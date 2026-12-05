"""
Unitree Go2 terrain trial: the pretrained Go2 walks through an environment built from a JSON spec.

The robot, policy and control loop are Antioch's ``unitree_walk`` example
(antioch-examples/isaac-sim-6.0.1/unitree/walk.py, copied unchanged to
``scenarios/reference_walk.py``): Isaac Sim's pretrained ``Go2FlatTerrainPolicy`` on the torch
backend, stepped from POST_PHYSICS_STEP, Newton physics at 200 Hz / 50 Hz render. Nothing about the
controller is retrained or re-implemented. What this scenario adds:

* the environment: ramps, stairs, boxes (static or loose), friction patches and rough ground from
  ``terrain_spec.primitives`` as static colliders with their own physics materials;
* a velocity-command schedule instead of a constant command;
* telemetry at 50 Hz (position, linear/angular velocity, roll/pitch/yaw, tilt, clearance above the
  terrain under the feet, scheduled and applied command, the 12 joint positions/velocities/efforts,
  per-foot contact forces where the contact sensors report, and the surface under the robot) saved as
  ``telemetry.json`` (schema v2) and ``telemetry.mcap``, plus fall events and pass/fail checks;
* an optional command-level controller (``controller.py``: heading hold, lateral line hold, speed
  scaling, tilt slowdown) between the command schedule and the unchanged policy. Its default is the
  identity, so runs without ``controller_json`` behave exactly as before;
* an MP4 of the chase camera (``run.record_video``) and PNG snapshots.

    antioch scenario run terrain_trial                       # flat-ground control
    antioch scenario run terrain_trial --all-cases           # physics verification cases
    antioch scenario run terrain_trial --rows '[{"spec_json": "{...}"}]'
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from typing import Literal

import antioch
import controller as ctl
import telemetry_mcap as tm
import terrain_spec as ts

logger = antioch.Logger("terrain")

PHYSICS_DT = 1.0 / 200.0
RENDER_DT = 1.0 / 50.0
SETTLE_S = 1.5
RAMP_S = 1.0
POST_FALL_S = 1.0     # keep simulating this long after a fall so the video shows it, then stop
FALL_HOLD_S = 0.5     # a clearance/tilt violation must last this long to count as a fall
GO2_FEET = ((0.19, 0.15), (0.19, -0.15), (-0.19, 0.15), (-0.19, -0.15))  # approx foot xy in the body frame
CONFIG = antioch.SimulationConfig(physics_dt=PHYSICS_DT, render_dt=RENDER_DT, physics_engine="newton")
CONFIG_PHYSX = antioch.SimulationConfig(physics_dt=PHYSICS_DT, render_dt=RENDER_DT, physics_engine="physx")

_CASES = [antioch.case({"spec_json": ts.preset_json(name)}, id=name, tags=["physics"]) for name in ts.PRESETS]


def _pose_metrics(pos, quat):
    """Position, roll/pitch/yaw (rad) and tilt (deg) from an Isaac WXYZ quaternion."""
    w, x, y, z = quat
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    up_z = 1.0 - 2.0 * (x * x + y * y)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
    return roll, pitch, yaw, tilt


def _feet_terrain(spec, px, py, yaw):
    """Mean terrain height under the four approximate foot positions."""
    c, s = math.cos(yaw), math.sin(yaw)
    hs = [ts.terrain_height(spec, px + c * fx - s * fy, py + s * fx + c * fy) for fx, fy in GO2_FEET]
    return sum(hs) / len(hs)


def _surface_wins(prim) -> None:
    """Make this surface's friction the contact friction under Newton's MuJoCo solver.

    MuJoCo (and Newton's SolverMuJoCo, newton/_src/solvers/mujoco/kernels.py contact_params)
    resolves a contact's friction as max(geom1, geom2) unless one geom has a higher priority, whose
    friction then wins. Without this an ice patch under the Go2's rubber feet gets the feet's
    friction: ice (0.05) and a mu 1.0 control ran identically (Antioch runs fbca84a4, 6fa65bfb).
    Newton reads ``mjc:priority`` from shape and material prims; PhysX ignores it.
    """
    from pxr import Sdf

    prim.CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int).Set(1)


def _build_environment(stage, spec, logger, binding: str = "physics"):
    """Static colliders (and loose rigid bodies) for every primitive, each with a physics material."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    try:
        from pxr import PhysxSchema
    except ImportError:  # pragma: no cover - present in Isaac Sim
        PhysxSchema = None

    UsdGeom.Xform.Define(stage, "/World/Terrain")
    UsdGeom.Scope.Define(stage, "/World/Terrain/Looks")
    materials: dict[float, UsdShade.Material] = {}

    def material(mu: float) -> UsdShade.Material:
        key = round(float(mu), 4)
        if key not in materials:
            path = f"/World/Terrain/Looks/mu_{str(key).replace('.', '_')}"
            mat = UsdShade.Material.Define(stage, path)
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr().Set(key)
            api.CreateDynamicFrictionAttr().Set(key)
            api.CreateRestitutionAttr().Set(float(spec.ground.restitution))
            _surface_wins(mat.GetPrim())
            if PhysxSchema is not None:
                # "min" outranks the default "average", so a 0.05 ice patch stays 0.05 against the
                # robot's rubber feet instead of being averaged up towards their friction.
                PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
            materials[key] = mat
        return materials[key]

    for p in ts.primitives(spec):
        path = f"/World/Terrain/{p['name']}"
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*p["color"])])
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*p["center"]))
        # USD rotateY(+θ) tips +x downwards; the spec's pitch > 0 tips +x up.
        xf.AddRotateXYZOp().Set(Gf.Vec3f(0.0, -float(p["pitch_deg"]), float(p["yaw_deg"])))
        xf.AddScaleOp().Set(Gf.Vec3f(*p["size"]))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        if p["dynamic"]:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(p["mass_kg"]))
        _surface_wins(prim)
        mu = p["friction"] if p["friction"] is not None else spec.ground.friction
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        if binding == "all":  # all-purpose binding, as unitree_walk binds its ground material
            api.Bind(material(mu))
        else:
            api.Bind(material(mu), UsdShade.Tokens.weakerThanDescendants, "physics")
    logger.info(f"built {len(ts.primitives(spec))} terrain colliders with {len(materials)} materials")


SPEC_PARAM = antioch.param(ts.preset_json("flat"), description="EnvironmentSpec JSON (see scenarios/terrain_spec.py)")
LABEL_PARAM = antioch.param("", description="Free-form label from the web app (its local run id)")
BINDING_PARAM = antioch.param("physics", description="Terrain material binding purpose: 'physics' or 'all' (diagnostic)")
CONTROLLER_PARAM = antioch.param("{}", description="ControllerConfig JSON (see scenarios/controller.py); {} = plain scheduled command")
POLICY_PARAM = antioch.param("", description='Uploaded policy: {"id","path","sha256":{"policy.pt","env.yaml"}} JSON; "" = Isaac Sim built-in')


@antioch.scenario(tags=["terrain"], config=CONFIG, cases=_CASES)
def terrain_trial(
    run: antioch.ScenarioRun,
    spec_json: str = SPEC_PARAM,
    run_label: str = LABEL_PARAM,
    material_binding: Literal["physics", "all"] = BINDING_PARAM,
    controller_json: str = CONTROLLER_PARAM,
    policy_json: str = POLICY_PARAM,
) -> None:
    """Walk the pretrained Go2 through a spec-defined environment and judge the attempt (Newton, as unitree_walk)."""
    _trial(run, spec_json, run_label, material_binding, "newton", controller_json, policy_json)


@antioch.scenario(tags=["terrain-physx"], config=CONFIG_PHYSX,
                  cases=[antioch.case({"spec_json": ts.preset_json(n)}, id=n, tags=["physics-physx"]) for n in ts.PRESETS])
def terrain_trial_physx(
    run: antioch.ScenarioRun,
    spec_json: str = SPEC_PARAM,
    run_label: str = LABEL_PARAM,
    material_binding: Literal["physics", "all"] = BINDING_PARAM,
    controller_json: str = CONTROLLER_PARAM,
    policy_json: str = POLICY_PARAM,
) -> None:
    """The same trial on PhysX: the web app's default engine.

    Newton (as configured in antioch-engine/isaac-sim-6.0.1) ignores authored surface friction: a
    12 degree ramp at mu 0.05 was climbed exactly like one at mu 1.0 (runs 55a73d7c, 0c6a8854, and
    1aeacef3 with an all-purpose binding). On PhysX the same iced ramp sends the Go2 sliding back
    ~5 m (run 2143d48b) while mu 1.0 is climbed (run ff1f8b59).
    """
    _trial(run, spec_json, run_label, material_binding, "physx", controller_json, policy_json)


def _import_mcap() -> bool:
    """The ``mcap`` writer is pure Python; install it to /tmp if the engine image lacks it."""
    try:
        import mcap  # noqa: F401
        return True
    except ImportError:
        pass
    target = "/tmp/terrain_trials_pydeps"
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", target, "mcap>=1.2"],
                       check=True, timeout=120, capture_output=True)
        if target not in sys.path:
            sys.path.insert(0, target)
        import mcap  # noqa: F401
        return True
    except Exception as exc:
        logger.warning(f"mcap unavailable on the engine ({exc}); the web app converts telemetry.json locally")
        return False


def _foot_contact_sensors(stage):
    """One contact sensor per lower-leg rigid body (feet are collision geoms on the calf links).

    Uses isaacsim.sensors.experimental.physics (PhysX contact reporting). Any failure leaves contacts
    out of the telemetry instead of failing the run.
    """
    from pxr import Usd, UsdPhysics

    try:
        import omni.kit.app

        mgr = omni.kit.app.get_app().get_extension_manager()
        ext = "isaacsim.sensors.experimental.physics"
        if not mgr.is_extension_enabled(ext):
            mgr.set_extension_enabled_immediate(ext, True)
        from isaacsim.sensors.experimental.physics import Contact, ContactSensor
    except Exception as exc:
        logger.warning(f"contact sensors unavailable: {exc}")
        return []
    bodies = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Go2")):
        name = prim.GetName()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (name.endswith("_foot") or name.endswith("_calf")):
            leg = name.rsplit("_", 1)[0]
            if leg not in bodies or name.endswith("_foot"):
                bodies[leg] = str(prim.GetPath())
    sensors = []
    for leg in sorted(bodies):
        try:
            sensors.append((leg, ContactSensor(Contact.create(bodies[leg] + "/foot_contact", min_threshold=0.1, max_threshold=100000.0))))
        except Exception as exc:
            logger.warning(f"contact sensor on {bodies[leg]} failed: {exc}")
    logger.info(f"foot contact sensors: {[leg for leg, _ in sensors]} on {sorted(bodies.values())}")
    return sensors


def _resolve_policy(policy_json: str) -> dict | None:
    """An uploaded policy synced with the project source (policies/<id>/), checked against its hashes."""
    if not (policy_json or "").strip():
        return None
    import hashlib
    import os

    ref = json.loads(policy_json)
    rel = str(ref["path"])
    if not rel.startswith("policies/") or ".." in rel:
        raise ValueError(f"policy path must be under policies/: {rel!r}")
    base = os.path.join(os.environ.get("ANTIOCH_PROJECT_DIR", "/workspace/project"), rel)
    files = {}
    for name in ("policy.pt", "env.yaml"):
        path = os.path.join(base, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"uploaded policy file {rel}/{name} did not reach the session; is policies/ gitignored or excluded from sync?")
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        want = (ref.get("sha256") or {}).get(name)
        if want and digest != want:
            raise ValueError(f"{rel}/{name} sha256 {digest[:12]} does not match the uploaded {want[:12]}")
        files[name] = path
    return {"id": ref.get("id"), "name": ref.get("name"), "path": rel, "policy_path": files["policy.pt"], "env_config_path": files["env.yaml"]}


def _trial(run, spec_json: str, run_label: str, material_binding: str, engine: str, controller_json: str = "{}", policy_json: str = "") -> None:
    import isaacsim.core.experimental.utils.stage as stage_utils
    import numpy as np
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.policy.examples.robots import Go2FlatTerrainPolicy
    from isaacsim.storage.native import get_assets_root_path
    from pxr import UsdLux, UsdPhysics, UsdShade

    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    spec = ts.parse(spec_json)
    derived = ts.derive(spec)
    cfg = ctl.parse(controller_json)
    logger.info("controller json: " + cfg.model_dump_json())
    goal = derived["goal_x"]
    logger.info(f"spec '{spec.name}' ({derived['spec_hash']}): {len(spec.features)} features, goal x={goal}")
    # Logger.value would hand a nested dict to Rerun, which raises; log the spec as one JSON line.
    logger.info("spec json: " + ts.canonical_json(spec))

    world = antioch.world()
    stage = antioch.stage()

    # ── Robot environment exactly as in unitree_walk ────────────────────────
    SimulationManager.set_backend("torch")
    SimulationManager.set_physics_sim_device("cuda")

    stage_utils.add_reference_to_stage(
        usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
        path="/World/ground",
    )
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(700.0)
    material = UsdShade.Material.Define(stage, "/World/ground/Looks/PhysicsMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr().Set(float(spec.ground.friction))
    physics_material.CreateDynamicFrictionAttr().Set(float(spec.ground.friction))
    physics_material.CreateRestitutionAttr().Set(float(spec.ground.restitution))
    ground_geom = stage.GetPrimAtPath("/World/ground/GroundPlane/CollisionPlane")
    if spec.ground.friction != 1.0:  # leave the reference ground untouched at the training friction
        if PhysxSchema is not None:
            PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
        _surface_wins(material.GetPrim())
        if ground_geom.IsValid():
            _surface_wins(ground_geom)
    if ground_geom.IsValid():
        UsdShade.MaterialBindingAPI.Apply(ground_geom).Bind(material)
    else:
        logger.warning("ground collision plane not found; friction material unbound")

    # ── The spec's environment ──────────────────────────────────────────────
    _build_environment(stage, spec, logger, material_binding)

    policy = _resolve_policy(policy_json)
    if policy:  # same robot wrapper (observation and action layout), different weights and env config
        logger.info(f"loading uploaded policy {policy['id']} ({policy['name']}) from {policy['path']}")
        go2 = Go2FlatTerrainPolicy(prim_path="/World/Go2", position=[0.0, 0.0, 0.50],
                                   policy_path=policy["policy_path"], env_config_path=policy["env_config_path"])
    else:
        go2 = Go2FlatTerrainPolicy(prim_path="/World/Go2", position=[0.0, 0.0, 0.50])
    contact_sensors = _foot_contact_sensors(stage) if engine == "physx" else []
    world.reset()

    import torch

    device = torch.device(str(go2.robot._device))
    command = torch.zeros(3, device=device)

    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

    physics_ready = {"value": False}

    def on_physics_step(step_size: float, context: object = None) -> None:
        if physics_ready["value"]:
            go2.forward(step_size, command)
        else:
            physics_ready["value"] = True
            go2.initialize()
            go2.post_reset()

    policy_callback = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)

    def base_state():
        pos, quat = go2.robot.get_world_poses()
        p = pos.numpy().reshape(-1)[:3].astype(float)
        q = [float(v) for v in quat.numpy().reshape(-1)[:4]]  # WXYZ
        return p, _pose_metrics(p, q)

    joint_names = list(go2.robot.dof_names)
    joints = {"names": joint_names, "position": [], "velocity": [], "effort": [],
              "units": "rad, rad/s; effort = PhysX projected joint force (N*m), the active joint torque the drives produced"}
    try:  # calf links: their incoming (knee) joint force carries the foot's ground load
        calf_names = [n for n in go2.robot.link_names if n.endswith("_calf")]
        calf_idx = go2.robot.get_link_indices(calf_names) if calf_names else None
    except Exception as exc:
        calf_names, calf_idx = [], None
        logger.warning(f"calf links unavailable: {exc}")
    leg_load = {"names": [n.replace("_calf", "") for n in calf_names], "force_n": [],
                "note": "magnitude of each calf link's incoming (knee) joint force from PhysX; a proxy for foot load, not a contact sensor"}
    contacts = {"names": [leg for leg, _ in contact_sensors], "force": [], "in_contact": [], "valid_samples": 0}
    angular = {"ok": True}

    def sample_robot():
        """Joint states, foot contacts and the world-frame angular velocity for one telemetry row."""
        rnd = lambda a: [round(float(v), 4) for v in a]  # noqa: E731
        if joints is not None:
            try:
                q = rnd(go2.robot.get_dof_positions().numpy().reshape(-1))
                qd = rnd(go2.robot.get_dof_velocities().numpy().reshape(-1))
            except Exception as exc:  # keep the run; drop joint telemetry
                logger.warning(f"joint states unavailable: {exc}")
                joints["position"], joints["velocity"], joints["effort"] = [], [], []
                joints["disabled"] = str(exc)
            else:
                if "disabled" not in joints:
                    joints["position"].append(q)
                    joints["velocity"].append(qd)
                    try:
                        joints["effort"].append(rnd(go2.robot.get_dof_projected_joint_forces().numpy().reshape(-1)))
                    except Exception:
                        joints["effort"].append(None)
        if calf_idx is not None and leg_load is not None:
            try:
                f, _ = go2.robot.get_link_incoming_joint_force(link_indices=calf_idx)
                arr = f.numpy().reshape(-1, 3)
                leg_load["force_n"].append([round(float((r * r).sum() ** 0.5), 2) for r in arr])
            except Exception as exc:
                logger.warning(f"leg load unavailable: {exc}")
                leg_load["force_n"] = []
                leg_load["disabled"] = str(exc)
        if contact_sensors:
            forces, flags = [], []
            for _, sensor in contact_sensors:
                r = sensor.get_sensor_reading()
                ok = bool(getattr(r, "is_valid", False))
                contacts["valid_samples"] += int(ok)
                forces.append(round(float(r.value), 3) if ok else 0.0)
                flags.append(bool(r.in_contact) if ok else False)
            contacts["force"].append(forces)
            contacts["in_contact"].append(flags)
        w = (0.0, 0.0, 0.0)
        if angular["ok"]:
            try:
                _, ang = go2.robot.get_velocities()
                w = tuple(float(v) for v in ang.numpy().reshape(-1)[:3])
            except Exception as exc:
                angular["ok"] = False
                logger.warning(f"angular velocity unavailable: {exc}")
        return w

    def chase_camera(target) -> None:
        tz = ts.terrain_height(spec, float(target[0]), float(target[1]))
        eye = [float(target[0]) - 1.8, float(target[1]) - 1.8, 1.2 + tz]
        set_camera_view(eye=eye, target=[float(target[0]), float(target[1]), 0.3 + tz])

    def viewport_frame():
        pixels = antioch.capture_viewport()
        if pixels is None:
            return None
        return np.asarray(pixels)[..., :3].astype(np.uint8)

    def snapshot(name: str) -> None:
        frame = viewport_frame()
        if frame is None:
            logger.warning(f"viewport capture returned no frame for {name}")
            return
        logger.image(f"snapshots/{name}", frame)
        try:
            from PIL import Image

            path = f"/tmp/{name}.png"
            Image.fromarray(frame).save(path)
            run.add_artifact(path, name=f"{name}.png", content_type="image/png")
        except Exception as exc:
            logger.warning(f"could not save {name}.png: {exc}")

    # Overview shot of the whole course before anything moves.
    end_x = max(derived["course_end_x"], 3.0)
    set_camera_view(eye=[end_x * 0.5 - 1.0, -end_x * 0.9 - 2.0, end_x * 0.45 + 1.5], target=[end_x * 0.5, 0.0, 0.0])
    for _ in range(3):
        world.step(render=True)
    snapshot("overview")

    video = None
    try:
        video = run.record_video("video.mp4", size=(960, 540), fps=25)
    except Exception as exc:  # the MP4 is evidence, not the measurement: keep going without it
        logger.warning(f"video recording unavailable: {exc}")

    telemetry = {k: [] for k in ("t", "x", "y", "z", "vx", "vy", "vz", "speed", "roll_deg", "pitch_deg", "yaw_deg",
                                 "tilt_deg", "terrain_z", "clearance", "cmd_vx", "cmd_vy", "cmd_wz", "phase",
                                 "wx", "wy", "wz", "sched_vx", "sched_vy", "sched_wz", "heading_err", "lateral_err", "speed_scale",
                                 "surface_feature", "surface_kind", "surface_part", "surface_friction")}
    events: list[dict] = []
    checks: list[dict] = []

    def check(criterion: str, passed: bool, detail: str) -> None:
        run.check(criterion, passed, detail=detail)
        checks.append({"criterion": criterion, "passed": bool(passed), "detail": detail})

    def record(t, p, v, rpy_tilt, terrain_z, cmd, phase, sched=None, info=None):
        roll, pitch, yaw, tilt = rpy_tilt
        w = sample_robot()
        surf = ts.surface_at(spec, float(p[0]), float(p[1]))
        sched = sched or cmd
        info = info or {}
        row = {"t": t, "x": p[0], "y": p[1], "z": p[2], "vx": v[0], "vy": v[1], "vz": v[2], "speed": math.hypot(v[0], v[1]),
               "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch), "yaw_deg": math.degrees(yaw), "tilt_deg": tilt,
               "terrain_z": terrain_z, "clearance": p[2] - terrain_z, "cmd_vx": cmd[0], "cmd_vy": cmd[1], "cmd_wz": cmd[2], "phase": phase,
               "wx": w[0], "wy": w[1], "wz": w[2], "sched_vx": sched[0], "sched_vy": sched[1], "sched_wz": sched[2],
               "heading_err": info.get("heading_err", 0.0), "lateral_err": info.get("lateral_err", 0.0),
               "speed_scale": info.get("speed_scale", 1.0), "surface_feature": surf["feature"], "surface_kind": surf["kind"],
               "surface_part": surf["part"], "surface_friction": surf["friction"]}
        for k, val in row.items():
            telemetry[k].append(val if isinstance(val, (str, int)) or val is None else round(float(val), 4))
        return row

    try:
        # ── Settle under zero command (as unitree_walk) ─────────────────────
        start_unix_ns = time.time_ns()
        p0, m0 = base_state()
        chase_camera(p0)
        prev_p = p0
        sim_t = 0.0
        for i in range(int(SETTLE_S / RENDER_DT)):
            world.step(render=True)
            sim_t += RENDER_DT
            p, m = base_state()
            v = (p - prev_p) / RENDER_DT
            prev_p = p
            record(sim_t, p, v, m, _feet_terrain(spec, p[0], p[1], m[2]), (0.0, 0.0, 0.0), "settle")
        settle_p, (_, _, settle_yaw, settle_tilt) = base_state()
        settle_clear = float(settle_p[2]) - _feet_terrain(spec, settle_p[0], settle_p[1], settle_yaw)
        check("settled upright", settle_clear > 0.20 and settle_tilt < 15.0,
              f"clearance {settle_clear:.3f} m > 0.20 m, tilt {settle_tilt:.1f}° < 15.0°")
        snapshot("settled")

        # ── Walk ────────────────────────────────────────────────────────────
        min_clear, max_tilt, path_m, total_yaw = math.inf, 0.0, 0.0, 0.0
        max_x = float(settle_p[0])
        prev_yaw = settle_yaw
        fall = None
        violation_since = None
        goal_t = None
        stop_at = None
        shaper = ctl.CommandShaper(cfg, float(settle_p[0]), float(settle_p[1]), settle_yaw)
        cur_p, cur_yaw, cur_tilt = settle_p, settle_yaw, settle_tilt
        max_lat = 0.0
        steps = int(spec.duration_s / RENDER_DT)
        for i in range(steps):
            t_walk = i * RENDER_DT
            ramp = min(1.0, t_walk / RAMP_S) if RAMP_S > 0 else 1.0
            svx, svy, swz = ts.command_at(spec, t_walk)
            if t_walk < RAMP_S:
                svx, svy, swz = svx * ramp, svy * ramp, swz * ramp
            cvx, cvy, cwz, info = shaper.step(RENDER_DT, (svx, svy, swz), float(cur_p[0]), float(cur_p[1]), cur_yaw, cur_tilt)
            if fall is not None:
                cvx = cvy = cwz = 0.0
                svx = svy = swz = 0.0
            command[0], command[1], command[2] = cvx, cvy, cwz
            world.step(render=True)
            sim_t += RENDER_DT
            p, m = base_state()
            roll, pitch, yaw, tilt = m
            v = (p - prev_p) / RENDER_DT
            terrain_z = _feet_terrain(spec, p[0], p[1], yaw)
            row = record(sim_t, p, v, m, terrain_z, (cvx, cvy, cwz), "walk" if fall is None else "fallen", (svx, svy, swz), info)
            cur_p, cur_yaw, cur_tilt = p, yaw, tilt
            if fall is None:
                max_lat = max(max_lat, abs(info["lateral_err"]))
            path_m += float(np.linalg.norm((p - prev_p)[:2]))
            dyaw = yaw - prev_yaw
            total_yaw += math.atan2(math.sin(dyaw), math.cos(dyaw))
            prev_yaw, prev_p = yaw, p
            max_x = max(max_x, float(p[0]))
            if fall is None and violation_since is None:  # stats up to the start of any fall
                min_clear = min(min_clear, row["clearance"])
                max_tilt = max(max_tilt, tilt)
            if fall is None:
                if goal is not None and goal_t is None and p[0] >= goal:
                    goal_t = t_walk
                    events.append({"type": "goal_reached", "t": round(sim_t, 3), "x": round(float(p[0]), 3)})
                    logger.info(f"goal x={goal} reached at t={t_walk:.2f} s")
                bad = tilt > spec.success.max_tilt_deg or row["clearance"] < spec.success.min_clearance_m
                if bad:
                    violation_since = sim_t if violation_since is None else violation_since
                    if sim_t - violation_since >= FALL_HOLD_S:
                        reason = "tilt" if tilt > spec.success.max_tilt_deg else "low clearance"
                        fall = {"type": "fall", "t": round(violation_since, 3), "walk_t": round(violation_since - SETTLE_S, 3),
                                "x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "reason": reason,
                                "tilt_deg": round(tilt, 1), "clearance_m": round(row["clearance"], 3),
                                "terrain_z": round(terrain_z, 3)}
                        events.append(fall)
                        logger.warning(f"FALL at t={violation_since:.2f} s, x={p[0]:.2f} m ({reason})")
                        stop_at = i + int(POST_FALL_S / RENDER_DT)
                else:
                    violation_since = None
            if i % 5 == 0:
                logger.scalar("base/x", float(p[0]))
                logger.scalar("base/y", float(p[1]))
                logger.scalar("base/height", float(p[2]))
                logger.scalar("base/clearance", row["clearance"])
                logger.scalar("base/tilt_deg", tilt)
                logger.scalar("base/speed_mps", row["speed"])
                logger.scalar("base/yaw_deg", math.degrees(total_yaw))
                logger.scalar("command/vx", cvx)
            chase_camera(p)
            if i == steps // 2 and fall is None:
                snapshot("mid_walk")
            if stop_at is not None and i >= stop_at:
                break
        end_p, (_, _, _, end_tilt) = base_state()
        snapshot("fall" if fall else "end")
    finally:
        SimulationManager.deregister_callback(policy_callback)
        if video is not None:
            try:
                video.stop()
            except Exception as exc:
                logger.warning(f"video finalize failed: {exc}")

    # ── Results ─────────────────────────────────────────────────────────────
    walked_s = min(spec.duration_s, (i + 1) * RENDER_DT)
    progress = float(end_p[0] - settle_p[0])
    results = {
        "spec_name": spec.name,
        "spec_hash": derived["spec_hash"],
        "run_label": run_label,
        "goal_x_m": goal,
        "course_end_x_m": derived["course_end_x"],
        "fell": fall is not None,
        "fall": fall,
        "events": events,
        "reached_goal": goal_t is not None,
        "goal_time_s": None if goal_t is None else round(goal_t, 2),
        "progress_x_m": round(progress, 3),
        "max_x_m": round(max_x, 3),
        "path_m": round(path_m, 3),
        "walked_s": round(walked_s, 2),
        "mean_speed_mps": round(path_m / walked_s, 3) if walked_s > 0 else 0.0,
        "min_clearance_m": round(min_clear, 3) if math.isfinite(min_clear) else None,
        "max_tilt_deg": round(max_tilt, 1),
        "final_position": [round(float(v), 3) for v in end_p],
        "final_tilt_deg": round(end_tilt, 1),
        "total_yaw_deg": round(math.degrees(total_yaw), 1),
        "collider_count": derived["collider_count"],
        "physics": {"engine": engine, "material_binding": material_binding, "physics_dt": PHYSICS_DT, "render_dt": RENDER_DT},
        "policy": ("isaacsim.robot.policy.examples Go2FlatTerrainPolicy (pretrained, unmodified)" if not policy else
                   f"Go2FlatTerrainPolicy wrapper with uploaded policy {policy['id']} ({policy['name']})"),
        "policy_id": policy["id"] if policy else "builtin",
        "controller": cfg.model_dump(mode="json"),
        "max_lateral_offset_m": round(max_lat, 3),
        "telemetry_signals": {"joints": len(joint_names), "contact_sensors": len(contact_sensors),
                              "contact_valid_samples": contacts["valid_samples"], "angular_velocity": angular["ok"]},
    }
    # A signal that never left zero is not a measurement: leave it out (and say so) instead of recording zeros.
    omitted = {}
    if joints["effort"] and (any(e is None for e in joints["effort"]) or not any(any(abs(v) > 1e-6 for v in e) for e in joints["effort"])):
        joints["effort"] = None
        omitted["joint_effort"] = "projected joint forces unavailable or all zero"
    if contacts["valid_samples"] and not any(any(v > 0 for v in r) for r in contacts["force"]):
        omitted["foot_contacts"] = f"{len(contact_sensors)} contact sensors reported no contact in {contacts['valid_samples']} readings"
        contacts["valid_samples"] = 0
    if "disabled" in leg_load or not leg_load["force_n"] or not any(any(v > 0 for v in r) for r in leg_load["force_n"]):
        omitted["leg_load"] = leg_load.get("disabled", "calf incoming joint forces unavailable or all zero")
        leg_load = None
    if omitted:
        logger.warning(f"telemetry signals omitted: {omitted}")
    results["telemetry_signals"].update({"omitted": omitted, "leg_load": leg_load is not None})
    run.add_results(results)

    # ── Checks (the verdict) ────────────────────────────────────────────────
    check("did not fall", fall is None,
          "no fall" if fall is None else f"fell at t={fall['walk_t']:.2f} s, x={fall['x']:.2f} m ({fall['reason']})")
    check("stayed upright", max_tilt <= spec.success.max_tilt_deg,
          f"max tilt {max_tilt:.1f}° <= {spec.success.max_tilt_deg:.0f}° (before any fall)")
    if goal is not None:
        check("reached the goal", goal_t is not None,
              f"reached x={goal:.2f} m at t={goal_t:.2f} s" if goal_t is not None else f"furthest x={max_x:.2f} m of {goal:.2f} m")
    else:
        expected = abs(ts.reachable_x(spec))
        check("kept moving", path_m >= 0.3 * max(expected, 1.0), f"path {path_m:.2f} m >= {0.3 * max(expected, 1.0):.2f} m")

    # ── Telemetry artifacts: JSON (web app) and MCAP (Alloy) ────────────────
    payload = {"schema": "terrain-trials.telemetry/v2", "rate_hz": 1.0 / RENDER_DT, "settle_s": SETTLE_S,
               "start_unix_ns": start_unix_ns, "spec": spec.model_dump(mode="json"),
               "derived": {k: v for k, v in derived.items() if k != "primitives"}, "controller": cfg.model_dump(mode="json"),
               "events": events, "results": results, "checks": checks, "columns": telemetry,
               "joints": joints if joints["position"] else None,
               "contacts": contacts if contacts["valid_samples"] > 0 else None,
               "leg_load": leg_load, "omitted": omitted,
               "notes": {"wx_wy_wz": "world frame, rad/s", "cmd_*": "command sent to the policy (after the controller)",
                         "sched_*": "scheduled command (spec), before the controller", "contacts": "IsaacContactSensor per calf link, N"}}
    try:
        with open("/tmp/telemetry.json", "w") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        run.add_artifact("/tmp/telemetry.json", name="telemetry.json", content_type="application/json",
                         description="50 Hz base pose, velocities, tilt, clearance, commands, joints, contacts, surface, events")
        with open("/tmp/spec.json", "w") as fh:
            json.dump(spec.model_dump(mode="json"), fh, indent=2)
        run.add_artifact("/tmp/spec.json", name="spec.json", content_type="application/json", description="The environment spec this run built")
    except Exception as exc:
        logger.error(f"could not store telemetry artifact: {exc}")
    if _import_mcap():
        try:
            counts = tm.write_mcap(payload, "/tmp/telemetry.mcap")
            run.add_artifact("/tmp/telemetry.mcap", name="telemetry.mcap", content_type="application/octet-stream",
                             description="The same telemetry as MCAP (JSON messages with JSON Schemas) for Alloy")
            logger.info(f"telemetry.mcap: {counts}")
        except Exception as exc:
            logger.error(f"could not write telemetry.mcap: {exc}")
