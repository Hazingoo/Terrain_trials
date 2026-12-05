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
* telemetry at 50 Hz (position, velocity, roll/pitch/yaw, tilt, clearance above the terrain under
  the feet, command) saved as ``telemetry.json``, plus fall events and pass/fail checks;
* an MP4 of the chase camera (``run.record_video``) and PNG snapshots.

    antioch scenario run terrain_trial                       # flat-ground control
    antioch scenario run terrain_trial --all-cases           # physics verification cases
    antioch scenario run terrain_trial --rows '[{"spec_json": "{...}"}]'
"""

from __future__ import annotations

import json
import math
from typing import Literal

import antioch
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


@antioch.scenario(tags=["terrain"], config=CONFIG, cases=_CASES)
def terrain_trial(
    run: antioch.ScenarioRun,
    spec_json: str = SPEC_PARAM,
    run_label: str = LABEL_PARAM,
    material_binding: Literal["physics", "all"] = BINDING_PARAM,
) -> None:
    """Walk the pretrained Go2 through a spec-defined environment and judge the attempt (Newton, as unitree_walk)."""
    _trial(run, spec_json, run_label, material_binding, "newton")


@antioch.scenario(tags=["terrain-physx"], config=CONFIG_PHYSX,
                  cases=[antioch.case({"spec_json": ts.preset_json(n)}, id=n, tags=["physics-physx"]) for n in ts.PRESETS])
def terrain_trial_physx(
    run: antioch.ScenarioRun,
    spec_json: str = SPEC_PARAM,
    run_label: str = LABEL_PARAM,
    material_binding: Literal["physics", "all"] = BINDING_PARAM,
) -> None:
    """The same trial on PhysX: the web app's default engine.

    Newton (as configured in antioch-engine/isaac-sim-6.0.1) ignores authored surface friction: a
    12 degree ramp at mu 0.05 was climbed exactly like one at mu 1.0 (runs 55a73d7c, 0c6a8854, and
    1aeacef3 with an all-purpose binding). On PhysX the same iced ramp sends the Go2 sliding back
    ~5 m (run 2143d48b) while mu 1.0 is climbed (run ff1f8b59).
    """
    _trial(run, spec_json, run_label, material_binding, "physx")


def _trial(run, spec_json: str, run_label: str, material_binding: str, engine: str) -> None:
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

    go2 = Go2FlatTerrainPolicy(prim_path="/World/Go2", position=[0.0, 0.0, 0.50])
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
                                 "tilt_deg", "terrain_z", "clearance", "cmd_vx", "cmd_vy", "cmd_wz", "phase")}
    events: list[dict] = []

    def record(t, p, v, rpy_tilt, terrain_z, cmd, phase):
        roll, pitch, yaw, tilt = rpy_tilt
        row = {"t": t, "x": p[0], "y": p[1], "z": p[2], "vx": v[0], "vy": v[1], "vz": v[2], "speed": math.hypot(v[0], v[1]),
               "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch), "yaw_deg": math.degrees(yaw), "tilt_deg": tilt,
               "terrain_z": terrain_z, "clearance": p[2] - terrain_z, "cmd_vx": cmd[0], "cmd_vy": cmd[1], "cmd_wz": cmd[2], "phase": phase}
        for k, val in row.items():
            telemetry[k].append(round(float(val), 4) if not isinstance(val, str) else val)
        return row

    try:
        # ── Settle under zero command (as unitree_walk) ─────────────────────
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
        run.check("settled upright", settle_clear > 0.20 and settle_tilt < 15.0,
                  detail=f"clearance {settle_clear:.3f} m > 0.20 m, tilt {settle_tilt:.1f}° < 15.0°")
        snapshot("settled")

        # ── Walk ────────────────────────────────────────────────────────────
        min_clear, max_tilt, path_m, total_yaw = math.inf, 0.0, 0.0, 0.0
        max_x = float(settle_p[0])
        prev_yaw = settle_yaw
        fall = None
        violation_since = None
        goal_t = None
        stop_at = None
        steps = int(spec.duration_s / RENDER_DT)
        for i in range(steps):
            t_walk = i * RENDER_DT
            ramp = min(1.0, t_walk / RAMP_S) if RAMP_S > 0 else 1.0
            cvx, cvy, cwz = ts.command_at(spec, t_walk)
            if t_walk < RAMP_S:
                cvx, cvy, cwz = cvx * ramp, cvy * ramp, cwz * ramp
            if fall is not None:
                cvx = cvy = cwz = 0.0
            command[0], command[1], command[2] = cvx, cvy, cwz
            world.step(render=True)
            sim_t += RENDER_DT
            p, m = base_state()
            roll, pitch, yaw, tilt = m
            v = (p - prev_p) / RENDER_DT
            terrain_z = _feet_terrain(spec, p[0], p[1], yaw)
            row = record(sim_t, p, v, m, terrain_z, (cvx, cvy, cwz), "walk" if fall is None else "fallen")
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
        "policy": "isaacsim.robot.policy.examples Go2FlatTerrainPolicy (pretrained, unmodified)",
    }
    run.add_results(results)

    try:
        payload = {"schema": "terrain-trials.telemetry/v1", "rate_hz": 1.0 / RENDER_DT, "settle_s": SETTLE_S,
                   "spec": spec.model_dump(mode="json"), "derived": {k: v for k, v in derived.items() if k != "primitives"},
                   "events": events, "results": results, "columns": telemetry}
        with open("/tmp/telemetry.json", "w") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        run.add_artifact("/tmp/telemetry.json", name="telemetry.json", content_type="application/json",
                         description="50 Hz base pose, velocity, tilt, clearance and command, with events")
        with open("/tmp/spec.json", "w") as fh:
            json.dump(spec.model_dump(mode="json"), fh, indent=2)
        run.add_artifact("/tmp/spec.json", name="spec.json", content_type="application/json", description="The environment spec this run built")
    except Exception as exc:
        logger.error(f"could not store telemetry artifact: {exc}")

    # ── Checks (the verdict) ────────────────────────────────────────────────
    run.check("did not fall", fall is None,
              detail="no fall" if fall is None else f"fell at t={fall['walk_t']:.2f} s, x={fall['x']:.2f} m ({fall['reason']})")
    run.check("stayed upright", max_tilt <= spec.success.max_tilt_deg,
              detail=f"max tilt {max_tilt:.1f}° <= {spec.success.max_tilt_deg:.0f}° (before any fall)")
    if goal is not None:
        run.check("reached the goal", goal_t is not None,
                  detail=f"reached x={goal:.2f} m at t={goal_t:.2f} s" if goal_t is not None else f"furthest x={max_x:.2f} m of {goal:.2f} m")
    else:
        expected = abs(ts.reachable_x(spec))
        run.check("kept moving", path_m >= 0.3 * max(expected, 1.0), detail=f"path {path_m:.2f} m >= {0.3 * max(expected, 1.0):.2f} m")
