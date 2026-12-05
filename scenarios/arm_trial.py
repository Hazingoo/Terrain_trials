"""SO-101 pick-and-place trial: an arm counterpart of terrain_trial on Antioch (PhysX).

The robot is NVIDIA's Isaac Sim 6.0 SO-101 asset (``Isaac/Robots/RobotStudio/so101_new_calib``) with
its own joint drives. There is no learned policy: a scripted controller (scenarios/arm_controller.py)
plans with the arm's kinematics (scenarios/so101_kin.py) and sends joint position targets. Descent,
lift and lowering are Cartesian (IK every tick); transport is a joint-space move.

The grasp is contact-only: the cube is an ordinary rigid body held by the jaws' friction. Nothing
attaches it to the gripper, so a slip or drop is a real outcome. Success is judged from the cube's
pose after release (within tolerance of the target, resting on its support, upright).

Telemetry (50 Hz) goes to telemetry.json and telemetry.mcap like the Go2 trial: joints (position,
target, velocity, measured torque), grasp site (commanded, measured from the gripper link, and FK of
the measured joints), gripper, cube pose and velocity, phase, events.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time

import antioch
import arm_controller as actl
import arm_spec as asp
import so101_kin as kin
import telemetry_mcap as tm

logger = antioch.Logger("arm")

PHYSICS_DT = 1.0 / 240.0
RENDER_DT = 1.0 / 60.0
RATE_DIV = 1  # telemetry every render step (60 Hz)
ASSET = "/Isaac/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd"
CONFIG = antioch.SimulationConfig(physics_dt=PHYSICS_DT, render_dt=RENDER_DT, physics_engine="physx")
HOLD_DIST = 0.02   # cube centre within this of the grasp site counts as "in the gripper"

SPEC_PARAM = antioch.param(asp.preset_json("standard"), description="ArmTaskSpec JSON (see scenarios/arm_spec.py)")
LABEL_PARAM = antioch.param("", description="Free-form label from the web app (its local run id)")
CONTROLLER_PARAM = antioch.param("{}", description="ArmControllerConfig JSON (see scenarios/arm_controller.py); {} = defaults")


@antioch.scenario(tags=["arm", "so101"], config=CONFIG,
                  cases=[antioch.case({"spec_json": asp.preset_json(n)}, id=n, tags=["arm-presets"]) for n in asp.PRESETS])
def arm_trial_physx(
    run: antioch.ScenarioRun,
    spec_json: str = SPEC_PARAM,
    run_label: str = LABEL_PARAM,
    controller_json: str = CONTROLLER_PARAM,
) -> None:
    """Pick a cube up and place it on a target with the SO-101 arm (scripted, contact-only grasp)."""
    _trial(run, spec_json, run_label, controller_json)


def _import_mcap() -> bool:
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


def _quat_tilt_yaw(q):
    w, x, y, z = q
    up_z = 1.0 - 2.0 * (x * x + y * y)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
    yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return tilt, yaw


def _material(stage, path, friction, restitution=0.0):
    from pxr import UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(float(friction))
    api.CreateDynamicFrictionAttr().Set(float(friction))
    api.CreateRestitutionAttr().Set(float(restitution))
    return mat


def _bind(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _box(stage, path, center, size, color, *, collider=True, rigid=False, mass=None):
    from pxr import Gf, UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if rigid:
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        m = UsdPhysics.MassAPI.Apply(cube.GetPrim())
        m.CreateMassAttr(float(mass))
    return cube.GetPrim()


def _trial(run, spec_json: str, run_label: str, controller_json: str) -> None:
    import isaacsim.core.experimental.utils.stage as stage_utils
    import numpy as np
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf, UsdGeom, UsdLux

    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    spec = asp.parse(spec_json)
    derived = asp.derive(spec)
    cfg = actl.parse(controller_json)
    logger.info("spec json: " + asp.canonical_json(spec))
    logger.info("controller json: " + cfg.model_dump_json())
    c, tgt = spec.cube, spec.target
    w = c.size_m
    offset = kin.grasp_offset(w)
    site_h = kin.site_height(w, w)
    cube_yaw = math.radians(c.yaw_deg)
    grasp_yaw_world = cube_yaw  # jaws open along a face normal of the cube (the IK treats yaw mod 90 deg)
    cwx, cwy = asp.to_world(c.x_m, c.y_m)
    twx, twy = asp.to_world(tgt.x_m, tgt.y_m)
    support_t = tgt.platform_height_m

    world = antioch.world()
    stage = antioch.stage()
    SimulationManager.set_backend("torch")
    SimulationManager.set_physics_sim_device("cuda")
    root = get_assets_root_path()

    # ── Table (the ground plane), lights, cube, target, optional platform ───
    stage_utils.add_reference_to_stage(usd_path=root + "/Isaac/Environments/Grid/default_environment.usd", path="/World/ground")
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(900.0)
    table_mat = _material(stage, "/World/Looks/Table", spec.table.friction)
    ground_geom = stage.GetPrimAtPath("/World/ground/GroundPlane/CollisionPlane")
    if ground_geom.IsValid():
        _bind(ground_geom, table_mat)
    else:
        logger.warning("ground collision plane not found; table friction unbound")
    cube_prim = _box(stage, "/World/Cube", (cwx, cwy, w / 2 + 0.0005), (w, w, w), (0.85, 0.25, 0.2), rigid=True, mass=c.mass_kg)
    if c.yaw_deg:
        UsdGeom.Xformable(cube_prim).AddRotateZOp().Set(float(c.yaw_deg))
    _bind(cube_prim, _material(stage, "/World/Looks/Cube", c.friction))
    if PhysxSchema is not None:
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(cube_prim)
        rb.CreateSolverPositionIterationCountAttr(32)
        rb.CreateSolverVelocityIterationCountAttr(4)
        PhysxSchema.PhysxCollisionAPI.Apply(cube_prim).CreateContactOffsetAttr(0.002)
    if support_t > 0:
        _bind(_box(stage, "/World/Platform", (twx, twy, support_t / 2), (0.07, 0.07, support_t), (0.45, 0.5, 0.6)), table_mat)
    disc = UsdGeom.Cylinder.Define(stage, "/World/TargetMarker")
    disc.CreateRadiusAttr(float(tgt.tolerance_m)); disc.CreateHeightAttr(0.001); disc.CreateAxisAttr("Z")
    UsdGeom.Xformable(disc).AddTranslateOp().Set(Gf.Vec3d(twx, twy, support_t + 0.0006))
    disc.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.8, 0.35)])

    # ── Robot (asset drives; the gripper drive scaled by grip_gain_scale) ──
    robot_prim = stage.DefinePrim("/World/SO101", "Xform")
    robot_prim.GetReferences().AddReference(root + ASSET)
    arm = Articulation("/World/SO101")
    cube = RigidPrim("/World/Cube")
    gripper_link = RigidPrim("/World/SO101/gripper")
    world.reset()

    dof_names = list(arm.dof_names)
    logger.info(f"SO-101 dofs: {dof_names}")
    arm_idx = [dof_names.index(n) for n in kin.ARM]
    grip_idx = dof_names.index(kin.GRIPPER)
    order = arm_idx + [grip_idx]
    try:
        stiff, damp = arm.get_dof_gains()
        stiff, damp = stiff.numpy().reshape(-1).astype(float), damp.numpy().reshape(-1).astype(float)
        logger.info(f"drive gains (stiffness, damping): {dict(zip(dof_names, zip(stiff.round(4), damp.round(5))))}")
        if cfg.grip_gain_scale != 1.0:
            stiff[grip_idx] *= cfg.grip_gain_scale
            damp[grip_idx] *= cfg.grip_gain_scale
            arm.set_dof_gains(stiffnesses=stiff.reshape(1, -1), dampings=damp.reshape(1, -1))
    except Exception as exc:
        logger.warning(f"drive gains unavailable: {exc}")

    def q_now():
        return arm.get_dof_positions().numpy().reshape(-1).astype(float)

    def send(q_arm, g):
        full = q_now()
        for i, k in enumerate(arm_idx):
            full[k] = float(q_arm[i])
        full[grip_idx] = float(g)
        arm.set_dof_position_targets(full.reshape(1, -1))
        cmd["q"] = [float(v) for v in q_arm] + [float(g)]

    def cube_state():
        p, q = cube.get_world_poses()
        v, wv = cube.get_velocities()
        return (p.numpy().reshape(-1)[:3].astype(float), [float(x) for x in q.numpy().reshape(-1)[:4]],
                v.numpy().reshape(-1)[:3].astype(float))

    def site_meas():
        p, q = gripper_link.get_world_poses()
        return kin.site_from_gripper_pose(p.numpy().reshape(-1)[:3], [float(x) for x in q.numpy().reshape(-1)[:4]], offset)

    # Start pose: above the middle of the workspace, gripper open (set directly, before anything moves).
    open_g = math.radians(cfg.open_deg)
    close_g = kin.contact_angle(w) - math.radians(cfg.squeeze_deg)
    home_w = asp.to_world(0.18, 0.0)
    q_home, _, _ = kin.ik([home_w[0], home_w[1], 0.11], yaw=-math.pi / 2, offset=offset)
    full0 = q_now()
    for i, k in enumerate(arm_idx):
        full0[k] = q_home[i]
    full0[grip_idx] = open_g
    arm.set_dof_positions(full0.reshape(1, -1))
    cmd = {"q": [float(v) for v in q_home] + [open_g], "site": None}
    arm.set_dof_position_targets(full0.reshape(1, -1))

    def safe_height(x, y, base, want):
        """The highest carry height <= want (above the grasp height) that a top-down pose reaches."""
        lo, hi = 0.0, want
        if kin.ik([x, y, base + site_h + want], yaw=grasp_yaw_world, offset=offset)[2]:
            return want
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if kin.ik([x, y, base + site_h + mid], yaw=grasp_yaw_world, offset=offset)[2] else (lo, mid)
        return lo

    approach_h = min(safe_height(cwx, cwy, 0.0, cfg.approach_height_m), cfg.approach_height_m)
    lift_h = min(safe_height(cwx, cwy, 0.0, cfg.lift_height_m), safe_height(twx, twy, support_t, cfg.lift_height_m))
    lift_h = max(lift_h, support_t + 0.02) if support_t > 0 else lift_h
    plan_notes = []
    if approach_h < cfg.approach_height_m - 1e-4:
        plan_notes.append(f"approach height lowered to {approach_h:.3f} m (arm reach)")
    if lift_h < cfg.lift_height_m - 1e-4:
        plan_notes.append(f"carry height lowered to {lift_h:.3f} m (arm reach)")
    for n in plan_notes:
        logger.warning(n)

    # ── Camera, snapshots, video ────────────────────────────────────────────
    mid = ((cwx + twx) / 2, (cwy + twy) / 2)
    set_camera_view(eye=[mid[0] + 0.42, mid[1] - 0.42, 0.32], target=[mid[0] * 0.6, mid[1] * 0.8, 0.03])

    def snapshot(name):
        try:
            pixels = antioch.capture_viewport()
            if pixels is None:
                return
            frame = np.asarray(pixels)[..., :3].astype(np.uint8)
            logger.image(f"snapshots/{name}", frame)
            from PIL import Image
            Image.fromarray(frame).save(f"/tmp/{name}.png")
            run.add_artifact(f"/tmp/{name}.png", name=f"{name}.png", content_type="image/png")
        except Exception as exc:
            logger.warning(f"snapshot {name} failed: {exc}")

    for _ in range(3):
        world.step(render=True)
    snapshot("overview")
    video = None
    try:
        video = run.record_video("video.mp4", size=(960, 540), fps=30)
    except Exception as exc:
        logger.warning(f"video recording unavailable: {exc}")

    # ── Telemetry ───────────────────────────────────────────────────────────
    cols = {k: [] for k in ("t", "phase", "site_cmd_x", "site_cmd_y", "site_cmd_z", "site_x", "site_y", "site_z", "site_err",
                            "fk_err", "cube_x", "cube_y", "cube_z", "cube_tilt_deg", "cube_yaw_deg", "cube_speed",
                            "cube_height", "cube_site_dist", "held", "gripper_deg", "gripper_cmd_deg", "gripper_effort",
                            "target_dist_xy")}
    joints = {"names": list(kin.ARM) + [kin.GRIPPER], "position": [], "target": [], "velocity": [], "effort": [],
              "units": "rad, rad/s; effort = PhysX projected joint force (N*m)"}
    events: list[dict] = []
    checks: list[dict] = []
    t_sim = [0.0]
    phase = ["start"]
    st = {"held": False, "max_slip": 0.0, "max_cube_h": 0.0, "lifted": False, "carry_dist0": None, "ik_fail": [],
          "max_site_err": 0.0, "max_fk_err": 0.0, "pre_close_push": 0.0, "lifted_once": False}
    c0, _, _ = cube_state()

    def check(criterion, passed, detail):
        run.check(criterion, passed, detail=detail)
        checks.append({"criterion": criterion, "passed": bool(passed), "detail": detail})

    def event(kind, **kw):
        e = {"type": kind, "t": round(t_sim[0], 3), "phase": phase[0]} | kw
        events.append(e)
        logger.info(f"event {kind} at t={t_sim[0]:.2f} s: {kw}")

    def step_and_record():
        world.step(render=True)
        t_sim[0] += RENDER_DT
        q = q_now()
        cp, cq, cv = cube_state()
        s = site_meas()
        fk_s = kin.fk(q[arm_idx], offset=offset)["site"]
        tilt, yaw = _quat_tilt_yaw(cq)
        dist = float(np.linalg.norm(cp - s))
        support = support_t if math.hypot(cp[0] - twx, cp[1] - twy) < 0.045 else 0.0
        height = float(cp[2] - w / 2 - support)
        held = dist < HOLD_DIST  # in the gripper (on or off its support)
        if st["held"] and not held and st["lifted_once"] and phase[0] in ("lift", "transport", "lower"):
            event("drop", cube_site_dist=round(dist, 4), cube_height=round(height, 4), x=round(float(cp[0]), 4), y=round(float(cp[1]), 4))
        st["held"] = held
        if held and st["carry_dist0"] is None and phase[0] in ("lift", "transport"):
            st["carry_dist0"] = dist
        if held and st["carry_dist0"] is not None:
            st["max_slip"] = max(st["max_slip"], dist - st["carry_dist0"])
        st["max_cube_h"] = max(st["max_cube_h"], height)
        if held and height > 0.01:
            st["lifted_once"] = True
        if phase[0] in ("to_pregrasp", "descend", "refine"):
            st["pre_close_push"] = max(st["pre_close_push"], float(np.linalg.norm(cp[:2] - c0[:2])))
        site_cmd = cmd["site"] if cmd["site"] is not None else s
        se = float(np.linalg.norm(s - site_cmd)) if cmd["site"] is not None else 0.0
        fe = float(np.linalg.norm(s - fk_s))
        st["max_fk_err"] = max(st["max_fk_err"], fe)
        try:
            eff = arm.get_dof_projected_joint_forces().numpy().reshape(-1)
        except Exception:
            eff = None
        qd = arm.get_dof_velocities().numpy().reshape(-1)
        row = {"t": round(t_sim[0], 4), "phase": phase[0], "site_cmd_x": site_cmd[0], "site_cmd_y": site_cmd[1], "site_cmd_z": site_cmd[2],
               "site_x": s[0], "site_y": s[1], "site_z": s[2], "site_err": se, "fk_err": fe,
               "cube_x": cp[0], "cube_y": cp[1], "cube_z": cp[2], "cube_tilt_deg": tilt, "cube_yaw_deg": yaw,
               "cube_speed": float(np.linalg.norm(cv)), "cube_height": height, "cube_site_dist": dist, "held": int(held),
               "gripper_deg": math.degrees(q[grip_idx]), "gripper_cmd_deg": math.degrees(cmd["q"][5]),
               "gripper_effort": float(eff[grip_idx]) if eff is not None else 0.0,
               "target_dist_xy": float(math.hypot(cp[0] - twx, cp[1] - twy))}
        for k, v in row.items():
            cols[k].append(v if isinstance(v, (str, int)) else round(float(v), 5))
        joints["position"].append([round(float(q[k]), 5) for k in order])
        joints["target"].append([round(v, 5) for v in cmd["q"]])
        joints["velocity"].append([round(float(qd[k]), 4) for k in order])
        joints["effort"].append([round(float(eff[k]), 4) for k in order] if eff is not None else None)
        if len(cols["t"]) % 6 == 0:
            logger.scalar("cube/height", height)
            logger.scalar("cube/site_dist", dist)
            logger.scalar("gripper/deg", math.degrees(q[grip_idx]))
        return row

    deadline = spec.duration_s

    def timed_out():
        return t_sim[0] >= deadline

    def set_phase(name):
        phase[0] = name
        event("phase", name=name)

    def joint_move(q_goal, g, speed=None):
        q_start = q_now()[arm_idx]
        g_start = cmd["q"][5]
        span = float(np.max(np.abs(np.asarray(q_goal) - q_start)))
        dur = max(0.4, span / (speed or cfg.move_speed), abs(g - g_start) / 2.0)
        n = max(1, int(dur / RENDER_DT))
        for i in range(1, n + 1):
            a = i / n
            a = a * a * (3 - 2 * a)  # smoothstep
            q_t = q_start + a * (np.asarray(q_goal) - q_start)
            cmd["site"] = kin.fk(q_t, offset=offset)["site"]
            send(q_t, g_start + a * (g - g_start))
            step_and_record()
            if timed_out():
                return False
        return True

    def cart_move(p_from, p_to, g, speed):
        dist = float(np.linalg.norm(np.asarray(p_to) - np.asarray(p_from)))
        n = max(1, int(dist / speed / RENDER_DT))
        q_warm = q_now()[arm_idx]
        for i in range(1, n + 1):
            p = np.asarray(p_from) + (i / n) * (np.asarray(p_to) - np.asarray(p_from))
            q_t, err, ok = kin.ik(p, yaw=grasp_yaw_world, q0=q_warm, iters=60, offset=offset)
            if not ok and err > 0.005:
                st["ik_fail"].append(round(t_sim[0], 3))
            q_warm = q_t
            cmd["site"] = p
            send(q_t, g)
            step_and_record()
            if timed_out():
                return False
        return True

    def dwell(seconds, g=None):
        for _ in range(max(1, int(seconds / RENDER_DT))):
            if g is not None:
                send(cmd["q"][:5], g)
            step_and_record()
            if timed_out():
                return False
        return True

    def plan(x, y, z):
        q, err, ok = kin.ik([x, y, z], yaw=grasp_yaw_world, offset=offset)
        if not ok:
            event("unreachable", x=round(x, 4), y=round(y, 4), z=round(z, 4), ik_error_m=round(err, 4))
        return q, ok

    start_unix_ns = time.time_ns()
    outcome = {"kind": None}
    try:
        set_phase("settle")
        dwell(0.6)
        grasp_z = site_h
        pre = (cwx, cwy, grasp_z + approach_h)
        set_phase("to_pregrasp")
        q_pre, ok = plan(*pre)
        if not ok:
            outcome["kind"] = "unreachable"
            raise StopIteration
        joint_move(q_pre, open_g)
        dwell(0.3)
        set_phase("descend")
        if not cart_move(pre, (cwx, cwy, grasp_z), open_g, cfg.descend_speed):
            raise StopIteration
        dwell(0.3)
        if cfg.refine:
            set_phase("refine")
            for _ in range(2):
                cp, _, _ = cube_state()
                want = np.array([cp[0], cp[1], grasp_z])
                err = want - site_meas()
                if np.linalg.norm(err[:2]) < 0.002:
                    break
                corrected = np.asarray(cmd["site"]) + np.array([err[0], err[1], 0.0])
                if not cart_move(cmd["site"], corrected, open_g, cfg.descend_speed / 2):
                    raise StopIteration
                dwell(0.2)
        set_phase("close")
        cp, _, _ = cube_state()
        event("closing", cube_site_dist=round(float(np.linalg.norm(cp - site_meas())), 4), pushed_before_close_m=round(st["pre_close_push"], 4))
        if not dwell(cfg.close_dwell_s + 0.4, g=close_g):
            raise StopIteration
        q_g = math.degrees(q_now()[grip_idx])
        event("closed", gripper_deg=round(q_g, 2), contact_deg=round(math.degrees(kin.contact_angle(w)), 2),
              cube_site_dist=round(float(np.linalg.norm(cube_state()[0] - site_meas())), 4))
        set_phase("lift")
        here = np.asarray(cmd["site"])
        if not cart_move(here, here + np.array([0, 0, lift_h]), close_g, cfg.descend_speed * 1.5):
            raise StopIteration
        dwell(0.3, g=close_g)
        cp, _, _ = cube_state()
        h = float(cp[2] - w / 2)
        st["lifted"] = h > 0.5 * lift_h
        event("lift_check", cube_height=round(h, 4), lifted=st["lifted"], wanted=round(lift_h, 4))
        set_phase("transport")
        q_above, ok = plan(twx, twy, support_t + grasp_z + lift_h)
        if not ok:
            outcome["kind"] = "unreachable"
            raise StopIteration
        if not joint_move(q_above, close_g):
            raise StopIteration
        dwell(0.3, g=close_g)
        set_phase("lower")
        above = np.array([twx, twy, support_t + grasp_z + lift_h])
        if not cart_move(above, (twx, twy, support_t + grasp_z + 0.002), close_g, cfg.descend_speed):
            raise StopIteration
        dwell(0.2, g=close_g)
        set_phase("release")
        event("releasing", cube_height=round(float(cube_state()[0][2] - w / 2 - support_t), 4))
        if not dwell(0.6, g=open_g):
            raise StopIteration
        set_phase("retreat")
        here = np.asarray(cmd["site"])
        cart_move(here, here + np.array([0, 0, approach_h]), open_g, cfg.descend_speed * 1.5)
        set_phase("settle_end")
        dwell(1.0)
    except StopIteration:
        pass
    finally:
        if timed_out():
            event("timeout", limit_s=deadline)
        snapshot("end")
        if video is not None:
            try:
                video.stop()
            except Exception as exc:
                logger.warning(f"video finalize failed: {exc}")

    # ── Judge from the cube's own final pose ────────────────────────────────
    cp, cq, cv = cube_state()
    tilt, yaw = _quat_tilt_yaw(cq)
    tdist = float(math.hypot(cp[0] - twx, cp[1] - twy))
    on_target_support = abs(float(cp[2]) - (support_t + w / 2)) < 0.006
    on_table = abs(float(cp[2]) - w / 2) < 0.006
    resting = float(np.linalg.norm(cv)) < 0.02
    upright = (tilt % 90) < 15 or (tilt % 90) > 75
    in_tol = tdist <= tgt.tolerance_m
    drops = [e for e in events if e["type"] == "drop"]
    success = in_tol and on_target_support and resting and upright
    if outcome["kind"] is None:
        if success:
            outcome["kind"] = None
        elif not st["lifted"]:
            outcome["kind"] = "missed_grasp"
        elif drops:
            outcome["kind"] = "dropped"
        elif timed_out():
            outcome["kind"] = "timeout"
        elif not upright:
            outcome["kind"] = "tipped_over"
        elif not in_tol:
            outcome["kind"] = "off_target"
        else:
            outcome["kind"] = "not_resting"
    cube_xy = asp.from_world(float(cp[0]), float(cp[1]))
    results = {
        "robot": "so101", "spec_name": spec.name, "spec_hash": derived["spec_hash"], "run_label": run_label,
        "success": success, "failure_kind": outcome["kind"], "events": events,
        "final_cube_robot_xy": [round(cube_xy[0], 4), round(cube_xy[1], 4)], "final_cube_z": round(float(cp[2]), 4),
        "final_target_dist_m": round(tdist, 4), "tolerance_m": tgt.tolerance_m, "final_tilt_deg": round(tilt, 1),
        "lifted": st["lifted"], "max_cube_height_m": round(st["max_cube_h"], 4), "max_slip_m": round(st["max_slip"], 4),
        "drops": len(drops), "pushed_before_close_m": round(st["pre_close_push"], 4),
        "max_fk_mismatch_m": round(st["max_fk_err"], 4), "ik_failures": st["ik_fail"][:20],
        "approach_height_m": round(approach_h, 4), "lift_height_m": round(lift_h, 4), "plan_notes": plan_notes,
        "gripper": {"open_deg": cfg.open_deg, "close_cmd_deg": round(math.degrees(close_g), 2), "contact_deg": round(math.degrees(kin.contact_angle(w)), 2)},
        "duration_s": round(t_sim[0], 3), "physics": {"engine": "physx", "physics_dt": PHYSICS_DT, "render_dt": RENDER_DT},
        "policy": "scripted pick-and-place (IK + joint-space moves), no learned policy", "controller": cfg.model_dump(mode="json"),
        "grasp": "contact-only (friction), no attachment",
    }
    check("reachable", outcome["kind"] != "unreachable", "every planned pose had an IK solution" if outcome["kind"] != "unreachable" else "a planned pose was out of reach")
    check("grasped and lifted", st["lifted"], f"cube rose {st['max_cube_h'] * 100:.1f} cm (needed {0.5 * lift_h * 100:.1f} cm)")
    check("held through transport", st["lifted"] and not drops, "no drop" if not drops else f"dropped at t={drops[0]['t']:.2f} s ({drops[0]['phase']})")
    check("placed on target", in_tol and on_target_support, f"cube {tdist * 100:.1f} cm from the target (tolerance {tgt.tolerance_m * 100:.1f} cm), z={cp[2]:.3f} m")
    check("upright and at rest", upright and resting, f"tilt {tilt:.0f} deg, speed {float(np.linalg.norm(cv)):.3f} m/s")
    run.add_results(results)

    payload = {"schema": "terrain-trials.arm-telemetry/v1", "robot": "so101", "rate_hz": 1.0 / RENDER_DT, "start_unix_ns": start_unix_ns,
               "spec": spec.model_dump(mode="json"), "derived": derived, "controller": cfg.model_dump(mode="json"),
               "events": events, "results": results, "checks": checks, "columns": cols, "joints": joints,
               "frames": {"world": "simulator world: robot base at the origin facing -y", "robot": "x forward, y left (spec frame)",
                          "target_world": [twx, twy, support_t], "cube_start_world": [cwx, cwy, w / 2]},
               "notes": {"site_*": "grasp site from the simulated gripper link pose", "site_cmd_*": "commanded grasp site",
                         "fk_err": "measured site vs forward kinematics of the measured joints (model check)",
                         "held": "cube centre within 2 cm of the grasp site", "cube_height": "cube bottom above its support (table or platform)",
                         "drop": "the cube left the gripper (> 2 cm from the site) after having been lifted, during lift/transport/lower"}}
    try:
        with open("/tmp/telemetry.json", "w") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        run.add_artifact("/tmp/telemetry.json", name="telemetry.json", content_type="application/json",
                         description="60 Hz joints, grasp site, gripper, cube pose, phase, events")
        with open("/tmp/spec.json", "w") as fh:
            json.dump(spec.model_dump(mode="json"), fh, indent=2)
        run.add_artifact("/tmp/spec.json", name="spec.json", content_type="application/json", description="The task spec this run built")
    except Exception as exc:
        logger.error(f"could not store telemetry artifact: {exc}")
    if _import_mcap():
        try:
            counts = tm.write_arm_mcap(payload, "/tmp/telemetry.mcap")
            run.add_artifact("/tmp/telemetry.mcap", name="telemetry.mcap", content_type="application/octet-stream",
                             description="The same telemetry as MCAP for Alloy")
            logger.info(f"telemetry.mcap: {counts}")
        except Exception as exc:
            logger.error(f"could not write telemetry.mcap: {exc}")
