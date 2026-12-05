"""SO-101 arm kinematics (numpy only), from NVIDIA's Isaac Sim 6.0 asset
``Isaac/Robots/RobotStudio/so101_new_calib/so101_new_calib.usd``.

Each revolute joint's frame is given in its parent link (``physics:localPos0`` / ``localRot0``, WXYZ)
and coincides with the child link's frame (``localPos1`` = 0, ``localRot1`` = identity), rotating about
its local Z axis. So ``child = parent @ T(pos0) @ R(rot0) @ Rz(q)``. The base is fixed at the world
origin (``root_joint``). At q = 0 this reproduces the asset's link transforms (tests check it).

Frames: the robot base sits at the world origin facing -y (its forward), z up. The grasp site is the
point between the jaw tips' inner faces, GRASP_OFFSET in the gripper link frame (its -z axis points
from the wrist to the jaw tips; its x axis is the jaw opening direction).
"""

from __future__ import annotations

import math

import numpy as np

# name, pos0 (m, in parent), rot0 (w, x, y, z), lower, upper (deg)
JOINTS = (
    ("shoulder_pan", (0.0207909, -0.0230745, 0.0948817), (9e-07, -0.7071055, -0.7071081, 9e-07), -110.0, 110.0),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (0.4999982, -0.5, -0.5, -0.5000018), -100.0, 100.0),
    ("elbow_flex", (-0.11257, -0.028, 0.0), (0.7071055, -0.0, -0.0, 0.7071081), -96.83, 96.83),
    ("wrist_flex", (-0.1349, 0.0052, 0.0), (0.7071055, 0.0, -0.0, -0.7071081), -95.0, 95.0),
    ("wrist_roll", (0.0, -0.0611, 0.0181), (9e-07, 9e-07, 0.7071081, 0.7071055), -157.211, 162.789),
    ("gripper", (0.0202, 0.0188, -0.0234), (0.7071055, 0.7071081, -0.0, -0.0), -10.0, 100.0),
)
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER = "gripper"
GRASP_OFFSET = np.array([0.0, 0.0, -0.088])  # gripper frame: 1.2 cm behind the jaw tips, centred between the jaws
FIXED_FACE_X = -0.0079   # inner face of the fixed jaw, gripper frame x (m); measured from the collision mesh
TIP_BELOW_SITE = 0.0174  # the jaw tips reach this far below the grasp site along the tool axis (m)
FACE_CLEARANCE = 0.003   # gap left between the fixed jaw and the cube before closing (m)
# Moving jaw tip centroid in its own frame and fixed jaw tip centroid in the gripper frame (collision mesh);
# the inner faces are 3.3 mm inside each centroid.
_JAW_TIP = np.array([-0.0089, -0.077, 0.019, 1.0])
_FIXED_TIP = np.array([-0.0113, -0.0004, -0.0988, 1.0])
LIMITS = np.radians(np.array([[lo, hi] for _, _, _, lo, hi in JOINTS[:5]]))


def _quat_matrix(w, x, y, z) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _tf(R=None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


_FIXED = [_tf(_quat_matrix(*rot), np.array(pos)) for _, pos, rot, _, _ in JOINTS]


def _rz(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return _tf(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))


def fk(q, gripper_q: float = 0.0, offset=None) -> dict:
    """World transforms (4x4) of shoulder .. gripper and the moving jaw, plus the grasp site, for arm angles q (rad)."""
    q = list(q) + [gripper_q]
    T = np.eye(4)
    out = {}
    names = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
    for i, name in enumerate(names):
        T = T @ _FIXED[i] @ _rz(q[i])
        out[name] = T
    g = out["gripper"]
    out["site"] = g[:3, :3] @ (GRASP_OFFSET if offset is None else np.asarray(offset)) + g[:3, 3]
    out["tool_axis"] = -g[:3, 2]      # wrist -> jaw tips
    out["open_axis"] = g[:3, 0]       # jaw opening direction
    return out


def site_from_gripper_pose(pos, quat_wxyz, offset=None) -> np.ndarray:
    """Grasp site in the world from the simulated gripper link pose (position, WXYZ quaternion)."""
    return _quat_matrix(*quat_wxyz) @ (GRASP_OFFSET if offset is None else np.asarray(offset)) + np.asarray(pos, dtype=float)


def _residual(q, target, yaw, offset=None):
    f = fk(q, offset=offset)
    tool, opn = f["tool_axis"], f["open_axis"]
    want_open = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    # position (m) | tool axis straight down (x, y of the axis) | opening axis aligned with yaw (cross term, 4-fold symmetric via sin 2θ)
    ang = math.atan2(opn[1], opn[0]) - yaw
    return np.concatenate([(f["site"] - target), 0.3 * tool[:2], [0.3 * 0.5 * math.sin(2 * ang) * (1 - abs(opn[2]))]])


def ik(target, yaw: float = 0.0, q0=None, iters: int = 200, tol: float = 5e-4, offset=None) -> tuple[np.ndarray, float, bool]:
    """Damped least squares for a top-down grasp: site at ``target`` (world, m), tool pointing down,
    jaws opening along ``yaw`` (rad, mod 90 deg). Returns (q, position error m, converged)."""
    target = np.asarray(target, dtype=float)
    if q0 is None:
        pan = math.atan2(target[0], -target[1])  # face the target; forward is -y
        q0 = np.array([pan, -0.3, 0.6, 1.2, 0.0])
    q = np.clip(np.array(q0, dtype=float), LIMITS[:, 0], LIMITS[:, 1])
    lam, eps = 0.02, 1e-5
    for _ in range(iters):
        r = _residual(q, target, yaw, offset)
        if np.linalg.norm(r[:3]) < tol and np.linalg.norm(r[3:]) < 2e-3:
            break
        J = np.empty((len(r), 5))
        for k in range(5):
            dq = np.zeros(5); dq[k] = eps
            J[:, k] = (_residual(q + dq, target, yaw, offset) - r) / eps
        step = -J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(len(r)), r)
        n = np.linalg.norm(step)
        if n > 0.2:
            step *= 0.2 / n
        q = np.clip(q + step, LIMITS[:, 0], LIMITS[:, 1])
    f = fk(q, offset=offset)
    err, tool = float(np.linalg.norm(f["site"] - target)), f["tool_axis"]
    return q, err, bool(err < 2e-3 and tool[2] < -0.98)


def reach_ok(x: float, y: float, z: float = 0.0) -> bool:
    """Whether a top-down grasp at (x, y, z) in the robot frame is solvable."""
    _, err, ok = ik([x, y, z])
    return ok


def jaw_gap(gripper_q: float) -> float:
    """Inner-face distance between the jaws (m) at a gripper angle (rad); about 1.6 cm at 0, opening with +q."""
    f = fk([0.0] * 5, gripper_q)
    d = (f["moving_jaw_so101_v1"] @ _JAW_TIP)[:3] - (f["gripper"] @ _FIXED_TIP)[:3]
    return float((np.linalg.inv(f["gripper"][:3, :3]) @ d)[0] - 0.0066)


def contact_angle(width: float) -> float:
    """Gripper angle (rad) at which the jaws touch an object of this width."""
    lo, hi = math.radians(-10), math.radians(60)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if jaw_gap(mid) < width else (lo, mid)
    return 0.5 * (lo + hi)


def grasp_offset(width: float) -> np.ndarray:
    """The gripper-frame point that should coincide with the object's centre for a grasp of this width:
    the object sits FACE_CLEARANCE off the fixed jaw, so the moving jaw pushes it onto the fixed one."""
    return np.array([FIXED_FACE_X + FACE_CLEARANCE + width / 2.0, 0.0, GRASP_OFFSET[2]])


def site_height(width: float, height: float) -> float:
    """How high above the support the grasp site goes for an object (m): its centre, but never so low
    that the jaw tips hit the support."""
    return max(height / 2.0, TIP_BELOW_SITE + 0.003)
