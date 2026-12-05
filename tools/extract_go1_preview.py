"""Bake Nemesis's Go1 display meshes and a walking-gait loop into app/static/assets/go1_preview.json.

Source (read-only): nemesis/web/public/assets/go1_scene.json (meshes, MuJoCo Menagerie Go1) and
sample_traj.json (a recorded Go1 rollout). The preview is cosmetic: the robot actually simulated on
Antioch is Isaac Sim's pretrained Go2. Body poses are stored relative to the trunk, so the web UI
can play the gait while moving the trunk along the Go2's real telemetry.

    uv run python tools/extract_go1_preview.py
"""

import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "nemesis" / "web" / "public" / "assets"
OUT = ROOT / "app" / "static" / "assets" / "go1_preview.json"


def unpack(p):
    return np.frombuffer(base64.b64decode(p["b64"]), dtype=p["dtype"]).reshape(p["shape"])


def pack(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return {"dtype": "float32", "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode()}


def qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(q):
    return q * np.array([1, -1, -1, -1])


def qrot(q, v):  # rotate vectors v [N,3] by unit quats q [N,4] (wxyz)
    u, w = q[:, 1:], q[:, :1]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


scene = json.loads((SRC / "go1_scene.json").read_text())
traj = json.loads((SRC / "sample_traj.json").read_text())
assert traj["bodies"] == [b["name"] for b in scene["bodies"]]
P, Q = unpack(traj["pos"]).astype(np.float64), unpack(traj["quat"]).astype(np.float64)  # [F, B, 3/4]

# Trunk-relative poses: rel_pos = R_t^-1 (p - p_t), rel_quat = q_t^-1 q.
F, B = P.shape[:2]
rel_p, rel_q = np.zeros_like(P), np.zeros_like(Q)
for f in range(F):
    qt = np.repeat(Q[f, :1], B, 0)
    rel_p[f] = qrot(qconj(qt), P[f] - P[f, 0])
    rel_q[f] = qmul(qconj(qt), Q[f])

# Steady walking happens before the scripted push at t0 (frame 1.9 s / dt). Find the loop
# [a, a + n) whose end pose best matches its start.
push_frame = int(min([p["t0"] for p in traj["overlays"].get("pushes", [])] + [traj["duration"]]) / traj["dt"])
a = 10
best = min(range(8, push_frame - a), key=lambda n: np.abs(rel_p[a + n] - rel_p[a]).sum())
loop_p, loop_q = rel_p[a:a + best], rel_q[a:a + best]
stride_m = float(np.linalg.norm(P[a + best, 0, :2] - P[a, 0, :2]))
print(f"gait loop: frames {a}..{a + best} ({best} frames, {best * traj['dt']:.2f} s, {stride_m:.2f} m), mismatch "
      f"{np.abs(rel_p[a + best] - rel_p[a]).max() * 1000:.1f} mm")

out = {
    "source": "nemesis/web/public/assets/{go1_scene,sample_traj}.json (Unitree Go1, MuJoCo Menagerie meshes)",
    "note": "display only; the simulated robot is Isaac Sim's pretrained Unitree Go2",
    "bodies": [b["name"] for b in scene["bodies"]],
    "geoms": [{k: g[k] for k in ("body", "pos", "quat", "rgba", "mesh")} for g in scene["geoms"] if g["type"] == "mesh"],
    "meshes": [{"name": m["name"], "vert": m["vert"], "face": m["face"]} for m in scene["meshes"]],
    "trunk_height": float(P[a:a + best, 0, 2].mean()),
    "gait": {"dt": traj["dt"], "frames": best, "distance_m": stride_m, "pos": pack(loop_p), "quat": pack(loop_q)},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":")))
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")
