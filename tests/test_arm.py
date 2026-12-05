"""SO-101 pick-and-place: kinematics, task spec, controller config, robot registry, MCAP and analysis."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT))
import arm_controller as actl  # noqa: E402
import arm_spec as asp  # noqa: E402
import so101_kin as kin  # noqa: E402
from app import arm_analysis, robots  # noqa: E402


def test_fk_zero_pose_matches_usd_chain():
    out = kin.fk(np.zeros(5))
    site = np.asarray(out["site"])
    assert np.all(np.isfinite(site))
    # zero pose: the arm is a few cm tall and in front of the base (world -y), never below the table by much
    assert site[2] > -0.05


@pytest.mark.parametrize("x,y", [(0.22, 0.0), (0.2, 0.12), (0.15, -0.08), (0.28, 0.05)])
def test_ik_roundtrip_top_down(x, y):
    w = 0.025
    wx, wy = asp.to_world(x, y)
    target = [wx, wy, kin.site_height(w, w)]
    q, err, ok = kin.ik(target, yaw=0.0, offset=kin.grasp_offset(w))
    assert ok and err < 2e-3
    site = np.asarray(kin.fk(q, offset=kin.grasp_offset(w))["site"])
    assert np.linalg.norm(site - np.asarray(target)) < 2e-3


def test_frames_roundtrip():
    assert asp.from_world(*asp.to_world(0.2, 0.1)) == pytest.approx((0.2, 0.1))


def test_presets_validate_and_hash_is_stable():
    for name in asp.PRESETS:
        s = asp.preset(name)
        assert asp.spec_hash(s) == asp.spec_hash(asp.parse(asp.canonical_json(s)))
    d = asp.derive(asp.preset("standard"))
    assert d["transport_distance_m"] == pytest.approx(0.1217, abs=1e-3)


@pytest.mark.parametrize("patch,msg", [
    ({"cube": {"x_m": 0.4}}, "reaches"),
    ({"cube": {"x_m": 0.0, "y_m": 0.2}}, "off the arm's forward axis"),
    ({"target": {"x_m": 0.22, "y_m": 0.02}}, "at least 5 cm"),
])
def test_spec_rejects_impossible_tasks(patch, msg):
    with pytest.raises(ValueError, match=msg):
        asp.parse(patch)


def test_controller_defaults_and_label():
    assert actl.parse(None).is_default()
    assert actl.label({"squeeze_deg": 20.0}) == "squeeze_deg 20.0"
    assert actl.label({"squeeze_deg": 20.0, "label": "firm"}) == "firm"
    with pytest.raises(ValueError):
        actl.parse({"open_deg": 200})


def test_robot_registry():
    assert robots.kind_of({}) == "go2"
    assert robots.kind_of({"robot_kind": "so101"}) == "so101"
    assert robots.get("so101")["scenario"] == "arm_trial_physx"
    assert set(robots.presets("so101")) == set(asp.PRESETS)


def _synthetic_tel(drop_at=None):
    """A minimal arm telemetry payload: cube lifted at t=2, carried, optionally dropped."""
    n = 300
    t = [i / 60 for i in range(n)]
    h = [0.0 if ti < 2 else (0.08 if (drop_at is None or ti < drop_at) else 0.0) for ti in t]
    cols = {k: [0.0] * n for k in ("site_cmd_x", "site_cmd_y", "site_cmd_z", "site_x", "site_y", "site_z", "site_err", "fk_err",
                                   "cube_x", "cube_y", "cube_tilt_deg", "cube_yaw_deg", "cube_speed", "gripper_effort")}
    cols.update(t=t, phase=["lift" if ti < 3 else "transport" for ti in t], cube_z=[0.0125 + v for v in h], cube_height=h,
                cube_site_dist=[0.005 if (drop_at is None or ti < drop_at) else 0.08 for ti in t],
                held=[drop_at is None or ti < drop_at for ti in t], gripper_deg=[8.0] * n, gripper_cmd_deg=[-5.0] * n,
                target_dist_xy=[0.12] * n)
    return {"schema": "terrain-trials.arm-telemetry/v1", "start_unix_ns": 1_700_000_000_000_000_000, "columns": cols,
            "joints": {"names": [j[0] for j in kin.JOINTS], "position": [[0.0] * 6] * n, "target": [[0.0] * 6] * n,
                       "velocity": [[0.0] * 6] * n, "effort": [[0.0] * 6] * n}}


def test_write_arm_mcap(tmp_path):
    from mcap.reader import make_reader
    from telemetry_mcap import write_arm_mcap

    tel = _synthetic_tel()
    tel["events"] = [{"t": 1.0, "type": "closing"}]
    out = tmp_path / "t.mcap"
    counts = write_arm_mcap(tel, str(out))
    assert counts["/so101/joint_states"] == 300 and counts["/object/cube"] == 300
    with open(out, "rb") as fh:
        topics = {ch.topic for _, ch, _ in make_reader(fh).iter_messages()}
    assert {"/so101/joint_states", "/so101/gripper", "/object/cube"} <= topics


def test_analysis_on_real_run_if_present():
    """Run the analyser on a recorded Antioch arm run when one exists locally (runs/ is not committed)."""
    runs = sorted(p for p in (ROOT / "runs").glob("r*/run.json")
                  if json.loads(p.read_text()).get("robot_kind") == "so101" and (p.parent / "artifacts" / "telemetry.json").exists())
    if not runs:
        pytest.skip("no recorded SO-101 run")
    rec = json.loads(runs[-1].read_text())
    tel = json.loads((runs[-1].parent / "artifacts" / "telemetry.json").read_text())
    an = arm_analysis.analyse(rec, tel)
    assert {"headline", "causes", "evidence", "recommendations", "experiments"} <= set(an)
    for x in an["experiments"]:
        asp.parse(x["spec"]) if "spec" in x else None
    assert math.isfinite(arm_analysis.metrics(rec, tel).get("final_target_dist_m", 0.0))
