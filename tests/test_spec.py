"""The spec's colliders and its terrain-height function must describe the same surface."""

import math
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenarios"))
import terrain_spec as ts  # noqa: E402


def _top_z(p, x, y):
    """Top surface of one oriented primitive at (x, y), or None outside its footprint (pitch or yaw only)."""
    cx, cy, cz = p["center"]
    sx, sy, sz = p["size"]
    a = math.radians(p["pitch_deg"])
    yaw = math.radians(p["yaw_deg"])
    # undo yaw
    dx, dy = x - cx, y - cy
    lx, ly = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
    if abs(ly) > sy / 2:
        return None
    # top face: centre + (sz/2) * normal, normal = (-sin a, 0, cos a); axis = (cos a, 0, sin a)
    tx, tz = cx - (sz / 2) * math.sin(a), cz + (sz / 2) * math.cos(a)
    u = (x - tx) / math.cos(a)  # distance along the axis from the top-face centre
    if abs(u) > sx / 2 + 1e-9:
        return None
    return tz + u * math.sin(a)


@pytest.mark.parametrize("name", list(ts.PRESETS))
def test_primitives_match_terrain_height(name):
    spec = ts.preset(name)
    prims = [p for p in ts.primitives(spec) if not p["dynamic"]]
    for x in [i * 0.05 + 0.013 for i in range(200)]:
        for y in (0.011, 0.31, -0.42):
            tops = [z for p in prims if (z := _top_z(p, x, y)) is not None]
            expected = ts.terrain_height(spec, x, y)
            got = max(tops, default=0.0)
            assert got == pytest.approx(expected, abs=2e-3), (name, x, y, got, expected)


def test_ramp_height():
    spec = ts.EnvironmentSpec.model_validate({"features": [{"kind": "ramp", "start_x": 1.0, "angle_deg": 10, "length_m": 2.0}]})
    H = 2.0 * math.tan(math.radians(10))
    assert ts.terrain_height(spec, 2.0, 0) == pytest.approx(H / 2)
    assert ts.terrain_height(spec, 3.5, 0) == pytest.approx(H)
    assert ts.terrain_height(spec, 3.5, 1.5) == 0.0


def test_rejects_obstacle_on_spawn():
    with pytest.raises(ValidationError, match="spawn"):
        ts.EnvironmentSpec.model_validate({"features": [{"kind": "box", "x": 0.2, "y": 0.0}]})


def test_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        ts.EnvironmentSpec.model_validate({"features": [{"kind": "lava", "x": 3}]})


def test_goal_and_warnings():
    spec = ts.preset("stairs")
    d = ts.derive(spec)
    assert d["goal_x"] == pytest.approx(ts.course_end_x(spec) + 0.3)
    assert any("blind" in w for w in d["warnings"])
    assert ts.goal_x(ts.EnvironmentSpec.model_validate({"command": {"vx": 0.5, "wz": 0.5}})) is None


def test_canonical_roundtrip():
    spec = ts.preset("obstacles")
    assert ts.parse(ts.canonical_json(spec)) == spec
    assert ts.spec_hash(spec) == ts.spec_hash(ts.parse(ts.canonical_json(spec)))


def test_schedule():
    spec = ts.EnvironmentSpec.model_validate({"command": {"vx": 1.0}, "command_schedule": [{"t_s": 4, "vx": 0.3, "wz": 0.5}]})
    assert ts.command_at(spec, 1.0) == (1.0, 0.0, 0.0)
    assert ts.command_at(spec, 5.0) == (0.3, 0.0, 0.5)


def test_rejects_overlapping_course_sections():
    with pytest.raises(ValidationError, match="overlap"):
        ts.EnvironmentSpec.model_validate({"features": [
            {"kind": "ramp", "start_x": 1.0, "angle_deg": 14, "length_m": 3.0, "top_length_m": 1.5},
            {"kind": "rough", "start_x": 5.5, "length_m": 3.0}]})
    ts.EnvironmentSpec.model_validate({"features": [  # side by side is fine
        {"kind": "ramp", "start_x": 1.0, "width_m": 2.0, "center_y": -1.5},
        {"kind": "rough", "start_x": 1.0, "width_m": 1.0, "center_y": 1.5}]})


def test_rejects_hidden_friction_patch():
    with pytest.raises(ValidationError, match="no effect"):
        ts.EnvironmentSpec.model_validate({"features": [
            {"kind": "stairs", "start_x": 0.7, "step_count": 5},
            {"kind": "friction_patch", "start_x": 0.7, "length_m": 2.0, "width_m": 2.0}]})
