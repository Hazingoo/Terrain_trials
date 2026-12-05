"""Controller, surface lookup, MCAP export, failure analysis and Alloy answer import."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT))
import controller as ctl  # noqa: E402
import telemetry_mcap as tm  # noqa: E402
import terrain_spec as ts  # noqa: E402

from app import alloy, analysis  # noqa: E402

RAMP = {"name": "wide ramp", "description": "", "features": [
    {"kind": "ramp", "start_x": 1.0, "angle_deg": 10, "length_m": 2.0, "width_m": 2.0, "top_length_m": 1.0, "descend": True, "friction": 0.4}],
    "duration_s": 10.0}


# ── controller ──────────────────────────────────────────────────────────────

def test_identity_controller_passes_the_command_through():
    sh = ctl.CommandShaper(ctl.parse("{}"), 0.0, 0.0, 0.0)
    for _ in range(50):
        assert sh.step(0.02, (0.8, 0.1, 0.0), 1.0, 0.4, 0.3, 12.0)[:3] == (0.8, 0.1, 0.0)


def test_heading_and_lateral_corrections_point_back_to_the_line():
    sh = ctl.CommandShaper(ctl.parse({"heading_kp": 1.5, "lateral_kp": 0.8}), 0.0, 0.0, 0.0)
    vx, vy, wz, info = sh.step(0.02, (1.0, 0.0, 0.0), 2.0, 0.5, 0.2, 3.0)  # drifted left, yawed left
    assert info["lateral_err"] == pytest.approx(0.5)
    assert vy < 0 and wz < 0  # steer right, step right
    assert abs(vy) <= 0.4 + 1e-9 and abs(wz) <= 0.8 + 1e-9


def test_tilt_slowdown_and_limits():
    sh = ctl.CommandShaper(ctl.parse({"vx_scale": 1.5, "tilt_slowdown_deg": 10, "tilt_min_scale": 0.4}), 0, 0, 0)
    assert sh.step(0.02, (1.0, 0, 0), 0, 0, 0, 5.0)[0] == 1.0  # clipped to the training range
    assert sh.step(0.02, (1.0, 0, 0), 0, 0, 0, 25.0)[0] == pytest.approx(1.0 * 1.5 * 0.4)


def test_controller_rejects_out_of_range_gains():
    with pytest.raises(Exception):
        ctl.parse({"heading_kp": 99})


# ── environment ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", list(ts.PRESETS))
def test_surface_at_agrees_with_terrain_height(name):
    spec = ts.preset(name)
    for x in [i * 0.1 for i in range(0, 120)]:
        for y in (-0.5, 0.0, 0.7):
            assert ts.surface_at(spec, x, y)["height_m"] == pytest.approx(ts.terrain_height(spec, x, y), abs=1e-3)


def test_surface_at_reports_feature_part_and_friction():
    spec = ts.parse(RAMP)
    s = ts.surface_at(spec, 2.0, 0.0)
    assert (s["kind"], s["part"], s["friction"]) == ("ramp", "incline", 0.4)
    assert ts.surface_at(spec, 2.0, 1.5)["kind"] == "ground"


# ── synthetic run: drifts left off the side of the ramp and tips over ──────

def _synthetic(fall=True):
    spec = ts.parse(RAMP)
    cols = {k: [] for k in ("t", "x", "y", "z", "vx", "vy", "vz", "speed", "roll_deg", "pitch_deg", "yaw_deg", "tilt_deg",
                            "terrain_z", "clearance", "cmd_vx", "cmd_vy", "cmd_wz", "phase")}
    joints = {"names": [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf")], "position": [], "velocity": [], "effort": []}
    contacts = {"names": ["FL", "FR", "RL", "RR"], "force": [], "in_contact": []}
    x = y = 0.0
    n_settle, n_walk = 75, 400
    fall_t = None
    for i in range(n_settle + n_walk):
        t = (i + 1) * 0.02
        walking = i >= n_settle
        tw = t - 1.5
        if walking:
            x += 0.4 * 0.02
            y += 0.004  # 0.2 m/s to the left
        tz = ts.terrain_height(spec, x, y)
        tilt = 5.0 if not (fall and y > 1.1) else 60.0
        if fall and y > 1.1 and fall_t is None:
            fall_t = t
        row = {"t": t, "x": x, "y": y, "z": tz + 0.28, "vx": 0.4 if walking else 0, "vy": 0.2 if walking else 0, "vz": 0, "speed": 0.45,
               "roll_deg": -tilt if tilt > 10 else -2, "pitch_deg": 3, "yaw_deg": min(30, tw * 4) if walking else 0, "tilt_deg": tilt,
               "terrain_z": tz, "clearance": 0.28, "cmd_vx": 1.0 if walking else 0, "cmd_vy": 0, "cmd_wz": 0,
               "phase": "settle" if not walking else ("walk" if fall_t is None else "fallen")}
        for k, v in row.items():
            cols[k].append(v)
        joints["position"].append([0.1] * 12); joints["velocity"].append([0.0] * 12)
        joints["effort"].append([2.0 if fall_t is None else 9.0] * 12)
        contacts["force"].append([40.0] * 4); contacts["in_contact"].append([True] * 4)
    fall_ev = {"type": "fall", "t": round(fall_t, 3), "walk_t": round(fall_t - 1.5, 3), "x": round(x, 3), "y": 1.12, "reason": "tilt",
               "tilt_deg": 60.0, "clearance_m": 0.2, "terrain_z": 0.0} if fall else None
    tel = {"schema": "terrain-trials.telemetry/v2", "rate_hz": 50, "settle_s": 1.5, "start_unix_ns": 1_800_000_000_000_000_000,
           "spec": spec.model_dump(mode="json"), "derived": {"spec_hash": ts.spec_hash(spec)}, "events": [fall_ev] if fall else [],
           "columns": cols, "joints": joints, "contacts": contacts}
    record = {"run_id": "rtest-synth", "verdict": "failed" if fall else "passed", "spec": spec.model_dump(mode="json"), "spec_hash": ts.spec_hash(spec),
              "controller": ctl.ControllerConfig().model_dump(mode="json"), "checks": [{"criterion": "did not fall", "passed": not fall, "detail": ""}],
              "results": {"fell": fall, "fall": fall_ev, "reached_goal": False, "goal_x_m": 5.3, "max_x_m": x, "progress_x_m": x,
                          "physics": {"engine": "physx"}}}
    return record, tel


def test_mcap_round_trip(tmp_path):
    record, tel = _synthetic()
    out = tmp_path / "t.mcap"
    counts = tm.write_mcap(tel, str(out))
    summary = tm.read_summary(str(out))
    n = len(tel["columns"]["t"])
    for topic in ("/go2/base_state", "/go2/command", "/go2/joint_states", "/go2/foot_contacts", "/environment/surface"):
        assert counts[topic] == n and summary[topic]["count"] == n
    assert summary["/events"]["count"] == 1 and summary["/run/result"]["count"] == 1
    assert summary["/go2/base_state"]["start_ns"] == 1_800_000_000_000_000_000 + 20_000_000
    assert out.read_bytes()[:8] == b"\x89MCAP0\r\n"


def test_analysis_finds_the_edge_and_recommends_line_holding():
    record, tel = _synthetic()
    a = analysis.analyse(record, tel)
    titles = [c["title"] for c in a["causes"]]
    assert "Walked off the side edge" in titles
    assert a["failure"]["on"].startswith("the side of the 10° ramp")
    assert a["recommendations"][0]["id"] == "hold_line"
    assert any(e["signal"].startswith("y at the fall") for e in a["evidence"])
    assert any(x["title"].endswith("m wide") for x in a["experiments"])
    for x in a["experiments"]:
        ts.parse(x["spec"])  # every proposed experiment is a valid spec
    assert a["metrics"]["max_lateral_offset_m"] > 1.0


def test_passing_run_has_nothing_to_fix():
    record, tel = _synthetic(fall=False)
    a = analysis.analyse(record, tel)
    assert not a["failed"] and a["recommendations"] == []


def test_compare_marks_improvements():
    rows = {r["metric"]: r for r in analysis.compare({"fell": True, "max_x_m": 1.8, "max_lateral_offset_m": 1.7},
                                                     {"fell": False, "max_x_m": 6.0, "max_lateral_offset_m": 0.2})}
    assert rows["fell"]["better"] is True and rows["max_x_m"]["better"] is True and rows["max_lateral_offset_m"]["better"] is True


# ── Alloy answer import ─────────────────────────────────────────────────────

def test_parse_investigation_keeps_known_fields_and_valid_knobs():
    ans = ("Analysis text.\n```json\n" + json.dumps({
        "failure_time_s": 10.8, "summary": "s", "causes": [{"title": "drift"}], "unknown": 1,
        "controller_changes": [{"title": "a", "controller": {"heading_kp": 1.5, "made_up": 2}}, {"title": "b", "controller": {"heading_kp": 50}}],
        "report_url": "https://example.invalid/report"}) + "\n```")
    p = alloy.parse_investigation(ans)
    assert "unknown" not in p and p["failure_time_s"] == 10.8
    assert p["controller_changes"][0]["controller"] == {"heading_kp": 1.5} and p["controller_changes"][0]["valid"]
    assert not p["controller_changes"][1]["valid"]
    entry = alloy.investigation_entry(ans, None, "test")
    assert entry["report_url"] == "https://example.invalid/report"
    assert alloy.investigation_entry("no json here", "javascript:alert(1)", "test")["report_url"] is None


def test_brief_names_the_recording_and_asks_the_five_questions():
    record, _ = _synthetic()
    record["alloy"] = {"upload": {"prefix": "uploads/sdk-uploads/terrain-trials/rtest-synth/"}}
    b = alloy.brief(record)
    assert "uploads/sdk-uploads/terrain-trials/rtest-synth/" in b
    for q in ("When the failure occurred", "caused or contributed", "signals", "controller", "follow-up experiments"):
        assert q in b
    assert '"report_url"' in b


def test_analysis_accepts_surface_columns_with_float_indexes():
    """Regression: the first v2 runs stored surface_feature as 0.0 (rounded like the other columns)."""
    record, tel = _synthetic()
    spec = ts.parse(record["spec"])
    c = tel["columns"]
    surf = [ts.surface_at(spec, x, y) for x, y in zip(c["x"], c["y"])]
    c["surface_feature"] = [None if s["feature"] is None else float(s["feature"]) for s in surf]
    for k in ("kind", "part", "friction"):
        c[f"surface_{k}"] = [s[k] for s in surf]
    a = analysis.analyse(record, tel)
    assert "Walked off the side edge" in [x["title"] for x in a["causes"]]


# ── Alloy MCP client helpers ────────────────────────────────────────────────

from app import alloy_mcp as amcp  # noqa: E402


def test_request_arguments_follow_the_tool_schema():
    t = {"name": "alloy_request", "input_schema": {"type": "object", "properties": {"prompt": {"type": "string"}, "mission_id": {"type": "string"}}, "required": ["prompt"]}}
    assert amcp.request_arguments(t, "hi") == {"prompt": "hi"}
    only = {"name": "x", "input_schema": {"properties": {"body": {"type": "string"}, "n": {"type": "integer"}}}}
    assert amcp.request_arguments(only, "hi") == {"body": "hi"}
    with pytest.raises(ValueError):  # another required argument we cannot fill
        amcp.request_arguments({"name": "x", "input_schema": {"properties": {"prompt": {"type": "string"}, "org": {"type": "string"}}, "required": ["prompt", "org"]}}, "hi")
    with pytest.raises(ValueError):  # ambiguous
        amcp.request_arguments({"name": "x", "input_schema": {"properties": {"a": {"type": "string"}, "b": {"type": "string"}}}}, "hi")


def test_alloy_links_pick_the_report():
    links = amcp.alloy_links("see https://aus.usealloy.ai/missions/m1, and https://aus.usealloy.ai/reports/r9.", {"u": "https://aus.usealloy.ai/mcp"}, "https://evil.example/x")
    assert links == ["https://aus.usealloy.ai/missions/m1", "https://aus.usealloy.ai/reports/r9"]
    assert amcp.report_link(links) == "https://aus.usealloy.ai/reports/r9"
    assert amcp.report_link([]) is None


def test_token_storage_drops_a_registration_for_another_address(tmp_path, monkeypatch):
    import asyncio
    from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
    monkeypatch.setattr(amcp, "STATE_DIR", tmp_path)
    monkeypatch.setattr(amcp, "OAUTH_FILE", tmp_path / "oauth.json")
    a = amcp.FileTokenStorage("http://127.0.0.1:8765/api/alloy/mcp/callback")
    info = OAuthClientInformationFull(client_id="c1", redirect_uris=["http://127.0.0.1:8765/api/alloy/mcp/callback"])

    async def go():
        await a.set_client_info(info)
        await a.set_tokens(OAuthToken(access_token="t", token_type="Bearer"))
        same = await a.get_client_info()
        other = await amcp.FileTokenStorage("http://localhost:9000/api/alloy/mcp/callback").get_client_info()
        return same, other, await a.get_tokens()

    same, other, tok = asyncio.run(go())
    assert same.client_id == "c1" and other is None and tok.access_token == "t"
    assert (tmp_path / "oauth.json").stat().st_mode & 0o077 == 0


def test_alloy_links_stop_at_json_escapes():
    import json as _j
    blob = _j.dumps({"answer": "chart: https://aus.usealloy.ai/artifacts/art_ch_1\nx: 1"})
    assert amcp.alloy_links(blob) == ["https://aus.usealloy.ai/artifacts/art_ch_1"]
