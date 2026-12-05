"""Alloy integration: MCAP + metadata upload through the official SDK, and investigation hand-off.

What is automated, and what is not (docs.usealloy.ai, checked 2026-12-05):

* Upload: automated. ``alloy-sdk`` Storage (``storage.connect().upload_folder``) with ``ALLOY_API_KEY``
  and ``ALLOY_DATA_URL``; accepts ``.mcap`` plus ``.json``/``.yml`` sidecars. A sidecar whose file name
  contains "metadata" is read as recording metadata; each key becomes a mission filter. The docs say
  new MCAP uploads become missions when the organisation has both Storage and the Agent Platform;
  they do not document mission creation from the SDK explicitly, so the panel says so.
* Investigation: through Alloy's MCP server (https://aus.usealloy.ai/mcp), which authenticates a person
  with a browser OAuth flow; no API key for the agent is documented. app/alloy_mcp.py makes the web app
  its own MCP client ("Connect Alloy" in the panel) and sends the brief below to the request tool. As a
  fallback the brief can be pasted into Alloy by hand and the answer pasted back, or POSTed by another
  signed-in client to ``/api/runs/{id}/alloy/investigation`` (see tools/alloy_investigation.py).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path

from app.paths import RUNS, ts

UPLOAD_ROOT = "terrain-trials"  # storage path prefix: uploads/sdk-uploads/terrain-trials/<run_id>/
INVESTIGATION_FIELDS = ("failure_time_s", "summary", "causes", "evidence", "controller_changes", "follow_up_experiments", "report_url")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def status() -> dict:
    try:
        import alloy.storage  # noqa: F401
        sdk = True
    except Exception:
        sdk = False
    key, url = bool(os.environ.get("ALLOY_API_KEY")), os.environ.get("ALLOY_DATA_URL")
    return {"sdk": sdk, "api_key": key, "data_url": url, "ready": sdk and key and bool(url),
            "auto_upload": os.environ.get("ALLOY_AUTO_UPLOAD", "1") != "0", "app_url": os.environ.get("ALLOY_APP_URL") or None,
            "investigation": "through the app's own Alloy MCP connection (OAuth in the browser), or by hand"}


def _run_dir(record: dict) -> Path:
    return RUNS / record["run_id"]


def load_telemetry(record: dict) -> dict | None:
    rel = (record.get("artifacts") or {}).get("telemetry.json")
    if not rel:
        return None
    p = _run_dir(record) / rel
    return json.loads(p.read_text()) if p.exists() else None


def ensure_mcap(record: dict) -> tuple[Path, str] | None:
    """The run's MCAP: the one the scenario wrote on Antioch, else converted here from telemetry.json."""
    arts = record.get("artifacts") or {}
    if arts.get("telemetry.mcap"):
        p = _run_dir(record) / arts["telemetry.mcap"]
        if p.exists():
            return p, "antioch"
    tel = load_telemetry(record)
    if tel is None:
        return None
    import telemetry_mcap as tm

    spec = ts.parse(record["spec"])
    cols = tel["columns"]
    if "surface_kind" not in cols:  # telemetry v1: add the environment columns from the spec
        surf = [ts.surface_at(spec, x, y) for x, y in zip(cols["x"], cols["y"])]
        for k in ("feature", "kind", "part", "friction"):
            cols[f"surface_{k}"] = [s[k] for s in surf]
    start = tel.get("start_unix_ns")
    if not start:
        a = record.get("antioch") or {}
        start = int(a["started_at"]) * 1000 if a.get("started_at") else 0  # Antioch timestamps are microseconds
    out = _run_dir(record) / "artifacts" / "telemetry.local.mcap"
    tm.write_mcap(tel, str(out), start_unix_ns=start, checks=record.get("checks"))
    record.setdefault("artifacts", {})["telemetry.local.mcap"] = str(out.relative_to(_run_dir(record)))
    return out, "local"


def controller_label(cfg: dict | None) -> str:
    import controller as ctl

    c = ctl.parse(cfg or {})
    return "none" if c.is_identity() else (c.label or "custom")


def metadata(record: dict) -> dict:
    """Flat key-value metadata for the sidecar (each key becomes an Alloy mission filter)."""
    r = record.get("results") or {}
    fall = r.get("fall") or {}
    ctl = record.get("controller") or {}
    a = record.get("antioch") or {}
    md = {
        "source": "terrain-trials", "robot": "Unitree Go2", "policy": "Go2FlatTerrainPolicy (Isaac Sim pretrained, unmodified)",
        "run_id": record["run_id"], "parent_run_id": record.get("parent_run_id") or "", "verdict": record.get("verdict") or "",
        "fell": bool(r.get("fell")), "fall_reason": fall.get("reason") or "", "fall_walk_t_s": fall.get("walk_t"),
        "fall_x_m": fall.get("x"), "fall_y_m": fall.get("y"), "reached_goal": bool(r.get("reached_goal")),
        "progress_x_m": r.get("progress_x_m"), "max_tilt_deg": r.get("max_tilt_deg"),
        "spec_name": record["spec"].get("name"), "spec_hash": record.get("spec_hash"), "engine": (r.get("physics") or {}).get("engine") or "",
        "controller": controller_label(ctl),
        "controller_json": json.dumps(ctl, sort_keys=True), "simulator": "Isaac Sim 6.0.1 on Antioch",
        "antioch_scenario_run_id": a.get("scenario_run_id") or "", "antioch_scenario": a.get("scenario") or "",
        "prompt": (record.get("prompt") or "")[:500], "spec_json": ts.canonical_json(ts.parse(record["spec"])),
    }
    return {k: v for k, v in md.items() if v is not None}


def stage(record: dict) -> tuple[Path, str]:
    """runs/<id>/alloy/ = telemetry.mcap + run_metadata.json (only file types the SDK accepts)."""
    found = ensure_mcap(record)
    if found is None:
        raise RuntimeError("this run has no telemetry to upload")
    mcap_path, origin = found
    d = _run_dir(record) / "alloy"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copyfile(mcap_path, d / "telemetry.mcap")
    (d / "run_metadata.json").write_text(json.dumps(metadata(record) | {"mcap_origin": origin}, indent=2))
    return d, origin


def upload(record: dict) -> dict:
    """Upload the staged folder with the Alloy SDK. Returns the record's ``alloy.upload`` entry."""
    st = status()
    if not st["ready"]:
        missing = [n for n, ok in (("alloy-sdk", st["sdk"]), ("ALLOY_API_KEY", st["api_key"]), ("ALLOY_DATA_URL", bool(st["data_url"]))) if not ok]
        return {"status": "not_configured", "error": "missing " + ", ".join(missing), "at": _now()}
    from alloy import storage

    folder, origin = stage(record)
    path = f"{UPLOAD_ROOT}/{record['run_id']}"
    try:
        with storage.connect() as store:
            res = store.upload_folder(folder, path=path, overwrite=False)
            entry = {"status": "uploaded", "at": _now(), "path": res.path, "prefix": res.prefix, "total_bytes": res.total_bytes,
                     "files": [{"key": f.key, "size": f.size} for f in res.files], "mcap_origin": origin}
            try:
                listed = store.list_files(path=path, recursive=True)
                entry["verified_keys"] = [f.key for f in listed.files]
            except Exception as exc:  # listing is a check, not part of the upload
                entry["verify_error"] = f"{type(exc).__name__}: {exc}"
            return entry
    except storage.AlloyStorageConflictError as exc:
        return {"status": "already_uploaded", "at": _now(), "path": path, "prefix": f"uploads/sdk-uploads/{path}/", "error": str(exc), "mcap_origin": origin}
    except Exception as exc:
        return {"status": "error", "at": _now(), "path": path, "error": f"{type(exc).__name__}: {exc}", "mcap_origin": origin}


def brief(record: dict) -> str:
    """The investigation request for Alloy, built from the run's recorded facts (no local hypotheses)."""
    r = record.get("results") or {}
    fall = r.get("fall") or {}
    up = ((record.get("alloy") or {}).get("upload") or {})
    where = (f"Alloy Storage key prefix `{up['prefix']}` (files: telemetry.mcap, run_metadata.json)"
             if up.get("prefix") else "not uploaded yet: attach runs/" + record["run_id"] + "/alloy/telemetry.mcap")
    fall_txt = (f"The scenario's fall detector fired {fall.get('walk_t')} s into the walk (sim time {fall.get('t')} s) at x={fall.get('x')} m, "
                f"y={fall.get('y')} m, reason: {fall.get('reason')}." if fall else "No fall was detected; the run " + str(record.get("verdict")) + ".")
    return f"""Investigate this robot simulation failure using the recorded telemetry, and write it up as an Alloy report.

Recording: {where}. It was uploaded through the Storage SDK and is not a mission; read it from Storage (the alloy.mesh tables, matching the file's r2_key).
Run: terrain-trials {record['run_id']} (Antioch scenario run {(record.get('antioch') or {}).get('scenario_run_id')})
Robot: Unitree Go2 running Isaac Sim's pretrained, blind (proprioceptive-only) Go2FlatTerrainPolicy, which tracks a body-frame velocity command [vx, vy, wz]. Simulated in Isaac Sim 6.0.1 ({(r.get('physics') or {}).get('engine', 'physx')}) on Antioch.
Outcome: {record.get('verdict')}. {fall_txt}
Environment spec (metres, degrees; robot starts at the origin facing +x, +y is left):
{json.dumps(record['spec'], separators=(',', ':'))}
Controller around the policy: {json.dumps(record.get('controller') or {})}

MCAP topics (JSON messages, 50 Hz): /go2/base_state (x, y, z, vx, vy, vz, wx, wy, wz, roll/pitch/yaw, tilt_deg, clearance, terrain_z, phase), /go2/command (scheduled_* vs sent vx, vy, wz), /go2/controller (heading_err_rad, lateral_err_m, speed_scale), /go2/joint_states, /go2/foot_contacts (if present), /environment/surface (feature, part, friction under the robot), /environment/spec, /events, /run/result.

Please determine, citing the telemetry:
1. When the failure occurred (and when it started to develop).
2. What caused or contributed to it.
3. Which signals and time windows support the explanation.
4. What changes to the command-level controller would improve it. Available knobs: heading_kp, lateral_kp, vx_scale, tilt_slowdown_deg, tilt_min_scale, max_wz, max_vy (the policy itself cannot be changed or retrained).
5. Which follow-up experiments to run.

End your answer with a JSON block in exactly this shape so it can be imported:
```json
{{"failure_time_s": <walk time in s>, "summary": "<one paragraph>",
 "causes": [{{"title": "...", "detail": "..."}}],
 "evidence": [{{"signal": "<topic/field>", "observation": "...", "t_from": <s>, "t_to": <s>}}],
 "controller_changes": [{{"title": "...", "controller": {{"heading_kp": 1.5, "lateral_kp": 0.8}}, "rationale": "..."}}],
 "follow_up_experiments": [{{"title": "...", "rationale": "..."}}],
 "report_url": "<link to the Alloy report>"}}
```"""


def parse_investigation(text: str) -> dict | None:
    """The last JSON object in the answer (fenced or bare), restricted to the documented fields."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidates = blocks[::-1] or [text[text.find("{"): text.rfind("}") + 1]] if "{" in text else blocks
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and any(k in obj for k in INVESTIGATION_FIELDS):
            out = {k: obj[k] for k in INVESTIGATION_FIELDS if k in obj}
            for ch in out.get("controller_changes") or []:  # keep only knobs the controller has
                if isinstance(ch, dict) and isinstance(ch.get("controller"), dict):
                    import controller as ctl

                    allowed = set(ctl.ControllerConfig.model_fields)
                    ch["controller"] = {k: v for k, v in ch["controller"].items() if k in allowed}
                    try:
                        ctl.parse(ch["controller"])
                        ch["valid"] = True
                    except Exception as exc:
                        ch["valid"] = False
                        ch["error"] = str(exc)[:300]
            return out
    return None


def investigation_entry(text: str, report_url: str | None, source: str) -> dict:
    parsed = parse_investigation(text)
    url = (report_url or "").strip() or (parsed or {}).get("report_url") or None
    if url and not re.match(r"^https?://", url):
        url = None
    return {"received_at": _now(), "source": source, "report_url": url, "text": text, "parsed": parsed}
