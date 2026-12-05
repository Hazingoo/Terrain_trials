"""Runs specs on Antioch and keeps every run as a structured, append-only local record.

Each run lives in ``runs/<run_id>/``:

    run.json          the record (schema "terrain-trials.run/v1"): prompt, spec, Antioch ids,
                      phase/outcome, checks, results, artifact paths, status log
    artifacts/        everything the scenario stored: telemetry.json, spec.json, video.mp4,
                      video.jpg, video.sheet.jpg, overview/settled/mid_walk/end|fall PNGs,
                      telemetry.rrd (Rerun), output logs

and ``runs/index.jsonl`` gets one summary line per finished run. That layout is the hand-off for
Alloy: everything needed to reproduce a run (the exact spec JSON and its hash, the Antioch
scenario_run_id to rerun or re-download) and to analyse it (50 Hz telemetry) is on disk as JSON.

Submission goes through ``antioch.Client`` (the SDK's documented automation API, equivalent to
``antioch scenario run terrain_trial --set spec_json=...``); nothing is simulated locally.
"""

from __future__ import annotations

import datetime as dt
import json
import secrets
import threading
import traceback
from pathlib import Path

from app import alloy, policies, robots
from app.paths import ROOT, RUNS, ts
import controller as ctl  # scenarios/controller.py (on sys.path via app.paths)

RUN_SCHEMA = "terrain-trials.run/v1"
# PhysX, not Newton: only PhysX applies the spec's surface friction (see terrain_trial_physx docstring).
SCENARIO = "terrain_trial_physx"
TIMEOUT_S = 1200
TERMINAL = {"completed"}

_lock = threading.Lock()
# antioch.Client discovers scenarios by importing the project's scenario files in this process; two
# submissions discovering at once collide (one saw only unitree_walk). Submit one at a time; the runs
# themselves still execute in parallel on Antioch.
_submit_lock = threading.Lock()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _dir(run_id: str) -> Path:
    if not run_id.replace("-", "").isalnum():
        raise ValueError("bad run id")
    return RUNS / run_id


def load(run_id: str) -> dict:
    return json.loads((_dir(run_id) / "run.json").read_text())


def save(record: dict) -> None:
    record["updated_at"] = _now()
    d = _dir(record["run_id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "run.json.tmp"
    tmp.write_text(json.dumps(record, indent=2, default=str))
    tmp.replace(d / "run.json")


def list_runs() -> list[dict]:
    out = []
    if RUNS.exists():
        for p in RUNS.glob("*/run.json"):
            try:
                r = json.loads(p.read_text())
            except json.JSONDecodeError:
                continue
            out.append({k: r.get(k) for k in ("run_id", "created_at", "status", "verdict", "prompt", "parent_run_id")}
                       | {"name": r["spec"].get("name"), "fell": (r.get("results") or {}).get("fell"), "robot_kind": robots.kind_of(r),
                          "failure_kind": (r.get("results") or {}).get("failure_kind"),
                          "scenario_run_id": (r.get("antioch") or {}).get("scenario_run_id"), "spec_hash": r.get("spec_hash"),
                          "controller": robots.controller_label(robots.kind_of(r), r.get("controller")),
                          "policy": (r.get("policy") or {}).get("name") if (r.get("policy") or {}).get("id") not in (None, "builtin") else None,
                          "policy_id": (r.get("policy") or {}).get("id") or "builtin",
                          "alloy": ((r.get("alloy") or {}).get("upload") or {}).get("status")})
    return sorted(out, key=lambda r: r["created_at"], reverse=True)


def _log(record: dict, msg: str) -> None:
    with _lock:
        record.setdefault("log", []).append({"t": _now(), "msg": msg})
        save(record)


def create(spec_dict: dict, prompt: str | None = None, parent_run_id: str | None = None, generation: dict | None = None,
           controller: dict | None = None, retest_of: dict | None = None, policy_id: str | None = None, robot: str = "go2") -> dict:
    kind = robots.get(robot)["id"]
    spec = robots.parse_spec(kind, spec_dict)
    if kind == "go2":
        pol = policies.get(policy_id)  # raises PolicyError for an unknown id
        pol_rec = {"id": pol["id"], "name": pol["name"]} | ({"path": pol["path"], "sha256": {k: v["sha256"] for k, v in pol["files"].items()}}
                                                              if pol["id"] != "builtin" else {})
    else:
        if policy_id not in (None, "", "builtin", "scripted"):
            raise policies.PolicyError("the SO-101 arm runs a scripted controller; uploaded policies are for the Go2")
        pol = {"id": "scripted", "name": robots.ROBOTS[kind]["policy"]}
        pol_rec = dict(pol)
    derived = robots.derive(kind, spec)
    cfg = robots.parse_controller(kind, controller)
    run_id = dt.datetime.now().strftime("r%Y%m%d-%H%M%S-") + secrets.token_hex(2)
    record = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "created_at": _now(),
        "status": "submitting",
        "verdict": None,
        "prompt": prompt,
        "parent_run_id": parent_run_id,
        "generation": generation,
        "robot_kind": kind,
        "robot": {"model": robots.ROBOTS[kind]["name"], "policy": pol["name"] if kind != "go2" else
                  ("Go2FlatTerrainPolicy (Isaac Sim pretrained, unmodified)" if pol["id"] == "builtin"
                   else f"Go2FlatTerrainPolicy wrapper + uploaded policy {pol['id']} ({pol['name']})")},
        "policy": pol_rec,
        "spec": spec.model_dump(mode="json"),
        "spec_hash": derived["spec_hash"],
        "derived": {k: v for k, v in derived.items() if k != "primitives"},
        "controller": cfg.model_dump(mode="json"),
        "retest_of": retest_of,
        "antioch": {"scenario": robots.ROBOTS[kind]["scenario"], "project_root": str(ROOT)},
        "checks": [],
        "results": {},
        "artifacts": {},
        "log": [],
    }
    save(record)
    _following.add(run_id)
    threading.Thread(target=_execute, args=(record,), name=f"run-{run_id}", daemon=True).start()
    return record


def _record_update(record: dict, rec) -> None:
    a = record["antioch"]
    a.update({
        "scenario_run_id": rec.scenario_run_id,
        "invocation_id": rec.invocation_id,
        "project_id": rec.project_id,
        "session_id": rec.session_id,
        "phase": rec.phase,
        "outcome": rec.outcome,
        "error": rec.error,
        "failure_kind": rec.failure_kind,
        "wait_condition": rec.wait_condition.model_dump(mode="json") if getattr(rec, "wait_condition", None) is not None else None,
        "queued_at": rec.queued_at,
        "started_at": rec.started_at,
        "completed_at": rec.completed_at,
    })


def _execute(record: dict) -> None:
    """Submit a new run, then follow it to completion."""
    import antioch

    kind = robots.kind_of(record)
    spec_json = robots.canonical_json(kind, robots.parse_spec(kind, record["spec"]))
    params = {"spec_json": spec_json, "run_label": record["run_id"]}
    cfg = robots.parse_controller(kind, record.get("controller"))
    if not robots.controller_is_default(kind, cfg):  # runs without a controller submit exactly the parameters they always did
        params["controller_json"] = cfg.model_dump_json()
    pol_param = policies.run_param((record.get("policy") or {}).get("id")) if kind == "go2" else None
    if pol_param:  # the built-in policy keeps the original parameters
        params["policy_json"] = pol_param
    try:
        with antioch.Client(project=ROOT) as client:
            _log(record, f"submitting {robots.ROBOTS[kind]['name']} trial to Antioch" + ("" if robots.controller_is_default(kind, cfg) else f" with controller '{robots.controller_label(kind, record['controller'])}'")
                 + (f" and uploaded policy '{record['policy']['name']}' ({record['policy']['id']})" if pol_param else ""))
            with _submit_lock:
                submission = client.scenario.run(record["antioch"].get("scenario") or SCENARIO, set=params, stream=False, timeout=TIMEOUT_S)
            record["antioch"]["invocation_id"] = submission.invocation_id
            record["status"] = "queued"
            _log(record, f"accepted: invocation {submission.invocation_id}, runs {list(submission.scenario_run_ids)}")
            _follow(record, client, submission)
    except Exception as exc:
        _fail(record, exc)
    finally:
        _finish(record)


def _resume(record: dict) -> None:
    """Re-attach to a run this process stopped following (server restart, crash)."""
    import antioch

    try:
        with antioch.Client(project=ROOT) as client:
            submission = client.submission(record["antioch"]["invocation_id"])
            _log(record, "re-attached to Antioch after a restart")
            _follow(record, client, submission)
    except Exception as exc:
        _fail(record, exc)
    finally:
        _finish(record)
        _following.discard(record["run_id"])


def _follow(record: dict, client, submission) -> None:
    last_phase = None
    for rec in submission.events():
        if not hasattr(rec, "scenario_run_id"):
            continue
        with _lock:
            _record_update(record, rec)
            record["status"] = {"running": "running", "finishing": "running"}.get(rec.phase, "queued") if rec.phase not in TERMINAL else "downloading"
        if rec.phase != last_phase:
            last_phase = rec.phase
            _log(record, f"phase: {rec.phase}" + (f" ({rec.outcome})" if rec.outcome else ""))
    submission.wait()
    srid = submission.scenario_run_ids[0]
    rec = client.scenario.show(srid)
    with _lock:
        _record_update(record, rec)
        record["results"] = {k: v for k, v in rec.results.items() if k != "checks"}
        record["checks"] = rec.results.get("checks", [])
        record["verdict"] = rec.outcome
        record["antioch"]["artifact_names"] = sorted(rec.artifacts)
    _log(record, f"finished: {rec.outcome}; downloading {len(rec.artifacts)} artifacts")
    if rec.artifacts:
        transfer = client.scenario.download(srid, output=_dir(record["run_id"]) / "artifacts", force=True)
        with _lock:
            record["artifacts"] = {f.artifact: str(Path(f.path).resolve().relative_to(_dir(record["run_id"]).resolve()))
                                   for f in transfer.files}
    record["status"] = "completed"
    _log(record, "artifacts saved")
    _post_process(record)


def _post_process(record: dict) -> None:
    """MCAP for every run (Antioch's, or converted locally); upload failures to Alloy. Never fails the run."""
    try:
        found = alloy.ensure_mcap(record)
        if found:
            _log(record, f"MCAP ready ({'written on Antioch' if found[1] == 'antioch' else 'converted locally from telemetry.json'})")
    except Exception as exc:
        _log(record, f"MCAP export failed: {type(exc).__name__}: {exc}")
        return
    st = alloy.status()
    if record.get("verdict") != "passed" and st["auto_upload"]:
        if st["ready"]:
            upload_to_alloy(record)
        else:
            with _lock:
                record.setdefault("alloy", {})["upload"] = {"status": "not_configured", "at": _now(),
                                                            "error": "set ALLOY_API_KEY and ALLOY_DATA_URL in .env to upload automatically"}
            _log(record, "Alloy upload skipped: ALLOY_API_KEY / ALLOY_DATA_URL not set")


def upload_to_alloy(record: dict) -> dict:
    _log(record, "uploading MCAP + metadata to Alloy Storage")
    entry = alloy.upload(record)
    with _lock:
        record.setdefault("alloy", {})["upload"] = entry
    _log(record, f"Alloy upload: {entry['status']}" + (f" → {entry.get('prefix')}" if entry.get("prefix") else "") + (f" ({entry['error']})" if entry.get("error") else ""))
    return entry


def add_investigation(record: dict, text: str, report_url: str | None, source: str, extra: dict | None = None) -> dict:
    entry = alloy.investigation_entry(text, report_url, source, robots.kind_of(record)) | (extra or {})
    with _lock:
        record.setdefault("alloy", {}).setdefault("investigations", []).append(entry)
    _log(record, f"Alloy investigation saved ({source}{', with report link' if entry['report_url'] else ''})")
    return entry


def _fail(record: dict, exc: Exception) -> None:  # surfaced in the UI, never replaced with fake results
    record["status"] = "error"
    record["error"] = f"{type(exc).__name__}: {exc}"
    record["traceback"] = traceback.format_exc()[-4000:]
    _log(record, f"error: {record['error']}")


def _finish(record: dict) -> None:
    if record["status"] in ("completed", "error"):
        _index(record)


_following: set[str] = set()


def resume_unfinished() -> list[str]:
    """Start following every run whose record is not terminal but has an Antioch invocation."""
    resumed = []
    if not RUNS.exists():
        return resumed
    for p in RUNS.glob("*/run.json"):
        try:
            record = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if record.get("status") in ("completed", "error") or record["run_id"] in _following:
            continue
        if not (record.get("antioch") or {}).get("invocation_id"):
            continue  # never accepted by Antioch; nothing to re-attach to
        _following.add(record["run_id"])
        threading.Thread(target=_resume, args=(record,), name=f"resume-{record['run_id']}", daemon=True).start()
        resumed.append(record["run_id"])
    return resumed


def _index(record: dict) -> None:
    line = {
        "schema": RUN_SCHEMA, "run_id": record["run_id"], "created_at": record["created_at"], "status": record["status"],
        "verdict": record.get("verdict"), "spec_hash": record["spec_hash"], "spec_name": record["spec"].get("name"),
        "prompt": record.get("prompt"), "parent_run_id": record.get("parent_run_id"),
        "scenario_run_id": record["antioch"].get("scenario_run_id"), "invocation_id": record["antioch"].get("invocation_id"),
        "fell": record.get("results", {}).get("fell"), "reached_goal": record.get("results", {}).get("reached_goal"),
        "progress_x_m": record.get("results", {}).get("progress_x_m"), "max_tilt_deg": record.get("results", {}).get("max_tilt_deg"),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    with _lock, open(RUNS / "index.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")


def artifact_path(run_id: str, name: str) -> Path | None:
    record = load(run_id)
    rel = record.get("artifacts", {}).get(name)
    if rel is None:
        return None
    p = (_dir(run_id) / rel).resolve()
    if _dir(run_id).resolve() not in p.parents:
        return None
    return p if p.exists() else None
