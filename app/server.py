"""Local web app: describe an environment, inspect and edit the spec, run the Go2 on Antioch.

    uv run uvicorn app.server:app --port 8000
"""

from __future__ import annotations

import asyncio
import html
import json
import shutil
import subprocess

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from app import alloy, analysis, arm_analysis, llm, policies, robots, runner
from app.alloy_mcp import manager as alloy_mcp
from app import alloy_mcp as amcp
from app.alloy_mcp import CONFIRM_TOOL
from app.paths import ROOT, STATIC, ts
import controller as ctl  # scenarios/controller.py

load_dotenv(ROOT / ".env")

app = FastAPI(title="Terrain Trials")


@app.on_event("startup")
def _resume_runs() -> None:
    """Runs submitted before a restart keep running on Antioch; pick their records back up."""
    runner.resume_unfinished()


class GenerateIn(BaseModel):
    prompt: str
    current: dict | None = None
    robot: str = "go2"


class SpecIn(BaseModel):
    spec: dict
    robot: str = "go2"


class RunIn(BaseModel):
    spec: dict
    prompt: str | None = None
    parent_run_id: str | None = None
    generation: dict | None = None
    controller: dict | None = None
    policy_id: str | None = None
    robot: str = "go2"


class RetestIn(BaseModel):
    controller: dict
    source: str = "manual"  # "analysis:<rec id>", "alloy:<n>", or "manual"
    title: str | None = None


class InvestigationIn(BaseModel):
    text: str
    report_url: str | None = None
    source: str = "alloy (pasted in the web app)"


def _robot(kind: str | None) -> str:
    try:
        return robots.get(kind)["id"]
    except ValueError as exc:
        raise HTTPException(422, str(exc))


def _validated(spec: dict, robot: str = "go2") -> dict:
    kind = _robot(robot)
    try:
        s = robots.parse_spec(kind, spec)
    except ValidationError as exc:
        raise HTTPException(422, {"message": "spec is invalid", "errors": [
            {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()]})
    return {"spec": s.model_dump(mode="json"), "derived": robots.derive(kind, s), "robot": kind}


@app.get("/api/status")
def status():
    import os

    antioch_ok, who = False, None
    exe = shutil.which("antioch") or str(ROOT / ".venv/bin/antioch")
    try:
        out = subprocess.run([exe, "auth", "whoami"], capture_output=True, text=True, timeout=20, cwd=ROOT)
        antioch_ok = out.returncode == 0
        who = (out.stdout or out.stderr).strip().splitlines()[-1:] if (out.stdout or out.stderr) else None
    except Exception as exc:  # noqa: BLE001
        who = [str(exc)]
    return {"openai": bool(os.environ.get("OPENAI_API_KEY")), "openai_model": os.environ.get("OPENAI_MODEL", llm.DEFAULT_MODEL),
            "antioch": antioch_ok, "antioch_detail": who, "alloy": alloy.status() | {"mcp": alloy_mcp.status()}}


@app.get("/api/robots")
def list_robots():
    return [{k: v for k, v in r.items() if k in ("id", "name", "task", "scenario", "policy")} for r in robots.ROBOTS.values()]


@app.get("/api/presets")
def presets(robot: str = "go2"):
    return robots.presets(_robot(robot))


@app.get("/api/schema")
def schema(robot: str = "go2"):
    return robots.schema(_robot(robot))


@app.post("/api/generate")
def generate(body: GenerateIn):
    kind = _robot(body.robot)
    try:
        out = llm.generate(body.prompt, current=body.current, robot=kind)
    except llm.GenerationError as exc:
        raise HTTPException(400, {"message": str(exc), "attempts": exc.attempts})
    return out | _validated(out["spec"], kind)


@app.post("/api/validate")
def validate(body: SpecIn):
    return _validated(body.spec, body.robot)


@app.post("/api/runs")
def create_run(body: RunIn):
    kind = _robot(body.robot)
    _validated(body.spec, kind)
    controller = _controller(body.controller, kind)
    try:
        rec = runner.create(body.spec, prompt=body.prompt, parent_run_id=body.parent_run_id, generation=body.generation, controller=controller,
                            policy_id=body.policy_id, robot=kind)
    except policies.PolicyError as exc:
        raise HTTPException(422, str(exc))
    return rec


@app.get("/api/policies")
def list_policies():
    return policies.list_all()


@app.post("/api/policies")
async def upload_policy(policy: UploadFile = File(...), env: UploadFile = File(...), name: str = Form(""), notes: str = Form("")):
    """Upload a TorchScript Go2 policy and its Isaac Lab env.yaml. Stored in policies/<id>/, which Antioch syncs."""
    pb = await policy.read(policies.MAX_POLICY_BYTES + 1)
    eb = await env.read(policies.MAX_ENV_BYTES + 1)
    try:
        return policies.save(name, pb, eb, policy.filename or "policy.pt", env.filename or "env.yaml", notes=notes)
    except policies.PolicyError as exc:
        raise HTTPException(422, str(exc))


@app.delete("/api/policies/{policy_id}")
def delete_policy(policy_id: str):
    try:
        policies.delete(policy_id)
    except policies.PolicyError as exc:
        raise HTTPException(404, str(exc))
    return {"deleted": policy_id}


def _controller(cfg: dict | None, kind: str = "go2") -> dict:
    try:
        return robots.parse_controller(kind, cfg).model_dump(mode="json")
    except ValidationError as exc:
        raise HTTPException(422, {"message": "controller is invalid", "errors": [
            {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()]})


def _load(run_id: str) -> dict:
    try:
        return runner.load(run_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "no such run")


@app.get("/api/controller/schema")
def controller_schema(robot: str = "go2"):
    return robots.controller_schema(_robot(robot))


@app.get("/api/runs/{run_id}/analysis")
def run_analysis(run_id: str):
    rec = _load(run_id)
    tel = alloy.load_telemetry(rec)
    if rec.get("status") != "completed" or tel is None:
        raise HTTPException(409, "the run has no telemetry yet")
    out = (arm_analysis if robots.kind_of(rec) == "so101" else analysis).analyse(rec, tel)
    out["robot_kind"] = robots.kind_of(rec)
    out["alloy"] = rec.get("alloy") or {}
    job = out["alloy"].get("mcp_job")
    if job and job.get("status") == "running" and run_id not in alloy_mcp.tasks:
        job.update(status="interrupted", error="the server restarted while Alloy was working; start it again")
    out["alloy_mcp"] = alloy_mcp.status()
    out["retests"] = [r for r in runner.list_runs() if r.get("parent_run_id") == run_id and r.get("spec_hash") == rec.get("spec_hash")]
    return out


@app.post("/api/runs/{run_id}/alloy/upload")
def alloy_upload(run_id: str):
    rec = _load(run_id)
    if rec.get("status") != "completed":
        raise HTTPException(409, "the run has not finished")
    return runner.upload_to_alloy(rec)


@app.get("/api/runs/{run_id}/alloy/brief")
def alloy_brief(run_id: str):
    rec = _load(run_id)
    staged = (runner.RUNS / run_id / "alloy" / "telemetry.mcap")
    if not staged.exists() and rec.get("status") == "completed":
        try:
            alloy.stage(rec)  # so the brief can point at a local file to attach when not uploaded
        except Exception:
            pass
    return {"brief": alloy.brief(rec), "upload": (rec.get("alloy") or {}).get("upload"), "status": alloy.status(),
            "mcap_url": f"/api/runs/{run_id}/alloy/telemetry.mcap" if staged.exists() else None}


@app.get("/api/runs/{run_id}/alloy/telemetry.mcap")
def alloy_mcap(run_id: str):
    p = runner.RUNS / _load(run_id)["run_id"] / "alloy" / "telemetry.mcap"
    if not p.exists():
        raise HTTPException(404, "not staged")
    return FileResponse(p, filename=f"{run_id}.mcap", media_type="application/octet-stream")


@app.post("/api/runs/{run_id}/alloy/investigation")
def alloy_investigation(run_id: str, body: InvestigationIn):
    rec = _load(run_id)
    if not body.text.strip():
        raise HTTPException(422, "empty investigation")
    return runner.add_investigation(rec, body.text, body.report_url, body.source)


# ── Alloy MCP: the app signs in to Alloy's MCP server itself (OAuth in the browser) ──

@app.get("/api/alloy/mcp")
def alloy_mcp_status():
    return alloy_mcp.status()


@app.post("/api/alloy/mcp/connect")
async def alloy_mcp_connect(request: Request):
    return alloy_mcp.connect(str(request.url_for("alloy_mcp_callback")))


@app.get("/api/alloy/mcp/callback", response_class=HTMLResponse)
async def alloy_mcp_callback(request: Request):
    params = dict(request.query_params)
    ok = alloy_mcp.handle_callback(params)
    if params.get("error"):
        msg = f"Alloy sign-in failed: {params.get('error')} {params.get('error_description') or ''}"
    elif not ok:
        msg = "No sign-in was waiting for this response. Press Connect Alloy again."
    else:
        msg = "Signed in to Alloy. You can close this tab and go back to Terrain Trials."
    return f"""<!doctype html><meta charset=utf-8><title>Alloy sign-in</title>
<body style="font:15px system-ui;background:#0d1117;color:#e6edf3;padding:3em"><p>{html.escape(msg)}</p>
<script>setTimeout(() => window.close(), 1500)</script></body>"""


@app.post("/api/alloy/mcp/disconnect")
def alloy_mcp_disconnect():
    return alloy_mcp.disconnect()


@app.get("/api/alloy/mcp/tools")
def alloy_mcp_tools():
    return {"status": alloy_mcp.status(), "tools": alloy_mcp.tools()}


@app.post("/api/alloy/mcp/tools/refresh")
async def alloy_mcp_tools_refresh():
    try:
        return {"tools": await alloy_mcp.refresh_tools()}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, amcp._err(exc))


def _set_job(run_id: str, **fields) -> dict:
    with runner._lock:
        rec = runner.load(run_id)
        job = rec.setdefault("alloy", {}).setdefault("mcp_job", {})
        job.update(fields)
        runner.save(rec)
    return job


async def _investigate(run_id: str, tool: dict, confirmation: dict | None = None) -> None:
    try:
        rec = runner.load(run_id)
        up = (rec.get("alloy") or {}).get("upload") or {}
        if not confirmation and up.get("status") != "uploaded" and alloy.status()["ready"]:
            _set_job(run_id, step="uploading the telemetry to Alloy Storage")
            await asyncio.to_thread(runner.upload_to_alloy, rec)
            rec = runner.load(run_id)
        question = alloy.brief(rec)

        async def progress(reply: dict) -> None:
            pr = reply.get("progress") or {}
            _set_job(run_id, step=reply.get("current_step") or reply.get("status"), progress=pr.get("message"),
                     conversation_id=reply.get("conversation_id"))

        _set_job(run_id, step=f"asking Alloy ({CONFIRM_TOOL if confirmation else tool['name']})")
        out = await alloy_mcp.ask(tool, question, progress, confirmation=confirmation)
        reply = out["reply"]
        status = reply.get("status")
        if status == "needs_confirmation":
            _set_job(run_id, status="needs_confirmation", step=None, conversation_id=reply.get("conversation_id"),
                     confirmation=reply.get("confirmation"), message=reply.get("message"), finished_at=amcp._now())
            return
        text = amcp.answer_text(reply)
        links = amcp.alloy_links(text, out["artifacts"], {k: v for k, v in reply.items() if k not in ("answer", "partial_answer")})
        if text:
            rec = runner.load(run_id)
            entry = runner.add_investigation(rec, text, amcp.report_link(links), f"Alloy MCP ({tool['name']}, {status})",
                                             extra={"mcp": {"tool": tool["name"], "status": status, "conversation_id": reply.get("conversation_id"),
                                                            "answered_by": reply.get("answered_by"), "links": links,
                                                            "artifacts": out["artifacts"], "reply": {k: v for k, v in reply.items() if k not in ("answer", "partial_answer", "evidence")}}})
        else:
            entry = {"report_url": None}
        ok = status == "answered" and bool(text)
        _set_job(run_id, status="done" if ok else "error", finished_at=amcp._now(), step=None, conversation_id=reply.get("conversation_id"),
                 error=None if ok else (reply.get("error") or reply.get("message") or f"Alloy replied with status {status!r} and no answer"),
                 report_url=entry["report_url"], confirmation=None)
    except BaseException as exc:  # noqa: BLE001 - surfaced in the panel
        _set_job(run_id, status="error", finished_at=amcp._now(), step=None, error=amcp._err(exc))
        if not isinstance(exc, Exception):
            raise
    finally:
        alloy_mcp.tasks.pop(run_id, None)


def _request_tool() -> dict:
    st = alloy_mcp.status()
    if not st["signed_in"]:
        raise HTTPException(409, "connect Alloy first (Connect Alloy in the panel)")
    tool = next((t for t in alloy_mcp.tools() if t["name"] == amcp.request_tool_name()), None)
    if tool is None:
        raise HTTPException(409, f"Alloy's MCP server did not list a {amcp.request_tool_name()!r} tool; tools: {st['tools']}")
    try:
        amcp.request_arguments(tool, "x")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return tool


@app.post("/api/runs/{run_id}/alloy/confirm")
async def alloy_confirm(run_id: str):
    """The person approved the action Alloy held (needs_confirmation): run it once, then keep waiting."""
    rec = _load(run_id)
    job = (rec.get("alloy") or {}).get("mcp_job") or {}
    c = job.get("confirmation") or {}
    if job.get("status") != "needs_confirmation" or not c:
        raise HTTPException(409, "Alloy is not waiting for an approval on this run")
    tool = _request_tool()
    args = {"conversation_id": job.get("conversation_id") or c.get("conversation_id"),
            "confirmation_id": c.get("confirmation_id") or c.get("id"), "tool": c.get("tool"), "arguments": c.get("arguments") or {}}
    job = _set_job(run_id, status="running", started_at=amcp._now(), finished_at=None, error=None, step="approved; running the action")
    alloy_mcp.tasks[run_id] = asyncio.get_running_loop().create_task(_investigate(run_id, tool, confirmation=args))
    return job


@app.post("/api/runs/{run_id}/alloy/investigate")
async def alloy_investigate(run_id: str):
    """Send the investigation brief to Alloy's agent through the app's own MCP connection."""
    rec = _load(run_id)
    if rec.get("status") != "completed":
        raise HTTPException(409, "the run has not finished")
    if run_id in alloy_mcp.tasks:
        return (rec.get("alloy") or {}).get("mcp_job")
    tool = _request_tool()
    job = _set_job(run_id, status="running", started_at=amcp._now(), finished_at=None, error=None, tool=tool["name"], step="starting",
                   progress=None, confirmation=None, report_url=None)
    alloy_mcp.tasks[run_id] = asyncio.get_running_loop().create_task(_investigate(run_id, tool))
    return job


@app.post("/api/runs/{run_id}/retest")
def retest(run_id: str, body: RetestIn):
    """Same environment (identical spec), new controller: a new Antioch run linked to this one."""
    rec = _load(run_id)
    kind = robots.kind_of(rec)
    controller = _controller(body.controller, kind)
    if body.title and not controller.get("label"):
        controller["label"] = body.title[:80]
    try:
        return runner.create(rec["spec"], prompt=rec.get("prompt"), parent_run_id=run_id, generation=rec.get("generation"),
                             controller=controller, retest_of={"run_id": run_id, "source": body.source, "title": body.title},
                             policy_id=(rec.get("policy") or {}).get("id"), robot=kind)  # same environment and policy; only the controller changes
    except policies.PolicyError as exc:
        raise HTTPException(409, f"this run's policy is no longer available: {exc}")


@app.get("/api/runs/{run_id}/compare/{other_id}")
def compare(run_id: str, other_id: str):
    a, b = _load(run_id), _load(other_id)
    if robots.kind_of(a) != robots.kind_of(b):
        raise HTTPException(409, "these runs used different robots")
    mod = arm_analysis if robots.kind_of(a) == "so101" else analysis
    ma = mod.metrics(a, alloy.load_telemetry(a))
    mb = mod.metrics(b, alloy.load_telemetry(b))
    return {"original": {"run_id": run_id, "controller": a.get("controller"), "status": a.get("status"), "policy": a.get("policy") or policies.BUILTIN_REF},
            "improved": {"run_id": other_id, "controller": b.get("controller"), "status": b.get("status"), "policy": b.get("policy") or policies.BUILTIN_REF},
            "same_policy": ((a.get("policy") or {}).get("id") or "builtin") == ((b.get("policy") or {}).get("id") or "builtin"),
            "same_environment": a.get("spec_hash") == b.get("spec_hash"), "rows": mod.compare(ma, mb)}


@app.get("/api/runs")
def runs():
    return runner.list_runs()


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    try:
        rec = runner.load(run_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "no such run")
    rec["robot_kind"] = robots.kind_of(rec)
    if rec["robot_kind"] == "go2":
        rec["derived_primitives"] = ts.primitives(ts.parse(rec["spec"]))
    return rec


@app.get("/api/runs/{run_id}/artifacts/{name:path}")
def artifact(run_id: str, name: str):
    try:
        p = runner.artifact_path(run_id, name)
    except (FileNotFoundError, ValueError):
        p = None
    if p is None:
        raise HTTPException(404, "no such artifact")
    return FileResponse(p)


from app.shrink_api import router as _shrink_router  # noqa: E402 - "find simplest failing scene" (app/shrink.py)

app.include_router(_shrink_router)  # before the static mount, which would otherwise catch these paths
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
