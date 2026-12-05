"""Local web app: describe an environment, inspect and edit the spec, run the Go2 on Antioch.

    uv run uvicorn app.server:app --port 8000
"""

from __future__ import annotations

import shutil
import subprocess

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from app import llm, runner
from app.paths import ROOT, STATIC, ts

load_dotenv(ROOT / ".env")

app = FastAPI(title="Terrain Trials")


@app.on_event("startup")
def _resume_runs() -> None:
    """Runs submitted before a restart keep running on Antioch; pick their records back up."""
    runner.resume_unfinished()


class GenerateIn(BaseModel):
    prompt: str
    current: dict | None = None


class SpecIn(BaseModel):
    spec: dict


class RunIn(BaseModel):
    spec: dict
    prompt: str | None = None
    parent_run_id: str | None = None
    generation: dict | None = None


def _validated(spec: dict) -> dict:
    try:
        s = ts.parse(spec)
    except ValidationError as exc:
        raise HTTPException(422, {"message": "spec is invalid", "errors": [
            {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()]})
    return {"spec": s.model_dump(mode="json"), "derived": ts.derive(s)}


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
            "antioch": antioch_ok, "antioch_detail": who}


@app.get("/api/presets")
def presets():
    return {name: ts.preset(name).model_dump(mode="json") for name in ts.PRESETS}


@app.get("/api/schema")
def schema():
    return ts.EnvironmentSpec.model_json_schema()


@app.post("/api/generate")
def generate(body: GenerateIn):
    try:
        out = llm.generate(body.prompt, current=body.current)
    except llm.GenerationError as exc:
        raise HTTPException(400, {"message": str(exc), "attempts": exc.attempts})
    return out | _validated(out["spec"])


@app.post("/api/validate")
def validate(body: SpecIn):
    return _validated(body.spec)


@app.post("/api/runs")
def create_run(body: RunIn):
    _validated(body.spec)
    rec = runner.create(body.spec, prompt=body.prompt, parent_run_id=body.parent_run_id, generation=body.generation)
    return rec


@app.get("/api/runs")
def runs():
    return runner.list_runs()


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    try:
        rec = runner.load(run_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "no such run")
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


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
