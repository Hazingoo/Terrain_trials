"""HTTP routes for "find the simplest failing scene" (app/shrink.py). Included by app/server.py."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app import runner, shrink

router = APIRouter()
# Jobs whose thread died with the previous server process: mark them so the UI offers Resume.
shrink.mark_interrupted()


class ShrinkIn(BaseModel):
    budget: int = shrink.DEFAULT_BUDGET
    same_mode: bool = True
    confirm: int = 1


def _job(job_id: str) -> dict:
    active = shrink.is_running(job_id)
    try:
        job = shrink.load(job_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "no such simplification job")
    return job | {"active": active}


@router.post("/api/runs/{run_id}/shrink")
def start_shrink(run_id: str, body: ShrinkIn):
    try:
        runner.load(run_id)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "no such run")
    try:
        job = shrink.start(run_id, budget=body.budget, same_mode=body.same_mode, confirm=body.confirm)
        return _job(job["job_id"])
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.get("/api/runs/{run_id}/shrinks")
def run_shrinks(run_id: str):
    return [j | {"active": shrink.is_running(j["job_id"])} for j in shrink.list_jobs(run_id)]


@router.get("/api/shrinks/{job_id}")
def get_shrink(job_id: str):
    return _job(job_id)


@router.post("/api/shrinks/{job_id}/cancel")
def cancel_shrink(job_id: str):
    _job(job_id)
    try:
        return shrink.cancel(job_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/api/shrinks/{job_id}/resume")
def resume_shrink(job_id: str):
    _job(job_id)
    try:
        return shrink.resume(job_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
