"""Find the simplest scene that still fails: simprop shrinking for Go2 and SO-101 specs.

A failed run is the starting point. Each problem proposes one-step simplifications of its spec.
``ShrinkJob`` runs them on
Antioch as ordinary runs (same policy, same controller: only the environment changes) and keeps the
least complex one that still fails, until nothing simpler fails or the run budget is spent.

Every candidate is a normal run record with ``shrink_of`` set, so it has its own video, telemetry
and analysis. The job itself is ``runs/shrinks/<job_id>.json``.

Nothing here changes the scenario on Antioch or the spec format.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import secrets
import threading
import time
import traceback
from collections.abc import Iterable
from pathlib import Path

from app import robots, runner
from app.paths import RUNS, ts
from app.simprop import Outcome, Problem, ShrinkStep, Tester
import arm_spec as asp  # scenarios/arm_spec.py (on sys.path via app.paths)

type SceneSpec = ts.EnvironmentSpec | asp.ArmTaskSpec

JOB_SCHEMA = "terrain-trials.shrink/v1"
SHRINKS = RUNS / "shrinks"
DEFAULT_BUDGET = 24
# Candidates tried per runner call. The org runs one Antioch session at a time, so a big batch only
# queues; 2 keeps the session busy while cutting the wasted runs of evaluate-everything shrinking.
CHUNK = 2
POLL_S = 3.0

# Nominal values each part is pulled toward (0 complexity contribution beyond "the feature exists").
RAMP_ANGLE = 5.0
STEP_HEIGHT = 0.02
BOX_HEIGHT = 0.02
BOX_SIDE = 0.3
ROUGH_HEIGHT = 0.005
MIN_PATCH_LEN = 0.2
MIN_ROUGH_LEN = 0.3


# ── Complexity: 0 = flat ground and a straight walk ─────────────────────────


def _fric(mu: float | None, ground: float) -> float:
    return 0.0 if mu is None else abs(math.log(mu / ground))


def feature_complexity(f, ground: float) -> float:
    c = 1.0
    if isinstance(f, ts.Ramp):
        c += f.angle_deg / 15 + (0.0 if f.descend else 0.3)
    elif isinstance(f, ts.Stairs):
        c += f.step_count * f.step_height_m / 0.1 + (0.0 if f.descend else 0.3)
    elif isinstance(f, ts.BoxObstacle):
        c += f.size_z / 0.1 + 0.2 * abs(f.yaw_deg) / 180 + 0.3 * (abs(f.size_x - BOX_SIDE) + abs(f.size_y - BOX_SIDE))
    elif isinstance(f, ts.FrictionPatch):
        return c + abs(math.log(f.friction / ground)) * f.length_m / 2
    elif isinstance(f, ts.RoughTerrain):
        c += f.max_height_m / 0.03 * f.length_m / 3
    return c + _fric(f.friction, ground)


def complexity(spec: ts.EnvironmentSpec) -> float:
    g = spec.ground.friction
    total = abs(math.log(g)) + spec.ground.restitution
    total += sum(feature_complexity(f, g) for f in spec.features)
    total += abs(spec.command.vy) + abs(spec.command.wz)
    total += sum(0.5 + abs(c.vy) + abs(c.wz) for c in spec.command_schedule)
    return round(total, 6)


def spec_key(spec: SceneSpec) -> str:
    """Identity for caching, excluding the display name and description."""
    d = spec.model_dump(mode="json")
    d.pop("name", None)
    d.pop("description", None)
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


# ── Shrink moves ────────────────────────────────────────────────────────────


def _toward(v: float, target: float, snap: float, nd: int = 2) -> float | None:
    """Halfway from v to target, snapped to target when close; None if that changes nothing."""
    nv = round(target + (v - target) / 2, nd)
    if abs(nv - target) <= snap:
        nv = target
    return None if math.isclose(nv, v) else nv


def _name(f, i: int) -> str:
    return {"friction_patch": f"{getattr(f, 'label', '') or 'friction'} patch", "rough": "rough ground",
            "box": "loose box" if getattr(f, "dynamic", False) else "box"}.get(f.kind, f.kind) + f" #{i + 1}"


def _feature_moves(f, i: int, ground: float) -> Iterable[tuple[str, dict]]:
    """(label, changed fields) for one feature."""
    n = _name(f, i)
    if getattr(f, "friction", None) is not None and not isinstance(f, ts.FrictionPatch):
        yield f"{n}: friction {f.friction:g} → same as ground", {"friction": None}
    if isinstance(f, ts.Ramp):
        if f.angle_deg > RAMP_ANGLE and (a := _toward(f.angle_deg, RAMP_ANGLE, 1.0, 1)) is not None:
            yield f"{n}: {f.angle_deg:g}° → {a:g}°", {"angle_deg": a}
        if not f.descend:
            yield f"{n}: drop-off → ramp down", {"descend": True}
    elif isinstance(f, ts.Stairs):
        if f.step_count > 1:
            yield f"{n}: {f.step_count} → {f.step_count - 1} steps", {"step_count": f.step_count - 1}
        if f.step_height_m > STEP_HEIGHT and (h := _toward(f.step_height_m, STEP_HEIGHT, 0.01)) is not None:
            yield f"{n}: steps {f.step_height_m * 100:g} → {h * 100:g} cm", {"step_height_m": h}
        if not f.descend:
            yield f"{n}: drop-off → steps down", {"descend": True}
    elif isinstance(f, ts.BoxObstacle):
        if f.size_z > BOX_HEIGHT and (h := _toward(f.size_z, BOX_HEIGHT, 0.01)) is not None:
            yield f"{n}: height {f.size_z * 100:g} → {h * 100:g} cm", {"size_z": h}
        if f.yaw_deg:
            yield f"{n}: yaw {f.yaw_deg:g}° → 0°", {"yaw_deg": 0.0}
        sx, sy = _toward(f.size_x, BOX_SIDE, 0.03), _toward(f.size_y, BOX_SIDE, 0.03)
        if sx is not None or sy is not None:
            sx, sy = sx if sx is not None else f.size_x, sy if sy is not None else f.size_y
            yield f"{n}: footprint {f.size_x:g}×{f.size_y:g} → {sx:g}×{sy:g} m", {"size_x": sx, "size_y": sy}
    elif isinstance(f, ts.FrictionPatch):
        if not math.isclose(f.friction, ground):
            mu = round(math.sqrt(f.friction * ground), 3)
            if abs(math.log(mu / ground)) < 0.15:
                mu = ground
            yield f"{n}: friction {f.friction:g} → {mu:g}", {"friction": mu}
        if (ln := _toward(f.length_m, MIN_PATCH_LEN, 0.1)) is not None:
            yield f"{n}: length {f.length_m:g} → {ln:g} m", {"length_m": ln}
    elif isinstance(f, ts.RoughTerrain):
        if (h := _toward(f.max_height_m, ROUGH_HEIGHT, 0.004, 3)) is not None:
            yield f"{n}: bumps {f.max_height_m * 100:g} → {h * 100:g} cm", {"max_height_m": h}
        if (ln := _toward(f.length_m, MIN_ROUGH_LEN, 0.15)) is not None:
            yield f"{n}: length {f.length_m:g} → {ln:g} m", {"length_m": ln}


def moves(spec: ts.EnvironmentSpec) -> Iterable[tuple[str, dict]]:
    """(label, spec dict) for every one-step simplification. Validity is checked by the caller."""
    base = spec.model_dump(mode="json")

    def with_(**top) -> dict:
        d = json.loads(json.dumps(base))
        d.update(top)
        return d

    feats = base["features"]
    for i, f in enumerate(spec.features):
        yield f"removed {_name(f, i)}", with_(features=feats[:i] + feats[i + 1:])
    for i, c in enumerate(spec.command_schedule):
        yield f"removed command change at t={c.t_s:g} s", with_(command_schedule=base["command_schedule"][:i] + base["command_schedule"][i + 1:])
    g = spec.ground
    if g.friction != 1.0:
        yield f"ground friction {g.friction:g} → 1", with_(ground={**base["ground"], "friction": 1.0})
    if g.restitution:
        yield f"ground bounce {g.restitution:g} → 0", with_(ground={**base["ground"], "restitution": 0.0})
    if spec.command.vy:
        yield f"sideways command {spec.command.vy:g} → 0 m/s", with_(command={**base["command"], "vy": 0.0})
    if spec.command.wz:
        yield f"turn command {spec.command.wz:g} → 0 rad/s", with_(command={**base["command"], "wz": 0.0})
    for i, f in enumerate(spec.features):
        for label, change in _feature_moves(f, i, g.friction):
            yield label, with_(features=feats[:i] + [{**feats[i], **change}] + feats[i + 1:])


class TerrainProblem(Problem[ts.EnvironmentSpec]):
    """The environment space around one failing spec. Only ``shrink`` is used (no random search)."""

    def __init__(self, source: ts.EnvironmentSpec) -> None:
        # A source whose goal is already at the edge of what the command reaches keeps that allowance;
        # otherwise a candidate may not "fail" just by running out of time.
        self.tight_goal_ok = not self._goal_reachable(source)
        self.labels: dict[str, str] = {}

    @staticmethod
    def _goal_reachable(spec: ts.EnvironmentSpec) -> bool:
        g = ts.goal_x(spec)
        return g is None or g <= 0.95 * ts.reachable_x(spec)

    def generate(self, rng):  # pragma: no cover - the app shrinks real failures, it does not search
        raise NotImplementedError("terrain shrinking starts from a failed run")

    def complexity(self, spec):
        return complexity(spec)

    def key(self, spec):
        return spec_key(spec)

    def is_valid(self, spec):
        return self.tight_goal_ok or self._goal_reachable(spec)

    def shrink(self, spec):
        for label, d in moves(spec):
            try:
                cand = ts.parse(d)  # buildable: in bounds, no overlaps, spawn clear
            except ValueError:
                continue
            self.labels.setdefault(spec_key(cand), label)
            yield cand


# ── Arm scene simplification ────────────────────────────────────────────────

# Scalar fields, display labels, and the deviation that contributes one complexity point.
ARM_SCALARS = (
    ("table", "friction", "table friction", 0.5),
    ("cube", "friction", "cube friction", 0.5),
    ("cube", "mass_kg", "cube mass (kg)", 0.1),
    ("cube", "size_m", "cube size (m)", 0.01),
    ("cube", "yaw_deg", "cube yaw (°)", 30.0),
    ("target", "platform_height_m", "platform height (m)", 0.04),
)
ARM_POSITION_SCALE_M = 0.1
ARM_NOMINAL = {"table": asp.Table(), "cube": asp.Cube(), "target": asp.Target()}


def arm_complexity(spec: asp.ArmTaskSpec) -> float:
    total = sum(abs(getattr(getattr(spec, part), field) - getattr(ARM_NOMINAL[part], field)) / scale
                for part, field, _, scale in ARM_SCALARS)
    for part in ("cube", "target"):
        pose, nominal = getattr(spec, part), ARM_NOMINAL[part]
        total += math.hypot(pose.x_m - nominal.x_m, pose.y_m - nominal.y_m) / ARM_POSITION_SCALE_M
    return round(total, 6)


def arm_moves(spec: asp.ArmTaskSpec) -> Iterable[tuple[str, dict]]:
    """Move one scene parameter or XY position toward the standard arm preset."""
    base = spec.model_dump(mode="json")
    for part, field, label, scale in ARM_SCALARS:
        value = base[part][field]
        nominal = getattr(ARM_NOMINAL[part], field)
        if (simpler := _toward(value, nominal, scale / 20, 5)) is not None:
            yield f"{label}: {value:g} → {simpler:g}", {**base, part: {**base[part], field: simpler}}
    for part in ("cube", "target"):
        x, y = base[part]["x_m"], base[part]["y_m"]
        nominal = ARM_NOMINAL[part]
        nx = _toward(x, nominal.x_m, 0.002, 5)
        ny = _toward(y, nominal.y_m, 0.002, 5)
        if nx is None and ny is None:
            continue
        nx, ny = x if nx is None else nx, y if ny is None else ny
        yield (f"{part} position: ({x:g}, {y:g}) → ({nx:g}, {ny:g}) m",
               {**base, part: {**base[part], "x_m": nx, "y_m": ny}})


class ArmProblem(Problem[asp.ArmTaskSpec]):
    """Shrink tabletop tasks while preserving the trial duration and placement tolerance."""

    def __init__(self) -> None:
        self.labels: dict[str, str] = {}

    def complexity(self, spec):
        return arm_complexity(spec)

    def key(self, spec):
        return spec_key(spec)

    def shrink(self, spec):
        for label, data in arm_moves(spec):
            try:
                cand = asp.parse(data)
            except ValueError:
                continue
            self.labels.setdefault(self.key(cand), label)
            yield cand


# ── Outcomes from run records ───────────────────────────────────────────────


def failure_mode(record: dict) -> str | None:
    """How a trial failed, or None for a verdict other than failed."""
    if record.get("verdict") != "failed":
        return None
    res = record.get("results") or {}
    if robots.kind_of(record) == "so101":
        return res.get("failure_kind") or "unknown"
    checks = {c.get("criterion"): c.get("passed") for c in record.get("checks") or []}
    if res.get("fell"):
        return "fell"
    if checks.get("settled upright") is False:
        return "unsettled"
    if checks.get("stayed upright") is False:
        return "tilt"
    return "stalled"


def to_outcome(record: dict, target_mode: str | None) -> Outcome:
    """A run record as a simprop outcome. With a target mode, only that kind of failure counts."""
    info = {"run_id": record["run_id"]}
    if record.get("status") != "completed" or record.get("verdict") not in ("passed", "failed"):
        return Outcome(False, None, info | {"error": record.get("error") or f"run ended {record.get('status')}/{record.get('verdict')}"})
    res = record.get("results") or {}
    mode = failure_mode(record)
    failed = mode is not None and (target_mode is None or mode == target_mode)
    if robots.kind_of(record) == "so101":
        distance, tolerance = res.get("final_target_dist_m"), res.get("tolerance_m")
        robustness = round(tolerance - distance, 4) if distance is not None and tolerance is not None else None
        return Outcome(failed, robustness, info | {"mode": mode, "final_target_dist_m": distance, "tolerance_m": tolerance})
    goal, reach = res.get("goal_x_m"), res.get("max_x_m", res.get("progress_x_m"))
    robustness = round(reach - goal, 3) if goal is not None and reach is not None else None
    return Outcome(failed, robustness, info | {"mode": mode, "progress_x_m": res.get("progress_x_m"), "goal_x_m": goal})


def _robot_id(record: dict) -> tuple[str, str, str]:
    kind = robots.kind_of(record)
    pol = (record.get("policy") or {}).get("id") or ("scripted" if kind == "so101" else "builtin")
    controller = robots.parse_controller(kind, record.get("controller"))
    return kind, pol, controller.model_dump_json()


def seed_cache(tester: Tester, source: dict, target_mode: str | None) -> int:
    """Answer already-simulated specs from earlier runs with the same policy and controller."""
    robot = _robot_id(source)
    n = 0
    for p in RUNS.glob("*/run.json"):
        try:
            rec = json.loads(p.read_text())
            if rec.get("status") != "completed" or rec.get("verdict") not in ("passed", "failed") or _robot_id(rec) != robot:
                continue
            key = tester.problem.key(robots.parse_spec(robot[0], rec["spec"]))
        except Exception:  # noqa: BLE001 - an unreadable old record is just not reused
            continue
        if key not in tester.cache:
            tester.cache[key] = to_outcome(rec, target_mode)
            n += 1
    return n


# ── Jobs ────────────────────────────────────────────────────────────────────

_lock = threading.Lock()
_active: dict[str, "ShrinkJob"] = {}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _path(job_id: str) -> Path:
    if not job_id.replace("-", "").isalnum():
        raise ValueError("bad job id")
    return SHRINKS / f"{job_id}.json"


def load(job_id: str) -> dict:
    return json.loads(_path(job_id).read_text())


def _save(job: dict) -> None:
    job["updated_at"] = _now()
    SHRINKS.mkdir(parents=True, exist_ok=True)
    tmp = _path(job["job_id"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=2, default=str))
    tmp.replace(_path(job["job_id"]))


def list_jobs(run_id: str | None = None) -> list[dict]:
    """Jobs, newest first; with run_id, those that include that run."""
    if not SHRINKS.exists():
        return []
    out = []
    for p in SHRINKS.glob("*.json"):
        try:
            job = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if (run_id is None or job["source_run_id"] == run_id
                or any(entry.get("run_id") == run_id for entry in job["candidates"] + job["steps"])):
            out.append(job)
    return sorted(out, key=lambda j: j["created_at"], reverse=True)


def is_running(job_id: str) -> bool:
    with _lock:
        return job_id in _active


def _step(spec: SceneSpec, outcome: Outcome, change: str | None, round_no: int, score: float) -> dict:
    details = outcome.details
    step = {"run_id": details.get("run_id"), "change": change, "round": round_no, "complexity": score,
            "mode": details.get("mode"), "robustness": outcome.robustness, "spec": spec.model_dump(mode="json")}
    if isinstance(spec, asp.ArmTaskSpec):
        step.update(final_target_dist_m=details.get("final_target_dist_m"), tolerance_m=details.get("tolerance_m"))
    else:
        step.update(features=len(spec.features), progress_x_m=details.get("progress_x_m"), goal_x_m=details.get("goal_x_m"))
    return step


def start(source_run_id: str, budget: int = DEFAULT_BUDGET, same_mode: bool = True, confirm: int = 1) -> dict:
    """Start a job on a completed, failed run. Raises ValueError when the run cannot be shrunk."""
    source = runner.load(source_run_id)
    if source.get("status") != "completed" or source.get("verdict") != "failed":
        raise ValueError("only a completed, failed run can be simplified")
    for job in list_jobs(source_run_id):
        if job["source_run_id"] == source_run_id and is_running(job["job_id"]):
            raise ValueError(f"job {job['job_id']} is already simplifying this run")
    kind = robots.kind_of(source)
    spec = robots.parse_spec(kind, source["spec"])
    score = arm_complexity(spec) if kind == "so101" else complexity(spec)
    mode = failure_mode(source)
    origin = to_outcome(source, mode)
    job = {
        "schema": JOB_SCHEMA,
        "job_id": dt.datetime.now().strftime("s%Y%m%d-%H%M%S-") + secrets.token_hex(2),
        "created_at": _now(),
        "source_run_id": source_run_id,
        "robot_kind": kind,
        "status": "running",
        "stop_reason": None,
        "settings": {"budget": max(1, min(int(budget), 200)), "same_mode": bool(same_mode), "confirm": max(1, min(int(confirm), 3)), "chunk": CHUNK},
        "target_mode": mode if same_mode else None,
        "source_mode": mode,
        "policy_id": (source.get("policy") or {}).get("id"),
        "controller": source.get("controller"),
        "evaluations": 0,
        "errors": 0,
        "steps": [_step(spec, origin, None, 0, score)],
        "candidates": [],
        "log": [],
        "error": None,
    }
    _save(job)
    _launch(job)
    return job


def resume(job_id: str) -> dict:
    """Continue an interrupted, cancelled or budget-limited job from its last step, with the budget left."""
    job = load(job_id)
    if is_running(job_id):
        raise ValueError("job is already running")
    if job["status"] == "done":
        raise ValueError("job already reached its simplest failing scene")
    if job["status"] == "budget_exhausted" and job["evaluations"] >= job["settings"]["budget"]:
        raise ValueError("budget spent: start a new job (it reuses every run this one made)")
    job.update(status="running", stop_reason=None, error=None)
    _save(job)
    _launch(job)
    return job


def cancel(job_id: str) -> dict:
    with _lock:
        j = _active.get(job_id)
    if j is None:
        raise ValueError("job is not running")
    j.cancelled.set()
    return load(job_id)


def mark_interrupted() -> list[str]:
    """At startup: a job marked running has no thread anymore."""
    out = []
    for job in list_jobs():
        if job["status"] == "running" and not is_running(job["job_id"]):
            job["status"] = "interrupted"
            job["log"].append({"t": _now(), "msg": "server restarted; resume to continue (finished runs are reused)"})
            _save(job)
            out.append(job["job_id"])
    return out


def _launch(job: dict) -> None:
    j = ShrinkJob(job)
    with _lock:
        _active[job["job_id"]] = j
    threading.Thread(target=j.run, name=f"shrink-{job['job_id']}", daemon=True).start()


class ShrinkJob:
    """One shrinking job: a thread that owns its job record."""

    def __init__(self, job: dict) -> None:
        self.job = job
        self.cancelled = threading.Event()
        self.source = runner.load(job["source_run_id"])
        self.kind = job.get("robot_kind") or robots.kind_of(self.source)
        last = job["steps"][-1]
        self.start_spec = robots.parse_spec(self.kind, last["spec"])
        self.problem = ArmProblem() if self.kind == "so101" else TerrainProblem(ts.parse(self.source["spec"]))

    def log(self, msg: str) -> None:
        self.job["log"].append({"t": _now(), "msg": msg})
        _save(self.job)

    # Runner: a batch of specs -> one Antioch run each, waited on.
    def evaluate_batch(self, specs: list[SceneSpec]) -> list[Outcome]:
        job = self.job
        parent = job["steps"][-1]["run_id"] or job["source_run_id"]
        round_no = len(job["steps"])
        entries = []
        for spec in specs:
            key = self.problem.key(spec)
            change = self.problem.labels.get(key, "simplified")
            cand = spec.model_dump(mode="json")
            cand["name"] = (self.source["spec"].get("name") or "scene")[:60] + " · simplified"
            cand["description"] = f"Simplification round {round_no} of run {job['source_run_id']}: {change}"
            entry = {"run_id": None, "change": change, "round": round_no, "complexity": self.problem.complexity(spec), "status": "submitting", "mode": None}
            job["candidates"].append(entry)
            entries.append(entry)
            try:
                rec = runner.create(cand, prompt=self.source.get("prompt"), parent_run_id=parent, generation=None,
                                    controller=job["controller"], policy_id=job["policy_id"], robot=self.kind)
                # create() returns the record its run thread keeps saving, so the tag persists with it.
                with runner._lock:
                    rec["shrink_of"] = {"job_id": job["job_id"], "source_run_id": job["source_run_id"], "round": round_no, "change": change}
                    runner.save(rec)
                entry.update(run_id=rec["run_id"], status="queued")
            except Exception as exc:  # noqa: BLE001 - one bad submission is an error outcome, not a dead job
                entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
        _save(job)

        outcomes: list[Outcome | None] = [None] * len(specs)
        for i, e in enumerate(entries):
            if e["run_id"] is None:
                outcomes[i] = Outcome(False, None, {"error": e.get("error", "not submitted")})
        while any(o is None for o in outcomes):
            if self.cancelled.is_set():
                for i, e in enumerate(entries):
                    if outcomes[i] is None:  # the run keeps going on Antioch and stays in the history
                        e["status"] = "abandoned"
                        outcomes[i] = Outcome(False, None, {"run_id": e["run_id"], "error": "job cancelled before this run finished"})
                break
            time.sleep(POLL_S)
            changed = False
            for i, e in enumerate(entries):
                if outcomes[i] is not None:
                    continue
                rec = runner.load(e["run_id"])
                status = rec.get("status")
                if status in ("completed", "error"):
                    o = to_outcome(rec, job["target_mode"])
                    outcomes[i] = o
                    e.update(mode=o.details.get("mode"), robustness=o.robustness,
                             status="error" if "error" in o.details else ("still fails" if o.failed else
                                                                          ("fails differently" if o.details.get("mode") else "passed")))
                    changed = True
                elif status != e["status"]:
                    e["status"] = status
                    changed = True
            if changed:
                _save(job)
        return outcomes  # type: ignore[return-value]

    def on_event(self, kind: str, data: dict) -> None:
        job = self.job
        if kind == "evaluated":
            job["evaluations"] = self.tester.evaluations + self.spent_before
            job["errors"] = self.tester.errors + self.errors_before
        elif kind == "accepted":
            step: ShrinkStep = data["step"]
            change = self.problem.labels.get(self.problem.key(step.spec))
            job["steps"].append(_step(step.spec, step.outcome, change, len(job["steps"]), step.complexity))
            job["log"].append({"t": _now(), "msg": f"still fails after: {change} (complexity {step.complexity:.2f})"})
        _save(job)

    def run(self) -> None:
        job = self.job
        try:
            self.spent_before, self.errors_before = job["evaluations"], job["errors"]
            self.tester = Tester(
                self.problem, self.evaluate_batch, confirm=job["settings"]["confirm"], chunk=job["settings"]["chunk"],
                max_evaluations=max(0, job["settings"]["budget"] - job["evaluations"]),
                should_stop=self.cancelled.is_set, on_event=self.on_event, log=lambda _: None,
            )
            reused = seed_cache(self.tester, self.source, job["target_mode"])
            job["reused_available"] = reused
            last = job["steps"][-1]
            features = f"{last['features']} features, " if "features" in last else ""
            self.log(f"{'resuming' if len(job['steps']) > 1 or job['candidates'] else 'started'}: "
                     f"complexity {last['complexity']:.2f}, {features}"
                     f"failure mode {job['source_mode']}{' (must match)' if job['target_mode'] else ''}; "
                     f"{reused} earlier runs with this robot can be reused")
            origin = Outcome(True, last.get("robustness"), {"run_id": last["run_id"], "mode": last.get("mode")})
            self.tester.shrink(self.start_spec, origin)
            reason = self.tester.stop_reason
            job["status"] = {"exhausted": "done", "budget": "budget_exhausted", "cancelled": "cancelled"}.get(reason, "done")
            job["stop_reason"] = reason
            final = job["steps"][-1]
            features = f", {final['features']} features" if "features" in final else ""
            self.log({"done": f"simplest failing scene found: complexity {final['complexity']:.2f}{features}",
                      "budget_exhausted": f"run budget spent; simplest so far: complexity {final['complexity']:.2f}",
                      "cancelled": "cancelled"}[job["status"]])
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            job.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
            self.log(f"error: {job['error']}")
        finally:
            with _lock:
                _active.pop(job["job_id"], None)
