"""Scene simplification (app/shrink.py) against a fake simulator: no Antioch involved."""

import json
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import shrink
from app.paths import ts
from app.simprop import Outcome, Tester
import arm_spec as asp

BUSY = {
    "name": "busy course",
    "ground": {"friction": 0.8},
    "features": [
        {"kind": "friction_patch", "start_x": 1.0, "length_m": 1.5, "width_m": 2.5, "friction": 0.1, "label": "ice"},
        {"kind": "ramp", "start_x": 2.8, "angle_deg": 18, "length_m": 1.0, "top_length_m": 0.5, "descend": False},
        {"kind": "stairs", "start_x": 6.0, "step_count": 3, "step_height_m": 0.12, "step_depth_m": 0.3, "top_length_m": 0.6},
        {"kind": "rough", "start_x": 9.5, "length_m": 1.5, "max_height_m": 0.06, "cell_size_m": 0.3},
    ],
    "command": {"vx": 1.0, "vy": 0.2},
    "duration_s": 30,
}


def tall_steps(spec) -> bool:
    return any(isinstance(f, ts.Stairs) and f.step_height_m >= 0.10 for f in spec.features)


def fake_runner(specs):
    return [Outcome(tall_steps(s), None, {"mode": "fell" if tall_steps(s) else None}) for s in specs]


def shrink_busy(**kw):
    spec = ts.parse(BUSY)
    problem = shrink.TerrainProblem(spec)
    tester = Tester(problem, kw.pop("runner", fake_runner), chunk=2, log=lambda _: None, **kw)
    return problem, tester, tester.shrink(spec, Outcome(True))


def test_busy_course_shrinks_to_one_short_flight_of_tall_steps():
    _, tester, steps = shrink_busy()
    final = steps[-1].spec
    assert tester.stop_reason == "exhausted"
    assert [f.kind for f in final.features] == ["stairs"]
    (stairs,) = final.features
    assert stairs.step_count == 1 and stairs.step_height_m >= 0.10
    assert final.ground.friction == 1.0 and final.command.vy == 0.0
    assert final.command.vx == 1.0 and final.duration_s == 30 and final.success == ts.parse(BUSY).success  # never touched


def test_steps_strictly_simplify_and_every_candidate_is_buildable():
    problem, _, steps = shrink_busy()
    cs = [s.complexity for s in steps]
    assert all(a > b for a, b in zip(cs, cs[1:]))
    for s in steps:
        for label, d in shrink.moves(s.spec):
            try:
                ts.parse(d)
            except ValueError:
                continue  # invalid moves are dropped, never run
            assert label
    assert all(problem.labels.get(shrink.spec_key(s.spec)) for s in steps[1:])


def test_flat_ground_is_zero_complexity():
    assert shrink.complexity(ts.parse({})) == 0.0


def test_budget_is_respected():
    _, tester, steps = shrink_busy(max_evaluations=3)
    assert tester.evaluations <= 3 and tester.stop_reason == "budget"
    assert all(tall_steps(s.spec) for s in steps)


def test_goal_must_stay_reachable():
    short = ts.parse(BUSY | {"duration_s": 30})
    problem = shrink.TerrainProblem(short)
    too_short = ts.parse({"features": [BUSY["features"][2]], "duration_s": 3})
    assert not problem.is_valid(too_short)


def record(verdict, *, fell=False, settled=True, upright=True, goal=True, status="completed", spec=None, run_id="r1"):
    return {"run_id": run_id, "status": status, "verdict": verdict, "spec": spec or BUSY, "policy": {"id": "builtin"}, "controller": None,
            "results": {"fell": fell, "goal_x_m": 5.0, "max_x_m": 3.0, "progress_x_m": 3.0},
            "checks": [{"criterion": "settled upright", "passed": settled}, {"criterion": "did not fall", "passed": not fell},
                       {"criterion": "stayed upright", "passed": upright}, {"criterion": "reached the goal", "passed": goal}]}


@pytest.mark.parametrize("rec,mode", [
    (record("passed"), None),
    (record("failed", fell=True, upright=False, goal=False), "fell"),
    (record("failed", settled=False, goal=False), "unsettled"),
    (record("failed", upright=False, goal=False), "tilt"),
    (record("failed", goal=False), "stalled"),
])
def test_failure_modes(rec, mode):
    assert shrink.failure_mode(rec) == mode


def test_same_mode_only_counts_matching_failures():
    stalled = record("failed", goal=False)
    assert shrink.to_outcome(stalled, "stalled").failed
    assert not shrink.to_outcome(stalled, "fell").failed
    assert shrink.to_outcome(stalled, None).failed
    assert shrink.to_outcome(stalled, None).robustness == -2.0
    err = shrink.to_outcome(record(None, status="error"), None)
    assert not err.failed and "error" in err.details


def test_earlier_runs_seed_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(shrink, "RUNS", tmp_path)
    done = dict(BUSY, features=BUSY["features"][2:3], name="renamed")  # the name is not part of the identity
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "run.json").write_text(json.dumps(record("failed", fell=True, spec=done, run_id="r2")))
    (tmp_path / "r3").mkdir()  # another policy: not reusable
    (tmp_path / "r3" / "run.json").write_text(json.dumps(record("passed", run_id="r3") | {"policy": {"id": "abc"}}))
    calls = []

    def counting(specs):
        calls.extend(specs)
        return fake_runner(specs)

    tester = Tester(shrink.TerrainProblem(ts.parse(BUSY)), counting, log=lambda _: None)
    assert shrink.seed_cache(tester, record("failed", fell=True, run_id="src"), "fell") == 1
    key = shrink.spec_key(ts.parse(done))
    assert tester.cache[key].failed and tester.cache[key].details["run_id"] == "r2"
    tester.evaluate([ts.parse(done)])
    assert calls == []


class FakeRunner:
    """Stands in for app.runner: create() 'simulates' instantly with the tall-steps rule."""

    def __init__(self, root):
        self.root, self._lock, self.n = root, threading.Lock(), 0

    def save(self, rec):
        d = self.root / rec["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(rec))

    def load(self, run_id):
        return json.loads((self.root / run_id / "run.json").read_text())

    def create(self, spec, *, controller=None, policy_id=None, robot="go2", **_):
        self.n += 1
        s = ts.parse(spec)
        fails = tall_steps(s)
        rec = record("failed" if fails else "passed", fell=fails, upright=not fails, goal=not fails, spec=s.model_dump(mode="json"),
                     run_id=f"rc{self.n}") | {"robot_kind": robot}
        self.save(rec)
        return rec


def test_job_end_to_end_with_budget_and_resume(tmp_path, monkeypatch):
    fake = FakeRunner(tmp_path)
    monkeypatch.setattr(shrink, "runner", fake)
    monkeypatch.setattr(shrink, "RUNS", tmp_path)
    monkeypatch.setattr(shrink, "SHRINKS", tmp_path / "shrinks")
    monkeypatch.setattr(shrink, "POLL_S", 0.0)
    fake.save(record("failed", fell=True, upright=False, goal=False, run_id="src"))

    def wait(job_id):
        for _ in range(500):
            if not shrink.is_running(job_id):
                return shrink.load(job_id)
            time.sleep(0.01)
        raise AssertionError("job did not finish")

    job = wait(shrink.start("src", budget=4)["job_id"])
    assert job["status"] == "budget_exhausted" and job["evaluations"] == 4 == fake.n
    assert job["steps"][0]["run_id"] == "src" and len(job["steps"]) >= 2
    assert all(c["run_id"] and "shrink_of" in fake.load(c["run_id"]) for c in job["candidates"])

    job["settings"]["budget"] = 100
    shrink._save(job)
    job = wait(shrink.resume(job["job_id"])["job_id"])
    assert job["status"] == "done"
    final = ts.parse(job["steps"][-1]["spec"])
    assert [f.kind for f in final.features] == ["stairs"] and final.features[0].step_count == 1
    passed = next(c["run_id"] for c in job["candidates"] if c["status"] == "passed")
    with pytest.raises(ValueError, match="failed run"):
        shrink.start(passed)


ARM_SCENE = {
    "table": {"friction": 0.9},
    "cube": {"mass_kg": 0.15, "size_m": 0.028, "friction": 0.2, "x_m": 0.24, "y_m": -0.02, "yaw_deg": 10},
    "target": {"x_m": 0.18, "y_m": 0.10, "platform_height_m": 0.02, "tolerance_m": 0.02},
    "duration_s": 40,
}


def arm_record(run_id, spec, mode, *, controller=None, policy_id="scripted"):
    return {"run_id": run_id, "robot_kind": "so101", "status": "completed", "verdict": "failed" if mode else "passed",
            "spec": spec.model_dump(mode="json"), "policy": {"id": policy_id}, "controller": controller,
            "results": {"failure_kind": mode, "final_target_dist_m": 0.1 if mode else 0.01,
                        "tolerance_m": spec.target.tolerance_m}}


def test_arm_moves_reduce_complexity_and_preserve_placement_criteria():
    problem = shrink.ArmProblem()
    spec = asp.parse(ARM_SCENE)
    candidates = list(problem.shrink(spec))
    assert problem.complexity(asp.preset("standard")) == 0
    assert len(candidates) == 8
    for cand in candidates:
        assert problem.complexity(cand) < problem.complexity(spec)
        assert cand.duration_s == spec.duration_s
        assert cand.target.tolerance_m == spec.target.tolerance_m
        assert problem.labels[problem.key(cand)]

    close = asp.parse({"cube": {"x_m": 0.17}, "target": {"x_m": 0.22, "y_m": 0.03}})
    invalid = next(data for label, data in shrink.arm_moves(close) if label.startswith("cube position"))
    with pytest.raises(ValueError, match="away"):
        asp.parse(invalid)
    assert all(c.cube == close.cube for c in problem.shrink(close))


@pytest.mark.parametrize("mode", ["unreachable", "missed_grasp", "dropped", "timeout",
                                 "tipped_over", "off_target", "not_resting"])
def test_arm_outcomes_use_scenario_failure_kind(mode):
    rec = arm_record("arm", asp.parse(ARM_SCENE), mode)
    outcome = shrink.to_outcome(rec, mode)
    assert outcome.failed and outcome.details["mode"] == mode
    assert outcome.robustness == -0.08
    assert not shrink.to_outcome(rec, "fell").failed
    assert shrink.to_outcome(rec, None).failed


def test_arm_cache_only_reuses_matching_robot_policy_and_controller(tmp_path, monkeypatch):
    monkeypatch.setattr(shrink, "RUNS", tmp_path)
    fake = FakeRunner(tmp_path)
    spec = asp.parse(ARM_SCENE)
    controller = {"squeeze_deg": 18}
    source = arm_record("arm", spec, "dropped", controller=controller)
    renamed = asp.parse(spec.model_dump() | {"name": "renamed"})
    fake.save(arm_record("same", renamed, "dropped", controller=controller))
    fake.save(arm_record("other-controller", renamed, None))
    fake.save(arm_record("other-policy", renamed, None, controller=controller, policy_id="other"))
    fake.save(record("failed", run_id="go2"))
    problem = shrink.ArmProblem()
    tester = Tester(problem, None, log=lambda _: None)
    assert shrink.seed_cache(tester, source, "dropped") == 1
    assert tester.cache[problem.key(spec)].details["run_id"] == "same"
    assert tester.evaluate([spec])[0].failed


def test_arm_job_preserves_controller_and_failure_mode_through_resume(tmp_path, monkeypatch):
    spec = asp.parse(ARM_SCENE)
    controller = {"squeeze_deg": 18}
    release = threading.Event()

    class ArmRunner(FakeRunner):
        def create(self, spec, *, controller, policy_id, robot, **_):
            assert release.wait(timeout=5)
            assert robot == "so101" and policy_id == "scripted"
            assert controller == {"squeeze_deg": 18}
            s = asp.parse(spec)
            assert s.duration_s == 40 and s.target.tolerance_m == 0.02
            self.n += 1
            mode = "dropped" if s.cube.mass_kg >= 0.1 else "missed_grasp"
            rec = arm_record(f"arm{self.n}", s, mode, controller=controller)
            self.save(rec)
            return rec

    fake = ArmRunner(tmp_path)
    monkeypatch.setattr(shrink, "runner", fake)
    monkeypatch.setattr(shrink, "RUNS", tmp_path)
    monkeypatch.setattr(shrink, "SHRINKS", tmp_path / "shrinks")
    monkeypatch.setattr(shrink, "POLL_S", 0)
    fake.save(arm_record("src", spec, "dropped", controller=controller))

    from app import shrink_api

    monkeypatch.setattr(shrink_api, "runner", fake)
    api = FastAPI()
    api.include_router(shrink_api.router)
    client = TestClient(api)

    def wait(job_id):
        for _ in range(500):
            if not shrink.is_running(job_id):
                return shrink.load(job_id)
            time.sleep(0.01)
        raise AssertionError("arm job did not finish")

    try:
        started = client.post("/api/runs/src/shrink", json={"budget": 3})
        assert started.status_code == 200 and started.json()["active"]
    finally:
        release.set()
    job = wait(started.json()["job_id"])
    assert job["status"] == "budget_exhausted" and job["evaluations"] == fake.n == 3
    assert job["robot_kind"] == "so101" and len(job["steps"]) > 1
    job["settings"]["budget"] = 100
    shrink._save(job)
    resumed = client.post(f"/api/shrinks/{job['job_id']}/resume")
    assert resumed.status_code == 200
    job = wait(resumed.json()["job_id"])
    assert job["status"] == "done"
    final = job["steps"][-1]
    assert final["spec"]["cube"]["mass_kg"] == spec.cube.mass_kg
    nominal = asp.preset("standard").model_dump()
    assert final["spec"]["cube"] == nominal["cube"] | {"mass_kg": spec.cube.mass_kg}
    assert final["spec"]["table"] == nominal["table"]
    assert final["spec"]["target"] == nominal["target"] | {"tolerance_m": spec.target.tolerance_m}
    assert all(step["mode"] == "dropped" for step in job["steps"])
    assert final["final_target_dist_m"] == 0.1 and final["tolerance_m"] == 0.02
    assert "features" not in final
    assert any(c["mode"] == "missed_grasp" and c["status"] == "fails differently" for c in job["candidates"])
    assert all(fake.load(c["run_id"])["shrink_of"]["job_id"] == job["job_id"] for c in job["candidates"])
    assert client.get(f"/api/runs/{final['run_id']}/shrinks").json()[0]["job_id"] == job["job_id"]
