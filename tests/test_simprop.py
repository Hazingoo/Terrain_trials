"""The copied simprop framework (app/simprop.py): the original tests plus the terrain-trials additions.

The first three tests are copied from ../simprop/tests/test_simprop.py; the cube-sweep ones stay
there because they need that project's toy model.
"""

from dataclasses import dataclass

from app.simprop import Outcome, Problem, Tester


@dataclass(frozen=True)
class Ints:
    xs: tuple[int, ...]


class SumProblem(Problem[Ints]):
    """Property under test: sum(xs) < 100. Minimal counterexample: a single 100."""

    def generate(self, rng):
        return Ints(tuple(rng.randint(0, 60) for _ in range(rng.randint(0, 8))))

    def complexity(self, s):
        return len(s.xs) * 1000 + sum(abs(x) for x in s.xs)

    def shrink(self, s):
        for i in range(len(s.xs)):
            yield Ints(s.xs[:i] + s.xs[i + 1 :])
            for x in (0, s.xs[i] // 2, s.xs[i] - 1):
                yield Ints(s.xs[:i] + (x,) + s.xs[i + 1 :])
        if len(s.xs) >= 2:
            yield Ints((s.xs[0] + s.xs[1],) + s.xs[2:])  # merge keeps the sum


def sum_runner(specs):
    return [Outcome(sum(s.xs) >= 100, 99.5 - sum(s.xs)) for s in specs]


def quiet(**kw):
    return Tester(SumProblem(), kw.pop("runner", sum_runner), log=lambda _: None, **kw)


# -- copied from simprop -----------------------------------------------------


def test_shrinks_to_minimal_counterexample():
    report = quiet(seed=1).run(100)
    assert report.minimal is not None
    assert report.minimal.spec == Ints((100,))


def test_cache_runs_each_spec_once():
    calls = []

    def counting(specs):
        calls.extend(specs)
        return sum_runner(specs)

    tester = quiet(runner=counting)
    spec = Ints((50, 60))
    tester.evaluate([spec, spec])
    tester.evaluate([spec])
    assert calls == [spec]


def test_confirm_rejects_flaky_failures():
    flips = iter([True, False])
    tester = quiet(runner=lambda specs: [Outcome(next(flips)) for _ in specs], confirm=2)
    (out,) = tester.evaluate([Ints((1,))])
    assert not out.failed and out.details["flaky"]


# -- terrain-trials additions ------------------------------------------------

START = Ints((40, 30, 50, 20))


def test_first_fail_chunks_reach_the_same_minimum_with_fewer_runs():
    full = quiet()
    full_steps = full.shrink(START, sum_runner([START])[0])
    chunked = quiet(chunk=2)
    chunked_steps = chunked.shrink(START, sum_runner([START])[0])
    assert sum(chunked_steps[-1].spec.xs) >= 100
    assert len(chunked_steps[-1].spec.xs) == len(full_steps[-1].spec.xs)
    assert chunked.evaluations < full.evaluations
    assert chunked.stop_reason == "exhausted"


def test_budget_stops_cleanly_and_keeps_the_steps_so_far():
    tester = quiet(chunk=2, max_evaluations=5)
    steps = tester.shrink(START, sum_runner([START])[0])
    assert tester.evaluations <= 5
    assert tester.stop_reason == "budget"
    assert steps[0].spec == START
    assert all(sum(s.spec.xs) >= 100 for s in steps)
    assert [s.complexity for s in steps] == sorted((s.complexity for s in steps), reverse=True)


def test_cached_specs_cost_no_budget():
    tester = quiet(chunk=4, max_evaluations=0)
    first = sorted(SumProblem().shrink(START), key=SumProblem().complexity)
    for spec in first:  # pre-seeded results, as the app does from earlier runs
        tester.cache[tester.problem.key(spec)] = sum_runner([spec])[0]
    steps = tester.shrink(START, sum_runner([START])[0])
    assert tester.evaluations == 0
    assert len(steps) >= 2  # the first round was answered from the cache
    assert tester.stop_reason == "budget"


def test_should_stop_cancels_between_calls():
    calls = []

    def counting(specs):
        calls.append(len(specs))
        return sum_runner(specs)

    tester = quiet(runner=counting, chunk=1, should_stop=lambda: len(calls) >= 2)
    tester.shrink(START, sum_runner([START])[0])
    assert len(calls) == 2
    assert tester.stop_reason == "cancelled"


def test_events_report_every_run_and_step():
    events = []
    tester = quiet(chunk=3, on_event=lambda kind, data: events.append(kind))
    steps = tester.shrink(START, sum_runner([START])[0])
    assert events.count("evaluated") == tester.evaluations
    assert events.count("accepted") == len(steps) - 1
