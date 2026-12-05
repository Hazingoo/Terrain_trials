"""
simprop: property-based testing for simulations.

Copied from ``../simprop/simprop/__init__.py`` (simprop commit 4d785a7). It is copied rather than
added as a dependency because that project pins ``antioch-sim==0.5.748`` and terrain-trials needs
0.6. Additions here, all off by default so the original behaviour is unchanged:

- ``Tester(max_evaluations=N)``: stop shrinking once N specs have been run and keep the steps so far;
- ``Tester(chunk=k)``: first-fail shrinking: try the candidates cheapest first, k at a time, and take
  the first chunk that still fails instead of running every candidate (for slow, serial simulators);
- ``Tester(should_stop=fn)``: cooperative cancellation between runner calls;
- ``Tester(on_event=fn)``: progress callbacks (``evaluating``, ``evaluated``, ``accepted``);
- ``Tester.stop_reason``: why the last ``shrink`` ended (``exhausted``, ``budget``, ``cancelled``).

Find an environment where a property fails, then shrink it to the simplest
environment that still fails.

The framework knows nothing about USD, robots or cubes. The application supplies:

- a ``Problem``: how to generate environment specs, how "unusual" a spec is
  (``complexity``, roughly -log prior: 0 is perfectly normal), how to propose simpler
  specs (``shrink``) and which specs are legal (``is_valid``);
- a ``Runner``: any callable that evaluates a batch of specs and returns one
  ``Outcome`` each. A runner can be a local model, a pytest fixture, or an
  application-supplied adapter for an external simulator.

The framework owns the loop: sampling, batching, de-duplication and caching,
validity filtering, flake checking, and greedy shrinking toward lower complexity.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any


@dataclass(frozen=True)
class Outcome:
    """
    Result of one evaluation.

    ``robustness`` is the signed margin: > 0 passed with that much room, < 0
    failed by that much. It is optional, but it is what lets you see how close
    a passing run came to failing.
    """

    failed: bool
    robustness: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


type Runner[S] = Callable[[Sequence[S]], list[Outcome]]


class Problem[S]:
    """Application-side description of the environment space. Subclass it."""

    def generate(self, rng: random.Random) -> S:
        """Draw a spec to try. This is the search distribution; it may be broader than the prior."""
        raise NotImplementedError

    def complexity(self, spec: S) -> float:
        """How unusual ``spec`` is: 0 is nominal, larger is less likely. Additive over parts."""
        raise NotImplementedError

    def shrink(self, spec: S) -> Iterable[S]:
        """Propose simpler variants. The framework keeps only valid ones with lower complexity."""
        raise NotImplementedError

    def is_valid(self, spec: S) -> bool:
        """Preconditions (no overlaps, reachable, in bounds). Invalid specs are never run."""
        return True

    def key(self, spec: S) -> str:
        """Stable identity, used for caching and de-duplication."""
        return json.dumps(asdict(spec) if is_dataclass(spec) else spec, sort_keys=True, default=str)


def simplicity[S](problem: Problem[S], spec: S) -> float:
    """Complexity mapped to (0, 1]: 1 is nominal. Equivalent to a likelihood ratio against nominal."""
    return math.exp(-problem.complexity(spec))


@dataclass
class ShrinkStep[S]:
    complexity: float
    spec: S
    outcome: Outcome


@dataclass
class Report[S]:
    failures_found: int
    original: ShrinkStep[S] | None
    minimal: ShrinkStep[S] | None
    steps: list[ShrinkStep[S]]
    evaluations: int
    errors: int


class Tester[S]:
    """
    Search for failures, then shrink the most normal one.

    Shrinking is batch-greedy: each round evaluates every simpler candidate in
    one runner call and keeps the least complex one that still fails. This
    suits slow runners such as cloud simulation, where one batch of N runs
    costs about the same wall time as one run.
    """

    __test__ = False  # not a pytest test class, despite the name

    def __init__(
        self,
        problem: Problem[S],
        runner: Runner[S],
        *,
        batch_size: int = 64,
        confirm: int = 1,
        max_rounds: int = 50,
        seed: int = 0,
        log: Callable[[str], None] = print,
        max_evaluations: int | None = None,
        chunk: int | None = None,
        should_stop: Callable[[], bool] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.problem, self.runner = problem, runner
        self.batch_size, self.confirm, self.max_rounds = batch_size, confirm, max_rounds
        self.rng = random.Random(seed)
        self.log = log
        self.max_evaluations, self.chunk = max_evaluations, chunk
        self.should_stop = should_stop or (lambda: False)
        self.on_event = on_event or (lambda kind, data: None)
        self.cache: dict[str, Outcome] = {}
        self.evaluations = 0
        self.errors = 0
        self.stop_reason: str | None = None

    def remaining(self) -> int | None:
        """Runner evaluations left in the budget, or None when there is no budget."""
        return None if self.max_evaluations is None else max(0, self.max_evaluations - self.evaluations)

    # -- evaluation ---------------------------------------------------------

    def _call_runner(self, specs: list[S]) -> list[Outcome]:
        outcomes: list[Outcome] = []
        for start in range(0, len(specs), self.batch_size):
            chunk = specs[start : start + self.batch_size]
            result = self.runner(chunk)
            if len(result) != len(chunk):
                raise RuntimeError(f"runner returned {len(result)} outcomes for {len(chunk)} specs")
            outcomes.extend(result)
            self.evaluations += len(chunk)
        self.errors += sum(1 for o in outcomes if "error" in o.details)
        return outcomes

    def evaluate(self, specs: Sequence[S]) -> list[Outcome]:
        """Evaluate specs, reusing cached results and running each unique spec once."""
        pending: dict[str, S] = {}
        for spec in specs:
            k = self.problem.key(spec)
            if k not in self.cache:
                pending.setdefault(k, spec)
        if pending:
            keys, todo = list(pending), list(pending.values())
            self.on_event("evaluating", {"specs": todo})
            outcomes = self._call_runner(todo)
            if self.confirm > 1:
                outcomes = self._confirm(todo, outcomes)
            self.cache.update(zip(keys, outcomes))
            for spec, outcome in zip(todo, outcomes):
                self.on_event("evaluated", {"spec": spec, "outcome": outcome})
        return [self.cache[self.problem.key(s)] for s in specs]

    def _affordable(self, specs: list[S]) -> list[S]:
        """The prefix of ``specs`` the budget can pay for (cached specs are free)."""
        left = self.remaining()
        if left is None:
            return specs
        out: list[S] = []
        for spec in specs:
            if self.problem.key(spec) not in self.cache:
                if left == 0:
                    break
                left -= 1
            out.append(spec)
        return out

    def _confirm(self, specs: list[S], outcomes: list[Outcome]) -> list[Outcome]:
        """Re-run failures; a failure only counts if it fails every time (guards against flaky sims)."""
        failing = [i for i, o in enumerate(outcomes) if o.failed]
        for _ in range(self.confirm - 1):
            if not failing:
                break
            again = self._call_runner([specs[i] for i in failing])
            for i, o in zip(failing, again):
                if not o.failed:
                    outcomes[i] = Outcome(False, o.robustness, {**o.details, "flaky": True})
            failing = [i for i in failing if outcomes[i].failed]
        return outcomes

    # -- search -------------------------------------------------------------

    def search(self, n: int) -> list[tuple[S, Outcome]]:
        """Sample ``n`` valid specs, evaluate them, and return failures, most normal first."""
        specs: list[S] = []
        attempts = 0
        while len(specs) < n and attempts < 100 * n:
            attempts += 1
            spec = self.problem.generate(self.rng)
            if self.problem.is_valid(spec):
                specs.append(spec)
        outcomes = self.evaluate(specs)
        failures = [(s, o) for s, o in zip(specs, outcomes) if o.failed]
        failures.sort(key=lambda so: self.problem.complexity(so[0]))
        self.log(f"search: {len(failures)}/{len(specs)} sampled specs failed")
        return failures

    # -- shrink -------------------------------------------------------------

    def shrink(self, spec: S, outcome: Outcome) -> list[ShrinkStep[S]]:
        """Greedily lower complexity while the property keeps failing. Returns every accepted step."""
        current = ShrinkStep(self.problem.complexity(spec), spec, outcome)
        steps = [current]
        self.stop_reason = "exhausted"
        for round_no in range(1, self.max_rounds + 1):
            seen: set[str] = set()
            candidates: list[S] = []
            for cand in self.problem.shrink(current.spec):
                k = self.problem.key(cand)
                if k in seen or not self.problem.is_valid(cand):
                    continue
                if self.problem.complexity(cand) >= current.complexity - 1e-9:
                    continue
                seen.add(k)
                candidates.append(cand)
            if not candidates:
                break
            accepted = self._shrink_round(candidates)
            if accepted is None:
                break
            e, c, o = accepted
            current = ShrinkStep(e, c, o)
            steps.append(current)
            self.on_event("accepted", {"step": current, "round": round_no})
            self.log(f"shrink round {round_no}: {len(candidates)} candidates, complexity -> {e:.3f}")
        return steps

    def _shrink_round(self, candidates: list[S]) -> tuple[float, S, Outcome] | None:
        """One round: the least complex failing candidate, or None (and ``stop_reason`` says why)."""
        if self.chunk:
            candidates = sorted(candidates, key=self.problem.complexity)
            chunks = [candidates[i : i + self.chunk] for i in range(0, len(candidates), self.chunk)]
        else:
            chunks = [candidates]
        for chunk in chunks:
            if self.should_stop():
                self.stop_reason = "cancelled"
                return None
            affordable = self._affordable(chunk)
            if not affordable:
                self.stop_reason = "budget"
                return None
            outcomes = self.evaluate(affordable)
            failing = [(self.problem.complexity(c), c, o) for c, o in zip(affordable, outcomes) if o.failed]
            if failing:
                return min(failing, key=lambda t: t[0])
            if len(affordable) < len(chunk):
                self.stop_reason = "budget"
                return None
        if self.should_stop():
            self.stop_reason = "cancelled"
        return None

    def run(self, n_samples: int, restarts: int = 3) -> Report[S]:
        """
        Search, then shrink the ``restarts`` most normal failures and keep the best.

        Greedy shrinking stops at a local minimum: it can't make one part
        less normal to make another part much more normal. Shrinking from
        several starting failures is a cheap way to escape that.
        """

        failures = self.search(n_samples)
        if not failures:
            return Report(0, None, None, [], self.evaluations, self.errors)
        best: list[ShrinkStep[S]] | None = None
        for spec, outcome in failures[:restarts]:
            steps = self.shrink(spec, outcome)
            if best is None or steps[-1].complexity < best[-1].complexity:
                best = steps
        return Report(len(failures), best[0], best[-1], best, self.evaluations, self.errors)
