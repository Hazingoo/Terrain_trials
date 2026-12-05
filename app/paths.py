"""Project paths, and the shared spec module (scenarios/terrain_spec.py) imported for local use."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "scenarios"
RUNS = ROOT / "runs"
STATIC = Path(__file__).resolve().parent / "static"

if str(SCENARIOS) not in sys.path:
    sys.path.insert(0, str(SCENARIOS))

import terrain_spec as ts  # noqa: E402

__all__ = ["ROOT", "SCENARIOS", "RUNS", "STATIC", "ts"]
