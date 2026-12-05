"""The two robots the app can test, and what differs between them.

go2    Unitree Go2 quadruped, terrain courses (scenarios/terrain_spec.py), terrain_trial_physx.
so101  SO-101 arm, tabletop pick-and-place (scenarios/arm_spec.py), arm_trial_physx.

A run record carries ``robot_kind``; records from before the arm existed have none and are Go2 runs.
"""

from __future__ import annotations

from app.paths import ts  # puts scenarios/ on sys.path

import arm_controller as actl  # noqa: E402
import arm_spec as asp  # noqa: E402
import controller as ctl  # noqa: E402

ROBOTS = {
    "go2": {"id": "go2", "name": "Unitree Go2", "task": "terrain course", "scenario": "terrain_trial_physx",
            "spec": ts, "controller": ctl, "policy": "Isaac Sim Go2FlatTerrainPolicy (or an uploaded policy)"},
    "so101": {"id": "so101", "name": "SO-101 arm", "task": "tabletop pick and place", "scenario": "arm_trial_physx",
              "spec": asp, "controller": actl, "policy": "scripted pick-and-place (IK), no learned policy"},
}


def kind_of(record_or_spec: dict | None) -> str:
    r = record_or_spec or {}
    if r.get("robot_kind") in ROBOTS:
        return r["robot_kind"]
    spec = r.get("spec") if "spec" in r else r
    return "so101" if isinstance(spec, dict) and spec.get("robot") == "so101" else "go2"


def get(kind: str | None) -> dict:
    if (kind or "go2") not in ROBOTS:
        raise ValueError(f"unknown robot {kind!r}; choose one of {list(ROBOTS)}")
    return ROBOTS[kind or "go2"]


def parse_spec(kind: str, data):
    return get(kind)["spec"].parse(data)


def derive(kind: str, spec) -> dict:
    d = get(kind)["spec"].derive(spec)
    return d


def parse_controller(kind: str, data):
    return get(kind)["controller"].parse(data or {})


def controller_is_default(kind: str, cfg) -> bool:
    return cfg.is_identity() if kind == "go2" else cfg.is_default()


def controller_label(kind: str, cfg: dict | None) -> str:
    if kind == "so101":
        return actl.label(cfg)
    from app.alloy import controller_label as go2_label
    return go2_label(cfg)


def canonical_json(kind: str, spec) -> str:
    return get(kind)["spec"].canonical_json(spec)


def presets(kind: str) -> dict:
    mod = get(kind)["spec"]
    return {name: mod.preset(name).model_dump(mode="json") for name in mod.PRESETS}


def schema(kind: str) -> dict:
    return (ts.EnvironmentSpec if kind == "go2" else asp.ArmTaskSpec).model_json_schema()


def controller_schema(kind: str) -> dict:
    return (ctl.ControllerConfig if kind == "go2" else actl.ArmControllerConfig).model_json_schema()
