"""Natural language -> validated EnvironmentSpec, with the OpenAI API.

The model writes JSON against the spec's JSON Schema; pydantic validates it and checks it is
buildable. Invalid answers go back to the model once or twice with the exact validation errors.
The model never writes code.
"""

from __future__ import annotations

import json
import os

from openai import OpenAI
from pydantic import ValidationError

from app.paths import ts
import arm_spec as asp  # scenarios/arm_spec.py

DEFAULT_MODEL = "gpt-4.1-mini"
MAX_REPAIRS = 2

SYSTEM = """You design physical test environments for a Unitree Go2 quadruped robot in Isaac Sim.

Robot: Unitree Go2, 15 kg, body ~0.3 m above the ground, legs ~0.2 m long. It walks with a pretrained
BLIND flat-terrain locomotion policy that tracks a body-frame velocity command (vx forward, vy left,
wz yaw rate). It cannot see terrain. It was trained on flat ground with friction ~1.0 and commands
within vx, vy, wz in [-1, 1].

Frame: the robot starts at x=0, y=0 facing +x. +y is the robot's LEFT. Units: metres, degrees, seconds.
Place features ahead of the robot (x > 0.7 m). The policy tracks only ~60% of the commanded speed:
the robot covers about 0.6 * vx * duration_s metres on flat ground.

Turn the user's description into ONE environment spec as JSON that follows the schema below exactly
(no extra keys). Guidance:
- Keep the user's intent and realistic magnitudes: ice friction 0.05-0.1, wet tile 0.25-0.4,
  polished floor 0.4-0.5, rubber 1.0-1.2; door threshold 0.02 m, curb 0.10-0.15 m, household stair
  riser 0.17 m with 0.28 m treads; wheelchair ramp 5 deg, steep driveway 12-15 deg; rubble 0.05-0.10 m.
- Use "friction_patch" for slippery/grippy regions, "ground.friction" only when the whole floor changes.
- Make ramps and stairs at least 3 m wide unless the user asks for a narrow one: the blind policy
  drifts sideways ~0.4 m per 4 m walked, so a narrow ramp tests drift instead of the slope.
- Use "rough" for uneven ground, gravel, cobbles, rubble or broken pavement.
- Use "box" for obstacles (static by default; dynamic=true for loose objects that can be kicked).
- Footprints along x (a later section must start after the earlier one ends; leave ~0.5 m gaps):
  ramp: start_x .. start_x + length_m + top_length_m + (length_m if descend);
  stairs: start_x .. start_x + step_count*step_depth_m + top_length_m + ((step_count-1)*step_depth_m if descend);
  rough / friction_patch: start_x .. start_x + length_m. Boxes and friction patches may sit on other sections.
- Lay a multi-part course out in order along +x without unintended overlaps, and choose duration_s
  so the robot can reach the end: duration_s ~= course length / (0.6 * vx) + 2 s.
- Default command is {"vx": 1.0, "vy": 0.0, "wz": 0.0}; use command_schedule for speed changes or turns.
- Leave success.goal_x_m null unless the user names a target distance.
- "name" is 2-6 words; "description" is one sentence restating the scenario.
If the request is not a physical environment for a walking robot, return {"error": "<short reason>"}.

JSON Schema:
{schema}"""

ARM_SYSTEM = """You design tabletop pick-and-place tests for an SO-101 robot arm in Isaac Sim.

Robot: SO-101, a small 5-DOF arm (about 30 cm reach) with a one-jaw gripper that opens to about 5.5 cm.
Its base sits on the table. A scripted controller picks a cube up with a top-down grasp and places it
on a target; the grasp is held by friction only.

Frame (robot frame): the base is at x=0, y=0 on the table top; +x is forward (away from the base), +y is
the robot's LEFT, z up. Units: metres, degrees, kilograms, seconds.
Constraints (the spec is rejected otherwise):
- The cube and the target must each be 0.12-0.31 m from the base and within ±70 degrees of +x.
- The target must be at least 5 cm from the cube's start.
- Cube edge 0.015-0.04 m, mass 0.005-0.3 kg, friction 0.05-1.5.
Guidance for realistic values: wooden block mu 0.5-0.6, rubber 1.0-1.2, plastic 0.35-0.45, glossy or
oily 0.1-0.2, ice 0.05; a 2.5 cm wooden cube weighs ~10 g, plastic ~15 g, aluminium ~40 g, steel ~120 g.
Use target.platform_height_m (up to 0.06) for "onto a block / shelf / box"; keep 0 for the table.
Use table.friction for the table surface (felt 0.8, wood 0.5, glass 0.2).
Keep tolerance_m at 0.03 unless the user asks for precision.
"name" is 2-6 words; "description" is one sentence restating the task.
If the request is not a tabletop manipulation task for a small arm, return {"error": "<short reason>"}.

JSON Schema:
{schema}"""

EDIT = """Current environment spec:
{spec}

Change it as the user asks and return the COMPLETE updated spec. Keep everything they did not
mention unchanged.

User request: {text}"""


class GenerationError(Exception):
    def __init__(self, message: str, attempts: list[dict] | None = None):
        super().__init__(message)
        self.attempts = attempts or []


def _client() -> OpenAI:
    if not os.environ.get("OPENAI_API_KEY"):
        raise GenerationError("OPENAI_API_KEY is not set (put it in terrain-trials/.env)")
    return OpenAI(timeout=60.0, max_retries=2)


def system_prompt(robot: str = "go2") -> str:
    if robot == "so101":
        return ARM_SYSTEM.replace("{schema}", json.dumps(asp.ArmTaskSpec.model_json_schema()))
    return SYSTEM.replace("{schema}", json.dumps(ts.EnvironmentSpec.model_json_schema()))


def _parse(raw: str, robot: str = "go2"):
    data = json.loads(raw)
    if isinstance(data, dict) and "error" in data and len(data) == 1:
        raise GenerationError(f"The model declined: {data['error']}")
    return asp.parse(data) if robot == "so101" else ts.parse(data)


def generate(text: str, current: dict | None = None, model: str | None = None, robot: str = "go2") -> dict:
    """Returns {"spec": <validated spec dict>, "attempts": [...], "model": ...}."""
    model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    text = text.strip()[:2000]
    if not text:
        raise GenerationError("Describe the environment first")
    user = EDIT.format(spec=json.dumps(current, indent=1), text=text) if current else f"User description: {text}"
    messages = [{"role": "system", "content": system_prompt(robot)}, {"role": "user", "content": user}]
    client = _client()
    attempts: list[dict] = []
    for attempt in range(MAX_REPAIRS + 1):
        resp = client.chat.completions.create(model=model, messages=messages, response_format={"type": "json_object"}, temperature=0.2)
        raw = resp.choices[0].message.content or ""
        try:
            spec = _parse(raw, robot)
            attempts.append({"ok": True, "raw": raw})
            notes = []
            if robot == "so101":
                return {"spec": spec.model_dump(mode="json"), "attempts": attempts, "model": model, "notes": notes}
            need = ts.fair_duration(spec)
            if need is not None and spec.duration_s < need:
                notes.append(f"duration_s raised from {spec.duration_s:g} to {need:g} s so the robot can reach the goal at its measured ~0.6 m/s per 1 m/s commanded")
                spec = ts.parse(spec.model_dump(mode="json") | {"duration_s": need})
            return {"spec": spec.model_dump(mode="json"), "attempts": attempts, "model": model, "notes": notes}
        except (ValidationError, ValueError) as exc:  # json errors are ValueErrors
            err = str(exc)[:1500]
            attempts.append({"ok": False, "raw": raw, "error": err})
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That spec is invalid:\n{err}\nReturn the corrected complete JSON only."}]
    raise GenerationError("The model could not produce a valid spec", attempts)
