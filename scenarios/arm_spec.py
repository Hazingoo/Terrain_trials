"""SO-101 pick-and-place task spec (the arm counterpart of terrain_spec.py).

Robot frame: the arm's base is at the origin on the table top, x points forward (away from the
robot), y to its left, z up, metres and degrees. In the simulator the asset faces world -y, so
``to_world(x, y) = (y, -x)``.

The task: pick the cube up from (cube.x_m, cube.y_m) and set it down on the target, optionally on a
raised platform. Success is judged from the cube's own pose after release, not the gripper's.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "arm/1.0"
REACH_MIN, REACH_MAX = 0.12, 0.31   # metres from the base where a top-down grasp is solvable with margin
MAX_BEARING_DEG = 70.0


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Table(_M):
    friction: float = Field(0.6, ge=0.05, le=1.5, description="Table top friction coefficient")


class Cube(_M):
    size_m: float = Field(0.025, ge=0.015, le=0.04, description="Edge length; the gripper opens to about 5.5 cm")
    mass_kg: float = Field(0.03, ge=0.005, le=0.3)
    friction: float = Field(0.8, ge=0.05, le=1.5, description="Friction coefficient of the cube's surface")
    x_m: float = Field(0.22, description="Start position, forward of the base")
    y_m: float = Field(0.0, description="Start position, left of the base")
    yaw_deg: float = Field(0.0, ge=-45, le=45)


class Target(_M):
    x_m: float = Field(0.2, description="Where the cube should end up, forward of the base")
    y_m: float = Field(0.12)
    tolerance_m: float = Field(0.03, ge=0.005, le=0.08, description="Allowed distance between cube centre and target (xy)")
    platform_height_m: float = Field(0.0, ge=0.0, le=0.06, description="Height of a block to place onto (0 = table)")


class ArmTaskSpec(_M):
    schema_version: Literal["arm/1.0"] = SCHEMA_VERSION
    robot: Literal["so101"] = "so101"
    name: str = Field("pick and place", max_length=120)
    description: str = Field("", max_length=1000)
    table: Table = Table()
    cube: Cube = Cube()
    target: Target = Target()
    duration_s: float = Field(30.0, ge=10.0, le=60.0)

    @model_validator(mode="after")
    def _reachable(self):
        for what, x, y in (("cube", self.cube.x_m, self.cube.y_m), ("target", self.target.x_m, self.target.y_m)):
            r = math.hypot(x, y)
            bearing = math.degrees(math.atan2(y, x))
            if not (REACH_MIN <= r <= REACH_MAX):
                raise ValueError(f"{what} is {r:.3f} m from the base; the SO-101 reaches {REACH_MIN}-{REACH_MAX} m for a top-down grasp")
            if abs(bearing) > MAX_BEARING_DEG:
                raise ValueError(f"{what} is {bearing:.0f} deg off the arm's forward axis; keep it within ±{MAX_BEARING_DEG:.0f} deg")
        try:  # a top-down grasp must be solvable at the grasp height (the scenario lowers carry heights to fit)
            import so101_kin as kin
        except ImportError:
            kin = None
        if kin is not None:
            w = self.cube.size_m
            for what, x, y, base in (("cube", self.cube.x_m, self.cube.y_m, 0.0),
                                     ("target", self.target.x_m, self.target.y_m, self.target.platform_height_m)):
                wx, wy = to_world(x, y)
                _, err, ok = kin.ik([wx, wy, base + kin.site_height(w, w)], yaw=math.radians(self.cube.yaw_deg), offset=kin.grasp_offset(w))
                if not ok:
                    raise ValueError(f"the gripper cannot reach straight down to the {what} at ({x:.3f}, {y:.3f}) m (IK error {err * 1000:.0f} mm)")
        d = math.hypot(self.cube.x_m - self.target.x_m, self.cube.y_m - self.target.y_m)
        if d < max(0.05, 2 * self.cube.size_m):
            raise ValueError(f"target is only {d:.3f} m from the cube's start; move it at least 5 cm away")
        return self


PRESETS: dict[str, dict] = {
    "standard": {"name": "standard cube", "description": "A 2.5 cm, 30 g cube moved 12 cm to the left on a dry table."},
    "heavy": {"name": "heavy cube", "description": "A dense 3 cm, 150 g cube.",
              "cube": {"size_m": 0.03, "mass_kg": 0.15}},
    "slippery": {"name": "slippery cube", "description": "A glossy, low-friction cube (mu 0.15).",
                 "cube": {"friction": 0.15}},
    "small": {"name": "small cube", "description": "A 1.8 cm cube, close to the jaws' smallest reliable grasp.",
              "cube": {"size_m": 0.018, "mass_kg": 0.012}},
    "shelf": {"name": "onto a block", "description": "Place the cube on top of a 4 cm block.",
              "target": {"x_m": 0.2, "y_m": 0.12, "platform_height_m": 0.04, "tolerance_m": 0.025}},
    "far": {"name": "far reach", "description": "Pick from near the edge of the arm's reach.",
            "cube": {"x_m": 0.29, "y_m": -0.05}, "target": {"x_m": 0.18, "y_m": 0.1}},
}


def parse(data: dict | str | ArmTaskSpec) -> ArmTaskSpec:
    if isinstance(data, ArmTaskSpec):
        return data
    if isinstance(data, str):
        data = json.loads(data)
    return ArmTaskSpec.model_validate(data)


def preset(name: str) -> ArmTaskSpec:
    return parse(PRESETS[name])


def canonical_json(spec: ArmTaskSpec) -> str:
    return json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def preset_json(name: str) -> str:
    return canonical_json(preset(name))


def spec_hash(spec: ArmTaskSpec) -> str:
    return hashlib.sha256(canonical_json(spec).encode()).hexdigest()[:12]


def to_world(x: float, y: float) -> tuple[float, float]:
    """Robot frame (x forward, y left) -> simulator world (the asset faces world -y)."""
    return y, -x


def from_world(wx: float, wy: float) -> tuple[float, float]:
    return -wy, wx


def derive(spec: ArmTaskSpec) -> dict:
    c, t = spec.cube, spec.target
    return {"spec_hash": spec_hash(spec), "robot": "so101",
            "transport_distance_m": round(math.hypot(c.x_m - t.x_m, c.y_m - t.y_m), 4),
            "cube_reach_m": round(math.hypot(c.x_m, c.y_m), 4), "target_reach_m": round(math.hypot(t.x_m, t.y_m), 4),
            "cube_weight_n": round(c.mass_kg * 9.81, 4)}
