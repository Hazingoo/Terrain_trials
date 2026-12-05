"""Environment specification: the JSON contract between the LLM, the web app and the simulator.

A spec is validated data, never code. The same module runs in two places:

* locally, where the web app validates what the LLM wrote and draws the 3D preview, and
* on the Antioch GPU machine, where ``scenarios/terrain_trial.py`` turns the same geometry into
  Isaac Sim colliders and measures the robot against the same terrain-height function.

Everything here is pure Python + pydantic (both present in the Antioch engine image), and the
geometry is deterministic (rough terrain uses ``random.Random(seed)``), so the preview, the
simulated world and the fall check agree box for box.

Frame: the robot starts at the origin facing +x; +y is to its left; z is up; units are metres,
degrees, seconds. Features are laid out ahead of the robot along +x.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"

# Go2 geometry and the pretrained flat-terrain policy's comfortable command range.
SPAWN_CLEAR_X = 0.7          # nothing may start closer than this ahead of the spawn point (m)
SPAWN_HALF = (0.6, 0.4)      # spawn footprint half-extents kept free of obstacles (m)
MAX_EXTENT_X = 16.0
MAX_EXTENT_Y = 5.0
MAX_ROUGH_CELLS = 600
POLICY_VX = (-1.0, 1.0)      # Isaac Lab Go2 velocity-command training range
POLICY_WZ = (-1.0, 1.0)
# Measured on the unchanged unitree_walk baseline (Antioch run a5fc23357b7340ea85270f43db7f0f2c):
# commanded 7.5 m at vx=1.0 over 8 s, walked a 4.45 m path -> the policy tracks ~60% of vx.
SPEED_TRACKING = 0.6
PATCH_THICKNESS = 0.004      # friction patches are 4 mm slabs on the ground
RAMP_THICKNESS = 0.2
# Every static block reaches this far below the floor. A thin box
# (a 4 mm friction patch, a 1 cm rubble block) is thinner than a foot's contact penetration, and the
# solver then pushes the foot out through the box's sides or bottom and traps it. Measured: the
# 4 mm slab stalled the Go2 at its edge at friction 1.0 exactly as at 0.05 (Antioch runs 97610e04, c979db80).
SINK = 0.3


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── Features ────────────────────────────────────────────────────────────────


class Ramp(_Model):
    """An inclined plane up from the ground, a flat top, then (optionally) a ramp back down."""

    kind: Literal["ramp"]
    start_x: float = Field(1.5, ge=SPAWN_CLEAR_X, le=12.0, description="where the incline leaves the ground (m ahead)")
    angle_deg: float = Field(10.0, ge=1.0, le=30.0, description="incline in degrees: wheelchair ramp 4-5, steep driveway 10-15, very steep 20+")
    length_m: float = Field(2.0, ge=0.4, le=5.0, description="horizontal run of the incline (m)")
    width_m: float = Field(2.0, ge=0.6, le=6.0, description="width across the path (m)")
    top_length_m: float = Field(1.5, ge=0.0, le=4.0, description="flat top after the incline (m)")
    descend: bool = Field(True, description="add a symmetric ramp back down after the top; false leaves a drop-off")
    center_y: float = Field(0.0, ge=-3.0, le=3.0)
    friction: float | None = Field(None, ge=0.01, le=2.0, description="surface friction; null = same as ground")


class Stairs(_Model):
    """A flight of steps up, a landing, then (optionally) the same steps back down."""

    kind: Literal["stairs"]
    start_x: float = Field(1.5, ge=SPAWN_CLEAR_X, le=12.0, description="first riser (m ahead)")
    step_count: int = Field(3, ge=1, le=12)
    step_height_m: float = Field(0.08, ge=0.01, le=0.25, description="riser height: threshold 0.02, curb 0.10-0.15, household stair 0.17")
    step_depth_m: float = Field(0.30, ge=0.15, le=0.8, description="tread depth (m)")
    width_m: float = Field(2.0, ge=0.6, le=6.0)
    top_length_m: float = Field(1.2, ge=0.2, le=4.0, description="landing length at the top (m)")
    descend: bool = Field(True, description="add the same steps back down after the landing; false leaves a drop-off")
    center_y: float = Field(0.0, ge=-3.0, le=3.0)
    friction: float | None = Field(None, ge=0.01, le=2.0)


class BoxObstacle(_Model):
    """A box on the ground: a static block (curb stone, beam, crate) or a loose dynamic object."""

    kind: Literal["box"]
    x: float = Field(ge=-2.0, le=14.0, description="centre x (m)")
    y: float = Field(0.0, ge=-4.0, le=4.0, description="centre y (m), + is the robot's left")
    size_x: float = Field(0.3, ge=0.02, le=4.0)
    size_y: float = Field(0.3, ge=0.02, le=4.0)
    size_z: float = Field(0.1, ge=0.01, le=1.5, description="height (m); the Go2's body is ~0.3 m off the ground")
    yaw_deg: float = Field(0.0, ge=-180.0, le=180.0)
    dynamic: bool = Field(False, description="true = loose rigid body that can be pushed or kicked")
    mass_kg: float = Field(2.0, ge=0.05, le=100.0, description="only used when dynamic")
    friction: float | None = Field(None, ge=0.01, le=2.0)


class FrictionPatch(_Model):
    """A region of different grip on the floor (ice, wet tile, oil, rubber mat). No height change."""

    kind: Literal["friction_patch"]
    start_x: float = Field(1.0, ge=0.0, le=14.0, description="near edge (m ahead); may include the start")
    length_m: float = Field(2.0, ge=0.2, le=10.0)
    width_m: float = Field(2.5, ge=0.3, le=8.0)
    center_y: float = Field(0.0, ge=-3.0, le=3.0)
    friction: float = Field(0.1, ge=0.01, le=2.0, description="ice 0.05-0.1, wet tile 0.25-0.4, dry concrete 0.8-1.0")
    label: str = Field("ice", max_length=24)


class RoughTerrain(_Model):
    """Uneven ground: a grid of blocks with random heights (rubble, cobbles, broken pavement)."""

    kind: Literal["rough"]
    start_x: float = Field(1.0, ge=SPAWN_CLEAR_X - 0.1, le=12.0)
    length_m: float = Field(3.0, ge=0.3, le=10.0)
    width_m: float = Field(2.0, ge=0.4, le=6.0)
    center_y: float = Field(0.0, ge=-3.0, le=3.0)
    max_height_m: float = Field(0.04, ge=0.005, le=0.15, description="tallest block: pebbles 0.01, cobbles 0.03, rubble 0.06-0.10")
    cell_size_m: float = Field(0.25, ge=0.08, le=0.6, description="block footprint (m)")
    seed: int = Field(0, ge=0, le=1_000_000)
    friction: float | None = Field(None, ge=0.01, le=2.0)


Feature = Annotated[Union[Ramp, Stairs, BoxObstacle, FrictionPatch, RoughTerrain], Field(discriminator="kind")]


# ── Spec ────────────────────────────────────────────────────────────────────


class Ground(_Model):
    friction: float = Field(1.0, ge=0.01, le=2.0, description="whole-floor friction; the policy was trained at 1.0")
    restitution: float = Field(0.0, ge=0.0, le=0.8)


class Command(_Model):
    """Body-frame velocity command fed to the pretrained policy (like a joystick)."""

    vx: float = Field(1.0, ge=-1.0, le=1.5, description="forward speed (m/s)")
    vy: float = Field(0.0, ge=-1.0, le=1.0, description="sideways speed (m/s), + is left")
    wz: float = Field(0.0, ge=-1.5, le=1.5, description="yaw rate (rad/s), + is counter-clockwise")


class CommandChange(Command):
    t_s: float = Field(ge=0.0, le=60.0, description="time after the walk starts when this command takes over")


class Success(_Model):
    goal_x_m: float | None = Field(None, ge=0.3, le=MAX_EXTENT_X, description="x the robot must reach; null = just past the last feature")
    max_tilt_deg: float = Field(45.0, ge=10.0, le=90.0, description="body tilt counted as a fall")
    min_clearance_m: float = Field(0.09, ge=0.05, le=0.3, description="base height above the terrain under the feet counted as a fall (the Go2 walks at ~0.17 m)")


class EnvironmentSpec(_Model):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    name: str = Field("flat ground", max_length=80)
    description: str = Field("", max_length=600)
    ground: Ground = Field(default_factory=Ground)
    features: list[Feature] = Field(default_factory=list, max_length=12)
    command: Command = Field(default_factory=Command)
    command_schedule: list[CommandChange] = Field(default_factory=list, max_length=6)
    duration_s: float = Field(10.0, ge=3.0, le=40.0, description="walking time after the 1.5 s settle")
    success: Success = Field(default_factory=Success)

    @model_validator(mode="after")
    def _buildable(self) -> "EnvironmentSpec":
        problems = check_buildable(self)
        if problems:
            raise ValueError("; ".join(problems))
        self.command_schedule = sorted(self.command_schedule, key=lambda c: c.t_s)
        return self


# ── Geometry ────────────────────────────────────────────────────────────────

FEATURE_COLORS = {
    "ramp": (0.85, 0.55, 0.25),
    "stairs": (0.55, 0.6, 0.7),
    "box": (0.75, 0.3, 0.3),
    "box_dynamic": (0.95, 0.75, 0.2),
    "friction_patch": (0.45, 0.75, 0.95),
    "rough": (0.5, 0.45, 0.4),
}


def _box(name, role, center, size, *, yaw=0.0, pitch=0.0, friction=None, dynamic=False, mass=0.0, color=(0.6, 0.6, 0.6)):
    if not dynamic and pitch == 0.0:  # a block standing on the floor: same top, bottom SINK m under the floor
        top = center[2] + size[2] / 2
        center = (center[0], center[1], (top - SINK) / 2)
        size = (size[0], size[1], top + SINK)
    return {
        "name": name, "role": role, "center": [round(c, 5) for c in center], "size": [round(s, 5) for s in size],
        "yaw_deg": round(yaw, 4), "pitch_deg": round(pitch, 4), "friction": friction,
        "dynamic": dynamic, "mass_kg": mass, "color": list(color),
    }


def _rough_heights(f: RoughTerrain) -> tuple[int, int, list[list[float]]]:
    nx = max(1, math.ceil(f.length_m / f.cell_size_m))
    ny = max(1, math.ceil(f.width_m / f.cell_size_m))
    rng = random.Random(f.seed)
    return nx, ny, [[rng.uniform(0.15, 1.0) * f.max_height_m for _ in range(ny)] for _ in range(nx)]


def feature_extent_x(f) -> tuple[float, float]:
    """Near and far x of a feature's footprint."""
    if isinstance(f, Ramp):
        far = f.start_x + f.length_m + f.top_length_m + (f.length_m if f.descend else 0.0)
        return f.start_x, far
    if isinstance(f, Stairs):
        up = f.step_count * f.step_depth_m
        down = (f.step_count - 1) * f.step_depth_m if f.descend else 0.0
        return f.start_x, f.start_x + up + f.top_length_m + down
    if isinstance(f, BoxObstacle):
        r = 0.5 * math.hypot(f.size_x, f.size_y)
        return f.x - r, f.x + r
    if isinstance(f, (FrictionPatch, RoughTerrain)):
        return f.start_x, f.start_x + f.length_m
    raise TypeError(f)


def primitives(spec: EnvironmentSpec) -> list[dict]:
    """Every collider as an oriented box: centre, full size, yaw then pitch (pitch > 0 tilts +x up)."""
    out: list[dict] = []
    for i, f in enumerate(spec.features):
        tag = f"f{i}_{f.kind}"
        if isinstance(f, Ramp):
            a = math.radians(f.angle_deg)
            H, t, L = f.length_m * math.tan(a), RAMP_THICKNESS, f.length_m
            s = L / math.cos(a)
            c = FEATURE_COLORS["ramp"]
            up_c = (f.start_x + L / 2 + (t / 2) * math.sin(a), f.center_y, H / 2 - (t / 2) * math.cos(a))
            out.append(_box(f"{tag}_up", "ramp", up_c, (s, f.width_m, t), pitch=f.angle_deg, friction=f.friction, color=c))
            x_top = f.start_x + L
            if f.top_length_m > 0:
                out.append(_box(f"{tag}_top", "ramp", (x_top + f.top_length_m / 2, f.center_y, H / 2), (f.top_length_m, f.width_m, H), friction=f.friction, color=c))
            if f.descend:
                x1 = x_top + f.top_length_m
                dn_c = (x1 + L / 2 - (t / 2) * math.sin(a), f.center_y, H / 2 - (t / 2) * math.cos(a))
                out.append(_box(f"{tag}_down", "ramp", dn_c, (s, f.width_m, t), pitch=-f.angle_deg, friction=f.friction, color=c))
        elif isinstance(f, Stairs):
            n, h, d = f.step_count, f.step_height_m, f.step_depth_m
            c = FEATURE_COLORS["stairs"]
            for k in range(n):
                z = (k + 1) * h
                out.append(_box(f"{tag}_up{k}", "stairs", (f.start_x + (k + 0.5) * d, f.center_y, z / 2), (d, f.width_m, z), friction=f.friction, color=c))
            x_land = f.start_x + n * d
            out.append(_box(f"{tag}_landing", "stairs", (x_land + f.top_length_m / 2, f.center_y, n * h / 2), (f.top_length_m, f.width_m, n * h), friction=f.friction, color=c))
            if f.descend:
                x_dn = x_land + f.top_length_m
                for k in range(n - 1):
                    z = (n - 1 - k) * h
                    out.append(_box(f"{tag}_down{k}", "stairs", (x_dn + (k + 0.5) * d, f.center_y, z / 2), (d, f.width_m, z), friction=f.friction, color=c))
        elif isinstance(f, BoxObstacle):
            c = FEATURE_COLORS["box_dynamic" if f.dynamic else "box"]
            out.append(_box(tag, "obstacle", (f.x, f.y, f.size_z / 2), (f.size_x, f.size_y, f.size_z), yaw=f.yaw_deg,
                            friction=f.friction, dynamic=f.dynamic, mass=f.mass_kg if f.dynamic else 0.0, color=c))
        elif isinstance(f, FrictionPatch):
            out.append(_box(tag, "friction_patch", (f.start_x + f.length_m / 2, f.center_y, PATCH_THICKNESS / 2),
                            (f.length_m, f.width_m, PATCH_THICKNESS), friction=f.friction, color=FEATURE_COLORS["friction_patch"]))
        elif isinstance(f, RoughTerrain):
            nx, ny, hs = _rough_heights(f)
            cx, cy = f.length_m / nx, f.width_m / ny
            for ix in range(nx):
                for iy in range(ny):
                    z = hs[ix][iy]
                    shade = 0.75 + 0.25 * (z / f.max_height_m)
                    col = tuple(min(1.0, v * shade) for v in FEATURE_COLORS["rough"])
                    out.append(_box(f"{tag}_{ix}_{iy}", "rough",
                                    (f.start_x + (ix + 0.5) * cx, f.center_y - f.width_m / 2 + (iy + 0.5) * cy, z / 2),
                                    (cx, cy, z), friction=f.friction, color=col))
    return out


def terrain_height(spec: EnvironmentSpec, x: float, y: float) -> float:
    """Height of the static terrain surface at (x, y). Dynamic boxes are ignored (they move)."""
    h = 0.0
    for f in spec.features:
        if isinstance(f, Ramp):
            if abs(y - f.center_y) > f.width_m / 2:
                continue
            a = math.tan(math.radians(f.angle_deg))
            H = f.length_m * a
            x_top = f.start_x + f.length_m
            x1 = x_top + f.top_length_m
            if f.start_x <= x < x_top:
                h = max(h, (x - f.start_x) * a)
            elif x_top <= x < x1:
                h = max(h, H)
            elif f.descend and x1 <= x < x1 + f.length_m:
                h = max(h, H - (x - x1) * a)
        elif isinstance(f, Stairs):
            if abs(y - f.center_y) > f.width_m / 2 or x < f.start_x:
                continue
            n, st, d = f.step_count, f.step_height_m, f.step_depth_m
            x_land = f.start_x + n * d
            if x < x_land:
                h = max(h, (int((x - f.start_x) // d) + 1) * st)
            elif x < x_land + f.top_length_m:
                h = max(h, n * st)
            elif f.descend and x < x_land + f.top_length_m + (n - 1) * d:
                k = int((x - x_land - f.top_length_m) // d)
                h = max(h, (n - 1 - k) * st)
        elif isinstance(f, BoxObstacle):
            if f.dynamic:
                continue
            c, s = math.cos(math.radians(f.yaw_deg)), math.sin(math.radians(f.yaw_deg))
            lx, ly = c * (x - f.x) + s * (y - f.y), -s * (x - f.x) + c * (y - f.y)
            if abs(lx) <= f.size_x / 2 and abs(ly) <= f.size_y / 2:
                h = max(h, f.size_z)
        elif isinstance(f, FrictionPatch):
            if f.start_x <= x <= f.start_x + f.length_m and abs(y - f.center_y) <= f.width_m / 2:
                h = max(h, PATCH_THICKNESS)
        elif isinstance(f, RoughTerrain):
            y0 = f.center_y - f.width_m / 2
            if f.start_x <= x < f.start_x + f.length_m and y0 <= y < y0 + f.width_m:
                nx, ny, hs = _rough_heights(f)
                ix = min(nx - 1, int((x - f.start_x) / (f.length_m / nx)))
                iy = min(ny - 1, int((y - y0) / (f.width_m / ny)))
                h = max(h, hs[ix][iy])
    return h


def surface_at(spec: EnvironmentSpec, x: float, y: float) -> dict:
    """The static surface at (x, y): which feature it belongs to, its friction and the robot-relevant part.

    The top-most surface wins (the same rule terrain_height uses), with friction patches beating the
    bare floor they sit on. Used for the environment telemetry and the failure analysis.
    """
    best = {"feature": None, "kind": "ground", "part": "floor", "friction": float(spec.ground.friction), "height_m": 0.0}
    best_h = -1.0
    for i, f in enumerate(spec.features):
        h, part = None, None
        if isinstance(f, Ramp) and abs(y - f.center_y) <= f.width_m / 2:
            a = math.tan(math.radians(f.angle_deg))
            x_top, x1 = f.start_x + f.length_m, f.start_x + f.length_m + f.top_length_m
            if f.start_x <= x < x_top:
                h, part = (x - f.start_x) * a, "incline"
            elif x_top <= x < x1:
                h, part = f.length_m * a, "top"
            elif f.descend and x1 <= x < x1 + f.length_m:
                h, part = f.length_m * a - (x - x1) * a, "decline"
        elif isinstance(f, Stairs) and abs(y - f.center_y) <= f.width_m / 2 and x >= f.start_x:
            x_land = f.start_x + f.step_count * f.step_depth_m
            if x < x_land:
                h, part = (int((x - f.start_x) // f.step_depth_m) + 1) * f.step_height_m, "steps up"
            elif x < x_land + f.top_length_m:
                h, part = f.step_count * f.step_height_m, "landing"
            elif f.descend and x < x_land + f.top_length_m + (f.step_count - 1) * f.step_depth_m:
                k = int((x - x_land - f.top_length_m) // f.step_depth_m)
                h, part = (f.step_count - 1 - k) * f.step_height_m, "steps down"
        elif isinstance(f, BoxObstacle) and not f.dynamic:
            c, s = math.cos(math.radians(f.yaw_deg)), math.sin(math.radians(f.yaw_deg))
            lx, ly = c * (x - f.x) + s * (y - f.y), -s * (x - f.x) + c * (y - f.y)
            if abs(lx) <= f.size_x / 2 and abs(ly) <= f.size_y / 2:
                h, part = f.size_z, "box top"
        elif isinstance(f, FrictionPatch):
            if f.start_x <= x <= f.start_x + f.length_m and abs(y - f.center_y) <= f.width_m / 2:
                h, part = PATCH_THICKNESS, f.label
        elif isinstance(f, RoughTerrain):
            y0 = f.center_y - f.width_m / 2
            if f.start_x <= x < f.start_x + f.length_m and y0 <= y < y0 + f.width_m:
                nx, ny, hs = _rough_heights(f)
                h = hs[min(nx - 1, int((x - f.start_x) / (f.length_m / nx)))][min(ny - 1, int((y - y0) / (f.width_m / ny)))]
                part = "blocks"
        if h is not None and h >= best_h:
            best_h = h
            mu = getattr(f, "friction", None)
            best = {"feature": i, "kind": f.kind, "part": part, "friction": float(mu if mu is not None else spec.ground.friction),
                    "height_m": round(float(h), 4)}
    return best


def course_end_x(spec: EnvironmentSpec) -> float:
    ends = [feature_extent_x(f)[1] for f in spec.features if not isinstance(f, BoxObstacle) or abs(f.y) < 1.5]
    return max(ends, default=0.0)


def reachable_x(spec: EnvironmentSpec) -> float:
    """Forward distance the Go2 should actually cover (commanded distance x measured tracking, ignores turning)."""
    segs = [(0.0, spec.command.vx)] + [(c.t_s, c.vx) for c in spec.command_schedule]
    total, ramp_s = 0.0, 1.0
    for k, (t0, vx) in enumerate(segs):
        t1 = segs[k + 1][0] if k + 1 < len(segs) else spec.duration_s
        t0, t1 = min(t0, spec.duration_s), min(t1, spec.duration_s)
        total += vx * max(0.0, t1 - t0)
    return SPEED_TRACKING * (total - 0.5 * ramp_s * spec.command.vx)


def goal_x(spec: EnvironmentSpec) -> float | None:
    """x the robot must reach to pass; None when the command does not ask for forward progress."""
    if spec.success.goal_x_m is not None:
        return spec.success.goal_x_m
    if spec.command.vx <= 0.05 or any(abs(c.wz) > 0.05 for c in [spec.command, *spec.command_schedule]):
        return None
    end = course_end_x(spec)
    if end <= 0.0:
        return round(0.5 * reachable_x(spec), 2)
    return round(end + 0.3, 2)


def check_buildable(spec: EnvironmentSpec) -> list[str]:
    """Hard errors (the spec is refused). Written for the LLM to read and fix."""
    problems = []
    rough_cells = 0
    for i, f in enumerate(spec.features):
        where = f"features[{i}] ({f.kind})"
        x0, x1 = feature_extent_x(f)
        if x1 > MAX_EXTENT_X:
            problems.append(f"{where} ends at x={x1:.2f} m; everything must end within {MAX_EXTENT_X} m of the start")
        if isinstance(f, BoxObstacle):
            hx, hy = SPAWN_HALF
            r = 0.5 * math.hypot(f.size_x, f.size_y)
            if abs(f.x) < hx + r and abs(f.y) < hy + r:
                problems.append(f"{where} overlaps the robot's spawn area (|x| < {hx} m, |y| < {hy} m); move it further ahead")
        if isinstance(f, RoughTerrain):
            nx, ny, _ = _rough_heights(f)
            rough_cells += nx * ny
        if isinstance(f, Ramp):
            H = f.length_m * math.tan(math.radians(f.angle_deg))
            if H > 1.5:
                problems.append(f"{where} rises {H:.2f} m; keep ramp height (length_m * tan(angle)) under 1.5 m")
            if not f.descend and f.top_length_m < 0.3:
                problems.append(f"{where} needs top_length_m >= 0.3 when descend is false")
        if isinstance(f, Stairs) and f.step_count * f.step_height_m > 1.5:
            problems.append(f"{where} rises {f.step_count * f.step_height_m:.2f} m; keep step_count * step_height_m under 1.5 m")
        y = getattr(f, "center_y", getattr(f, "y", 0.0))
        w = getattr(f, "width_m", getattr(f, "size_y", 0.0))
        if abs(y) + w / 2 > MAX_EXTENT_Y:
            problems.append(f"{where} extends past |y| = {MAX_EXTENT_Y} m")
    # Ramps, stairs and rough ground are solid course sections: two of them in the same place is
    # almost always a layout mistake (the higher one silently swallows the other).
    solid = [(i, f) for i, f in enumerate(spec.features) if isinstance(f, (Ramp, Stairs, RoughTerrain))]
    for a in range(len(solid)):
        for b in range(a + 1, len(solid)):
            (i, f), (j, g) = solid[a], solid[b]
            fx0, fx1 = feature_extent_x(f)
            gx0, gx1 = feature_extent_x(g)
            overlap_y = abs(f.center_y - g.center_y) < (f.width_m + g.width_m) / 2
            if overlap_y and fx0 < gx1 - 1e-6 and gx0 < fx1 - 1e-6:
                problems.append(f"features[{i}] ({f.kind}, x {fx0:.2f}-{fx1:.2f} m) and features[{j}] ({g.kind}, x {gx0:.2f}-{gx1:.2f} m) "
                                f"overlap; start the later one after the earlier one ends (a ramp's footprint includes its top and descent)")
    for i, f in enumerate(spec.features):
        if not isinstance(f, FrictionPatch):
            continue
        for j, g in solid:
            gx0, gx1 = feature_extent_x(g)
            covers_y = abs(f.center_y - g.center_y) <= g.width_m / 2  # hidden along the patch's centreline
            if covers_y and gx0 <= f.start_x + 1e-6 and f.start_x + f.length_m <= gx1 + 1e-6 and not isinstance(g, Ramp):
                problems.append(f"features[{i}] (friction_patch, x {f.start_x:.2f}-{f.start_x + f.length_m:.2f} m) is hidden under "
                                f"features[{j}] ({g.kind}, x {gx0:.2f}-{gx1:.2f} m) and would have no effect; put it before or after "
                                f"that section, or set that section's own friction instead")
    if rough_cells > MAX_ROUGH_CELLS:
        problems.append(f"rough terrain uses {rough_cells} blocks; at most {MAX_ROUGH_CELLS} (use a larger cell_size_m or a smaller area)")
    if any(c.t_s >= spec.duration_s for c in spec.command_schedule):
        problems.append("every command_schedule entry must start before duration_s")
    return problems


def fair_duration(spec: EnvironmentSpec) -> float | None:
    """Walking time the Go2 needs to reach the goal at its measured tracking, or None if no goal."""
    g = goal_x(spec)
    if g is None or spec.command.vx <= 0.05 or spec.command_schedule:
        return None
    return min(40.0, math.ceil(g / (SPEED_TRACKING * spec.command.vx) + 2.0))


def warnings(spec: EnvironmentSpec) -> list[str]:
    """Soft notes shown to the user (the spec still runs)."""
    out = []
    for cmd in [spec.command, *spec.command_schedule]:
        if not POLICY_VX[0] <= cmd.vx <= POLICY_VX[1]:
            out.append(f"vx={cmd.vx} m/s is outside the policy's training range {POLICY_VX}; expect degraded tracking")
        if not POLICY_WZ[0] <= cmd.wz <= POLICY_WZ[1]:
            out.append(f"wz={cmd.wz} rad/s is outside the policy's training range {POLICY_WZ}")
    g = goal_x(spec)
    if g is not None and g > reachable_x(spec) * 0.95:
        out.append(f"goal x={g:.1f} m is about as far as the command reaches in {spec.duration_s:g} s (~{reachable_x(spec):.1f} m); "
                   "raise duration_s or vx if you want the robot to have a fair chance")
    if any(isinstance(f, (Stairs, Ramp, RoughTerrain)) for f in spec.features) or any(isinstance(f, BoxObstacle) and not f.dynamic for f in spec.features):
        out.append("the pretrained policy is blind (flat-terrain, proprioception only): it cannot see steps or obstacles")
    return out


def derive(spec: EnvironmentSpec) -> dict:
    """Everything the UI and the simulator need, computed once from the spec."""
    prims = primitives(spec)
    return {
        "primitives": prims,
        "course_end_x": round(course_end_x(spec), 3),
        "goal_x": goal_x(spec),
        "reachable_x": round(reachable_x(spec), 3),
        "warnings": warnings(spec),
        "spec_hash": spec_hash(spec),
        "collider_count": len(prims),
    }


def spec_hash(spec: EnvironmentSpec) -> str:
    return hashlib.sha256(canonical_json(spec).encode()).hexdigest()[:16]


def canonical_json(spec: EnvironmentSpec) -> str:
    return json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def parse(text_or_dict) -> EnvironmentSpec:
    if isinstance(text_or_dict, EnvironmentSpec):
        return text_or_dict
    if isinstance(text_or_dict, str):
        return EnvironmentSpec.model_validate_json(text_or_dict)
    return EnvironmentSpec.model_validate(text_or_dict)


def command_at(spec: EnvironmentSpec, t: float) -> tuple[float, float, float]:
    cmd: Command = spec.command
    for c in spec.command_schedule:
        if c.t_s <= t:
            cmd = c
    return cmd.vx, cmd.vy, cmd.wz


# ── Presets used for the physics verification cases and the UI examples ─────

PRESETS: dict[str, dict] = {
    "flat": {"name": "flat ground control", "description": "Flat floor at the policy's training friction, walking forward at 1 m/s.",
             "duration_s": 8.0},
    "ice": {"name": "ice sheet", "description": "A 5 m sheet of ice (mu 0.05) across the whole path.",
            "features": [{"kind": "friction_patch", "start_x": 1.0, "length_m": 5.0, "width_m": 4.0, "friction": 0.05, "label": "ice"}],
            "duration_s": 12.0},
    "patch_control": {"name": "ice-slab control (mu 1.0)", "description": "The ice preset's 4 mm slab with normal friction: isolates friction from the slab edge.",
                      "features": [{"kind": "friction_patch", "start_x": 1.0, "length_m": 5.0, "width_m": 4.0, "friction": 1.0, "label": "control"}],
                      "duration_s": 12.0},
    "ramp_grip": {"name": "wide 12 degree ramp, mu 1.0", "description": "Friction check, part 1: a 4 m wide 12 degree ramp at normal grip.",
                  "features": [{"kind": "ramp", "start_x": 1.5, "angle_deg": 12, "length_m": 2.5, "width_m": 4.0, "top_length_m": 1.5, "descend": False, "friction": 1.0}],
                  "duration_s": 12.0, "success": {"goal_x_m": 4.5}},
    "ramp_ice": {"name": "wide 12 degree ramp, mu 0.05", "description": "Friction check, part 2: the same ramp iced (mu 0.05 < tan 12 deg = 0.21), so it cannot be climbed.",
                 "features": [{"kind": "ramp", "start_x": 1.5, "angle_deg": 12, "length_m": 2.5, "width_m": 4.0, "top_length_m": 1.5, "descend": False, "friction": 0.05}],
                 "duration_s": 12.0, "success": {"goal_x_m": 4.5}},
    "ramp": {"name": "12 degree ramp", "description": "A 12 degree ramp up to a platform and back down.",
             "features": [{"kind": "ramp", "start_x": 1.5, "angle_deg": 12, "length_m": 2.0, "width_m": 2.0, "top_length_m": 1.0, "descend": True}],
             "duration_s": 13.0},
    "obstacles": {"name": "crate field", "description": "Two static crates and one loose box in the path.",
                  "features": [{"kind": "box", "x": 1.8, "y": 0.0, "size_x": 0.3, "size_y": 0.6, "size_z": 0.08},
                               {"kind": "box", "x": 3.0, "y": 0.25, "size_x": 0.4, "size_y": 0.4, "size_z": 0.25},
                               {"kind": "box", "x": 4.2, "y": -0.1, "size_x": 0.3, "size_y": 0.3, "size_z": 0.2, "dynamic": True, "mass_kg": 1.5}],
                  "duration_s": 10.0},
    "stairs": {"name": "porch steps", "description": "Three 8 cm steps up, a landing, and back down.",
               "features": [{"kind": "stairs", "start_x": 1.5, "step_count": 3, "step_height_m": 0.08, "step_depth_m": 0.3, "width_m": 2.0, "top_length_m": 1.2}],
               "duration_s": 10.0},
    "rough": {"name": "rubble strip", "description": "A 3 m strip of uneven blocks up to 5 cm high.",
              "features": [{"kind": "rough", "start_x": 1.0, "length_m": 3.0, "width_m": 2.0, "max_height_m": 0.05, "cell_size_m": 0.25, "seed": 3}],
              "duration_s": 9.0},
}


def preset(name: str) -> EnvironmentSpec:
    return EnvironmentSpec.model_validate(PRESETS[name])


def preset_json(name: str) -> str:
    return canonical_json(preset(name))
