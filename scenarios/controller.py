"""Command-level controller around the unchanged pretrained Go2 policy.

The policy (Go2FlatTerrainPolicy) is never retrained or modified. It tracks a body-frame velocity
command [vx, vy, wz]; this module only shapes that command from the measured base state, the way a
joystick operator would correct a drifting robot:

* ``heading_kp``      yaw-rate correction towards the intended heading (the integral of the
                       scheduled wz), so a blind walk does not veer;
* ``lateral_kp``      sideways correction back onto the line the robot is meant to walk, so it does
                       not drift off the side of a ramp or stair run;
* ``vx_scale``        scales the scheduled forward speed;
* ``tilt_slowdown_deg`` above this tilt the forward command is reduced linearly, reaching
                       ``tilt_min_scale`` at ``tilt_slowdown_deg + 15``;

all limited to the policy's training range. The default (all gains 0, scales 1) reproduces the plain
scheduled command exactly, so runs without a controller are unchanged.

The same module runs remotely (inside the Antioch scenario) and locally (tests, the web app).
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field

CMD_LIMIT = 1.0  # Isaac Lab Go2 velocity-command training range is [-1, 1] for vx, vy and wz


class ControllerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heading_kp: float = Field(0.0, ge=0.0, le=5.0, description="yaw-rate correction per radian of heading error")
    lateral_kp: float = Field(0.0, ge=0.0, le=5.0, description="sideways speed correction per metre of lateral offset")
    vx_scale: float = Field(1.0, ge=0.1, le=1.5, description="multiplier on the scheduled forward speed")
    tilt_slowdown_deg: float | None = Field(None, ge=2.0, le=40.0, description="reduce forward speed above this tilt (null = off)")
    tilt_min_scale: float = Field(0.4, ge=0.0, le=1.0, description="forward-speed scale reached 15 deg above tilt_slowdown_deg")
    max_wz: float = Field(0.8, ge=0.0, le=CMD_LIMIT, description="limit on the corrected yaw rate (rad/s)")
    max_vy: float = Field(0.4, ge=0.0, le=CMD_LIMIT, description="limit on the corrected sideways speed (m/s)")
    label: str = Field("", max_length=80, description="where this configuration came from")

    def is_identity(self) -> bool:
        return (self.heading_kp == 0 and self.lateral_kp == 0 and self.vx_scale == 1.0 and self.tilt_slowdown_deg is None)


def parse(text_or_dict) -> ControllerConfig:
    if isinstance(text_or_dict, ControllerConfig):
        return text_or_dict
    if not text_or_dict:
        return ControllerConfig()
    if isinstance(text_or_dict, str):
        return ControllerConfig.model_validate_json(text_or_dict)
    return ControllerConfig.model_validate(text_or_dict)


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _clip(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


class CommandShaper:
    """Stateful: call ``step`` once per control tick with the scheduled command and the measured state."""

    def __init__(self, cfg: ControllerConfig, x0: float, y0: float, yaw0: float):
        self.cfg = cfg
        self.yaw_ref = yaw0
        self.anchor = (x0, y0)  # a point on the line being walked; re-anchored while turning

    def step(self, dt: float, cmd: tuple[float, float, float], x: float, y: float, yaw: float, tilt_deg: float):
        """Returns (vx, vy, wz, info) with info holding the errors the corrections were computed from."""
        cvx, cvy, cwz = cmd
        cfg = self.cfg
        self.yaw_ref = _wrap(self.yaw_ref + cwz * dt)
        heading_err = _wrap(self.yaw_ref - yaw)
        if abs(cwz) > 1e-6:  # turning on purpose: walk a new line from wherever the robot is
            self.anchor = (x, y)
        ax, ay = self.anchor
        # signed offset to the left of the intended line (through the anchor, along yaw_ref)
        lateral_err = -(x - ax) * math.sin(self.yaw_ref) + (y - ay) * math.cos(self.yaw_ref)
        if cfg.is_identity():
            return cvx, cvy, cwz, {"heading_err": heading_err, "lateral_err": lateral_err, "speed_scale": 1.0}
        scale = cfg.vx_scale
        if cfg.tilt_slowdown_deg is not None and tilt_deg > cfg.tilt_slowdown_deg:
            frac = min(1.0, (tilt_deg - cfg.tilt_slowdown_deg) / 15.0)
            scale *= 1.0 - frac * (1.0 - cfg.tilt_min_scale)
        vx = _clip(cvx * scale, CMD_LIMIT)
        wz = _clip(cwz + _clip(cfg.heading_kp * heading_err, cfg.max_wz), CMD_LIMIT)
        # the lateral error is in the path frame; the policy's vy is in the body frame (nearly aligned
        # once heading is held), so correct along body-y with the heading error folded in
        vy_path = _clip(-cfg.lateral_kp * lateral_err, cfg.max_vy)
        vy = _clip(cvy + vy_path * math.cos(heading_err), CMD_LIMIT)
        return vx, vy, wz, {"heading_err": heading_err, "lateral_err": lateral_err, "speed_scale": scale}
