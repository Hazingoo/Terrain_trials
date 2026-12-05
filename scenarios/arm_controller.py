"""Scripted pick-and-place controller settings for the SO-101 (no learned policy).

The sequence: open -> above the cube -> descend (Cartesian, IK every tick) -> close -> lift ->
transport (joint-space, as Antioch's notes advise for a 5-DOF arm under load) -> lower -> release ->
retreat. These knobs are what a retest changes, the arm's counterpart of controller.py.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field


class ArmControllerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    open_deg: float = Field(35.0, ge=15.0, le=60.0, description="Gripper angle while approaching (35 deg ~ 6.6 cm between the jaws)")
    squeeze_deg: float = Field(12.0, ge=0.0, le=30.0, description="How far past first contact the gripper is driven: grip force ~ drive stiffness x this")
    grip_gain_scale: float = Field(1.0, ge=0.5, le=6.0, description="Multiplies the gripper drive's stiffness and damping")
    approach_height_m: float = Field(0.06, ge=0.02, le=0.12, description="Height above the cube where the descent starts")
    lift_height_m: float = Field(0.08, ge=0.03, le=0.15, description="Height the cube is carried at")
    move_speed: float = Field(0.8, ge=0.15, le=2.5, description="Peak joint speed for joint-space moves (rad/s)")
    descend_speed: float = Field(0.04, ge=0.01, le=0.12, description="Vertical speed of the Cartesian descent, lift and lowering (m/s)")
    close_dwell_s: float = Field(0.6, ge=0.1, le=2.0, description="Wait after closing before lifting")
    refine: bool = Field(True, description="Correct the final approach with the measured grasp-site error")
    label: str | None = Field(None, max_length=80)

    def is_default(self) -> bool:
        return self.model_dump(exclude={"label"}) == ArmControllerConfig().model_dump(exclude={"label"})


def parse(data: dict | str | None) -> ArmControllerConfig:
    if data is None or data == "":
        return ArmControllerConfig()
    if isinstance(data, str):
        data = json.loads(data or "{}")
    return ArmControllerConfig.model_validate(data)


def label(cfg: dict | None) -> str:
    if not cfg:
        return "default"
    c = parse(cfg)
    if c.label:
        return c.label
    if c.is_default():
        return "default"
    diff = {k: v for k, v in c.model_dump(exclude={"label"}).items() if v != ArmControllerConfig().model_dump()[k]}
    return ", ".join(f"{k} {v}" for k, v in diff.items())
