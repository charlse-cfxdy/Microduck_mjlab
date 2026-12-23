# Copyright 2025 Marc Duclusaud & Grégoire Passault
# Copyright 2026 ftservo
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See LICENSE in this directory.

"""HD1910 motor and friction equations from the BAM mjlab backend."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class HD1910Model:
  name: str
  kt: float
  R: float
  armature: float
  friction_base: float
  friction_viscous: float
  friction_stribeck: float = 0.0
  dtheta_stribeck: float = 1.0
  alpha: float = 1.0
  load_friction_base: float = 0.0
  load_friction_stribeck: float = 0.0
  load_friction_motor: float = 0.0
  load_friction_external: float = 0.0
  load_friction_motor_stribeck: float = 0.0
  load_friction_external_stribeck: float = 0.0
  load_friction_motor_quad: float = 0.0
  load_friction_external_quad: float = 0.0

  def pwm(self, position_error: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
    return torch.clamp(position_error * kp * 0.163, -0.97, 0.97)

  def torque(self, voltage: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return self.kt * voltage / self.R - self.kt**2 * velocity / self.R

  def friction_budget(
    self,
    motor_torque: torch.Tensor,
    external_torque: torch.Tensor,
    velocity: torch.Tensor,
  ) -> torch.Tensor:
    """Return the non-viscous friction budget for each joint in each world."""
    friction = torch.full_like(motor_torque, self.friction_base)
    if self.name == "m1":
      return friction
    if self.name == "m3":
      return friction + self.load_friction_base * (external_torque - motor_torque).abs()

    speed_ratio = velocity.abs() / self.dtheta_stribeck
    stribeck = torch.exp(-torch.pow(speed_ratio, self.alpha))
    friction = friction + stribeck * self.friction_stribeck
    if self.name == "m2":
      return friction
    if self.name == "m4":
      load = (external_torque - motor_torque).abs()
      return (
        friction
        + self.load_friction_base * load
        + (stribeck * self.load_friction_stribeck * load)
      )

    friction = (
      friction
      + (
        external_torque * self.load_friction_external
        - motor_torque * self.load_friction_motor
      ).abs()
    )
    friction = (
      friction
      + stribeck
      * (
        external_torque * self.load_friction_external_stribeck
        - motor_torque * self.load_friction_motor_stribeck
      ).abs()
    )
    if self.name == "m6":
      abs_external = external_torque.abs()
      abs_motor = motor_torque.abs()
      # Match the BAM mjlab backend's drive/backdrive split.
      quadratic = torch.where(
        abs_motor > abs_external,
        self.load_friction_external_quad * abs_external.square(),
        self.load_friction_motor_quad * abs_motor.square(),
      )
      friction = friction + stribeck * quadratic
    return friction


def load_model(name: str) -> HD1910Model:
  if name not in ("m1", "m2", "m3", "m4", "m5", "m6"):
    raise ValueError(f"Unknown HD1910 friction model {name!r}. Select m1 to m6.")

  path = Path(__file__).resolve().parent / "params" / f"{name}.json"
  with path.open(encoding="utf-8") as file:
    params = json.load(file)
  if params.pop("actuator") != "hd1910" or params.pop("model") != name:
    raise ValueError(f"{path} does not contain HD1910 {name} parameters.")

  # These two coefficients describe the identification rig's reference
  # position and command transport. mjlab applies its own command delay.
  params.pop("q_offset", None)
  params.pop("command_delay", None)
  return HD1910Model(name=name, **params)
