# Copyright 2025 Marc Duclusaud & Grégoire Passault
# Copyright 2026 ftservo
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See LICENSE in this directory.

"""mjlab position-target actuator backed by the Feetech HD1910 model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.actuator.actuator import (
  Actuator,
  ActuatorCfg,
  ActuatorCmd,
  CommandField,
  TransmissionType,
)
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.spec import create_motor_actuator

from .model import load_model

if TYPE_CHECKING:
  import mujoco_warp as mjwarp

  from mjlab.entity import Entity


_FRICTION_FIELDS = ("dof_frictionloss", "dof_damping")
_FRICTION_DOF_CONSTRAINT = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
_STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
_STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


@requires_model_fields(*_FRICTION_FIELDS)
def bam_init(env, env_ids=None) -> None:
  """Register as a startup event to expand friction fields per world."""


@dataclass(kw_only=True)
class HD1910ActuatorCfg(ActuatorCfg):
  """Use fitted HD1910 parameters with mjlab position targets in radians."""

  model: str = "m6"
  vin: float = 7.4
  kp_fw: float = 32.0
  vin_range: tuple[float, float] | None = None
  vin_drop_resistance_range: tuple[float, float] | None = None
  """Battery resistance in ohms for current-based voltage sag."""
  vin_drop_gain_range: tuple[float, float] | None = None
  """Voltage drop per N·m of total absolute motor torque, sampled per world."""
  vin_min: float | None = None
  friction_scale_range: tuple[float, float] | None = None
  stiff_frictionloss: bool = True

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.transmission_type != TransmissionType.JOINT:
      raise ValueError("HD1910ActuatorCfg requires a hinge joint transmission.")

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> HD1910Actuator:
    # Tasks may override these ranges after constructing the robot config.
    if self.vin_drop_gain_range is not None:
      if self.vin_drop_resistance_range is not None:
        raise ValueError("Select only one HD1910 voltage drop model.")
      lo, hi = self.vin_drop_gain_range
      if not 0 <= lo <= hi < float("inf"):
        raise ValueError("Invalid HD1910 vin_drop_gain_range.")
    return HD1910Actuator(self, entity, target_ids, target_names)


class HD1910Actuator(Actuator[HD1910ActuatorCfg]):
  """Drive MuJoCo torque inputs and update joint friction for each world."""

  def __init__(
    self,
    cfg: HD1910ActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self._hd1910 = load_model(cfg.model)
    self._previous_pwm: torch.Tensor | None = None

  @property
  def command_field(self) -> CommandField:
    return "position"

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    joints = {joint.name: joint for joint in spec.joints}
    existing_motors = {}
    for motor in spec.actuators:
      if (
        motor.trntype
        not in (
          mujoco.mjtTrn.mjTRN_JOINT,
          mujoco.mjtTrn.mjTRN_JOINTINPARENT,
        )
        or motor.target not in target_names
      ):
        continue
      if motor.target in existing_motors:
        raise ValueError(f"Joint {motor.target!r} has multiple MJCF actuators.")
      existing_motors[motor.target] = motor

    # Keep control inputs in the same order as the mjlab command targets.
    for target in target_names:
      joint = joints[target]
      if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(f"HD1910 requires a hinge joint, got {target!r}.")
      motor = existing_motors.get(target)
      if motor is None:
        motor = create_motor_actuator(
          spec,
          target,
          effort_limit=0.0,
          armature=self._hd1910.armature,
          frictionloss=0.0,
          transmission_type=TransmissionType.JOINT,
        )
      else:
        motor.set_to_motor()

      motor.gear[:] = 0.0
      motor.gear[0] = 1.0
      motor.forcelimited = False
      motor.ctrllimited = False
      joint.armature = self._hd1910.armature
      joint.damping = np.zeros((3, 1))
      joint.frictionloss = 0.0
      if self.cfg.stiff_frictionloss:
        joint.solref_friction = _STIFF_SOLREF_FRICTION
        joint.solimp_friction = _STIFF_SOLIMP_FRICTION
      self._mjs_actuators.append(motor)

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self._physics_model = model
    self._data = data
    self._device = device
    self._friction_fields_checked = False
    joint_ids = self.entity.indexing.joint_ids[self._target_ids_list].tolist()
    self._dof_ids = torch.as_tensor(
      mj_model.jnt_dofadr[joint_ids], dtype=torch.long, device=device
    )

    # Each environment has one supply and gain scale for this group.
    shape = (data.nworld, 1)
    self.kp_scale = torch.ones(shape, dtype=torch.float32, device=device)
    self.kd_scale = torch.ones_like(self.kp_scale)
    self.vin_tensor = torch.full(
      shape, self.cfg.vin, dtype=torch.float32, device=device
    )
    if self.cfg.vin_range is not None:
      self.vin_tensor.uniform_(*self.cfg.vin_range)
    self.vin_drop_resistance = None
    if self.cfg.vin_drop_resistance_range is not None:
      self.vin_drop_resistance = torch.empty_like(self.vin_tensor).uniform_(
        *self.cfg.vin_drop_resistance_range
      )
    self.vin_drop_gain = None
    if self.cfg.vin_drop_gain_range is not None:
      self.vin_drop_gain = torch.empty_like(self.vin_tensor).uniform_(
        *self.cfg.vin_drop_gain_range
      )
      self._previous_load = torch.zeros_like(self.vin_tensor)
    self.friction_scale = None
    if self.cfg.friction_scale_range is not None:
      self.friction_scale = torch.empty_like(self.vin_tensor).uniform_(
        *self.cfg.friction_scale_range
      )
    self._previous_pwm = None

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if self.vin_drop_gain is not None:
      self._previous_load[... if env_ids is None else env_ids] = 0.0
    if self._previous_pwm is not None:
      self._previous_pwm[... if env_ids is None else env_ids] = 0.0

  def set_gains(
    self,
    env_ids: torch.Tensor | slice,
    kp_scale: torch.Tensor | None = None,
    kd_scale: torch.Tensor | None = None,
  ) -> None:
    """Scale firmware P gain and back-EMF damping for selected worlds."""
    if kp_scale is not None:
      self.kp_scale[env_ids] = kp_scale
    if kd_scale is not None:
      self.kd_scale[env_ids] = kd_scale

  def reset_gains(self, env_ids: torch.Tensor | slice) -> None:
    self.kp_scale[env_ids] = 1.0
    self.kd_scale[env_ids] = 1.0

  def _as_tensor(self, value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
      return value
    if hasattr(value, "_tensor"):  # mjlab's TorchArray view of Warp data.
      return value[...]
    return torch.as_tensor(value, device=self._device)

  def _dof_friction_force(self, nv: int) -> torch.Tensor:
    """Extract the previous solver's DOF-friction forces."""
    efc = self._data.efc
    types = self._as_tensor(efc.type)
    indices = self._as_tensor(efc.id)
    forces = self._as_tensor(efc.force)
    active_count = self._as_tensor(self._data.nefc)
    rows = torch.arange(types.shape[1], device=types.device)
    mask = (rows < active_count.unsqueeze(1)) & (types == _FRICTION_DOF_CONSTRAINT)
    indices = torch.where(mask, indices, 0).long()
    forces = torch.where(mask, forces, 0.0)
    joint_forces = forces.new_zeros((types.shape[0], nv))
    return joint_forces.scatter_add_(1, indices, forces)

  def _write_frictions(self, friction: torch.Tensor) -> None:
    # Fetch current views in case mjlab has just expanded the Warp arrays.
    frictionloss = self._physics_model.dof_frictionloss
    damping = self._physics_model.dof_damping
    if not self._friction_fields_checked:
      if self._data.nworld > 1 and any(
        field.shape[0] != self._data.nworld or field.stride(0) == 0
        for field in (frictionloss, damping)
      ):
        raise RuntimeError(
          "HD1910 requires per-world friction fields. Register "
          "bam_init as an mjlab startup event or call "
          "sim.expand_model_fields(('dof_frictionloss', 'dof_damping'))."
        )
      self._friction_fields_checked = True
    frictionloss[:, self._dof_ids] = friction
    damping[:, self._dof_ids] = self._hd1910.friction_viscous

  def _supply_voltage(self, previous_torque: torch.Tensor) -> torch.Tensor:
    if self.vin_drop_gain is not None:
      drop = self.vin_drop_gain * self._previous_load
    elif self.vin_drop_resistance is not None and self._previous_pwm is not None:
      current_per_joint = self._previous_pwm * previous_torque / self._hd1910.kt
      battery_current = current_per_joint.sum(dim=1, keepdim=True)
      drop = self.vin_drop_resistance * battery_current.clamp_min(0.0)
    else:
      return self.vin_tensor
    vin = self.vin_tensor - drop
    return vin if self.cfg.vin_min is None else vin.clamp_min(self.cfg.vin_min)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    previous_torque = self._as_tensor(self._data.qfrc_actuator)[:, self._dof_ids]
    vin = self._supply_voltage(previous_torque)
    position_error = cmd.position_target - cmd.pos
    pwm = self._hd1910.pwm(position_error, self.cfg.kp_fw * self.kp_scale)
    torque = self._hd1910.torque(vin * pwm, cmd.vel * self.kd_scale)
    if self.vin_drop_gain is not None:
      # All motors in a group share the same supply.
      self._previous_load.copy_(torque.detach().abs().sum(dim=1, keepdim=True))
    elif self.vin_drop_resistance is not None:
      self._previous_pwm = pwm

    bias = self._as_tensor(self._data.qfrc_bias)
    constraint = self._as_tensor(self._data.qfrc_constraint)
    # Contacts and joint limits load the gearbox; the actuator's own joint
    # friction must be removed before evaluating the next friction budget.
    joint_friction = self._dof_friction_force(bias.shape[-1])
    external_torque = (
      -bias[:, self._dof_ids]
      + constraint[:, self._dof_ids]
      - joint_friction[:, self._dof_ids]
    )
    friction = self._hd1910.friction_budget(previous_torque, external_torque, cmd.vel)
    if self.friction_scale is not None:
      friction = friction * self.friction_scale
    self._write_frictions(friction)
    return torque
