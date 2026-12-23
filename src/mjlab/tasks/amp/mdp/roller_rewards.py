"""Ground-relative wheel slip, support changes and stride-scale velocity errors."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  matrix_from_quat,
  quat_apply_inverse,
  yaw_quat,
)

from .observations import heading_twist
from .rewards import _CommandWindow

if TYPE_CHECKING:
  from .roller_command import RollerVelocityCommand, RollerVelocityCommandCfg


def wheel_slip(
  velocity: torch.Tensor,
  angular_velocity: torch.Tensor,
  arm: torch.Tensor,
  axle: torch.Tensor,
  loaded: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Mean absolute lateral and longitudinal contact speeds over loaded wheels."""
  contact = velocity + torch.linalg.cross(angular_velocity, arm)
  lateral = torch.nn.functional.normalize(axle[..., :2], dim=-1)
  rolling = torch.stack((lateral[..., 1], -lateral[..., 0]), dim=-1)
  weight = loaded / loaded.sum(1, keepdim=True).clamp_min(1)
  xy = contact[..., :2]
  return (
    ((xy * lateral).sum(-1).abs() * weight).sum(1),
    ((xy * rolling).sum(-1).abs() * weight).sum(1),
  )


class RollerState(_CommandWindow):
  """Update history once per control step, independent of enabled reward terms."""

  def __init__(self, env: ManagerBasedRlEnv, cfg: RollerVelocityCommandCfg):
    super().__init__(env, cfg.window_steps, 3)
    self.cfg = cfg
    self.sensor: ContactSensor = env.scene["feet_ground_contact"]
    if tuple(self.sensor.primary_names) != cfg.wheel_bodies:
      raise ValueError("Expected wheel contact channels in LF, LR, RF, RR order")
    if not 0.5 < cfg.support_share < 1 or cfg.contact_threshold <= 0:
      raise ValueError("Invalid support hysteresis or contact threshold")
    robot = env.scene[cfg.entity_name]
    self.wheels = robot.find_bodies(cfg.wheel_bodies, preserve_order=True)[0]
    self.joints = robot.find_joints(cfg.wheel_joints, preserve_order=True)[0]
    self.side = torch.zeros(env.num_envs, device=env.device)
    self.elapsed = torch.zeros_like(self.side)
    self.single_time = torch.zeros_like(self.side)
    # When present, this live mask also excludes the final settling step.
    self.locomotion_mask: torch.Tensor | None = None
    self.values: dict[str, torch.Tensor] = {}

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self.side[env_ids] = 0
    self.elapsed[env_ids] = 0
    self.single_time[env_ids] = 0

  def _support(self, loads: torch.Tensor, moving: torch.Tensor, dt: float) -> None:
    # Keep the last dominant side through double support. A flight or stop
    # interrupts the sequence, as does a change in the commanded speed.
    left, right = loads.reshape(-1, 2, 2).sum(-1).unbind(-1)
    total = left + right
    active = moving & (total > 0)
    threshold = total * self.cfg.support_share
    side = (left > threshold).float() - (right > threshold).float()
    switched = active & (self.side * side < 0)
    changed = (side != 0) & (side != self.side)
    self.elapsed += dt
    self.values["switch_interval"] = torch.where(switched, self.elapsed, 0.0)
    self.values["support_switch_rate"] = switched.float() / dt
    self.elapsed.masked_fill_(changed | ~active, 0)
    self.side.copy_(torch.where(changed, side, self.side)).masked_fill_(~active, 0)

    l_only = (left > 0) & (right == 0)
    r_only = (right > 0) & (left == 0)
    self.single_time.masked_fill_(changed, 0).add_(dt)
    self.single_time.masked_fill_(~((l_only | r_only) & active), 0)
    self.values["left_support_ratio"] = l_only.float()
    self.values["right_support_ratio"] = r_only.float()
    self.values["double_support_ratio"] = ((left > 0) & (right > 0)).float()
    self.values["flight_ratio"] = (total == 0).float()

  def update(self, env: ManagerBasedRlEnv, command: torch.Tensor) -> None:
    if self._step == env.common_step_counter:
      return
    data = env.scene[self.cfg.entity_name].data
    quat = data.root_link_quat_w
    actual = heading_twist(quat, data.root_link_lin_vel_w, data.root_link_ang_vel_w)
    self.error = actual - command
    changed = (self._command != command).any(1)
    self._update(env.common_step_counter, command, self.error)
    self.moving = (command != 0).any(1)
    if self.locomotion_mask is not None:
      self.moving &= self.locomotion_mask
      self._sum.masked_fill_(~self.locomotion_mask[:, None], 0)
      self._count.masked_fill_(~self.locomotion_mask[:, None], 0)
    self.mean_error = self._sum / self._count.clamp_min(1)
    self.values["trunk_pitch"] = euler_xyz_from_quat(quat)[1]
    self.values["wheel_speed"] = data.joint_vel[:, self.joints].abs().mean(1)
    centers = data.body_link_pos_w[:, self.wheels]
    delta = centers[:, :2].mean(1) - centers[:, 2:].mean(1)
    self.values["feet_separation"] = quat_apply_inverse(yaw_quat(quat), delta)[:, 1]

    contact = self.sensor.data
    assert contact.force is not None and contact.pos is not None
    normal = contact.force[..., 2].abs()
    loaded = normal > self.cfg.contact_threshold
    self._support(normal * loaded, self.moving & ~changed, env.step_dt)
    self.values["wheel_air_time_ratio"] = (~loaded).float().mean(1)
    # The rotor's local Y is its axle. Full angular velocity includes passive
    # wheel spin and foot rotation. The contact centroid accounts for lean.
    axle = matrix_from_quat(data.body_link_quat_w[:, self.wheels])[..., :, 1]
    self.values["wheel_lateral_slip"], self.values["wheel_rolling_slip"] = wheel_slip(
      data.body_link_lin_vel_w[:, self.wheels],
      data.body_link_ang_vel_w[:, self.wheels],
      contact.pos - centers,
      axle,
      loaded,
    )


def _state(env: ManagerBasedRlEnv) -> RollerState:
  term = cast("RollerVelocityCommand", env.command_manager.get_term("twist"))
  term.state.update(env, term.command)
  return term.state


def measure(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
  return _state(env).values[name]


def velocity_error(env: ManagerBasedRlEnv, axis: int, averaged: bool) -> torch.Tensor:
  state = _state(env)
  return (state.mean_error if averaged else state.error)[:, axis].abs()


def track_velocity(
  env: ManagerBasedRlEnv, axis: int, std: float, instant_weight: float
) -> torch.Tensor:
  if std <= 0 or not 0 <= instant_weight <= 1:
    raise ValueError("Expected positive std and instant_weight in [0, 1]")
  state = _state(env)
  instant = torch.exp(-(state.error[:, axis] / std).square())
  mean = torch.exp(-(state.mean_error[:, axis] / std).square())
  return torch.where(state.moving, torch.lerp(mean, instant, instant_weight), instant)


def outside_range(
  env: ManagerBasedRlEnv,
  name: str,
  lower: float | None,
  upper: float | None,
  scale: float,
) -> torch.Tensor:
  value = measure(env, name)
  return ((value - value.clamp(lower, upper)) / scale).square()


def support_leg_switch(
  env: ManagerBasedRlEnv,
  minimum: float,
  target: float,
  maximum: float,
  warmup_steps: tuple[int, int],
) -> torch.Tensor:
  """Score alternate load transfers with a peak at the expert half-stride."""
  start, end = warmup_steps
  if not 0 < minimum < target < maximum or end <= start:
    raise ValueError("Expected ordered support intervals and increasing warmup steps")
  interval = measure(env, "switch_interval")
  score = torch.minimum(
    (interval - minimum) / (target - minimum),
    (maximum - interval) / (maximum - target),
  ).clamp_min(0)
  progress = min(1.0, max(0.0, (env.common_step_counter - start) / (end - start)))
  # A transfer is a one-step event. Normalize by its expected frequency.
  return score * (target / env.step_dt) * (0.2 + 0.8 * progress)


def single_support_duration(env: ManagerBasedRlEnv, target: float) -> torch.Tensor:
  duration = _state(env).single_time
  return (1 - (duration / target - 1).abs()).clamp_min(0)
