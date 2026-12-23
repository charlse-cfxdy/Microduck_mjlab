"""Microduck actuator friction and actor-side IMU calibration errors."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.servo_bam.Feetech.actuator import HD1910Actuator
from mjlab.envs.mdp.observations import builtin_sensor
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_angle_axis

from .observations import motion_anchor_ori_b

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers import EventTermCfg


def randomize_bam_friction(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  """Resample one non-viscous friction multiplier per resetting robot."""
  servo = env.scene["robot"].actuators[0]
  assert isinstance(servo, HD1910Actuator)
  scale = servo.friction_scale
  assert scale is not None and servo.cfg.friction_scale_range is not None
  scale[env_ids] = scale.new_empty((len(env_ids), 1)).uniform_(
    *servo.cfg.friction_scale_range
  )


class ImuMount:
  """One body-to-IMU rotation per robot, shared across observations and resets."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    # Observation shapes are probed before startup events run.
    self.rotation = torch.eye(3, device=env.device).repeat(env.num_envs, 1, 1)

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, max_angle_deg: float
  ) -> None:
    count = env.num_envs if env_ids is None else len(env_ids)
    axes = torch.randn(count, 3, device=env.device)
    angles = torch.rand(count, device=env.device) * math.radians(max_angle_deg)
    self.rotation[slice(None) if env_ids is None else env_ids] = matrix_from_quat(
      quat_from_angle_axis(angles, axes)
    )


def _imu_rotation(env: ManagerBasedRlEnv) -> torch.Tensor:
  mount = env.event_manager.get_term_cfg("imu_mount").func
  assert isinstance(mount, ImuMount)
  return mount.rotation


def imu_angular_velocity(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  gyro = builtin_sensor(env, sensor_name)
  return torch.bmm(_imu_rotation(env), gyro.unsqueeze(-1)).squeeze(-1)


def imu_anchor_orientation(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Rotate both reference axes into the same measured frame as the gyro."""
  axes = motion_anchor_ori_b(env, command_name).reshape(env.num_envs, 3, 2)
  return torch.bmm(_imu_rotation(env), axes).reshape(env.num_envs, 6)
