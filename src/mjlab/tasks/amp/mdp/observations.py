"""The same feature transform is used for simulation and demonstrations."""

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)


def motion_features(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  root_ang_vel: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_vel: torch.Tensor,
  key_pos: torch.Tensor,
  root_lin_vel: torch.Tensor | None = None,
) -> torch.Tensor:
  """Remove world translation and heading. Inputs use world coordinates and WXYZ."""
  local = quat_mul(quat_conjugate(yaw_quat(root_quat)), root_quat)
  rot = matrix_from_quat(local)
  offsets = quat_apply_inverse(
    root_quat[:, None].expand(-1, key_pos.shape[1], -1),
    key_pos - root_pos[:, None],
  )
  features = torch.cat(
    (
      rot[:, :, 0],
      rot[:, :, 2],
      quat_apply_inverse(root_quat, root_ang_vel),
      joint_pos,
      joint_vel,
      offsets.flatten(1),
    ),
    dim=-1,
  )
  if root_lin_vel is not None:
    features = torch.cat((features, quat_apply_inverse(root_quat, root_lin_vel)), -1)
  return features


def heading_twist(
  quat: torch.Tensor, lin: torch.Tensor, ang: torch.Tensor
) -> torch.Tensor:
  """Planar velocity in a yaw-aligned frame and angular speed about world Z."""
  return torch.cat((quat_apply_inverse(yaw_quat(quat), lin)[:, :2], ang[:, 2:]), -1)


def motion_state(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, include_root_lin_vel: bool = False
) -> torch.Tensor:
  data = env.scene[asset_cfg.name].data
  return motion_features(
    data.root_link_pos_w,
    data.root_link_quat_w,
    data.root_link_ang_vel_w,
    data.joint_pos[:, asset_cfg.joint_ids],
    data.joint_vel[:, asset_cfg.joint_ids],
    data.body_link_pos_w[:, asset_cfg.body_ids],
    data.root_link_lin_vel_w if include_root_lin_vel else None,
  )


def motion_context(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Keep command and frame counter separate from discriminator features."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  return torch.cat((command, env.episode_length_buf[:, None]), dim=1)


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  return (found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Compress signed net forces for the critic while retaining their direction."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  flat = force.flatten(start_dim=1)
  return flat.sign() * flat.abs().log1p()
