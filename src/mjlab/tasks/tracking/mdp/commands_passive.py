"""Named tracking references with additional unactuated simulation joints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionLoader

if TYPE_CHECKING:
  from mjlab.entity import Entity


def _name_order(data, key: str, expected: tuple[str, ...]) -> list[int]:
  if data[key].ndim != 1 or data[key].dtype.kind not in "US":
    raise ValueError(f"{key} must be a one-dimensional string array")
  names = data[key].tolist()
  if len(set(names)) != len(names) or set(names) != set(expected):
    raise ValueError(f"{key} must contain exactly {expected}; got {names}")
  return [names.index(name) for name in expected]


class PassiveJointMotionLoader(MotionLoader):
  """Validate and reorder named motor, passive joint and body arrays."""

  active_joint_names: tuple[str, ...]
  passive_joint_names: tuple[str, ...]

  def __init__(
    self,
    path: str,
    robot: Entity,
    body_indexes: torch.Tensor,
    device: str,
    step_dt: float,
  ):
    with np.load(path, allow_pickle=False) as data:
      required = (
        "fps",
        "joint_names",
        "passive_joint_names",
        "body_names",
        "joint_pos",
        "joint_vel",
        "passive_joint_pos",
        "passive_joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
      )
      missing = set(required) - set(data.files)
      if missing:
        raise ValueError(f"Motion is missing fields: {sorted(missing)}")
      if data["fps"].size != 1 or not np.isclose(
        float(data["fps"].item()), 1 / step_dt
      ):
        raise ValueError(f"Motion fps must match the {1 / step_dt:g} Hz control rate")
      joint_order = _name_order(data, "joint_names", self.active_joint_names)
      passive_order = _name_order(data, "passive_joint_names", self.passive_joint_names)
      body_order = _name_order(data, "body_names", robot.body_names)
      self.time_step_total = len(data["joint_pos"])
      if self.time_step_total < 3:
        raise ValueError("Motion requires at least three frames")

      def tensor(key: str, order: list[int], width: int | None = None) -> torch.Tensor:
        value = data[key]
        shape = (self.time_step_total, len(order))
        if width is not None:
          shape += (width,)
        if value.shape != shape or not np.isfinite(value).all():
          raise ValueError(
            f"{key} must be finite and have shape {shape}; got {value.shape}"
          )
        return torch.tensor(value[:, order], dtype=torch.float32, device=device)

      self.joint_pos = tensor("joint_pos", joint_order)
      self.joint_vel = tensor("joint_vel", joint_order)
      self.passive_joint_pos = tensor("passive_joint_pos", passive_order)
      self.passive_joint_vel = tensor("passive_joint_vel", passive_order)
      self._body_pos_w = tensor("body_pos_w", body_order, 3)
      self._body_quat_w = tensor("body_quat_w", body_order, 4)
      self._body_lin_vel_w = tensor("body_lin_vel_w", body_order, 3)
      self._body_ang_vel_w = tensor("body_ang_vel_w", body_order, 3)
      norms = torch.linalg.vector_norm(self._body_quat_w, dim=-1)
      if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4):
        raise ValueError("body_quat_w must contain normalized WXYZ quaternions")
    self._body_indexes = body_indexes
    self.body_pos_w = self._body_pos_w[:, body_indexes]
    self.body_quat_w = self._body_quat_w[:, body_indexes]
    self.body_lin_vel_w = self._body_lin_vel_w[:, body_indexes]
    self.body_ang_vel_w = self._body_ang_vel_w[:, body_indexes]


class PassiveJointMotionCommand(MotionCommand):
  """Track powered joints and restore passive state on reset, wrap and seek."""

  loader_type: type[PassiveJointMotionLoader]
  motion: PassiveJointMotionLoader

  def _load_motion(self) -> PassiveJointMotionLoader:
    active, _ = self.robot.find_joints(
      self.loader_type.active_joint_names, preserve_order=True
    )
    passive, _ = self.robot.find_joints(
      self.loader_type.passive_joint_names, preserve_order=True
    )
    self.active_ids = torch.tensor(active, device=self.device)
    self.passive_ids = torch.tensor(passive, device=self.device)
    return self.loader_type(
      self.cfg.motion_file,
      self.robot,
      self.body_indexes,
      self.device,
      self._env.step_dt,
    )

  @property
  def robot_joint_pos(self) -> torch.Tensor:
    return self.robot.data.joint_pos[:, self.active_ids]

  @property
  def robot_joint_vel(self) -> torch.Tensor:
    return self.robot.data.joint_vel[:, self.active_ids]

  @property
  def simulation_joint_pos(self) -> torch.Tensor:
    positions = self.robot.data.default_joint_pos.clone()
    positions[:, self.active_ids] = self.joint_pos
    positions[:, self.passive_ids] = self.motion.passive_joint_pos[self.time_steps]
    return positions

  def _reset_active_positions(
    self, env_ids: torch.Tensor, joint_pos: torch.Tensor
  ) -> torch.Tensor:
    return joint_pos

  def _write_reference_state_to_sim(
    self,
    env_ids: torch.Tensor,
    root_pos: torch.Tensor,
    root_ori: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> None:
    frames = self.time_steps[env_ids]
    full_pos = self.robot.data.default_joint_pos[env_ids].clone()
    full_vel = self.robot.data.default_joint_vel[env_ids].clone()
    full_pos[:, self.active_ids] = self._reset_active_positions(env_ids, joint_pos)
    full_vel[:, self.active_ids] = joint_vel
    full_pos[:, self.passive_ids] = self.motion.passive_joint_pos[frames]
    full_vel[:, self.passive_ids] = self.motion.passive_joint_vel[frames]
    super()._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      full_pos,
      full_vel,
    )
