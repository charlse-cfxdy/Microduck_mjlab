"""Velocity commands with optional matched reference starts for passive rollers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .observations import heading_twist
from .roller_rewards import RollerState
from .velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.amp.motion.motion_sampler import MotionSampler


class RollerVelocityCommand(UniformVelocityCommand):
  def __init__(self, cfg: RollerVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if not 0 <= cfg.reference_start_probability <= 1:
      raise ValueError("Expected a reference start probability in [0, 1]")
    if cfg.heading_command or cfg.rel_world_envs or cfg.init_velocity_prob:
      raise ValueError("Roller starts require unmodified local velocity commands")
    self.reference_start_probability = cfg.reference_start_probability
    self.sampler: MotionSampler | None = None
    self.state = RollerState(env, cfg)
    self.metrics["reference_start"] = torch.zeros(self.num_envs, device=self.device)

  def _update_metrics(self) -> None:
    data = self.robot.data
    actual = heading_twist(
      data.root_link_quat_w, data.root_link_lin_vel_w, data.root_link_ang_vel_w
    )
    error = (actual - self.command) * (
      self._env.step_dt / self.cfg.resampling_time_range[1]
    )
    self.metrics["error_vel_xy"] += error[:, :2].norm(dim=1)
    self.metrics["error_vel_yaw"] += error[:, 2].abs()

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    assert isinstance(env_ids, torch.Tensor)
    extras = super().reset(env_ids)
    self.state.reset(env_ids)
    if self.sampler is not None:
      self._reset_from_reference(env_ids)
    return extras

  def _reset_from_reference(self, env_ids: torch.Tensor) -> None:
    # Only training attaches an expert sampler. Command changes never teleport.
    assert self.sampler is not None
    if not len(env_ids):
      return
    # Standing is sampled at reset, before command_manager.compute() runs.
    twist = self.vel_command_b[env_ids].masked_fill(
      self.is_standing_env[env_ids, None], 0
    )
    bins, supported = self.sampler.lookup(twist)
    draw = torch.rand(len(env_ids), device=self.device)
    use = (supported & (draw < self.reference_start_probability)).nonzero().flatten()
    ids = env_ids[use]
    if len(ids):
      states = self.sampler.dataset.reset_states
      assert states is not None
      sampled = states[self.sampler.sample_indices(bins[use])]
      root = sampled[:, :13]
      root[:, :2] = 0
      root[:, :3] += self._env.scene.env_origins[ids]
      q, qd = sampled[:, 13:].chunk(2, dim=1)
      self.robot.write_root_state_to_sim(root, env_ids=ids)
      self.robot.write_joint_state_to_sim(q, qd, env_ids=ids)
      self.metrics["reference_start"][ids] = 1


@dataclass(kw_only=True)
class RollerVelocityCommandCfg(UniformVelocityCommandCfg):
  wheel_bodies: tuple[str, str, str, str]
  """Left front, left rear, right front and right rear."""
  wheel_joints: tuple[str, str, str, str]
  window_steps: int
  reference_start_probability: float
  contact_threshold: float = 0.1
  support_share: float = 0.7

  def build(self, env: ManagerBasedRlEnv) -> RollerVelocityCommand:
    return RollerVelocityCommand(self, env)
