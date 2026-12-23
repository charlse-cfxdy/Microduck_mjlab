"""One recovery state per robot, shared by termination, rewards and AMP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

from ..roller_command import RollerVelocityCommand, RollerVelocityCommandCfg
from ..velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class _RecoveryCommandCfg(UniformVelocityCommandCfg):
  fall_angle_deg: float
  low_height: float
  upright_angle_deg: float
  upright_height: float
  height_ceiling: float
  min_fallen_s: float = 0.5
  settle_s: float = 0.2
  confirm_s: float = 0.6
  timeout_s: float = 8.0
  head_support_n: float
  support_s: float
  prone_s: float
  stall_s: float

  def __post_init__(self) -> None:
    super().__post_init__()
    if not 0 < self.upright_angle_deg < self.fall_angle_deg < 180:
      raise ValueError("Recovery requires distinct upright and fall angles")
    if not 0 < self.low_height < self.upright_height <= self.height_ceiling:
      raise ValueError("Expected low_height < upright_height <= height_ceiling")
    if not (
      0 < self.min_fallen_s < self.timeout_s
      and self.head_support_n > 0
      and 0 < self.support_s < self.timeout_s
      and 0 < self.prone_s < self.timeout_s
      and 0 < self.stall_s < self.timeout_s
      and 0 < self.settle_s <= self.confirm_s < self.timeout_s
    ):
      raise ValueError("Invalid recovery durations")


@dataclass(kw_only=True)
class RecoveryVelocityCommandCfg(_RecoveryCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> RecoveryVelocityCommand:
    return RecoveryVelocityCommand(self, env)


@dataclass(kw_only=True)
class RollerRecoveryVelocityCommandCfg(_RecoveryCommandCfg, RollerVelocityCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> RollerRecoveryVelocityCommand:
    return RollerRecoveryVelocityCommand(self, env)


class RecoveryState:
  """Advance only on control steps. Reset reads the new pose before forward()."""

  def __init__(self, env: ManagerBasedRlEnv, cfg: _RecoveryCommandCfg):
    self.cfg = cfg
    self.robot = env.scene[cfg.entity_name]
    self.fall_cos = math.cos(math.radians(cfg.fall_angle_deg))
    self.up_cos = math.cos(math.radians(cfg.upright_angle_deg))
    self.arm_steps = math.ceil(cfg.min_fallen_s / env.step_dt)
    self.settle_steps = math.ceil(cfg.settle_s / env.step_dt)
    self.confirm_steps = math.ceil(cfg.confirm_s / env.step_dt)
    self.timeout_steps = math.ceil(cfg.timeout_s / env.step_dt)
    self.head: ContactSensor = env.scene["head_floor"]
    self.support_steps = math.ceil(cfg.support_s / env.step_dt)
    self.prone_steps = math.ceil(cfg.prone_s / env.step_dt)
    self.stall_steps = math.ceil(cfg.stall_s / env.step_dt)
    self.step = -1
    self.start_step = 0
    self.steps_per_iteration = 24
    self.directions = torch.tensor([2, 3, 4, 5], device=env.device)
    self.levels = torch.zeros_like(self.directions)
    self.level_since = torch.zeros_like(self.levels)
    self.trials = torch.zeros_like(self.levels)
    self.wins = torch.zeros_like(self.levels)
    self.full_trials = torch.zeros_like(self.levels)
    self.full_wins = torch.zeros_like(self.levels)
    self.start_pose = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self.start_level = torch.zeros_like(self.start_pose)
    self.down_steps = torch.zeros_like(self.start_pose)
    self.tilt_steps = torch.zeros_like(self.start_pose)
    self.stable_steps = torch.zeros_like(self.start_pose)
    self.active = torch.zeros_like(self.start_pose, dtype=torch.bool)
    self.initial_recovery = torch.zeros_like(self.active)
    self.walk_fall = torch.zeros_like(self.active)
    self.leaning = torch.zeros_like(self.active)
    self.needs_roll = torch.zeros_like(self.active)
    self.supported = torch.zeros_like(self.active)
    self.prone = torch.zeros_like(self.active)
    self.support_count = torch.zeros_like(self.start_pose)
    self.prone_count = torch.zeros_like(self.start_pose)
    self.stall_count = torch.zeros_like(self.start_pose)
    self.just_supported = torch.zeros_like(self.active)
    self.just_prone = torch.zeros_like(self.active)
    self.walking = torch.ones_like(self.active)
    self.tax = torch.zeros_like(self.active)
    self.armed = torch.zeros_like(self.active)
    self.attempt = torch.zeros_like(self.active)
    self.success = torch.zeros_like(self.active)
    self.confirming = torch.zeros_like(self.active)
    self.held = torch.zeros_like(self.active)
    self.just_held = torch.zeros_like(self.active)
    self.resolved = torch.zeros_like(self.active)
    self.fresh = torch.ones_like(self.active)
    self.cos_tilt = torch.zeros(env.num_envs, device=env.device)
    self.forward = torch.zeros_like(self.cos_tilt)
    self.best_rise = torch.zeros_like(self.cos_tilt)
    self.height = torch.zeros_like(self.cos_tilt)
    self.orientation_progress = torch.zeros_like(self.cos_tilt)
    self.delta_height = torch.zeros_like(self.height)
    self.torque = torch.zeros_like(self.robot.data.qfrc_actuator)
    self.torque_rate = torch.zeros_like(self.height)

  def _pose(self, env: ManagerBasedRlEnv, ids: torch.Tensor | slice):
    # Use integrated coordinates even before MuJoCo refreshes derived body poses.
    adr = self.robot.indexing.free_joint_q_adr
    rows = ids[:, None] if isinstance(ids, torch.Tensor) else ids
    pose = env.sim.data.qpos[rows, adr]
    height = pose[:, 2] - env.scene.env_origins[ids, 2]
    w, x, y, z = pose[:, 3:7].unbind(-1)
    # Body-frame gravity X is positive prone, Y is negative right side down.
    return (
      1 - 2 * (x.square() + y.square()),
      height,
      2 * (w * y - x * z),
      -2 * (w * x + y * z),
    )

  def reset(self, env: ManagerBasedRlEnv, ids: torch.Tensor) -> None:
    self.cos_tilt[ids], self.height[ids], self.forward[ids], _ = self._pose(env, ids)
    self.needs_roll[ids] = self.start_pose[ids] >= 3
    self.active[ids] = self.start_pose[ids] != 0
    self.initial_recovery[ids] = self.active[ids]
    self.walking[ids] = ~self.active[ids]
    self.fresh[ids] = True
    for buf in (
      self.supported,
      self.prone,
      self.support_count,
      self.prone_count,
      self.stall_count,
      self.best_rise,
      self.just_supported,
      self.just_prone,
      self.down_steps,
      self.walk_fall,
      self.tilt_steps,
      self.stable_steps,
      self.tax,
      self.armed,
      self.attempt,
      self.success,
      self.confirming,
      self.held,
      self.just_held,
      self.resolved,
      self.orientation_progress,
      self.delta_height,
      self.torque,
      self.torque_rate,
    ):
      buf[ids] = 0

  def _update_roll(self, forward: torch.Tensor, lateral: torch.Tensor) -> None:
    # Identify natural rear/side falls before the attempt is armed. Do not
    # reclassify a prone start that tips sideways while trying to stand.
    new = self.down_steps == 1
    self.supported &= ~new
    self.prone &= ~new
    self.needs_roll &= ~new | self.fresh
    natural = self.active & ((self.start_pose == 0) | self.resolved)
    self.needs_roll |= (
      natural & (self.cos_tilt < 0.5) & ((forward < -0.55) | (lateral.abs() > 0.65))
    )
    rolling = self.active & self.needs_roll & ~self.prone
    forces = self.head.data.force_history
    assert forces is not None
    loaded = forces[:, 0, :, 2].abs().mean(-1) > self.cfg.head_support_n
    belly = (forward > 0.8) & (lateral.abs() < 0.5)
    braced = rolling & loaded & ~belly & (self.cos_tilt < 0.5)
    self.support_count.add_(1).masked_fill_(~braced, 0)
    self.just_supported.copy_(
      ~self.supported & (self.support_count >= self.support_steps)
    )
    self.supported |= self.just_supported
    self.prone_count.add_(1).masked_fill_(~(rolling & self.supported & belly), 0)
    self.just_prone.copy_(~self.prone & (self.prone_count >= self.prone_steps))
    self.prone |= self.just_prone

    # During the turn, reward rotation toward the floor, not lifting the torso.
    self.orientation_progress.copy_(
      torch.where(rolling, forward - self.forward, self.orientation_progress)
    )
    self.delta_height.masked_fill_(rolling, 0)
    self.forward.copy_(forward)
    # A small oscillation cannot restart this timer. Only a new high in
    # uprightness and height counts as progress after reaching the belly.
    rise = self.cos_tilt + 3 * self.height.clamp_max(self.cfg.height_ceiling)
    improving = new | self.just_prone | (rise > self.best_rise + 0.02)
    self.best_rise.copy_(torch.where(improving, rise, self.best_rise))
    trying = self.active & ~rolling & (forward > 0.4)
    self.stall_count.add_(1).masked_fill_(~trying | improving, 0)

  def update(self, env: ManagerBasedRlEnv) -> None:
    if self.step == env.common_step_counter:
      return
    self.step = env.common_step_counter
    cos_tilt, height, forward, lateral = self._pose(env, slice(None))
    ceiling = self.cfg.height_ceiling
    self.orientation_progress.copy_(cos_tilt - self.cos_tilt)
    self.delta_height.copy_(height.clamp_max(ceiling) - self.height.clamp_max(ceiling))
    self.cos_tilt.copy_(cos_tilt)
    self.height.copy_(height)
    torque = self.robot.data.qfrc_actuator
    self.torque_rate.copy_((torque - self.torque).square().sum(-1))
    self.torque_rate.masked_fill_(self.fresh, 0)
    self.torque.copy_(torque)

    tilted = cos_tilt < self.fall_cos
    down = tilted | (height < self.cfg.low_height)
    up = (cos_tilt > self.up_cos) & (height > self.cfg.upright_height)
    # Only a sampled start can earn recovery rewards. Consume eligibility
    # after the settling step, before admitting another fall (even immediately).
    self.initial_recovery &= self.active
    self.walk_fall.copy_(down & ~self.active)
    self.down_steps.masked_fill_(~self.active, 0)
    self.active |= down
    self.down_steps.add_(1).masked_fill_(~self.active, 0)
    self.tilt_steps.add_(1).masked_fill_(~tilted, 0)
    self.tax |= down
    self._update_roll(forward, lateral)
    # A sampled reset is already a known attempt. Natural falls still need
    # sustained tilt, so a stumble during walking cannot collect a bonus.
    sampled = self.fresh & (self.start_pose != 0)
    self.fresh.zero_()
    self.attempt.copy_(sampled | (~self.armed & (self.tilt_steps >= self.arm_steps)))
    self.armed |= self.attempt
    self.stable_steps.add_(1).masked_fill_(~up, 0)
    # The step completing a recovery still belongs to it, even for a zero twist.
    self.walking.copy_(~self.active)
    settled = self.active & (self.stable_steps >= self.settle_steps)
    # Resume walking even if the robot stood up by a different route.
    correct = ~self.needs_roll | self.prone
    self.success.copy_(self.armed & settled & correct)
    self.active &= ~settled
    self.tax &= ~settled
    self.armed &= ~settled
    # Score only the initial reset for the curriculum. Require standing
    # through the transition back to the original walking command.
    self.resolved |= settled & ~correct
    self.confirming |= settled & ~self.resolved & self.initial_recovery
    self.just_held.copy_(self.confirming & (self.stable_steps >= self.confirm_steps))
    self.held |= self.just_held
    self.resolved |= (
      self.held
      | (self.confirming & ~up)
      | (self.active & (self.down_steps >= self.timeout_steps))
    )
    self.confirming &= ~self.resolved


class _RecoveryCommand(UniformVelocityCommand):
  """Keep the requested twist and its remaining duration while standing up."""

  recovery: RecoveryState

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b.masked_fill(self.recovery.active[:, None], 0.0)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    assert isinstance(env_ids, torch.Tensor)
    extras = super().reset(env_ids)
    self.recovery.reset(self._env, env_ids)
    return extras

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    if env_ids is None:
      # Ordinarily updated before rewards. Playback can disable all terminations.
      self.recovery.update(self._env)
      dt = dt * self.recovery.walking
    super().compute(dt, env_ids)


class RecoveryVelocityCommand(_RecoveryCommand):
  def __init__(self, cfg: RecoveryVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.state = self.recovery = RecoveryState(env, cfg)


class RollerRecoveryVelocityCommand(_RecoveryCommand, RollerVelocityCommand):
  """Run the roller reset first, then read the final pose for recovery."""

  def __init__(self, cfg: RollerRecoveryVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.recovery = RecoveryState(env, cfg)
    self.state.locomotion_mask = self.recovery.walking

  def _reset_from_reference(self, env_ids: torch.Tensor) -> None:
    # GroundStarts has already selected and placed the recovery environments.
    skating = self.recovery.start_pose[env_ids] == 0
    super()._reset_from_reference(env_ids[skating])


def recovery_state(env: ManagerBasedRlEnv) -> RecoveryState:
  command = env.command_manager.get_term("twist")
  assert isinstance(command, _RecoveryCommand)
  return command.recovery
