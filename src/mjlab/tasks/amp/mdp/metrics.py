"""AMP tracking errors in physical units, averaged over actual episode steps."""

from typing import Literal

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.amp.mdp.rewards import WindowedVelocityTracking, foot_landings


def twist_abs_error(env: ManagerBasedRlEnv, axis: Literal[0, 1, 2]) -> torch.Tensor:
  """Body-frame absolute velocity error in m/s for x/y or rad/s for yaw."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  data = env.scene["robot"].data
  velocity = data.root_link_ang_vel_b if axis == 2 else data.root_link_lin_vel_b
  return (velocity[:, axis] - command[:, axis]).abs()


def window_abs_error(env: ManagerBasedRlEnv, axis: Literal[0, 1, 2]) -> torch.Tensor:
  """Read the current reward window after the reward manager has advanced it."""
  name = "track_angular_velocity" if axis == 2 else "track_linear_velocity"
  tracker = env.reward_manager.get_term_cfg(name).func
  assert isinstance(tracker, WindowedVelocityTracking)
  return tracker.mean_error[:, 0 if axis == 2 else axis].abs()


def landings_per_second(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Count both feet, excluding initial contact without a preceding swing."""
  landed, _ = foot_landings(env, sensor_name)
  return landed.sum(dim=-1) / env.step_dt
