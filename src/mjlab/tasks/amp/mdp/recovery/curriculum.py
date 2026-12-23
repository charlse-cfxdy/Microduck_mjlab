"""Promote all four directions independently using completed first attempts."""

import torch

from mjlab.envs import ManagerBasedRlEnv

from .state import recovery_state


def recovery_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  last_level: int,
  min_samples: int,
  min_iterations: int,
  promote_rate: float,
) -> dict[str, float | torch.Tensor]:
  state = recovery_state(env)
  iteration = (env.common_step_counter - state.start_step) // state.steps_per_iteration
  # Called before the reset event replaces the old pose. Ignore truncated starts
  # with no outcome and keep the full-fall probes separate from easier levels.
  pose = state.start_pose[env_ids]
  side = pose[:, None] == state.directions
  finished = side & state.resolved[env_ids, None]
  passed = state.held[env_ids, None]
  level = state.start_level[env_ids, None]
  current = finished & (level == state.levels)
  full = finished & (level == last_level)
  state.trials += current.sum(0)
  state.wins += (current & passed).sum(0)
  state.full_trials += full.sum(0)
  state.full_wins += (full & passed).sum(0)

  rate = state.wins / state.trials.clamp_min(1)
  full_rate = state.full_wins / state.full_trials.clamp_min(1)
  # Exclude the previous level's in-flight episodes after promotion.
  advance = (
    (state.levels < last_level)
    & (state.trials >= min_samples)
    & (iteration - state.level_since >= min_iterations)
    & (rate >= promote_rate)
  )
  state.levels += advance.long()
  state.level_since.masked_fill_(advance, iteration)
  state.trials.masked_fill_(advance, 0)
  state.wins.masked_fill_(advance, 0)
  metrics: dict[str, float | torch.Tensor] = {"iteration": iteration}
  for i, name in enumerate(("front", "back", "right", "left")):
    metrics[f"{name}_level"] = state.levels[i]
    metrics[f"{name}_rate"] = rate[i]
    metrics[f"{name}_full_rate"] = full_rate[i]
    metrics[f"{name}_full_trials"] = state.full_trials[i]
  return metrics
