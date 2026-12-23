"""Time the whole attempt, including a stalled intermediate pose."""

import torch

from mjlab.envs import ManagerBasedRlEnv

from .state import recovery_state


def recovery_timeout(env: ManagerBasedRlEnv) -> torch.Tensor:
  state = recovery_state(env)
  state.update(env)
  return state.active & (state.down_steps >= state.timeout_steps)
