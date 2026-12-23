"""Motion shaping and gait reward gates for a velocity policy that can get up."""

from collections.abc import Callable
from typing import Any

import torch

from mjlab.envs import ManagerBasedRlEnv

from ..observations import motion_context
from ..rewards import WindowedForwardBias, WindowedVelocityTracking
from .state import recovery_state


def recovery_context(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The extra bit only travels through the discriminator's context history."""
  return torch.cat((motion_context(env), recovery_state(env).walking[:, None]), dim=1)


class WalkingVelocityTracking(WindowedVelocityTracking):
  """Discard samples during recovery, including when the desired twist is zero."""

  def __call__(self, env: ManagerBasedRlEnv, *args: Any, **kwargs: Any) -> torch.Tensor:
    state = recovery_state(env)
    value = super().__call__(env, *args, **kwargs)
    self._sum.masked_fill_(~state.walking[:, None], 0)
    self._count.masked_fill_(~state.walking[:, None], 0)
    return value * state.walking


class SkatingForwardBias(WindowedForwardBias):
  """Avoid carrying a foot offset from a get-up into the next skating stride."""

  def __call__(self, env: ManagerBasedRlEnv, *args: Any, **kwargs: Any) -> torch.Tensor:
    state = recovery_state(env)
    value = super().__call__(env, *args, **kwargs)
    self._sum.masked_fill_(~state.walking[:, None], 0)
    self._count.masked_fill_(~state.walking[:, None], 0)
    return value * state.walking


def walking_only(
  env: ManagerBasedRlEnv, term: Callable[..., torch.Tensor], **kwargs: Any
) -> torch.Tensor:
  return term(env, **kwargs) * recovery_state(env).walking


def upright_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  state = recovery_state(env)
  return state.orientation_progress * state.initial_recovery


def height_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  state = recovery_state(env)
  return state.delta_height * state.initial_recovery


def walk_fall(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Count the transition out of walking once, including short stumbles."""
  return recovery_state(env).walk_fall.float()


def fallen_tax(env: ManagerBasedRlEnv) -> torch.Tensor:
  return recovery_state(env).tax.float()


def recovery_success(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Pay once on the curriculum's first confirmed stand, including the hold."""
  return recovery_state(env).just_held.float()


def torque_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
  return recovery_state(env).torque_rate


def recovering(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (~recovery_state(env).walking).float()


def attempts(env: ManagerBasedRlEnv) -> torch.Tensor:
  return recovery_state(env).attempt.float()


def recovered(env: ManagerBasedRlEnv) -> torch.Tensor:
  return recovery_state(env).success.float()


def head_support(env: ManagerBasedRlEnv) -> torch.Tensor:
  state = recovery_state(env)
  return (state.just_supported & state.initial_recovery).float()


def rolled_prone(env: ManagerBasedRlEnv) -> torch.Tensor:
  state = recovery_state(env)
  return (state.just_prone & state.initial_recovery).float()


def prone_stall(env: ManagerBasedRlEnv) -> torch.Tensor:
  state = recovery_state(env)
  return (state.stall_count >= state.stall_steps).float()
