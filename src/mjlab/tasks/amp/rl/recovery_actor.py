"""Exploration for recovery transitions without changing the deployed actor."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import GaussianDistribution, HiddenState
from tensordict import TensorDict
from torch.distributions import Normal


class RecoveryGaussian(GaussianDistribution):
  """Add independent variance only to samples marked as recovering."""

  def __init__(self, output_dim: int, recovery_std: float, **kwargs):
    super().__init__(output_dim, **kwargs)
    if recovery_std < 0:
      raise ValueError("Recovery exploration standard deviation must be nonnegative")
    self.recovery_std = recovery_std

  def sample_recovery(self, mean: torch.Tensor, walking: torch.Tensor) -> torch.Tensor:
    self.update(mean)
    std = torch.where(
      walking, self.std, (self.std.square() + self.recovery_std**2).sqrt()
    )
    # PPO must evaluate the same Normal for rollout, log probability, KL and
    # entropy. The mask comes from each stored sample, including shuffled batches.
    self._distribution = Normal(mean, std)
    return self.sample()


class RecoveryActor(MLPModel):
  """Keep the 51-input mean network and checkpoint layout of the walking policy."""

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    mean = super().forward(obs, masks, hidden_state)
    if not stochastic_output:
      return mean
    assert isinstance(self.distribution, RecoveryGaussian)
    walking = obs["amp_context"][:, -1, 4:5].bool()
    return self.distribution.sample_recovery(mean, walking)
