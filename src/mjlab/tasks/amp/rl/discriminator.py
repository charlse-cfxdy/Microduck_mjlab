"""Least-squares motion discriminator with an expert input gradient penalty."""

import torch
from rsl_rl.modules import MLP, EmpiricalNormalization
from torch import nn


class Discriminator(nn.Module):
  def __init__(self, frame_dim: int, history: int, hidden_dims: tuple[int, ...]):
    super().__init__()
    self.frame_dim = frame_dim
    self.normalizer = EmpiricalNormalization(frame_dim)
    self.network = MLP(frame_dim * history, 1, hidden_dims, activation="elu")

  def normalize(self, windows: torch.Tensor) -> torch.Tensor:
    frames = windows.reshape(-1, self.frame_dim)
    return self.normalizer(frames).reshape_as(windows).clamp(-10, 10)

  @torch.no_grad()
  def style_reward(self, windows: torch.Tensor) -> torch.Tensor:
    score = self.network(self.normalize(windows)).squeeze(-1)
    return (1 - 0.25 * (score - 1).square()).clamp_min(0)

  def loss(
    self, policy: torch.Tensor, expert: torch.Tensor, penalty: float
  ) -> tuple[torch.Tensor, torch.Tensor]:
    self.normalizer.update(torch.cat((policy, expert)).reshape(-1, self.frame_dim))
    positive = self.normalize(expert).requires_grad_(True)
    real = self.network(positive)
    fake = self.network(self.normalize(policy))
    grad = torch.autograd.grad(real.sum(), positive, create_graph=True)[0]
    gp = grad.square().sum(-1).mean()
    mse = 0.5 * ((real - 1).square().mean() + (fake + 1).square().mean())
    return mse + penalty * gp, gp
