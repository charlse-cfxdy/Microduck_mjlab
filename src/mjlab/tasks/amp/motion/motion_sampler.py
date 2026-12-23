"""Sample expert windows globally or from a precomputed command lookup table."""

import math
from dataclasses import dataclass

import torch

from .motion_dataset import MotionDataset


@dataclass(kw_only=True)
class MotionSamplerCfg:
  tolerance: tuple[float, float, float]
  """Allowed differences in vx, vy (m/s) and yaw rate (rad/s)."""
  top_k: int = 256
  temperature: float = 0.15
  conditional_sampling: bool = True
  """Match velocities when possible. Otherwise sample globally by clip weight."""


class MotionSampler:
  """Sample weighted expert windows, optionally conditioned on velocity."""

  def __init__(
    self,
    dataset: MotionDataset,
    cfg: MotionSamplerCfg,
    ranges: tuple[tuple[float, float], ...],
  ):
    self.dataset = dataset
    self.conditional_sampling = cfg.conditional_sampling
    if not self.conditional_sampling:
      return
    if cfg.temperature <= 0 or cfg.top_k < 1 or min(cfg.tolerance) <= 0:
      raise ValueError("AMP tolerances, temperature and top_k must be positive")
    device = dataset.commands.device
    tolerance = dataset.commands.new_tensor(cfg.tolerance)
    self.spacing = tolerance / 4
    # Include zero on each axis for standing commands, even for one-way tasks.
    bounds = [
      (min(0, math.floor(lo * 4 / tol)), max(0, math.ceil(hi * 4 / tol)))
      for (lo, hi), tol in zip(ranges, cfg.tolerance, strict=True)
    ]
    axes = [torch.arange(lo, hi + 1, device=device) for lo, hi in bounds]
    self.lower = torch.tensor([lo for lo, _ in bounds], device=device)
    self.shape = torch.tensor([len(axis) for axis in axes], device=device)
    centers = torch.cartesian_prod(*axes) * self.spacing
    indices, probabilities, supported = [], [], []
    k = min(cfg.top_k, len(dataset.commands))
    for chunk in centers.split(128):
      delta = (chunk[:, None] - dataset.commands) / tolerance
      distance = delta.square().sum(-1).masked_fill(delta.abs().amax(-1) > 1, torch.inf)
      dist, ids = distance.topk(k, largest=False)
      supported.append(torch.isfinite(dist[:, 0]))
      # Keep empty rows finite. The sampler draws their experts globally.
      logits = -dist / cfg.temperature + dataset.weights[ids].log()
      logits = logits.masked_fill(~supported[-1][:, None], 0)
      indices.append(ids)
      probabilities.append(logits.softmax(dim=-1))
    self.indices = torch.cat(indices)
    self.probabilities = torch.cat(probabilities)
    self.supported = torch.cat(supported)

  def lookup(self, commands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return replay bins and coverage. A missed lookup uses bin -1 for replay."""
    if not self.conditional_sampling:
      # All commands share one replay bin and have access to every expert window.
      bins = torch.zeros_like(commands[:, 0], dtype=torch.long)
      return bins, torch.ones_like(bins, dtype=torch.bool)
    xyz = (commands / self.spacing).round().long() - self.lower
    inside = ((xyz >= 0) & (xyz < self.shape)).all(-1)
    x, y, z = xyz.unbind(-1)
    ids = ((x * self.shape[1] + y) * self.shape[2] + z).clamp(
      0, len(self.supported) - 1
    )
    supported = inside & self.supported[ids]
    # An out-of-grid command can clamp to a bin that has unrelated experts.
    return ids.masked_fill(~supported, -1), supported

  def _sample_global(self, count: int) -> torch.Tensor:
    return torch.multinomial(self.dataset.weights, count, replacement=True)

  def sample_indices(self, bins: torch.Tensor) -> torch.Tensor:
    """Draw fresh experts for each replay row, falling back to the full library."""
    if not len(bins):
      return bins.clone()
    if not self.conditional_sampling:
      return self._sample_global(len(bins))
    missing = (bins < 0).nonzero().flatten()
    if len(missing) == len(bins):
      return self._sample_global(len(bins))
    safe_bins = bins.clamp_min(0)
    local = torch.multinomial(self.probabilities[safe_bins], 1)
    rows = self.indices[safe_bins].gather(1, local).squeeze(1)
    if len(missing):
      rows[missing] = self._sample_global(len(missing))
    return rows

  def sample(self, bins: torch.Tensor) -> torch.Tensor:
    return self.dataset.windows[self.sample_indices(bins)]
