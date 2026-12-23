"""Device-resident ring of complete policy windows and their command bins."""

import torch


class ReplayBuffer:
  def __init__(self, capacity: int, width: int, device: str):
    if capacity < 1:
      raise ValueError("Replay capacity must be positive")
    self.windows = torch.empty(capacity, width, device=device)
    self.bins = torch.empty(capacity, dtype=torch.long, device=device)
    self.size = 0
    self.cursor = 0

  def insert(self, windows: torch.Tensor, bins: torch.Tensor) -> None:
    capacity = len(self.windows)
    count = min(len(windows), capacity)
    if not count:
      return
    ids = (torch.arange(count, device=windows.device) + self.cursor) % capacity
    self.windows[ids] = windows[-count:]
    self.bins[ids] = bins[-count:]
    self.cursor = (self.cursor + count) % capacity
    self.size = min(self.size + count, capacity)

  def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.randint(self.size, (count,), device=self.windows.device)
    return self.windows[ids], self.bins[ids]
