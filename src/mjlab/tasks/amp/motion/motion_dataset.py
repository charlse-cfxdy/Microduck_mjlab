"""Build fixed-length expert windows without crossing motion boundaries."""

from dataclasses import dataclass, field
from pathlib import Path

import torch

from .motion_loader import MotionSpec, load_motion


@dataclass(kw_only=True)
class MotionDatasetCfg:
  motion_dir: str
  """A directory of expert clips or a single NPZ file."""
  weights: dict[str, float] = field(default_factory=dict)
  """Relative weight per file stem. Unlisted clips get weight one."""
  command_window_frames: int | None = None
  """Centered speed-label window. Defaults to the discriminator history length."""
  boundary_margin_s: float = 0.04
  max_joint_speed: float = 30.0
  max_angular_speed: float = 8.0
  max_linear_speed: float = 3.0
  heading_frame: bool = False
  """Use yaw-aligned horizontal speed and world Z rate for command matching."""


def _command_labels(
  twist: torch.Tensor,
  valid: torch.Tensor,
  keep: torch.Tensor,
  length: int,
  frames: int | None,
) -> torch.Tensor:
  if frames is None or frames == length:
    return twist.unfold(0, length, 1).mean(-1)[keep]
  if frames < length or (frames - length) % 2:
    raise ValueError("command_window_frames must extend both sides equally")
  # Expand only within each uninterrupted valid segment of this clip.
  extra = (frames - length) // 2
  starts = keep.nonzero().flatten()
  indices = starts[:, None] + torch.arange(-extra, length + extra)
  inside = (indices >= 0) & (indices < len(valid))
  indices.clamp_(0, len(valid) - 1)
  segment = (~valid).cumsum(0)
  inside &= valid[indices] & (segment[indices] == segment[starts, None])
  return (twist[indices] * inside[..., None]).sum(1) / inside.sum(1, keepdim=True)


class MotionDataset:
  """Precompute chronological windows, local mean velocities and clip priors."""

  def __init__(
    self,
    cfg: MotionDatasetCfg,
    spec: MotionSpec,
    device: str,
    *,
    reset_joints: tuple[str, ...] = (),
  ):
    source = Path(cfg.motion_dir).expanduser()
    paths = [source] if source.is_file() else sorted(source.glob("*.npz"))
    if not paths:
      raise FileNotFoundError(f"No expert NPZ files in {cfg.motion_dir}")
    margin = round(cfg.boundary_margin_s / spec.step_dt)
    if cfg.boundary_margin_s < 0 or spec.history_length < 2:
      raise ValueError("Invalid boundary margin or AMP window length")
    windows, velocities, priors = [], [], []
    reset_states = []
    length = spec.history_length
    for path in paths:
      weight = cfg.weights.get(path.stem, 1.0)
      if weight == 0:
        continue
      if not 0 < weight < float("inf"):
        raise ValueError(f"Invalid motion weight for {path}")
      clip = load_motion(
        path, spec, heading_frame=cfg.heading_frame, reset_joints=reset_joints
      )
      if len(clip.features) < length + 2 * margin:
        raise ValueError(f"{path} too short for AMP window and boundary margins")
      # Filter all windows touching an outlier, without splicing the clip.
      valid = (
        (clip.joint_speed <= cfg.max_joint_speed)
        & (clip.angular_speed <= cfg.max_angular_speed)
        & (clip.linear_speed <= cfg.max_linear_speed)
      )
      if margin:
        valid[:margin] = False
        valid[-margin:] = False
      keep = valid.unfold(0, length, 1).all(-1)
      samples = clip.features.unfold(0, length, 1).transpose(1, 2)[keep]
      if not len(samples):
        raise ValueError(f"No valid AMP windows in {path}")
      windows.append(samples.flatten(1))
      if clip.reset_states is not None:
        centers = keep.nonzero().flatten() + length // 2
        reset_states.append(clip.reset_states[centers])
      velocities.append(
        _command_labels(clip.twist, valid, keep, length, cfg.command_window_frames)
      )
      priors.append(torch.full((len(samples),), weight / len(samples)))
    if not windows:
      raise ValueError("At least one expert clip must have positive weight")
    self.windows = torch.cat(windows).to(device)
    self.commands = torch.cat(velocities).to(device)
    self.weights = torch.cat(priors).to(device)
    self.reset_states = torch.cat(reset_states).to(device) if reset_states else None
