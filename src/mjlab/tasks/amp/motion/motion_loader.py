"""Read one named tracking NPZ, selecting features in simulation order."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.amp.mdp.observations import heading_twist, motion_features
from mjlab.utils.lab_api.math import quat_apply_inverse


@dataclass(frozen=True)
class MotionSpec:
  root_body: str
  joints: tuple[str, ...]
  key_bodies: tuple[str, ...]
  history_length: int
  step_dt: float
  include_root_lin_vel: bool = False


@dataclass(frozen=True)
class MotionClip:
  """Chronological states and speeds for matching and outlier rejection."""

  features: torch.Tensor
  twist: torch.Tensor
  joint_speed: torch.Tensor
  angular_speed: torch.Tensor
  linear_speed: torch.Tensor
  reset_states: torch.Tensor | None = None


def _names(values: np.ndarray, key: str) -> list[str]:
  if values.ndim != 1 or values.dtype.kind != "U":
    raise ValueError(f"Expected a vector of strings in {key}")
  names = values.tolist()
  if len(set(names)) != len(names):
    raise ValueError(f"Duplicate names in {key}")
  return names


def load_motion(
  path: Path,
  spec: MotionSpec,
  *,
  heading_frame: bool = False,
  reset_joints: tuple[str, ...] = (),
) -> MotionClip:
  """Read body-frame (vx, vy, wz) commands and the corresponding states."""
  try:
    with np.load(path, allow_pickle=False) as data:
      if not np.isclose(data["fps"].item(), 1 / spec.step_dt):
        raise ValueError(f"Expected {1 / spec.step_dt:g} fps")
      bodies = _names(data["body_names"], "body_names")
      joints = _names(data["joint_names"], "joint_names")
      root = bodies.index(spec.root_body)
      keys = [bodies.index(name) for name in spec.key_bodies]
      ids = [joints.index(name) for name in spec.joints]
      frames = len(data["joint_pos"])

      def read(name: str, *dims: int) -> torch.Tensor:
        value = np.asarray(data[name], dtype=np.float32)
        if value.shape != (frames, *dims) or not np.isfinite(value).all():
          raise ValueError(f"Invalid {name}, expected finite {(frames, *dims)}")
        return torch.from_numpy(value)

      pos = read("body_pos_w", len(bodies), 3)
      quat = read("body_quat_w", len(bodies), 4)[:, root]
      if not torch.allclose(quat.norm(dim=-1), torch.ones(frames), atol=1e-3):
        raise ValueError("Expected unit root quaternions")
      lin = read("body_lin_vel_w", len(bodies), 3)[:, root]
      ang = read("body_ang_vel_w", len(bodies), 3)[:, root]
      q = read("joint_pos", len(joints))
      qd = read("joint_vel", len(joints))
      joint_vel = qd[:, ids]
      features = motion_features(
        pos[:, root],
        quat,
        ang,
        q[:, ids],
        joint_vel,
        pos[:, keys],
        lin if spec.include_root_lin_vel else None,
      )
      if heading_frame:
        twist = heading_twist(quat, lin, ang)
      else:
        twist = torch.cat(
          (quat_apply_inverse(quat, lin)[:, :2], quat_apply_inverse(quat, ang)[:, 2:]),
          dim=1,
        )
      reset_states = None
      if reset_joints:
        # Passive coordinates belong to simulation resets only, never to AMP.
        if "passive_joint_names" in data:
          passive = _names(data["passive_joint_names"], "passive_joint_names")
          if set(joints).intersection(passive):
            raise ValueError("Overlapping active and passive joint names")
          joints += passive
          q = torch.cat((q, read("passive_joint_pos", len(passive))), 1)
          qd = torch.cat((qd, read("passive_joint_vel", len(passive))), 1)
        order = [joints.index(name) for name in reset_joints]
        reset_states = torch.cat(
          (pos[:, root], quat, lin, ang, q[:, order], qd[:, order]), 1
        )
      return MotionClip(
        features=features,
        twist=twist,
        joint_speed=joint_vel.abs().amax(1),
        angular_speed=ang.norm(dim=1),
        linear_speed=lin.norm(dim=1),
        reset_states=reset_states,
      )
  except (KeyError, ValueError, TypeError) as exc:
    raise ValueError(f"Invalid AMP clip {path}: {exc}") from exc
