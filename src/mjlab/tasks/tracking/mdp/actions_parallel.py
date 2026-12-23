"""Reference-centered joint actions for robots with parallel mechanisms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class ParallelJointPositionActionCfg(JointPositionActionCfg):
  """Replace selected position offsets with the current motion reference.

  Selected joints use ``reference_pos + action * scale``; other joints retain
  the parent action's default-pose or configured offset. Clipping applies to
  the resulting position target, as for ``JointPositionActionCfg``.
  """

  command_name: str = "motion"
  """Motion command supplying reference joint positions."""

  reference_joint_names: tuple[str, ...]
  """Names of all columns in the command's ``joint_pos`` array, in order."""

  residual_joint_names: tuple[str, ...]
  """Controlled joints whose offsets follow the reference, using exact names."""

  def __post_init__(self) -> None:
    super().__post_init__()
    for label, names in (
      ("reference_joint_names", self.reference_joint_names),
      ("residual_joint_names", self.residual_joint_names),
    ):
      if not names or len(set(names)) != len(names):
        raise ValueError(f"{label} must be nonempty and contain unique names")
    missing = set(self.residual_joint_names) - set(self.reference_joint_names)
    if missing:
      raise ValueError(f"Residual joints missing from reference: {sorted(missing)}")

  def build(self, env: ManagerBasedRlEnv) -> ParallelJointPositionAction:
    return ParallelJointPositionAction(self, env)


class ParallelJointPositionAction(JointPositionAction):
  """Snapshot reference offsets once per control step, before physics advances.

  No reference history is retained: the next call to ``process_actions`` uses
  the command's current frames after resets, resampling, or manual seeking.
  The inherited application path preserves encoder-bias compensation and
  actuator delays, and holds the processed target throughout decimation.
  """

  def __init__(self, cfg: ParallelJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    command = env.command_manager.get_term(cfg.command_name)
    if not isinstance(command, MotionCommand):
      raise TypeError(f"Command {cfg.command_name!r} must be a MotionCommand")
    if command.cfg.entity_name != cfg.entity_name:
      raise ValueError("Reference command and action must control the same entity")
    self._command = command
    missing = set(cfg.residual_joint_names) - set(self.target_names)
    if missing:
      raise ValueError(f"Residual joints are not controlled: {sorted(missing)}")
    self._residual_ids = torch.tensor(
      [self.target_names.index(name) for name in cfg.residual_joint_names],
      dtype=torch.long,
      device=self.device,
    )
    self._reference_ids = torch.tensor(
      [cfg.reference_joint_names.index(name) for name in cfg.residual_joint_names],
      dtype=torch.long,
      device=self.device,
    )
    self._reference_shape = (self.num_envs, len(cfg.reference_joint_names))
    # The parent also supports scalar offsets when use_default_offset=False.
    # Materialize one tensor so selected columns can be updated in place.
    if not isinstance(self._offset, torch.Tensor):
      self._offset = torch.full_like(self._raw_actions, self._offset)
    self._reference_positions()

  def _reference_positions(self) -> torch.Tensor:
    positions = self._command.joint_pos
    expected = self._reference_shape
    if positions.shape != expected:
      raise ValueError(
        f"Reference joint_pos must have shape {expected}; got {tuple(positions.shape)}"
      )
    return positions

  def process_actions(self, actions: torch.Tensor) -> None:
    reference = self._reference_positions()
    assert isinstance(self._offset, torch.Tensor)
    self._offset[:, self._residual_ids] = reference[:, self._reference_ids]
    super().process_actions(actions)
