"""Microduck servo references with optional free-rolling wheel state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mjlab.asset_zoo.robots import MICRODUCK_ACTUATED_JOINTS
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands_passive import (
  PassiveJointMotionCommand,
  PassiveJointMotionLoader,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

WHEEL_JOINT_NAMES = (
  "passive_LF_wheel",
  "passive_LR_wheel",
  "passive_RF_wheel",
  "passive_RR_wheel",
)


class MicroduckRollerMotionLoader(PassiveJointMotionLoader):
  active_joint_names = MICRODUCK_ACTUATED_JOINTS
  passive_joint_names = WHEEL_JOINT_NAMES


class MicroduckRollerMotionCommand(PassiveJointMotionCommand):
  loader_type = MicroduckRollerMotionLoader


@dataclass(kw_only=True)
class MicroduckRollerMotionCommandCfg(MotionCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> MicroduckRollerMotionCommand:
    return MicroduckRollerMotionCommand(self, env)


@dataclass(kw_only=True)
class MicroduckWalkMotionCommandCfg(MotionCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
    # Both clips contain 14 servo columns, but their body indexing differs.
    with np.load(self.motion_file, allow_pickle=False) as data:
      if "passive_joint_names" in data:
        raise ValueError("Use the Microduck-Roller task for a roller motion file")
    return super().build(env)
