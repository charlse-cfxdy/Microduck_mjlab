"""Microduck walk and roller configurations with HD1910 servos."""

from pathlib import Path

import mujoco

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

_MJCF_DIR = Path(__file__).parent / "mjcf"

MICRODUCK_ACTUATED_JOINTS = (
  "left_hip_yaw",
  "left_hip_roll",
  "left_hip_pitch",
  "left_knee",
  "left_ankle",
  "neck_pitch",
  "head_pitch",
  "head_yaw",
  "head_roll",
  "right_hip_yaw",
  "right_hip_roll",
  "right_hip_pitch",
  "right_knee",
  "right_ankle",
)


def get_microduck_robot_cfg(*, rollers: bool = False) -> EntityCfg:
  """Build the walking or roller Microduck with 7.4 V BAM servos."""
  xml_path = _MJCF_DIR / ("robot_rollers.xml" if rollers else "robot_walk.xml")
  height = 0.16 if rollers else 0.14
  return EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_file(str(xml_path)),
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, height)),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        HD1910ActuatorCfg(target_names_expr=MICRODUCK_ACTUATED_JOINTS, kp_fw=5.0),
      ),
    ),
  )
