"""Ground starts, roll demonstrations and recovery rewards shared by Microduck gaits."""

from mjlab.asset_zoo.robots.microduck import MICRODUCK_ACTUATED_JOINTS
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  CurriculumTermCfg,
  EventTermCfg,
  MetricsTermCfg,
  RewardTermCfg,
  TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ..roller_command import RollerVelocityCommandCfg
from ..velocity_command import UniformVelocityCommandCfg
from . import rewards
from .curriculum import recovery_curriculum
from .events import GroundStarts
from .state import RecoveryVelocityCommandCfg, RollerRecoveryVelocityCommandCfg
from .terminations import recovery_timeout

# Crouch, prone, supine, right side down, left side down. The rest start upright.
START_PROBS = (0.10, 0.20, 0.12, 0.09, 0.09)
CROUCH_ANGLES = {
  f"{side}_{joint}": angle
  for side in ("left", "right")
  for joint, angle in (("hip_pitch", -0.48), ("knee", -1.30), ("ankle", 0.60))
}

# Joint groups for each symmetric pose in the prone curriculum.
POSE_JOINTS = (
  ("left_hip_pitch", "right_hip_pitch"),
  ("left_knee", "right_knee"),
  ("left_ankle", "right_ankle"),
  ("neck_pitch",),
  ("head_pitch",),
)


def servo_angles(
  left: tuple[float, ...], head: tuple[float, ...], right: tuple[float, ...]
) -> dict[str, float]:
  """Left leg, neck/head, right leg, in active joint order."""
  return dict(zip(MICRODUCK_ACTUATED_JOINTS, (*left, *head, *right), strict=True))


def _mirror(pose: dict[str, float]) -> dict[str, float]:
  result = {}
  for name, angle in pose.items():
    side, joint = name.split("_", 1)
    other = {"left": "right", "right": "left"}.get(side, side) + "_" + joint
    result[other] = -angle if name.endswith(("_yaw", "_roll")) else angle
  return result


# Absolute servo targets for simulated demonstrations only. Keep one turn
# direction for symmetric supine observations to avoid averaging opposite actions.
BACK_BRACE = servo_angles(
  (-0.02, 0.09, -0.50, -0.30, 0.45),
  (0.48, -0.11, 0.40, 0.05),
  (0.20, -0.26, 1.40, 0.90, 0.91),
)
BACK_TURN = servo_angles(
  (-0.32, -0.32, -0.22, -0.92, 0.58),
  (-0.96, 0.12, -0.92, 0.04),
  (0.41, 0.13, -0.29, -0.76, 0.06),
)
RIGHT_BRACE = servo_angles(
  (-0.19, 0.27, -0.66, -0.46, 0.50),
  (-0.79, 0.44, 1.00, -0.38),
  (0.30, 0.06, -0.33, -0.32, 0.28),
)
RIGHT_TURN = servo_angles(
  (-0.12, -0.24, 0.25, -0.89, -0.04),
  (-0.24, -0.19, 0.11, 0.36),
  (-0.06, 0.32, -0.02, -0.46, -0.76),
)
BRACE = (BACK_BRACE, RIGHT_BRACE, _mirror(RIGHT_BRACE))
TURN = (BACK_TURN, RIGHT_TURN, _mirror(RIGHT_TURN))

# A stalled, head-loaded pose observed in v2 and its reflection.
LEAN = servo_angles(
  (-0.38, 0.23, -1.32, -0.18, 0.81),
  (0.96, 0.65, -0.35, 0.29),
  (-0.21, 0.02, -0.71, -0.26, 0.66),
)
LEAN_POSES = ((42, 52, LEAN), (-42, 52, _mirror(LEAN)))
JOINT_NOISE = servo_angles(
  (0.13, 0.12, 0.58, 0.65, 0.52),
  (0.57, 0.57, 0.74, 0.28),
  (0.13, 0.12, 0.58, 0.65, 0.52),
)

# Gradually remove the tuck until the final flat start used for evaluation.
# Each row contains a pitch range in degrees and joint angles in radians.
FRONT_POSES = (
  ((32, 45), (-1.18, -0.65, 0.28, -0.16, -0.08)),
  ((40, 52), (-1.22, -0.83, 0.14, -0.30, -0.28)),
  ((48, 59), (-1.38, -0.82, 0.23, -0.47, 0.13)),
  ((54, 65), (-1.36, -0.95, 0.05, 0.70, 0.10)),
  ((60, 73), (-1.30, -1.00, 0.05, 0.85, 0.10)),
  ((68, 81), (-1.22, -0.90, 0.12, 0.65, 0.20)),
  ((76, 90), (-1.10, -0.75, 0.20, 0.45, 0.25)),
  ((84, 90), (-0.90, -0.50, 0.30, 0.25, 0.30)),
  ((88, 90), (-0.68, -0.25, 0.38, 0.05, 0.35)),
  ((90, 90), ()),
)

LOCOMOTION_REWARDS = (
  "alive",
  "vertical_velocity",
  "body_ang_vel",
  "leg_trunk_contact",
  "undesired_contacts",
  "stand_still_joint_deviation_l1",
)


def configure_recovery(
  cfg: ManagerBasedRlEnvCfg,
  *,
  play: bool,
  low_height: float,
  upright_height: float,
  height_ceiling: float,
  locomotion_rewards: tuple[str, ...],
) -> None:
  """Apply the shared recovery settings to a fresh Walk or Roller configuration."""
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  command_cls = (
    RollerRecoveryVelocityCommandCfg
    if isinstance(twist, RollerVelocityCommandCfg)
    else RecoveryVelocityCommandCfg
  )
  cfg.commands["twist"] = command_cls(
    **vars(twist),
    fall_angle_deg=40.0,
    low_height=low_height,
    upright_angle_deg=25.0,
    upright_height=upright_height,
    height_ceiling=height_ceiling,
    min_fallen_s=0.5,
    settle_s=0.2,
    confirm_s=0.6,
    timeout_s=8.0,
    head_support_n=0.4,
    support_s=0.04,
    prone_s=0.06,
    stall_s=0.5,
  )

  head = ContactSensorCfg(
    name="head_floor",
    primary=ContactMatch(mode="body", pattern="jaw_soft", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
    history_length=cfg.decimation,
  )
  cfg.scene.sensors = (*cfg.scene.sensors, head)
  cfg.observations["amp_context"].terms["state"].func = rewards.recovery_context
  cfg.terminations.pop("fell_over")
  cfg.terminations.pop("base_height")
  cfg.terminations["recovery_timeout"] = TerminationTermCfg(func=recovery_timeout)
  cfg.curriculum["recovery"] = CurriculumTermCfg(
    func=recovery_curriculum,
    params={
      "last_level": len(FRONT_POSES) - 1,
      "min_samples": 256,
      "min_iterations": 200,
      "promote_rate": 0.45,
    },
  )
  # Overwrite the ordinary locomotion reset only for sampled recovery environments.
  cfg.events["recovery_start"] = EventTermCfg(
    func=GroundStarts,
    mode="reset",
    params={
      "crouch_angles": CROUCH_ANGLES.copy(),
      "crouch_pitch": 0.65,
      "bank_size": 128,
      "clearance": (0.002, 0.006),
      "pose_joints": POSE_JOINTS,
      "front_poses": FRONT_POSES,
      "joint_noise": JOINT_NOISE,
      "lean_poses": LEAN_POSES,
      "lean_prob": 0.0 if play else 0.25,
      "varied": not play,
      "start_probs": START_PROBS,
      "previous_prob": 0.0 if play else 0.20,
      "full_prob": 1.0 if play else 0.10,
    },
  )

  for name in locomotion_rewards:
    term = cfg.rewards[name]
    term.params["term"] = term.func
    term.func = rewards.walking_only
  cfg.rewards.update(
    # Shaping is exclusive to the sampled start. Each subsequent entry
    # into recovery costs 0.5 at 50 Hz and cannot replenish any bonus.
    walk_fall=RewardTermCfg(func=rewards.walk_fall, weight=-25.0),
    upright_progress=RewardTermCfg(func=rewards.upright_progress, weight=75.0),
    height_progress=RewardTermCfg(func=rewards.height_progress, weight=300.0),
    head_support=RewardTermCfg(func=rewards.head_support, weight=10.0),
    rolled_prone=RewardTermCfg(func=rewards.rolled_prone, weight=25.0),
    prone_stall=RewardTermCfg(func=rewards.prone_stall, weight=-0.75),
    fallen_tax=RewardTermCfg(func=rewards.fallen_tax, weight=-0.35),
    recovery_success=RewardTermCfg(func=rewards.recovery_success, weight=50.0),
    joint_torque_rate_l2=RewardTermCfg(func=rewards.torque_rate, weight=-0.002),
  )
  cfg.metrics.update(
    recovery_fraction=MetricsTermCfg(func=rewards.recovering),
    walk_falls=MetricsTermCfg(func=rewards.walk_fall, reduce="sum"),
    recovery_attempts=MetricsTermCfg(func=rewards.attempts, reduce="sum"),
    recovery_successes=MetricsTermCfg(func=rewards.recovered, reduce="sum"),
  )
