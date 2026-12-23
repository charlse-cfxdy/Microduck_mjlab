"""Flat-ground motion tracking for walking and roller Microduck models."""

import math

import mujoco

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg, bam_init
from mjlab.asset_zoo.robots import MICRODUCK_ACTUATED_JOINTS, get_microduck_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp.commands_microduck import (
  MicroduckRollerMotionCommandCfg,
  MicroduckWalkMotionCommandCfg,
)
from mjlab.tasks.tracking.mdp.randomization_microduck import (
  ImuMount,
  imu_anchor_orientation,
  imu_angular_velocity,
  randomize_bam_friction,
)
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.spec_config import GeomCfg
from mjlab.viewer.microduck.viewer_config_microduck import (
  microduck_scene_visuals,
  microduck_viewer_config,
)

# The first body supplies the floating-base state on reset. Track all four
# neck and head axes. Wheel rotation is unconstrained by the motion rewards.
TRACKED_BODY_NAMES = (
  "trunk_base",
  "yaw2roll",
  "hip_l",
  "upper_leg_left",
  "leg",
  "ankle_left",
  "neck",
  "neck_pitch",
  "yaw_roll_motion",
  "jaw_soft",
  "bearing_roll",
  "hip_l_2",
  "upper_leg_right",
  "leg_2",
  "ankle_right",
)
ROLLER_ANKLES = ("ankle_l_v1", "ankle_r_v1")
WALK_ANKLES = ("ankle_left", "ankle_right")
_ROLLER_LINKS: dict[str, str] = dict(zip(WALK_ANKLES, ROLLER_ANKLES, strict=True))
ROLLER_BODY_NAMES = tuple(_ROLLER_LINKS.get(name, name) for name in TRACKED_BODY_NAMES)
FOOT_COLLISION_EXPR = r"ankle_(left|right)_(toe_outer|sole_round_(inner|outer))"
WHEEL_COLLISION_EXPR = r"tire(_[234])?_rolling_cylinder"
HEAD_BODY_NAMES = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
COM_OFFSET_RANGE = (-0.003, 0.003)
MASS_INERTIA_SCALE = (0.9, 1.1)


def _walking_spec() -> mujoco.MjSpec:
  """Leave the floor and lighting to the scene without editing robot_walk.xml."""
  spec = get_microduck_robot_cfg().spec_fn()
  ground = spec.geom("ground")
  if ground is not None:
    spec.delete(ground)
  for light in list(spec.lights):
    spec.delete(light)
  return spec


def microduck_tracking_robot_cfg(*, rollers: bool = False) -> EntityCfg:
  robot = get_microduck_robot_cfg(rollers=rollers)
  if not rollers:
    robot.spec_fn = _walking_spec
  # Give the sole or tire precedence over the plane for low friction samples.
  contact_expr = WHEEL_COLLISION_EXPR if rollers else FOOT_COLLISION_EXPR
  robot.geoms = (GeomCfg(geom_names_expr=(contact_expr,), priority=1),)
  return robot


def _configure_training_randomization(cfg: ManagerBasedRlEnvCfg) -> None:
  """Apply the robot's physical and sensor uncertainties during training."""
  # World-frame velocity increments, independent of reference reset perturbations.
  push = cfg.events["push_robot"]
  push.interval_range_s = (6.0, 8.0)
  push.params["velocity_range"] = {
    "x": (-0.3, 0.3),
    "y": (-0.3, 0.3),
    "z": (-0.1, 0.1),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
  }

  # Fixed per robot. Pseudo-inertia scales mass and inertia by exp(2 * alpha).
  cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
  cfg.events["encoder_bias"].params["bias_range"] = (-0.015, 0.015)
  lo, hi = MASS_INERTIA_SCALE
  cfg.events["mass_inertia"] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
      "alpha_range": (math.log(lo) / 2, math.log(hi) / 2),
    },
  )
  cfg.events["imu_mount"] = EventTermCfg(
    func=ImuMount, mode="startup", params={"max_angle_deg": 6.0}
  )

  # Per episode. The model-field events start from the compiled XML defaults.
  cfg.events["base_com"].mode = "reset"
  cfg.events["head_com"] = EventTermCfg(
    func=dr.body_com_offset,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
      "operation": "add",
      "ranges": COM_OFFSET_RANGE,
    },
  )
  cfg.events["armature"] = EventTermCfg(
    func=dr.joint_armature,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=MICRODUCK_ACTUATED_JOINTS),
      "operation": "scale",
      "ranges": (0.9, 1.1),
    },
  )
  articulation = cfg.scene.entities["robot"].articulation
  assert articulation is not None
  servo = articulation.actuators[0]
  assert isinstance(servo, HD1910ActuatorCfg)
  # One supply per robot. Sample command latency in 5 ms physics steps.
  cfg.write_controls_on_reset = False
  servo.vin_range = (7.4, 8.0)
  servo.vin_drop_gain_range = (0.0, 0.2)  # V per N·m of total motor load.
  servo.vin_min = 7.0
  servo.delay_min_lag = 3
  servo.delay_max_lag = 6
  servo.friction_scale_range = (0.9, 1.1)
  cfg.events["bam_friction"] = EventTermCfg(func=randomize_bam_friction, mode="reset")

  # The tracking actor uses a 6D relative orientation instead of projected gravity.
  actor = cfg.observations["actor"].terms
  actor["base_ang_vel"].func = imu_angular_velocity
  actor["motion_anchor_ori_b"].func = imu_anchor_orientation
  for name in ("base_ang_vel", "motion_anchor_ori_b"):
    actor[name].delay_max_lag = 1
    actor[name].delay_update_period = 64
  actor["joint_vel"].delay_min_lag = actor["joint_vel"].delay_max_lag = 1
  for name, magnitude in (
    ("base_ang_vel", 0.03),
    ("motion_anchor_ori_b", 0.01),
    ("joint_pos", 0.001),
    ("joint_vel", 0.25),
  ):
    actor[name].noise = UniformNoiseCfg(n_min=-magnitude, n_max=magnitude)


def microduck_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  *,
  rollers: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Derive both flat variants from the common tracking task."""
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": microduck_tracking_robot_cfg(rollers=rollers)}
  cfg.scene.spec_fn = microduck_scene_visuals
  cfg.scene.env_spacing = 0.75
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=cfg.decimation,
    ),
  )
  cfg.viewer = microduck_viewer_config()
  cfg.sim.warn_solver_iterations = False

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.actuator_names = MICRODUCK_ACTUATED_JOINTS
  action.scale = {name: 0.25 for name in MICRODUCK_ACTUATED_JOINTS}

  motion_type = (
    MicroduckRollerMotionCommandCfg if rollers else MicroduckWalkMotionCommandCfg
  )
  motion = motion_type(**vars(cfg.commands["motion"]))
  cfg.commands["motion"] = motion
  motion.anchor_body_name = "trunk_base"
  motion.body_names = ROLLER_BODY_NAMES if rollers else TRACKED_BODY_NAMES
  if rollers:
    # The four wheel hinges are interleaved with the motors in robot_rollers.xml.
    servo_terms = [
      group.terms[name]
      for group in cfg.observations.values()
      for name in ("joint_pos", "joint_vel")
    ]
    for term in (*servo_terms, cfg.events["encoder_bias"], cfg.rewards["joint_limit"]):
      term.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=MICRODUCK_ACTUATED_JOINTS, preserve_order=True
      )
  # Initial offsets from the sampled reference frame, including clip wraparound.
  motion.pose_range = {
    "x": (-0.02, 0.02),
    "y": (-0.02, 0.02),
    "z": (0.0, 0.02),
    "roll": (-0.5, 0.5),
    "pitch": (-0.5, 0.5),
    "yaw": (-0.5, 0.5),
  }
  motion.velocity_range = {
    "x": (-0.3, 0.3),
    "y": (-0.3, 0.3),
    "z": (-0.1, 0.1),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
  }
  motion.joint_position_range = (-0.04, 0.04)
  cfg.events["bam_init"] = EventTermCfg(func=bam_init, mode="startup")
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
    WHEEL_COLLISION_EXPR if rollers else FOOT_COLLISION_EXPR
  )
  com = cfg.events["base_com"].params
  com["asset_cfg"].body_names = ("trunk_base",)
  com["ranges"] = COM_OFFSET_RANGE

  actor = cfg.observations["actor"]
  if has_state_estimation:
    actor.terms["motion_anchor_pos_b"].noise = UniformNoiseCfg(n_min=-0.02, n_max=0.02)
    actor.terms["base_lin_vel"].noise = UniformNoiseCfg(n_min=-0.08, n_max=0.08)
  else:
    for name in ("motion_anchor_pos_b", "base_lin_vel"):
      actor.terms.pop(name)

  cfg.rewards["motion_global_root_pos"].params["std"] = 0.05
  cfg.rewards["motion_body_pos"].params["std"] = 0.04
  cfg.rewards["motion_body_lin_vel"].params["std"] = 0.25
  cfg.rewards["self_collisions"].params["force_threshold"] = 0.5
  cfg.terminations["anchor_pos"].params["threshold"] = 0.1
  ankles = ROLLER_ANKLES if rollers else WALK_ANKLES
  cfg.terminations["ee_body_pos"].params.update(
    threshold=0.1, body_names=(*ankles, "jaw_soft")
  )

  if play:
    cfg.episode_length_s = int(1e9)
    actor.enable_corruption = False
    cfg.events.pop("push_robot")
    for name in ("anchor_pos", "anchor_ori", "ee_body_pos"):
      cfg.terminations.pop(name)
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0.0, 0.0)
    motion.sampling_mode = "start"
  else:
    _configure_training_randomization(cfg)
  return cfg
