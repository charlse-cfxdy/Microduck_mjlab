"""Microduck swizzles and recovery on passive wheels."""

import math

import mujoco

from mjlab.asset_zoo.robots.microduck import (
  MICRODUCK_ACTUATED_JOINTS,
  get_microduck_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp import dr
from mjlab.managers import (
  EventTermCfg,
  MetricsTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
)
from mjlab.sensor import ContactSensorCfg
from mjlab.tasks.amp.mdp import rewards, roller_rewards
from mjlab.tasks.amp.mdp.recovery import rewards as recovery_rewards
from mjlab.tasks.amp.mdp.recovery.microduck_cfg import (
  LOCOMOTION_REWARDS,
  configure_recovery,
  servo_angles,
)
from mjlab.tasks.amp.mdp.roller_command import RollerVelocityCommandCfg
from mjlab.tasks.amp.motion.motion_dataset import MotionDatasetCfg
from mjlab.tasks.amp.motion.motion_sampler import MotionSamplerCfg
from mjlab.tasks.amp.rl.config import AmpCfg

from .walk_env_cfgs import microduck_flat_amp_env_cfg

WHEELS = ("tire", "tire_2", "tire_3", "tire_4")
WHEEL_JOINTS = (
  "passive_LF_wheel",
  "passive_LR_wheel",
  "passive_RF_wheel",
  "passive_RR_wheel",
)
TREADS = r"tire(_[234])?_rolling_cylinder"
ANKLES = ("ankle_l_v1", "ankle_r_v1")
SKATING_CLIP = "motions/tracking/microduck/npz/roller_50fps/roller_skating.npz"
# 1.14 s velocity window at 50 Hz.
STRIDE_STEPS = 57


def _roller_spec() -> mujoco.MjSpec:
  """Load robot_rollers.xml and let the scene set its simulation options."""
  spec = get_microduck_robot_cfg(rollers=True).spec_fn()
  # MjSpec.attach discards child options. Apply these in MujocoCfg below.
  defaults = mujoco.MjSpec().option
  spec.option.integrator = defaults.integrator
  spec.option.cone = defaults.cone
  spec.option.impratio = defaults.impratio
  return spec


def microduck_roller_velocity_command_cfg(
  play: bool = False,
) -> RollerVelocityCommandCfg:
  return RollerVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(10.0, 12.0),
    rel_standing_envs=0.10,
    enable_single_axis_sampling=False,
    ranges=RollerVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.25, 0.55),
      lin_vel_y=(0.0, 0.0),
      ang_vel_z=(-0.5, 0.5),
    ),
    debug_vis=True,
    viz=RollerVelocityCommandCfg.VizCfg(z_offset=0.16, scale=0.1),
    wheel_bodies=WHEELS,
    wheel_joints=WHEEL_JOINTS,
    reference_start_probability=0.0 if play else 0.8,
    window_steps=STRIDE_STEPS,
  )


def microduck_roller_amp_cfg() -> AmpCfg:
  return AmpCfg(
    dataset=MotionDatasetCfg(
      motion_dir=SKATING_CLIP,
      boundary_margin_s=0.04,
      command_window_frames=STRIDE_STEPS,
      heading_frame=True,
      max_linear_speed=3.0,
      max_angular_speed=8.0,
      max_joint_speed=30.0,
    ),
    sampler=MotionSamplerCfg(
      conditional_sampling=True,
      tolerance=(0.04, 0.02, 0.06),
      top_k=256,
      temperature=0.15,
    ),
    task_weight=0.55,
    style_scale=5.0,
    learning_rate=1e-5,
    discriminator_updates=5,
  )


def _configure_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  for sensor in cfg.scene.sensors:
    if not isinstance(sensor, ContactSensorCfg):
      continue
    if sensor.name == "feet_ground_contact":
      sensor.primary.pattern = WHEELS
      sensor.fields = ("found", "force", "pos")
      sensor.track_air_time = False
      sensor.history_length = 0
    elif sensor.name == "nonfoot_ground_contact":
      sensor.primary.exclude = WHEELS
  cfg.observations["critic"].terms["wheel_vel"] = ObservationTermCfg(
    func=mdp.joint_vel_rel,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=WHEEL_JOINTS, preserve_order=True
      )
    },
  )
  cfg.observations["amp"].terms["state"].params = {
    "asset_cfg": SceneEntityCfg(
      "robot",
      joint_names=MICRODUCK_ACTUATED_JOINTS,
      body_names=(*ANKLES, "hip_l", "hip_l_2"),
      preserve_order=True,
    ),
    "include_root_lin_vel": True,
  }
  for group in ("amp", "amp_context"):
    cfg.observations[group].history_length = 5


def _configure_training_randomization(cfg: ManagerBasedRlEnvCfg) -> None:
  events = cfg.events
  events.pop("push_robot")
  events["reset_base"].params.update(pose_range={}, velocity_range={})
  events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  events["mass_inertia"].params["alpha_range"] = (
    math.log(0.95) / 2,
    math.log(1.05) / 2,
  )
  events["imu_mount"].params["max_angle_deg"] = 3.0
  for key in ("base_com", "head_com"):
    events[key].params["ranges"] = (-0.002, 0.002)

  # Independent draws shared by the four treads. Keep torsion at its XML value.
  events["foot_friction"].params.update(
    asset_cfg=SceneEntityCfg("robot", geom_names=TREADS), ranges=(0.8, 1.2)
  )
  events["rolling_friction"] = EventTermCfg(
    func=dr.geom_friction,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=TREADS),
      "axes": [2],
      "operation": "scale",
      "ranges": (0.8, 1.2),
      "shared_random": True,
    },
  )
  events["wheel_damping"] = EventTermCfg(
    func=dr.joint_damping,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS),
      "operation": "scale",
      "ranges": (0.8, 1.2),
      "shared_random": True,
    },
  )


def _configure_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  terms = cfg.rewards
  for name in (
    "feet_slide",
    "swing_feet_clearance",
    "feet_air_time_positive_biped",
    "short_swing_landings",
    "flat_orientation",
    "track_linear_velocity",
    "track_angular_velocity",
  ):
    del terms[name]
  del cfg.metrics["landings_per_s"]
  for axis, (name, weight, std) in enumerate(
    (("vx", 3.5, 0.06), ("vy", 0.8, 0.035), ("yaw_rate", 1.5, 0.20))
  ):
    terms[f"track_{name}"] = RewardTermCfg(
      func=roller_rewards.track_velocity,
      weight=weight,
      params={"axis": axis, "std": std, "instant_weight": 0.05},
    )
    for suffix, averaged in (("mae", False), ("window_mae", True)):
      cfg.metrics[f"{name}_{suffix}"] = MetricsTermCfg(
        func=roller_rewards.velocity_error,
        params={"axis": axis, "averaged": averaged},
      )
  terms["action_rate_l2"].weight = -0.003
  terms["body_ang_vel"].weight = -0.05
  terms["alive"].weight = 0.3
  for name, weight in (
    ("wheel_lateral_slip", -0.5),
    ("wheel_rolling_slip", -0.2),
    ("wheel_air_time_ratio", -0.8),
  ):
    terms[name] = RewardTermCfg(
      func=roller_rewards.measure, weight=weight, params={"name": name}
    )
  for name, quantity, lower, upper, scale, weight in (
    ("trunk_pitch", "trunk_pitch", -0.05, 0.38, 1.0, -0.3),
    ("feet_too_near", "feet_separation", 0.09, None, 0.05, -0.5),
    ("feet_too_far", "feet_separation", None, 0.16, 0.05, -0.5),
  ):
    terms[name] = RewardTermCfg(
      func=roller_rewards.outside_range,
      weight=weight,
      params={"name": quantity, "lower": lower, "upper": upper, "scale": scale},
    )
  terms["support_leg_switch"] = RewardTermCfg(
    func=roller_rewards.support_leg_switch,
    weight=1.0,
    params={
      "minimum": 0.30,
      "target": 0.57,
      "maximum": 0.90,
      "warmup_steps": (5000, 32000),
    },
  )
  terms["single_support_duration"] = RewardTermCfg(
    func=roller_rewards.single_support_duration, weight=0.3, params={"target": 0.13}
  )
  terms["persistent_foot_offset"] = RewardTermCfg(
    func=rewards.WindowedForwardBias,
    weight=-0.1,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=ANKLES, preserve_order=True),
      "command_name": "twist",
      "quantity": "foot_offset",
      "window_steps": STRIDE_STEPS,
      "min_forward_speed": 0.05,
      "max_lateral_speed": 0.02,
      "max_yaw_rate": 0.06,
      "tolerance": 0.015,
      "scale": 0.05,
    },
  )
  for name in (
    "wheel_lateral_slip",
    "wheel_rolling_slip",
    "wheel_air_time_ratio",
    "support_switch_rate",
    "left_support_ratio",
    "right_support_ratio",
    "double_support_ratio",
    "flight_ratio",
    "feet_separation",
    "trunk_pitch",
    "wheel_speed",
  ):
    cfg.metrics[name] = MetricsTermCfg(
      func=roller_rewards.measure, params={"name": name}
    )


def microduck_roller_flat_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Derive from a fresh Walk task, retaining its 14 BAM servo and actor settings."""
  cfg = microduck_flat_amp_env_cfg(play=play)
  robot = cfg.scene.entities["robot"]
  robot.spec_fn = _roller_spec
  robot.geoms = ()
  robot.init_state.pos = (0.0, 0.0, 0.13253)
  robot.init_state.joint_pos = {
    ".*_hip_pitch": -0.33,
    ".*_knee": -0.25,
    ".*_ankle": 0.58,
    "neck_pitch": -0.349,
    "head_pitch": 0.349,
  }
  cfg.commands["twist"] = microduck_roller_velocity_command_cfg(play=play)
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 1000
  cfg.sim.mujoco.integrator = "implicitfast"
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 20
  _configure_observations(cfg)
  _configure_rewards(cfg)
  if not play:
    cfg.scene.num_envs = 2048
    _configure_training_randomization(cfg)
  return cfg


# Roller Recovery

# On rollers, splay the skates while tucking, then extend both legs and
# counterbalance with the neck before handing control to the skating policy.
ROLLER_TUCK = servo_angles(
  (0.23, 0.04, -1.37, -1.39, -0.89),
  (1.05, 0.49, 0.0, 0.0),
  (-0.23, -0.04, -1.37, -1.39, -0.89),
)
ROLLER_RISE = servo_angles(
  (0.26, 0.04, -0.13, -0.06, 0.54),
  (-0.75, -0.09, 0.0, 0.0),
  (-0.26, -0.04, -0.13, -0.06, 0.54),
)

SKATING_ONLY_REWARDS = (
  *LOCOMOTION_REWARDS,
  "track_vx",
  "track_vy",
  "track_yaw_rate",
  "wheel_lateral_slip",
  "wheel_rolling_slip",
  "wheel_air_time_ratio",
  "trunk_pitch",
  "feet_too_near",
  "feet_too_far",
  "support_leg_switch",
  "single_support_duration",
)


def microduck_roller_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Recover on free-spinning wheels, then resume skating."""
  cfg = microduck_roller_flat_amp_env_cfg(play=play)
  cfg.rewards["persistent_foot_offset"].func = recovery_rewards.SkatingForwardBias
  configure_recovery(
    cfg,
    play=play,
    low_height=0.09,
    upright_height=0.103,
    height_ceiling=0.13,
    locomotion_rewards=SKATING_ONLY_REWARDS,
  )
  return cfg
