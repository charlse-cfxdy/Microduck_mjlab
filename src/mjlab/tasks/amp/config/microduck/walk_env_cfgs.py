"""Microduck flat walking and its optional fall recovery task."""

import math

import mujoco

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg, bam_init
from mjlab.asset_zoo.robots.microduck import (
  MICRODUCK_ACTUATED_JOINTS,
  get_microduck_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.amp.amp_env_cfg import make_amp_env_cfg
from mjlab.tasks.amp.mdp import metrics, rewards
from mjlab.tasks.amp.mdp.randomization_microduck import (
  ImuMount,
  imu_angular_velocity,
  imu_projected_gravity,
  randomize_bam_friction,
)
from mjlab.tasks.amp.mdp.recovery import rewards as recovery_rewards
from mjlab.tasks.amp.mdp.recovery.microduck_cfg import (
  LOCOMOTION_REWARDS,
  POSE_JOINTS,
  configure_recovery,
)
from mjlab.tasks.amp.mdp.velocity_command import UniformVelocityCommandCfg
from mjlab.tasks.amp.motion.motion_dataset import MotionDatasetCfg
from mjlab.tasks.amp.motion.motion_sampler import MotionSamplerCfg
from mjlab.tasks.amp.rl.config import AmpCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.spec_config import GeomCfg
from mjlab.viewer import ViewerConfig

FOOT_COLLISION_EXPR = r"ankle_(left|right)_(toe_outer|sole_round_(inner|outer))"
FEET = ("ankle_left", "ankle_right")
FOOT_SITES = ("left_foot", "right_foot")
HEAD_BODY_NAMES = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
COM_OFFSET_RANGE = (-0.003, 0.003)
MASS_INERTIA_SCALE = (0.9, 1.1)
BASE_VELOCITY_RANGE = {
  "x": (-0.3, 0.3),
  "y": (-0.3, 0.3),
  "z": (-0.1, 0.1),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}
# One left-right cycle in walk_sim lasts about 0.5 s at 50 Hz.
STRIDE_STEPS = 25


def _walking_spec() -> mujoco.MjSpec:
  """Leave the floor and lighting to the scene without editing robot_walk.xml."""
  spec = get_microduck_robot_cfg().spec_fn()
  ground = spec.geom("ground")
  if ground is not None:
    spec.delete(ground)
  for light in list(spec.lights):
    spec.delete(light)
  return spec


def _scene_visuals(spec: mujoco.MjSpec) -> None:
  """Keep the native viewer's world axes below the walking robot's trunk."""
  spec.visual.scale.framelength = 0.65
  spec.visual.scale.framewidth = 0.04


def _configure_training_randomization(cfg: ManagerBasedRlEnvCfg) -> None:
  """Apply the robot's physical and sensor uncertainties during training."""
  # Perturb the standing pose and sample pushes independently.
  reset = cfg.events["reset_base"].params
  reset["pose_range"] = {
    "x": (-0.02, 0.02),
    "y": (-0.02, 0.02),
    "z": (0.0, 0.02),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.5, 0.5),
  }
  reset["velocity_range"] = BASE_VELOCITY_RANGE.copy()
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.04, 0.04)

  push = cfg.events["push_robot"]
  push.interval_range_s = (6.0, 8.0)
  push.params["velocity_range"] = BASE_VELOCITY_RANGE.copy()

  # Fixed per robot. Pseudo-inertia scales mass and inertia by exp(2 * alpha).
  cfg.events["foot_friction"].params["ranges"] = (0.3, 0.9)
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
  cfg.events["base_com"].params["ranges"] = COM_OFFSET_RANGE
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

  # Keep measurement errors out of the critic and the discriminator.
  actor = cfg.observations["actor"].terms
  actor["base_ang_vel"].func = imu_angular_velocity
  actor["projected_gravity"].func = imu_projected_gravity
  actor["base_ang_vel"].params = {"sensor_name": "robot/imu_ang_vel"}
  # Include zero-lag feedback as used by play. Keep each lag for a block of steps.
  for name in ("base_ang_vel", "projected_gravity", "joint_vel"):
    actor[name].delay_max_lag = 1
    actor[name].delay_update_period = 64
  for name, magnitude in (
    ("base_ang_vel", 0.03),
    ("projected_gravity", 0.01),
    ("joint_pos", 0.001),
    ("joint_vel", 0.25),
  ):
    actor[name].noise = UniformNoiseCfg(n_min=-magnitude, n_max=magnitude)


def microduck_velocity_command_cfg(play: bool = False) -> UniformVelocityCommandCfg:
  """Body-frame commands shared by training, playback and the expert lookup grid."""
  return UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(5.0, 8.0),
    rel_standing_envs=0.1 if play else 0.15,
    enable_single_axis_sampling=True,
    # Fractions of non-standing commands. Keep mixed turns and translations too.
    rel_longitudinal_envs=0.0 if play else 0.20,
    rel_lateral_envs=0.0 if play else 0.25,
    rel_yaw_envs=0.0 if play else 0.15,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.15, 0.20),
      lin_vel_y=(-0.1, 0.1),
      ang_vel_z=(-1.0, 1.0),
    ),
    viz=UniformVelocityCommandCfg.VizCfg(z_offset=0.16, scale=0.1),
  )


def microduck_amp_cfg() -> AmpCfg:
  """Expert filtering, velocity matching and reward mixing for ablations."""
  return AmpCfg(
    dataset=MotionDatasetCfg(
      motion_dir="motions/tracking/microduck/npz/loco_50fps",
      boundary_margin_s=0.04,
      command_window_frames=STRIDE_STEPS,
      max_linear_speed=3.0,
      max_angular_speed=8.0,
      max_joint_speed=30.0,
      weights={"walk_sim": 1.0},
    ),
    sampler=MotionSamplerCfg(
      conditional_sampling=True,
      # Maximum differences from the grid center in vx, vy (m/s) and wz (rad/s).
      tolerance=(0.075, 0.045, 0.35),
      top_k=256,
      temperature=0.15,
    ),
    task_weight=0.6,
    style_scale=5.0,
    # Slow down separation of the small expert library from policy rollouts.
    learning_rate=1e-5,
    discriminator_updates=5,
  )


def _configure_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """Microduck walking rewards. Keep site order aligned with the contact channels."""
  sensor = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
  assert isinstance(sensor, ContactSensorCfg)
  sensor.track_air_time = True
  sensor.history_length = 3
  # Nonfoot ground contacts miss legs bracing against the battery and torso.
  leg_trunk = ContactSensorCfg(
    name="leg_trunk_contact",
    primary=ContactMatch(
      mode="body",
      pattern=("upper_leg_left", "leg", "upper_leg_right", "leg_2"),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="trunk_base", entity="robot"),
    fields=("force",),
    reduce="maxforce",
    history_length=cfg.decimation,
  )
  cfg.scene.sensors = (*cfg.scene.sensors, leg_trunk)
  feet = SceneEntityCfg("robot", site_names=FOOT_SITES, preserve_order=True)
  joints = SceneEntityCfg("robot", joint_names=MICRODUCK_ACTUATED_JOINTS)
  foot_contact = {
    "asset_cfg": feet,
    "sensor_name": sensor.name,
    "contact_threshold": 1.0,  # N
  }
  movement = {
    "command_name": "twist",
    "command_threshold": 0.01,  # m/s
    "yaw_threshold": 0.10,  # rad/s
  }

  # Let the trunk accelerate and decelerate within a stride. Stops stay immediate.
  tracking = {"window_steps": STRIDE_STEPS, "instant_weight": 0.05}
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=rewards.WindowedVelocityTracking,
    weight=3.0,
    params={**tracking, "std": 0.06, "std_y": 0.04},
  )
  cfg.rewards["track_angular_velocity"] = RewardTermCfg(
    func=rewards.WindowedVelocityTracking,
    weight=2.5,
    params={**tracking, "std": 0.24, "yaw": True},
  )
  cfg.rewards["action_rate_l2"].weight = -0.002
  cfg.rewards["leg_trunk_contact"] = RewardTermCfg(
    func=rewards.contact_fraction,
    weight=-0.8,
    params={"sensor_name": leg_trunk.name, "force_threshold": 0.5},
  )
  # A stationary, loaded servo still draws current even at zero mechanical power.
  cfg.rewards["joint_torques_l2"] = RewardTermCfg(
    func=mdp.joint_torques_l2, weight=-0.02
  )
  cfg.rewards["joint_vel_l2"] = RewardTermCfg(
    func=mdp.joint_vel_l2, weight=-2e-5, params={"asset_cfg": joints}
  )
  cfg.rewards["stand_still_joint_deviation_l1"] = RewardTermCfg(
    func=rewards.stand_still_joint_deviation_l1,
    weight=-0.1,
    params={"asset_cfg": joints, **movement},
  )
  cfg.rewards["feet_slide"] = RewardTermCfg(
    func=rewards.feet_slide,
    weight=-0.1,
    params=foot_contact,
  )
  cfg.rewards["swing_feet_clearance"] = RewardTermCfg(
    func=rewards.swing_feet_clearance,
    weight=-0.2,
    params={
      **foot_contact,
      "target_height": 0.005,  # Sole sites are about 24 mm below ankle origins.
      "velocity_threshold": 0.1,
    },
  )
  cfg.rewards["feet_air_time_positive_biped"] = RewardTermCfg(
    func=rewards.feet_air_time_positive_biped,
    weight=3.0,
    params={
      "sensor_name": sensor.name,
      **movement,
      "threshold": 0.20,  # Cap the incentive to hold one foot up.
    },
  )
  cfg.rewards["short_swing_landings"] = RewardTermCfg(
    func=rewards.short_swing_landings,
    weight=-0.8,
    params={"sensor_name": sensor.name, "min_air_time": 0.14},
  )
  cfg.metrics["landings_per_s"] = MetricsTermCfg(
    func=metrics.landings_per_second, params={"sensor_name": sensor.name}
  )
  # Report both instantaneous and stride-averaged errors for each velocity axis.
  for axis, name in enumerate(("vx", "vy", "yaw_rate")):
    cfg.metrics[f"{name}_mae"] = MetricsTermCfg(
      func=metrics.twist_abs_error, params={"axis": axis}
    )
    cfg.metrics[f"{name}_window_mae"] = MetricsTermCfg(
      func=metrics.window_abs_error, params={"axis": axis}
    )


def microduck_flat_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_amp_env_cfg(
    root_body="trunk_base",
    feet=FEET,
    action_joints=MICRODUCK_ACTUATED_JOINTS,
    key_bodies=(*FEET, "hip_l", "hip_l_2"),
    foot_geoms=FOOT_COLLISION_EXPR,
    min_height=0.08,
    command=microduck_velocity_command_cfg(play=play),
    history_length=3,
    play=play,
  )
  _configure_rewards(cfg)
  robot = get_microduck_robot_cfg()
  robot.spec_fn = _walking_spec
  robot.geoms = (GeomCfg(geom_names_expr=(FOOT_COLLISION_EXPR,), priority=1),)
  # Symmetrize the stationary ends of walk_sim. Leave ~2 mm of sole clearance.
  robot.init_state.pos = (0.0, 0.0, 0.119)
  robot.init_state.joint_pos = {
    "left_hip_roll": -0.09,
    "right_hip_roll": 0.09,
    ".*_hip_pitch": -0.45,
    ".*_knee": -0.01,
    ".*_ankle": 0.455,
    "neck_pitch": -0.135,
    "head_pitch": 0.41,
  }
  cfg.scene.entities = {"robot": robot}
  cfg.scene.spec_fn = _scene_visuals
  cfg.scene.env_spacing = 0.75
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="trunk_base",
    distance=0.55,
    elevation=-12.0,
    azimuth=120.0,
    fovy=50.0,
  )
  cfg.sim.njmax = 250
  cfg.sim.warn_solver_iterations = False
  cfg.events["bam_init"] = EventTermCfg(func=bam_init, mode="startup")
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = {name: 0.25 for name in MICRODUCK_ACTUATED_JOINTS}
  if not play:
    _configure_training_randomization(cfg)
  return cfg


# Walk Recovery

WALK_ONLY_REWARDS = (
  *LOCOMOTION_REWARDS,
  "feet_slide",
  "swing_feet_clearance",
  "feet_air_time_positive_biped",
  "short_swing_landings",
)


TUCK = {
  name: angle
  for group, angle in zip(POSE_JOINTS, (-1.40, -1.13, 0.00, 1.22, 0.40), strict=True)
  for name in group
}


def microduck_walk_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Extend Walk with ground starts and a walking-only motion prior."""
  cfg = microduck_flat_amp_env_cfg(play=play)
  for name in ("track_linear_velocity", "track_angular_velocity"):
    cfg.rewards[name].func = recovery_rewards.WalkingVelocityTracking
  configure_recovery(
    cfg,
    play=play,
    low_height=0.08,
    upright_height=0.09,
    height_ceiling=0.115,
    locomotion_rewards=WALK_ONLY_REWARDS,
  )
  return cfg
