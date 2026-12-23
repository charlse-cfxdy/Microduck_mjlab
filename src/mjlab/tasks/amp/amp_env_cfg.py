"""Flat-ground AMP locomotion with body-frame commands and motion history."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
  EventTermCfg,
  MetricsTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from .mdp import observations, rewards
from .mdp.velocity_command import UniformVelocityCommandCfg


def _policy_terms(controlled: SceneEntityCfg) -> dict[str, ObservationTermCfg]:
  """Build fresh terms for each group so actor overrides cannot affect the critic."""
  return {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2)
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05)
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"biased": True, "asset_cfg": controlled},
      noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      params={"asset_cfg": controlled},
      noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "twist"}
    ),
  }


def _events(
  root_body: str,
  foot_geoms: str | tuple[str, ...],
  controlled: SceneEntityCfg,
  play: bool,
) -> dict[str, EventTermCfg]:
  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {}
        if play
        else {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.01, 0.05),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }
  if play:
    return events

  events["push_robot"] = EventTermCfg(
    func=mdp.push_by_setting_velocity,
    mode="interval",
    interval_range_s=(1.0, 3.0),
    params={
      "velocity_range": {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.4, 0.4),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-0.78, 0.78),
      },
    },
  )
  events["foot_friction"] = EventTermCfg(
    mode="startup",
    func=mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geoms),
      "operation": "abs",
      "ranges": (0.3, 1.2),
      "shared_random": True,
    },
  )
  events["encoder_bias"] = EventTermCfg(
    mode="startup",
    func=mdp.dr.encoder_bias,
    params={"asset_cfg": controlled, "bias_range": (-0.015, 0.015)},
  )
  events["base_com"] = EventTermCfg(
    mode="startup",
    func=mdp.dr.body_com_offset,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(root_body,)),
      "operation": "add",
      "ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)},
    },
  )
  return events


def make_amp_env_cfg(
  *,
  root_body: str,
  feet: tuple[str, ...],
  action_joints: tuple[str, ...],
  key_bodies: tuple[str, ...],
  foot_geoms: str | tuple[str, ...],
  min_height: float,
  command: UniformVelocityCommandCfg,
  disc_joints: tuple[str, ...] | None = None,
  history_length: int = 3,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Configure the flat velocity MDP. Robot factories supply the asset and scales."""
  if history_length < 2:
    raise ValueError("AMP requires at least two consecutive frames")
  if command.heading_command or command.rel_world_envs:
    raise ValueError("AMP windows require piecewise constant body-frame commands")
  sensors = (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="body", pattern=feet, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      reduce="netforce",
    ),
    ContactSensorCfg(
      name="nonfoot_ground_contact",
      primary=ContactMatch(mode="body", pattern=".*", entity="robot", exclude=feet),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="none",
    ),
  )

  controlled = SceneEntityCfg("robot", joint_names=action_joints)
  # Preserve the policy and value network input order when adding privileged state.
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    **_policy_terms(controlled),
    "foot_contact": ObservationTermCfg(
      func=observations.foot_contact, params={"sensor_name": "feet_ground_contact"}
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=observations.foot_contact_forces,
      params={"sensor_name": "feet_ground_contact"},
    ),
  }
  critic_terms["base_ang_vel"] = ObservationTermCfg(func=mdp.base_ang_vel)
  critic_terms["joint_pos"] = ObservationTermCfg(
    func=mdp.joint_pos_rel, params={"asset_cfg": controlled}
  )
  groups = {
    "actor": ObservationGroupCfg(
      terms=_policy_terms(controlled), enable_corruption=not play
    ),
    "critic": ObservationGroupCfg(terms=critic_terms, enable_corruption=False),
  }
  state = SceneEntityCfg(
    "robot",
    joint_names=disc_joints or action_joints,
    body_names=key_bodies,
    preserve_order=True,
  )
  for name, term in (
    (
      "amp",
      ObservationTermCfg(func=observations.motion_state, params={"asset_cfg": state}),
    ),
    ("amp_context", ObservationTermCfg(func=observations.motion_context)),
  ):
    groups[name] = ObservationGroupCfg(
      terms={"state": term}, history_length=history_length, flatten_history_dim=False
    )

  reward_terms = {
    "track_linear_velocity": RewardTermCfg(
      func=rewards.track_velocity_xy, weight=2.5, params={"std": 0.5}
    ),
    "track_angular_velocity": RewardTermCfg(
      func=rewards.track_yaw_rate, weight=2.5, params={"std": 0.5}
    ),
    "alive": RewardTermCfg(func=mdp.is_alive, weight=0.15),
    "vertical_velocity": RewardTermCfg(func=rewards.vertical_velocity, weight=-0.5),
    "body_ang_vel": RewardTermCfg(
      func=rewards.body_angular_velocity_penalty,
      weight=-0.01,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=(root_body,))},
    ),
    "flat_orientation": RewardTermCfg(func=mdp.flat_orientation_l2, weight=-0.1),
    "joint_acc": RewardTermCfg(
      func=mdp.joint_acc_l2, weight=-2e-7, params={"asset_cfg": controlled}
    ),
    "joint_limit": RewardTermCfg(
      func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": controlled}
    ),
    "energy": RewardTermCfg(
      func=mdp.electrical_power_cost, weight=-1e-6, params={"asset_cfg": controlled}
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.001),
    "undesired_contacts": RewardTermCfg(
      func=rewards.undesired_contacts,
      weight=-1.0,
      params={"sensor_name": "nonfoot_ground_contact"},
    ),
    "termination": RewardTermCfg(func=mdp.is_terminated, weight=-20.0),
  }
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane", max_init_terrain_level=5),
      sensors=sensors,
      num_envs=1,
      extent=2.0,
    ),
    observations=groups,
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=action_joints,
        scale=0.5,
        use_default_offset=True,
      ),
    },
    commands={"twist": command},
    events=_events(root_body, foot_geoms, controlled, play),
    rewards=reward_terms,
    terminations={
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
      "fell_over": TerminationTermCfg(
        func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
      ),
      "base_height": TerminationTermCfg(
        func=mdp.root_height_below_minimum, params={"minimum_height": min_height}
      ),
    },
    metrics={"mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc)},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name=root_body,
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=35,
      njmax=1500,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=int(1e9) if play else 20.0,
  )
