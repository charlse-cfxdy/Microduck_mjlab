"""Check Microduck reward gates on known commands, foot speeds and contacts."""

import math
from unittest.mock import MagicMock

import pytest
import torch

from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.tasks.amp.mdp import rewards
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz

TASK = "Mjlab-AMP-Flat-Microduck"


def test_velocity_tracking_uses_axis_specific_widths():
  term = load_env_cfg(TASK).rewards["track_linear_velocity"]
  env = MagicMock(num_envs=4, device="cpu", common_step_counter=1)
  env.command_manager.get_command.return_value = torch.tensor(
    [[0, 0, 0], [-0.06, 0, 0], [0, 0.04, 0], [-0.06, -0.04, 0]]
  )
  env.scene["robot"].data.root_link_lin_vel_b = torch.zeros(4, 3)
  assert term.weight == 3.0
  torch.testing.assert_close(
    term.func(term, env)(env, **term.params), torch.exp(torch.tensor([0.0, -1, -1, -2]))
  )
  # Shared AMP configurations can keep using one width for both axes.
  expected = torch.exp(
    -torch.tensor([0.0, 0.06**2, 0.04**2, 0.06**2 + 0.04**2]) / 0.12**2
  )
  torch.testing.assert_close(rewards.track_velocity_xy(env, std=0.12), expected)
  yaw = load_env_cfg(TASK).rewards["track_angular_velocity"]
  env.num_envs = 1
  env.command_manager.get_command.return_value = torch.tensor([[0, 0, -0.24]])
  env.scene["robot"].data.root_link_ang_vel_b = torch.zeros(1, 3)
  torch.testing.assert_close(
    yaw.func(yaw, env)(env, **yaw.params), torch.tensor([-1.0]).exp()
  )


def test_velocity_window_allows_sway_but_resets_on_stops_and_command_changes():
  cfg = load_env_cfg(TASK)
  term = cfg.rewards["track_linear_velocity"]
  term.params["window_steps"] = 2
  env = MagicMock(num_envs=5, device="cpu", common_step_counter=1)
  cmd = torch.zeros(5, 3)
  cmd[:4, 0] = 0.1
  env.command_manager.get_command.return_value = cmd
  velocity = cmd.clone()
  velocity[:, 1] = 0.04
  env.scene["robot"].data.root_link_lin_vel_b = velocity
  tracker = term.func(term, env)
  env.reward_manager.get_term_cfg.return_value.func = tracker
  raw = torch.tensor(-1.0).exp()
  torch.testing.assert_close(tracker(env, **term.params), raw.expand(5))
  tracker.reset(env_ids=torch.tensor([0, 2]))
  cmd[3, 2] = 0.5
  env.common_step_counter += 1
  velocity[:, 1] = -0.04
  expected = raw.repeat(5)
  # Only row 1 has a continuous moving command. Row 4 is standing still.
  expected[1] = 0.95 + 0.05 * raw
  for _ in range(2):  # Repeated inspection cannot advance the window.
    torch.testing.assert_close(tracker(env, **term.params), expected)
  metric = cfg.metrics["vy_window_mae"]
  torch.testing.assert_close(
    metric.func(env, **metric.params), torch.tensor([0.04, 0, 0.04, 0.04, 0])
  )
  env.common_step_counter += 1
  torch.testing.assert_close(tracker(env, **term.params), raw.expand(5))
  cmd[1] = 0
  env.common_step_counter += 1
  velocity[1] = 0
  assert tracker(env, **term.params)[1] == 1
  torch.testing.assert_close(tracker.mean_error[1], torch.zeros(2))


def _forward_bias_term(quantity: str) -> RewardTermCfg:
  foot = quantity == "foot_offset"
  return RewardTermCfg(
    func=rewards.WindowedForwardBias,
    weight=-0.15 if foot else -0.10,
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot"),
      "quantity": quantity,
      "window_steps": 25,
      "min_forward_speed": 0.05,
      "max_lateral_speed": 0.02,
      "max_yaw_rate": 0.15,
      "tolerance": 0.015 if foot else math.radians(2),
      "scale": 0.030 if foot else math.radians(6),
    },
  )


def test_forward_bias_uses_heading_and_signed_roll_pitch_for_a_complete_stride():
  foot = _forward_bias_term("foot_offset")
  tilt = _forward_bias_term("trunk_tilt")
  foot.params["asset_cfg"].body_ids = [2, 0]
  env = MagicMock(num_envs=4, device="cpu")
  env.command_manager.get_command.return_value = torch.tensor([[0.15, 0, 0]] * 4)
  data = env.scene["robot"].data
  # Heading +90 degrees. Only world Y contributes, even with a pitched trunk.
  data.body_link_pos_w = torch.zeros(4, 3, 3)
  data.body_link_pos_w[:, 2] = torch.tensor([0.1, 0.045, 0.03])
  data.body_link_pos_w[:, 0, 1] = torch.tensor([0, 0.09, 0.035, 0.0])
  roll = torch.deg2rad(torch.tensor([8.0, -5, 1, 8]))
  pitch = torch.deg2rad(torch.tensor([-8.0, 0, 1, -8]))
  yaw = torch.full_like(roll, torch.pi / 2)
  offset = foot.func(foot, env)
  posture = tilt.func(tilt, env)
  for step in range(25):
    env.common_step_counter = step
    # Row 3 alternates large, opposing samples with a negligible mean.
    roll[3].neg_()
    pitch[3].neg_()
    data.body_link_pos_w[3, 2, 1].neg_()
    data.root_link_quat_w = quat_from_euler_xyz(roll, pitch, yaw)
    left = foot.weight * offset(env, **foot.params)
    lean = tilt.weight * posture(env, **tilt.params)
    if step < 24:
      assert not left.any() and not lean.any()
    else:
      torch.testing.assert_close(left, torch.tensor([-0.15, -0.15, 0, 0]))
      torch.testing.assert_close(lean, torch.tensor([-0.2, -0.025, 0, 0]))


@pytest.mark.parametrize("quantity", ["foot_offset", "trunk_tilt"])
def test_forward_bias_gates_and_independent_window_resets(quantity):
  term = _forward_bias_term(quantity)
  term.params["window_steps"] = 2
  cmd = torch.tensor(
    [[0.1, 0, 0]] * 4
    + [[0.05, 0, 0], [0, 0, 0], [-0.1, 0, 0], [0, 0.08, 0], [0, 0, 0.5]]
    + [[0.1, 0.02, 0], [0.1, -0.02, 0], [0.1, 0, 0.15], [0.1, 0, -0.15]]
  )
  env = MagicMock(num_envs=len(cmd), device="cpu", common_step_counter=1)
  env.command_manager.get_command.return_value = cmd
  data = env.scene["robot"].data
  data.body_link_pos_w = torch.zeros(len(cmd), 2, 3)
  data.body_link_pos_w[:, 0, 0] = 0.045
  roll = torch.deg2rad(torch.full((len(cmd),), 8.0))
  data.root_link_quat_w = quat_from_euler_xyz(roll, roll * 0, roll * 0)
  reward = term.func(term, env)
  for _ in range(2):
    assert not reward(env, **term.params).any()
  env.common_step_counter += 1
  expected = torch.zeros(len(cmd))
  expected[:4] = 1
  torch.testing.assert_close(reward(env, **term.params), expected)

  reward.reset(torch.tensor([0, 2]))
  cmd[3, 0] = 0.15  # Still forward, but a new command.
  cmd[7] = torch.tensor([0.1, -0.01, 0.1])
  env.common_step_counter += 1
  expected[[0, 2, 3]] = 0
  torch.testing.assert_close(reward(env, **term.params), expected)
  env.common_step_counter += 1
  expected[[0, 2, 3, 7]] = 1
  torch.testing.assert_close(reward(env, **term.params), expected)

  # Discard the oldest sample, preserving the sign of the new sample.
  data.body_link_pos_w.neg_()
  data.root_link_quat_w = quat_from_euler_xyz(-roll, roll * 0, roll * 0)
  env.common_step_counter += 1
  torch.testing.assert_close(reward(env, **term.params), torch.zeros_like(expected))


def test_short_swings_charged_only_on_touchdown():
  cfg = load_env_cfg(TASK)
  term = cfg.rewards["short_swing_landings"]
  metric = cfg.metrics["landings_per_s"]
  env = MagicMock(step_dt=0.02, physics_dt=0.005)
  feet = env.scene["feet_ground_contact"]
  feet.data.last_air_time = torch.tensor([[0.075, 0.145], [0.025, 0.040], [0, 0.16]])
  feet.compute_first_contact.return_value = torch.tensor(
    [[True, True], [False, True], [True, False]]
  )
  torch.testing.assert_close(
    term.func(env, **term.params), torch.tensor([0.5, 0.75, 0])
  )
  torch.testing.assert_close(
    metric.func(env, **metric.params), torch.tensor([100.0, 50, 0])
  )
  feet.compute_first_contact.assert_called_with(0.02)


def test_leg_trunk_contacts_and_stationary_servo_load():
  terms = load_env_cfg(TASK).rewards
  env = MagicMock()
  robot, contact = MagicMock(), MagicMock()
  env.scene = {"robot": robot, "leg_trunk_contact": contact}
  # At threshold, a single brief contact, and continuous bracing on both shins.
  forces = torch.zeros(3, 4, 4, 3)
  forces[0, 0, :, 0] = 0.5
  forces[1, 1, 0, 1:] = 0.4
  forces[2, [1, 3], :, 0] = -2.0
  contact.data.force_history = forces
  cost = terms["leg_trunk_contact"]
  torch.testing.assert_close(
    cost.weight * cost.func(env, **cost.params), torch.tensor([0.0, -0.05, -0.4])
  )

  robot.data.actuator_force = torch.tensor([[0.0, 0.0], [1.0, -2.0]])
  robot.data.joint_vel = torch.zeros(2, 2)
  effort = terms["joint_torques_l2"]
  torch.testing.assert_close(
    effort.weight * effort.func(env, **effort.params), torch.tensor([0.0, -0.1])
  )


def test_stand_and_single_support_gates():
  terms = load_env_cfg(TASK).rewards
  env = MagicMock()
  robot, feet = MagicMock(), MagicMock()
  env.scene = {"robot": robot, "feet_ground_contact": feet}
  # Stand, turn, walk sideways, walk backwards, flight, double support.
  env.command_manager.get_command.return_value = torch.tensor(
    [[0, 0, 0], [0, 0, -0.4], [0, 0.06, 0], [-0.1, 0, 0], [0.2, 0, 0], [0.2, 0, 0]]
  )
  robot.data.default_joint_pos = torch.tensor([[0.25, 0.5]]).expand(6, -1)
  robot.data.joint_pos = torch.tensor([[0.0, 1.0]]).expand(6, -1)
  feet.data.current_contact_time = torch.tensor(
    [[0.1, 0], [0.1, 0], [0, 0.08], [0.5, 0], [0, 0], [0.3, 0.1]]
  )
  feet.data.current_air_time = torch.tensor(
    [[0, 0.2], [0, 0.2], [0.1, 0], [0, 0.3], [0.1, 0.1], [0, 0]]
  )
  stand = terms["stand_still_joint_deviation_l1"]
  swing = terms["feet_air_time_positive_biped"]
  torch.testing.assert_close(
    stand.func(env, **stand.params), torch.tensor([0.75, 0, 0, 0, 0, 0])
  )
  torch.testing.assert_close(
    swing.func(env, **swing.params), torch.tensor([0, 0.1, 0.08, 0.20, 0, 0])
  )
  # Omitting yaw_threshold keeps the shared translation-only behavior.
  params = dict(swing.params)
  assert params.pop("yaw_threshold") == 0.1
  torch.testing.assert_close(
    swing.func(env, **params), torch.tensor([0, 0, 0.08, 0.20, 0, 0])
  )


def test_slide_and_clearance_use_distinct_velocity_frames():
  terms = load_env_cfg(TASK).rewards
  env = MagicMock()
  robot, feet = MagicMock(), MagicMock()
  env.scene.__getitem__.side_effect = {
    "robot": robot,
    "feet_ground_contact": feet,
  }.__getitem__
  env.scene.env_origins = torch.tensor([[0.0, 0.0, 0.25]]).expand(4, -1)
  history = torch.zeros(4, 2, 3, 3)
  history[:, 0, 2, 2] = 2.0  # Brief left stance earlier in the control step.
  history[:, 1, 0, 2] = 0.5  # Below the 1 N contact threshold.
  feet.data.force_history = history
  data = robot.data
  data.root_link_quat_w = torch.tensor([[1.0, 0, 0, 0]]).expand(4, -1)
  data.root_link_lin_vel_w = torch.tensor([[0.1, 0, 0]]).expand(4, -1)
  data.site_pos_w = torch.zeros(4, 2, 3)
  data.site_pos_w[:, 1, 2] = torch.tensor([0.25, 0.2525, 0.256, 0.25])
  data.site_lin_vel_w = torch.zeros(4, 2, 3)
  data.site_lin_vel_w[1, 0, :2] = torch.tensor([0.03, -0.04])
  # Relative swing speeds of 0.20, 0.15, 0.20 and 0.10 m/s.
  data.site_lin_vel_w[:, 1, 0] = torch.tensor([0.30, 0.25, 0.30, 0.20])
  slide = terms["feet_slide"]
  clearance = terms["swing_feet_clearance"]
  torch.testing.assert_close(
    slide.func(env, **slide.params), torch.tensor([0, 0.05, 0, 0])
  )
  torch.testing.assert_close(
    clearance.func(env, **clearance.params), torch.tensor([1.0, 0.25, 0, 0])
  )
