"""AMP data contract, history boundaries and end-to-end Microduck training."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, Mock

import numpy as np
import onnxruntime as ort
import pytest
import torch
from conftest import get_test_device
from viser import GuiApi, ViserServer

from mjlab.asset_zoo.robots.microduck import MICRODUCK_ACTUATED_JOINTS
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.sensor import ContactSensor
from mjlab.tasks.amp.mdp import randomization_microduck
from mjlab.tasks.amp.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.tasks.amp.motion.motion_dataset import MotionDataset, MotionDatasetCfg
from mjlab.tasks.amp.motion.motion_loader import MotionSpec, load_motion
from mjlab.tasks.amp.motion.motion_sampler import MotionSampler, MotionSamplerCfg
from mjlab.tasks.amp.rl.amp_ppo import AmpPPO, valid_windows
from mjlab.tasks.amp.rl.config import AmpPpoCfg
from mjlab.tasks.amp.rl.discriminator import Discriminator
from mjlab.tasks.amp.rl.replay_buffer import ReplayBuffer
from mjlab.tasks.amp.rl.runner_microduck import MicroduckAmpRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.noise import UniformNoiseCfg

TASK = "Mjlab-AMP-Flat-Microduck"
SPEC = MotionSpec("base", ("a", "b"), ("foot",), 3, 0.02)


def _clip(speed=0.1):
  # Root faces world +Y. Both body and joint orders differ from the policy.
  return dict(
    fps=np.array([50.0]),
    joint_names=np.array(["b", "a"]),
    body_names=np.array(["foot", "base"]),
    joint_pos=np.tile([2.0, 1.0], (9, 1)),
    joint_vel=np.tile([4.0, 3.0], (9, 1)),
    body_pos_w=np.tile([[1, 4, 2], [1, 3, 2]], (9, 1, 1)),
    body_quat_w=np.tile([1, 0, 0, 1], (9, 2, 1)) / np.sqrt(2),
    body_lin_vel_w=np.tile([0, speed, 0], (9, 2, 1)),
    body_ang_vel_w=np.tile([0, 0, 0.2], (9, 2, 1)),
  )


def test_named_features_and_invalid_clips(tmp_path):
  path = tmp_path / "clip.npz"
  np.savez(path, allow_pickle=False, **_clip())
  clip = load_motion(path, SPEC)
  torch.testing.assert_close(clip.twist[0], torch.tensor([0.1, 0.0, 0.2]))
  expected = torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0.2, 1, 2, 3, 4, 1, 0, 0])
  torch.testing.assert_close(clip.features[0], expected)
  for key, value in (
    ("fps", [30]),
    ("joint_names", ["a", "a"]),
    ("body_names", ["foot", "hip"]),
    ("body_quat_w", np.zeros((9, 2, 4))),
    ("joint_vel", np.full((9, 2), np.inf)),
    ("body_pos_w", np.zeros((8, 2, 3))),
  ):
    np.savez(path, allow_pickle=False, **{**_clip(), key: value})
    with pytest.raises(ValueError, match="clip.npz"):
      load_motion(path, SPEC)


def test_speed_labels_stop_at_outliers_and_keep_feature_windows(tmp_path):
  clip = _clip()
  clip["body_lin_vel_w"][:, 1, 1] = np.arange(9) / 10
  clip["joint_vel"][4, 1] = 50
  np.savez(tmp_path / "walk.npz", allow_pickle=False, **clip)
  cfg = MotionDatasetCfg(motion_dir=str(tmp_path), boundary_margin_s=0)
  base = MotionDataset(cfg, SPEC, "cpu")
  torch.testing.assert_close(base.commands[:, 0], torch.tensor([0.1, 0.2, 0.6, 0.7]))
  cfg.command_window_frames = 7
  smooth = MotionDataset(cfg, SPEC, "cpu")
  torch.testing.assert_close(smooth.windows, base.windows)
  torch.testing.assert_close(
    smooth.commands[:, 0], torch.tensor([0.15, 0.15, 0.65, 0.65])
  )
  cfg.command_window_frames = 4
  with pytest.raises(ValueError, match="command_window_frames"):
    MotionDataset(cfg, SPEC, "cpu")


def test_empty_motion_directory(tmp_path):
  cfg = MotionDatasetCfg(motion_dir=str(tmp_path))
  with pytest.raises(FileNotFoundError):
    MotionDataset(cfg, SPEC, "cpu")


@pytest.fixture
def walking_clips(tmp_path):
  """Four valid backward windows and seven forward windows, weighted 3:1."""
  back = _clip(-0.1)
  back["joint_pos"][:, 1] = -1
  back["joint_vel"][4, 1] = 50
  np.savez(tmp_path / "back.npz", allow_pickle=False, **back)
  np.savez(tmp_path / "forward.npz", allow_pickle=False, **_clip())
  cfg = MotionDatasetCfg(
    motion_dir=str(tmp_path), weights={"back": 3}, boundary_margin_s=0
  )
  return MotionDataset(cfg, SPEC, "cpu")


def test_window_boundaries_weights_and_command_matching(walking_clips):
  data = walking_clips
  assert data.windows.shape == (4 + 7, 3 * 16)
  assert data.weights[:4].sum() == 3
  assert data.windows.reshape(-1, 3, 16)[:, :, 9].diff(dim=1).eq(0).all()
  sampler = MotionSampler(
    data,
    MotionSamplerCfg(tolerance=(0.04, 0.05, 0.1)),
    ((-0.1, 0.1), (0, 0), (-0.3, 0.3)),
  )
  bins, supported = sampler.lookup(
    torch.tensor(
      [
        [0.1, 0, 0.2],
        [-0.1, 0, 0.2],
        [0, 0, 0.2],
        [3, 0, 0.2],
      ]
    )
  )
  assert supported.tolist() == [True, True, False, False]
  assert sampler.sample(bins[:2])[:, 9].tolist() == [1, -1]


def test_global_expert_sampling_preserves_clip_weights(walking_clips):
  sampler = MotionSampler(
    walking_clips,
    MotionSamplerCfg(conditional_sampling=False, tolerance=(0.01, 0.01, 0.01), top_k=1),
    ((-0.1, 0.1), (0, 0), (-0.3, 0.3)),
  )
  bins, supported = sampler.lookup(torch.tensor([[0.1, 0, 0.2], [0, 0.2, 0]]))
  assert supported.all() and bins.tolist() == [0, 0]
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(42)
    samples = sampler.sample(bins.repeat(2048))
  assert (samples[:, 9] == -1).float().mean().item() == pytest.approx(0.75, abs=0.03)


def test_unmatched_commands_use_all_weighted_experts_in_mixed_replay(walking_clips):
  sampler = MotionSampler(
    walking_clips,
    MotionSamplerCfg(tolerance=(0.04, 0.05, 0.1), top_k=1),
    ((-0.1, 0.1), (0, 0), (0, 0.2)),
  )
  # The last command is out of bounds and would clamp to a supported bin.
  commands = torch.tensor([[0.1, 0, 0.2], [0, 0, 0.2], [-0.1, 0, 0.2], [3, 0, 0.2]])
  bins, matched = sampler.lookup(commands)
  assert matched.tolist() == [True, False, True, False]
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(42)
    rows = sampler.sample_indices(bins.repeat(2048)).reshape(-1, 4)
    fallback = sampler.sample_indices(bins[~matched].repeat(2048))
  assert (rows[:, 0] >= 4).all() and (rows[:, 2] < 4).all()
  for samples in (rows[:, 1], rows[:, 3], fallback):
    # Even with top_k=1, all four backward and seven forward rows can be drawn.
    assert samples.unique().numel() == len(walking_clips.windows)
    assert (samples < 4).float().mean().item() == pytest.approx(0.75, abs=0.04)


def test_replay_wraparound_and_style_score():
  replay = ReplayBuffer(3, 1, "cpu")
  for ids in (torch.arange(2), torch.arange(2, 4), torch.arange(4, 9)):
    replay.insert(ids.float().unsqueeze(1), ids)
    assert replay.size == min(3, ids[-1].item() + 1)
    assert set(replay.bins[: replay.size].tolist()) == set(
      range(int(ids[-1]) + 1 - replay.size, int(ids[-1]) + 1)
    )
  windows, bins = replay.sample(12)
  torch.testing.assert_close(windows[:, 0], bins.float())
  disc = Discriminator(1, 2, (4,))
  with torch.no_grad():
    for param in disc.parameters():
      param.zero_()
  torch.testing.assert_close(disc.style_reward(torch.zeros(1, 2)), torch.tensor([0.75]))


def test_microduck_history_and_partial_reset():
  assert TASK in microduck_task_ids(include_amp=True)
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    raw, _ = env.reset()
    obs = cast(dict[str, torch.Tensor], raw)
    assert obs["actor"].shape == (4, 51)
    assert obs["critic"].shape == (4, 62)
    assert obs["amp"].shape == (4, 3, 49)
    assert env.step_dt == 0.02
    zeros = torch.zeros(4, 14, device=env.device)
    env.step(zeros)
    raw, _, done, *_ = env.step(zeros)
    obs = cast(dict[str, torch.Tensor], raw)
    assert valid_windows(obs["amp_context"], done).all()
    robot = env.scene["robot"]
    expected_pose = robot.data.default_joint_pos.new_tensor(
      [
        0,
        -0.09,
        -0.45,
        -0.01,
        0.455,
        -0.135,
        0.41,
        0,
        0,
        0,
        0.09,
        -0.45,
        -0.01,
        0.455,
      ]
    )
    torch.testing.assert_close(robot.data.default_joint_pos[0], expected_pose)
    torch.testing.assert_close(
      robot.data.joint_pos_target, robot.data.default_joint_pos
    )
    torch.testing.assert_close(obs["amp"][:, -1, 9:23], robot.data.joint_pos)
    feet = env.scene["feet_ground_contact"]
    assert isinstance(feet, ContactSensor)
    assert feet.primary_names == ["ankle_left", "ankle_right"]
    contact = env.scene["leg_trunk_contact"]
    assert isinstance(contact, ContactSensor)
    assert set(contact.primary_names) == {
      "upper_leg_left",
      "leg",
      "upper_leg_right",
      "leg_2",
    }
    forces = contact.data.force_history
    assert forces is not None and forces.shape == (4, 4, cfg.decimation, 3)
    forces.fill_(2.0)
    term = env.reward_manager.get_term_cfg("feet_slide")
    sites = term.params["asset_cfg"].site_ids
    assert [robot.site_names[i] for i in sites] == ["left_foot", "right_foot"]
    history = feet.data.force_history
    air = feet.data.current_air_time
    stance = feet.data.current_contact_time
    assert history is not None and history.shape == (4, 2, 3, 3)
    assert air is not None and stance is not None
    history.fill_(2.0)
    durations = (air + stance).clone()
    assert (durations > 0).all()
    before = obs["amp"].clone()
    raw, _ = env.reset(env_ids=torch.tensor([0, 2], device=env.device))
    obs = cast(dict[str, torch.Tensor], raw)
    assert not forces[[0, 2]].any()
    assert (forces[[1, 3]] == 2).all()
    assert not history[[0, 2]].any()
    assert (history[[1, 3]] == 2).all()
    assert not (air + stance)[[0, 2]].any()
    torch.testing.assert_close((air + stance)[[1, 3]], durations[[1, 3]])
    torch.testing.assert_close(obs["amp"][[1, 3]], before[[1, 3]])
    context = obs["amp_context"]
    assert valid_windows(context, done).tolist() == [False, True, False, True]
    context[1, -1, 0] += 1
    done[3] = True
    assert not valid_windows(context, done).any()

    # Large setpoints remain available for short, high-effort corrections.
    actions = zeros.clone()
    actions[:, 0] = 10
    actions[:, 9] = -10
    env.step(actions)
    torch.testing.assert_close(
      robot.data.joint_pos_target, robot.data.default_joint_pos + 0.25 * actions
    )
  finally:
    env.close()


def test_microduck_amp_defaults_and_independent_overrides():
  train = load_env_cfg(TASK)
  play = load_env_cfg(TASK, play=True)
  assert load_runner_cls(TASK) is MicroduckAmpRunner
  assert train.events["imu_mount"].func is randomization_microduck.ImuMount
  assert (
    train.events["bam_friction"].func is randomization_microduck.randomize_bam_friction
  )
  actor = train.observations["actor"].terms
  assert actor["base_ang_vel"].func is randomization_microduck.imu_angular_velocity
  assert (
    actor["projected_gravity"].func is randomization_microduck.imu_projected_gravity
  )
  for cfg in (train, play):
    command = cfg.commands["twist"]
    assert isinstance(command, UniformVelocityCommandCfg)
    assert command.resampling_time_range == (5.0, 8.0)
    assert command.ranges.lin_vel_x == (-0.15, 0.2)
    assert command.ranges.lin_vel_y == (-0.1, 0.1)
    assert command.ranges.ang_vel_z == (-1.0, 1.0)
    assert cfg.observations["amp"].history_length == 3
    assert cfg.scene.entities["robot"].init_state.pos[2] == 0.119
    for name in ("track_linear_velocity", "track_angular_velocity"):
      assert cfg.rewards[name].params["window_steps"] == 25
      assert cfg.rewards[name].params["instant_weight"] == 0.05
    assert "forward_foot_offset" not in cfg.rewards
    assert "forward_trunk_tilt" not in cfg.rewards
    assert cfg.rewards["short_swing_landings"].params["min_air_time"] == 0.14
    assert cfg.rewards["feet_air_time_positive_biped"].params["threshold"] == 0.20
    assert cfg.rewards["swing_feet_clearance"].params["velocity_threshold"] == 0.10
  assert (
    train.scene.entities["robot"].init_state == play.scene.entities["robot"].init_state
  )
  train_twist = train.commands["twist"]
  play_twist = play.commands["twist"]
  assert isinstance(train_twist, UniformVelocityCommandCfg)
  assert isinstance(play_twist, UniformVelocityCommandCfg)
  assert train_twist.rel_standing_envs == 0.15
  assert train_twist.enable_single_axis_sampling
  assert (train_twist.rel_longitudinal_envs, train_twist.rel_lateral_envs) == (
    0.2,
    0.25,
  )
  assert train_twist.rel_yaw_envs == 0.15
  assert play_twist.rel_standing_envs == 0.1
  assert play_twist.rel_longitudinal_envs == play_twist.rel_lateral_envs == 0
  assert play_twist.rel_yaw_envs == 0
  agent = load_rl_cfg(TASK)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  assert agent.save_interval == 1000
  assert agent.clip_actions is None
  assert agent.actor.distribution_cfg is not None
  assert agent.actor.distribution_cfg["init_std"] == 0.5
  assert agent.algorithm.entropy_coef == 0.003
  assert isinstance(agent.algorithm, AmpPpoCfg)
  amp = agent.algorithm.amp
  assert amp.learning_rate == 1e-5
  assert amp.discriminator_updates == 5
  assert amp.task_weight == 0.6
  assert amp.style_scale == 5.0
  assert amp.sampler.conditional_sampling
  assert amp.sampler.tolerance == (0.075, 0.045, 0.35)
  assert amp.sampler.temperature == 0.15
  assert amp.dataset.command_window_frames == 25
  assert amp.dataset.motion_dir == "motions/tracking/microduck/npz/loco_50fps"
  assert amp.dataset.weights == {"walk_sim": 1.0}
  amp.dataset.weights["walk_sim"] = 0.0
  other = load_rl_cfg(TASK)
  assert isinstance(other, RslRlOnPolicyRunnerCfg)
  assert isinstance(other.algorithm, AmpPpoCfg)
  assert other.algorithm.amp.dataset.weights["walk_sim"] == 1.0


def test_twist_errors_use_body_frame_and_physical_units():
  cfg = load_env_cfg(TASK)
  env = MagicMock()
  env.command_manager.get_command.return_value = torch.tensor([[-0.1, 0.06, -0.5]])
  data = env.scene["robot"].data
  data.root_link_lin_vel_b = torch.tensor([[-0.08, -0.01, 1.0]])
  data.root_link_ang_vel_b = torch.tensor([[0.2, -0.1, -0.6]])
  for name, expected in (("vx_mae", 0.02), ("vy_mae", 0.07), ("yaw_rate_mae", 0.1)):
    term = cfg.metrics[name]
    assert term.reduce == "mean"
    torch.testing.assert_close(term.func(env, **term.params), torch.tensor([expected]))


def test_pure_velocity_commands_preserve_sign_and_partial_reset():
  cfg = load_env_cfg(TASK).commands["twist"]
  assert isinstance(cfg, UniformVelocityCommandCfg)
  cfg.rel_standing_envs = 0.0
  cfg.rel_longitudinal_envs = 1.0
  cfg.rel_lateral_envs = 0.0
  cfg.rel_yaw_envs = 0.0
  cfg.ranges.lin_vel_x = (-0.1, -0.1)
  cfg.ranges.lin_vel_y = (0.06, 0.06)
  cfg.ranges.ang_vel_z = (0.5, 0.5)
  env = MagicMock(num_envs=4, device="cpu")
  twist = cfg.build(env)
  twist.reset(torch.arange(4))
  cfg.rel_longitudinal_envs, cfg.rel_lateral_envs = 0.0, 1.0
  ids = torch.tensor([1, 3])
  twist.reset(ids)
  torch.testing.assert_close(
    twist.command,
    torch.tensor([[-0.1, 0, 0], [0, 0.06, 0], [-0.1, 0, 0], [0, 0.06, 0]]),
  )
  # A lateral ablation must leave valid mixed commands in these slots.
  cfg.ranges.lin_vel_y = (0.0, 0.0)
  twist.reset(ids)
  torch.testing.assert_close(twist.command[ids], torch.tensor([[-0.1, 0, 0.5]] * 2))
  cfg.rel_yaw_envs = 0.1
  with pytest.raises(ValueError, match="fractions"):
    cfg.build(env)


def test_disable_single_axis_sampling_preserves_mixed_and_standing_commands():
  cfg = load_env_cfg(TASK).commands["twist"]
  assert isinstance(cfg, UniformVelocityCommandCfg)
  cfg.ranges.lin_vel_x = (-0.1, -0.1)
  cfg.ranges.lin_vel_y = (0.06, 0.06)
  cfg.ranges.ang_vel_z = (0.5, 0.5)
  cfg.rel_standing_envs = 0.0
  cfg.rel_forward_envs = 0.4  # All non-standing draws would be single-axis.
  cfg.enable_single_axis_sampling = False
  cmd = cfg.build(MagicMock(num_envs=4, device="cpu"))
  cmd.reset(torch.arange(4))
  mixed = torch.tensor([[-0.1, 0.06, 0.5]] * 4)
  torch.testing.assert_close(cmd.command, mixed)
  torch.testing.assert_close(cmd.vel_command_w, mixed)
  cfg.rel_standing_envs = 1.0
  cmd.reset(torch.tensor([1, 3]))
  cmd._resolve_command(torch.zeros(4))
  mixed[[1, 3]] = 0
  torch.testing.assert_close(cmd.command, mixed)
  assert not cmd.is_forward_env.any()


@pytest.mark.parametrize("yaw", [-0.2, 0.2])
def test_turn_in_place_and_disabled_yaw(yaw):
  cfg = load_env_cfg(TASK).commands["twist"]
  assert isinstance(cfg, UniformVelocityCommandCfg)
  cfg.rel_standing_envs = cfg.rel_longitudinal_envs = cfg.rel_lateral_envs = 0.0
  cfg.rel_yaw_envs = 1.0
  cfg.ranges.lin_vel_x = (0.1, 0.1)
  cfg.ranges.lin_vel_y = (0.03, 0.03)
  cfg.ranges.ang_vel_z = (yaw, yaw)
  cmd = cfg.build(MagicMock(num_envs=3, device="cpu"))
  cmd.reset(torch.arange(3))
  torch.testing.assert_close(cmd.command, torch.tensor([[0.0, 0, yaw]]).expand(3, -1))
  # Turning off the yaw axis returns the reserved fraction to mixed motion.
  cfg.ranges.ang_vel_z = (0.0, 0.0)
  cmd.reset(torch.tensor([0, 2]))
  torch.testing.assert_close(
    cmd.command, torch.tensor([[0.1, 0.03, 0], [0, 0, yaw], [0.1, 0.03, 0]])
  )


def test_microduck_amp_training_randomization():
  amp = load_env_cfg(TASK)
  root = amp.events["reset_base"].params
  assert root["pose_range"] == {
    "x": (-0.02, 0.02),
    "y": (-0.02, 0.02),
    "z": (0.0, 0.02),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.5, 0.5),
  }
  push = amp.events["push_robot"]
  assert push.interval_range_s == (6.0, 8.0)
  assert root["velocity_range"] is not push.params["velocity_range"]
  assert (
    root["velocity_range"]
    == push.params["velocity_range"]
    == {
      "x": (-0.3, 0.3),
      "y": (-0.3, 0.3),
      "z": (-0.1, 0.1),
      "roll": (-0.52, 0.52),
      "pitch": (-0.52, 0.52),
      "yaw": (-0.78, 0.78),
    }
  )
  assert amp.events["reset_robot_joints"].params["position_range"] == (-0.04, 0.04)
  assert amp.events["foot_friction"].params["ranges"] == (0.3, 0.9)
  assert amp.events["encoder_bias"].params["bias_range"] == (-0.015, 0.015)
  actor = amp.observations["actor"].terms
  for name, amplitude in (
    ("base_ang_vel", 0.03),
    ("projected_gravity", 0.01),
    ("joint_pos", 0.001),
    ("joint_vel", 0.25),
  ):
    assert actor[name].noise == UniformNoiseCfg(n_min=-amplitude, n_max=amplitude)
  for name in ("base_ang_vel", "projected_gravity", "joint_vel"):
    assert (actor[name].delay_min_lag, actor[name].delay_max_lag) == (0, 1)
    assert actor[name].delay_update_period == 64
  play = load_env_cfg(TASK, play=True)
  assert set(play.events) == {"reset_base", "reset_robot_joints", "bam_init"}
  assert play.events["reset_base"].params["pose_range"] == {}
  assert play.events["reset_base"].params["velocity_range"] == {}
  assert play.events["reset_robot_joints"].params["position_range"] == (0.0, 0.0)
  for group in (
    amp.observations["critic"],
    amp.observations["amp"],
    play.observations["actor"],
  ):
    assert not group.enable_corruption
    assert all(term.delay_max_lag == 0 for term in group.terms.values())


def test_microduck_amp_partial_reset():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 8
  cfg.seed = 42
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    robot = env.scene["robot"]
    sim = env.sim
    model = sim.model
    trunk = sim.mj_model.body("robot/trunk_base").id
    mass = model.body_mass[:, trunk].clone()
    ratio = mass / sim.get_default_field("body_mass")[trunk]
    assert ratio.min() >= 0.9 and ratio.max() <= 1.1 and ratio.std() > 0
    # Pseudo-inertia decomposition may permute the three principal axes.
    inertia = sim.get_default_field("body_inertia")[trunk].sort().values
    torch.testing.assert_close(
      model.body_inertia[:, trunk].sort().values,
      ratio[:, None] * inertia,
      rtol=1e-4,
      atol=1e-9,
    )
    mount = env.event_manager.get_term_cfg("imu_mount").func
    rotation = mount.rotation.clone()
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert trace.min() >= 1 + 2 * np.cos(np.deg2rad(6)) - 1e-6
    assert trace.std() > 0
    for name in ("projected_gravity", "base_ang_vel"):
      actor = env.observation_manager.get_term_cfg("actor", name)
      critic = env.observation_manager.get_term_cfg("critic", name)
      expected = critic.func(env, **critic.params).reshape(8, 3, -1)
      actual = actor.func(env, **actor.params).reshape(8, 3, -1)
      torch.testing.assert_close(actual, rotation @ expected)

    scale = robot.actuators[0].friction_scale
    bias = robot.data.encoder_bias.clone()
    assert bias.abs().max() <= 0.015
    before = (model.body_ipos[:].clone(), model.dof_armature[:].clone(), scale.clone())
    ids = torch.tensor([1, 6], device=env.device)
    unchanged = [0, 2, 3, 4, 5, 7]
    env.reset(env_ids=ids)
    after = (model.body_ipos[:], model.dof_armature[:], scale)
    for old, new in zip(before, after, strict=True):
      torch.testing.assert_close(new[unchanged], old[unchanged])
      assert not torch.equal(new[ids], old[ids])
    torch.testing.assert_close(model.body_mass[:, trunk], mass)
    torch.testing.assert_close(robot.data.encoder_bias, bias)
    torch.testing.assert_close(mount.rotation, rotation)
    offsets = model.body_ipos[:] - sim.get_default_field("body_ipos")
    assert offsets.abs().max() <= 0.003001
    affected = offsets.abs().amax(dim=(0, 2)).nonzero().flatten().tolist()
    assert {sim.mj_model.body(i).name for i in affected} == {
      "robot/trunk_base",
      "robot/neck",
      "robot/neck_pitch",
      "robot/yaw_roll_motion",
      "robot/jaw_soft",
    }
    armature = model.dof_armature[:, 6:] / sim.get_default_field("dof_armature")[6:]
    for values in (armature, scale):
      assert values.min() >= 0.9 and values.max() <= 1.1 and values.std() > 0
  finally:
    env.close()


@pytest.mark.parametrize("lateral", [0.0, -0.05])
def test_viser_lateral_ablation_keeps_yaw_index(lateral):
  cfg = load_env_cfg(TASK, play=True)
  if lateral == 0.0:
    cmd = cfg.commands["twist"]
    assert isinstance(cmd, UniformVelocityCommandCfg)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  loop = asyncio.new_event_loop()
  try:
    env.reset()
    command = env.command_manager.get_term("twist")
    assert isinstance(command, UniformVelocityCommand)
    with ThreadPoolExecutor(max_workers=1) as executor:
      server = Mock(spec=ViserServer)
      server._websock_server = Mock()
      server.gui = GuiApi(server, executor, loop)
      command.create_gui("twist", server, get_env_idx=lambda: 0)
      assert command._joystick_enabled is not None
      command._joystick_enabled.value = True
      command._joystick_sliders[0].value = 0.1
      if lateral == 0.0:
        assert 1 not in command._joystick_sliders
      else:
        command._joystick_sliders[1].value = lateral
      command._joystick_sliders[2].value = -0.5
      command.compute(env.step_dt)
      torch.testing.assert_close(
        command.command.cpu(), torch.tensor([[0.1, lateral, -0.5]])
      )
  finally:
    loop.close()
    env.close()


@pytest.fixture
def amp_training(tmp_path: Path):
  cfg = load_env_cfg(TASK)
  # Build a minimal named expert clip directly from the AMP feature selection.
  state = cfg.observations["amp"].terms["state"].params["asset_cfg"]
  bodies = ("trunk_base", *state.body_names)
  frames = 10
  joints = np.zeros((frames, len(state.joint_names)))
  vectors = np.zeros((frames, len(bodies), 3))
  np.savez(
    tmp_path / "stand.npz",
    fps=1 / (cfg.sim.mujoco.timestep * cfg.decimation),
    joint_names=state.joint_names,
    body_names=bodies,
    joint_pos=joints,
    joint_vel=joints,
    body_pos_w=vectors,
    body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (frames, len(bodies), 1)),
    body_lin_vel_w=vectors,
    body_ang_vel_w=vectors,
  )
  cfg.scene.num_envs = 5
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_standing_envs = 1.0
  agent = load_rl_cfg(TASK)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  agent.num_steps_per_env = 5
  agent.logger = "tensorboard"
  agent.upload_model = False
  assert isinstance(agent.algorithm, AmpPpoCfg)
  agent.algorithm.num_learning_epochs = 1
  agent.algorithm.num_mini_batches = 1
  amp = agent.algorithm.amp
  amp.dataset.motion_dir = str(tmp_path)
  amp.hidden_dims = (32, 16)
  amp.batch_size = 16
  amp.replay_capacity = 64
  cls = load_runner_cls(TASK)
  assert cls is not None
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=get_test_device()))
  try:
    runner = cls(env, asdict(agent), str(tmp_path), str(env.device))
    yield runner, env, agent
  finally:
    env.close()


@pytest.mark.parametrize("conditional", [True, False])
def test_contiguous_windows_mix_rewards_even_without_a_match(amp_training, conditional):
  runner, env, agent = amp_training
  alg = runner.alg
  assert isinstance(alg, AmpPPO)
  alg.amp.sampler.conditional_sampling = conditional
  alg.train_mode()
  obs = env.get_observations().clone()
  context = obs["amp_context"]
  context.zero_()
  context[:, :, 3] = torch.arange(3, device=env.device)
  context[1, :, 0] = 0.2  # No matching window in the stand-only library.
  context[2, 0, 0] = 0.1  # New command mid-window.
  context[3, :, 3] = 0  # Reset backfill.
  dones = torch.tensor([0, 0, 0, 0, 1], device=env.device)
  rewards = torch.full((5,), 0.1, device=env.device)
  extras = {}
  with torch.no_grad():
    for param in alg.discriminator.parameters():
      param.zero_()
    alg.act(obs)
    alg.process_env_step(obs, rewards, dones, extras)
  # D=0 gives a style score of 0.75. The task reward already includes dt.
  expected = rewards.clone()
  amp = agent.algorithm.amp
  style = 0.75 * amp.style_scale * env.unwrapped.step_dt
  expected[:2] = amp.task_weight * 0.1 + (1 - amp.task_weight) * style
  torch.testing.assert_close(alg.storage.rewards[0, :, 0], expected)
  assert alg.replay.size == 2
  torch.testing.assert_close(alg.replay.windows[:2], obs["amp"][:2].flatten(1))
  log = extras["log"]
  assert log["AMP/style_reward"].item() == pytest.approx(2 * style / 5)
  assert log["AMP/ready_fraction"].item() == pytest.approx(0.4)
  assert log["AMP/matched_fraction"].item() == pytest.approx(0.8 if conditional else 1)
  assert log["AMP/fallback_fraction"].item() == pytest.approx(0.2 if conditional else 0)


def test_amp_ppo_resume_and_actor_only_export(amp_training, tmp_path: Path):
  runner, env, agent = amp_training
  cls = type(runner)
  alg = runner.alg
  assert isinstance(alg, AmpPPO)
  amp = agent.algorithm.amp
  runner.learn(1)
  assert alg.replay.size > 0
  assert alg.disc_optimizer.state
  count = alg.discriminator.normalizer.state_dict()["count"]
  assert amp.discriminator_updates is not None
  assert count.item() == 2 * amp.batch_size * 3 * amp.discriminator_updates
  path = str(tmp_path / "model_0.pt")
  amp.dataset.motion_dir = str(tmp_path / "missing")
  restored = cls(env, asdict(agent), device=str(env.device))
  restored.load(path)
  assert restored.alg.disc_optimizer.state
  for key, item in alg.discriminator.state_dict().items():
    torch.testing.assert_close(restored.alg.discriminator.state_dict()[key], item)
  restored.load(path, load_cfg={"actor": True})
  obs = env.get_observations()
  with torch.no_grad():
    expected = restored.get_inference_policy()(obs)[:1].cpu().numpy()
  session = ort.InferenceSession(
    str(tmp_path / f"{tmp_path.name}.onnx"), providers=["CPUExecutionProvider"]
  )
  assert len(session.get_inputs()) == 1
  assert len(session.get_outputs()) == 1
  inputs = {session.get_inputs()[0].name: obs["actor"][:1].cpu().numpy()}
  result = np.asarray(session.run(None, inputs)[0])
  assert result.shape == (1, 14)
  np.testing.assert_allclose(result, expected, atol=1e-5)
  meta = session.get_modelmeta().custom_metadata_map
  assert meta["joint_names"].split(",") == list(MICRODUCK_ACTUATED_JOINTS)
  assert meta["actuator_type"] == "HD1910"
  assert float(meta["kp_fw"]) == 5.0
  assert float(meta["control_frequency"]) == 50
  assert "joint_stiffness" not in meta
  amp.enabled = False
  baseline = cls(env, asdict(agent), device=str(env.device))
  assert not isinstance(baseline.alg, AmpPPO)
