"""Passive wheel physics, reference starts and the Microduck AMP interfaces."""

from dataclasses import asdict
from pathlib import Path
from typing import cast

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device
from rsl_rl.modules import EmpiricalNormalization

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg
from mjlab.asset_zoo.robots.microduck import MICRODUCK_ACTUATED_JOINTS
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.tasks.amp.config.microduck.rl_cfg import RecoveryRunnerCfg
from mjlab.tasks.amp.config.microduck.roller_env_cfgs import (
  SKATING_ONLY_REWARDS,
  STRIDE_STEPS,
  TREADS,
  WHEEL_JOINTS,
  WHEELS,
)
from mjlab.tasks.amp.mdp import roller_rewards
from mjlab.tasks.amp.mdp.observations import heading_twist
from mjlab.tasks.amp.mdp.recovery.state import (
  RollerRecoveryVelocityCommand,
  RollerRecoveryVelocityCommandCfg,
)
from mjlab.tasks.amp.mdp.roller_command import (
  RollerVelocityCommand,
  RollerVelocityCommandCfg,
)
from mjlab.tasks.amp.rl.amp_ppo import AmpPPO, valid_windows
from mjlab.tasks.amp.rl.config import AmpPpoCfg
from mjlab.tasks.amp.rl.recovery_demo import _calibrate_obs
from mjlab.tasks.amp.rl.runner_microduck import (
  MicroduckRollerAmpRunner,
  MicroduckRollerRecoveryRunner,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-AMP-Flat-Microduck-Roller"
RECOVERY = f"{TASK}-Recovery"
WALK = "Mjlab-AMP-Flat-Microduck"


def test_registration_and_walk_isolation():
  registered = microduck_task_ids(include_amp=True)
  assert {name for name in registered if name.startswith(TASK)} == {TASK, RECOVERY}
  assert TASK not in microduck_task_ids()
  assert load_runner_cls(TASK) is MicroduckRollerAmpRunner
  cfg, walk = load_env_cfg(TASK), load_env_cfg(WALK)
  assert "feet_slide" in walk.rewards and "feet_slide" not in cfg.rewards
  assert "push_robot" in walk.events and "push_robot" not in cfg.events
  assert "wheel_vel" not in walk.observations["critic"].terms
  assert walk.observations["amp"].history_length == 3
  assert load_rl_cfg(WALK).experiment_name == "microduck_amp"
  agent = load_rl_cfg(TASK)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  assert agent.experiment_name == "microduck_amp_roller"
  assert isinstance(agent.algorithm, AmpPpoCfg)
  amp = agent.algorithm.amp
  assert amp.dataset.command_window_frames == STRIDE_STEPS == 57
  assert amp.dataset.heading_frame and amp.sampler.conditional_sampling
  assert amp.task_weight == 0.55
  assert amp.discriminator_updates == 5
  assert amp.dataset.motion_dir == (
    "motions/tracking/microduck/npz/roller_50fps/roller_skating.npz"
  )
  command = cfg.commands["twist"]
  assert isinstance(command, RollerVelocityCommandCfg)
  assert command.reference_start_probability == 0.8


def test_roller_command_ranges_and_rewards():
  for play in (False, True):
    cfg = load_env_cfg(TASK, play=play)
    command = cfg.commands["twist"]
    assert isinstance(command, RollerVelocityCommandCfg)
    assert command.ranges.lin_vel_x == (-0.25, 0.55)
    assert command.ranges.lin_vel_y == (0.0, 0.0)
    assert command.ranges.ang_vel_z == (-0.5, 0.5)
    assert cfg.rewards["wheel_air_time_ratio"].weight == -0.8
    assert cfg.rewards["single_support_duration"].weight == 0.3
    assert cfg.rewards["vertical_velocity"].weight == -0.5
    assert cfg.rewards["track_vy"].params["instant_weight"] == 0.05


def test_roller_recovery_preserves_gait():
  assert load_runner_cls(RECOVERY) is MicroduckRollerRecoveryRunner
  agent, original = load_rl_cfg(RECOVERY), load_rl_cfg(TASK)
  assert isinstance(agent, RecoveryRunnerCfg)
  assert isinstance(original, RslRlOnPolicyRunnerCfg)
  assert agent.experiment_name == original.experiment_name + "_recovery"
  assert agent.algorithm == original.algorithm
  assert agent.demo.front_steps == 29 and agent.demo.rise_steps == 12
  assert agent.demo.calibrate_obs
  assert agent.demo.updates == 3000
  for pose in (agent.demo.tuck, agent.demo.rise):
    assert tuple(pose) == MICRODUCK_ACTUATED_JOINTS
  for play in (False, True):
    cfg, gait = load_env_cfg(RECOVERY, play=play), load_env_cfg(TASK, play=play)
    assert cfg.actions == gait.actions
    assert cfg.scene.entities == gait.scene.entities
    assert set(cfg.terminations) == {"time_out", "recovery_timeout"}
    assert "recovery_start" not in gait.events
    twist = cfg.commands["twist"]
    assert isinstance(twist, RollerRecoveryVelocityCommandCfg)
    assert twist.reference_start_probability == (0.0 if play else 0.8)
    for name in ("actor", "critic", "amp"):
      assert cfg.observations[name] == gait.observations[name]
    for name, term in gait.rewards.items():
      assert cfg.rewards[name].weight == term.weight
    assert cfg.rewards["track_vy"].params["instant_weight"] == 0.05


def test_roller_demo_calibration_preserves_count_and_combines_variances():
  normalizer = EmpiricalNormalization(2)
  original = torch.tensor([[0.0, 1.0], [0.0, 3.0]])
  normalizer.update(original)
  demo = torch.tensor([[2.0, 1.0], [4.0, 1.0]])
  _calibrate_obs(normalizer, demo.repeat(3, 1))
  combined = torch.cat((original, demo))
  torch.testing.assert_close(normalizer.mean, combined.mean(0))
  torch.testing.assert_close(normalizer.std, combined.std(0, correction=0))
  assert normalizer.get_buffer("count").item() == len(original)


def test_rolling_contact_and_heading_frame():
  # A 15 mm radius wheel at 20 rad/s rolls at 0.3 m/s without slipping.
  velocity = torch.tensor([[[0.3, 0, 0], [0.0, -0.1, 0], [8, 7, 0]]])
  axle = torch.tensor([[[0.0, 1, 0]]]).expand_as(velocity)
  arm = torch.tensor([[[0.0, 0, -0.015]]]).expand_as(velocity)
  loaded = torch.tensor([[True, False, False]])
  lateral, rolling = roller_rewards.wheel_slip(velocity, 20 * axle, arm, axle, loaded)
  torch.testing.assert_close(lateral + rolling, torch.zeros(1))
  loaded[0, 1] = True
  lateral, rolling = roller_rewards.wheel_slip(velocity, 20 * axle, arm, axle, loaded)
  torch.testing.assert_close(lateral, torch.tensor([0.05]))
  torch.testing.assert_close(rolling, torch.tensor([0.15]))
  # Pitch and vertical motion do not change a horizontal velocity label.
  quat = torch.tensor([[0.8, 0, 0.6, 0]])
  twist = heading_twist(
    quat, torch.tensor([[0.2, 0, 0.1]]), torch.tensor([[1.0, 0, 0.3]])
  )
  torch.testing.assert_close(twist, torch.tensor([[0.2, 0, 0.3]]))


@pytest.fixture
def roller_play():
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 3
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    yield env
  finally:
    env.close()


def test_roller_play_without_experts(roller_play):
  env = roller_play
  robot = env.scene["robot"]
  command = env.command_manager.get_term("twist")
  assert command.sampler is None
  assert command.reference_start_probability == 0
  assert env.step_dt == 0.02 and env.physics_dt == 0.005
  model = env.sim.mj_model
  assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
  assert model.opt.impratio == 20
  assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  assert model.nu == 14 and model.nq == 25
  assert isinstance(robot.actuators[0].cfg, HD1910ActuatorCfg)
  assert robot.actuators[0].cfg.kp_fw == 5.0
  assert (
    tuple(env.action_manager.get_term("joint_pos").target_names)
    == MICRODUCK_ACTUATED_JOINTS
  )
  assert tuple(command.state.sensor.primary_names) == WHEELS
  assert not set(WHEELS).intersection(env.scene["nonfoot_ground_contact"].primary_names)
  assert len(robot.find_geoms(TREADS)[0]) == 4
  for name in WHEELS:
    geom = model.geom(f"robot/{name}_rolling_cylinder")
    assert geom.type[0] == mujoco.mjtGeom.mjGEOM_ELLIPSOID
    assert geom.condim[0] == 6 and geom.priority[0] == 2
  actions = torch.zeros(3, 14, device=env.device)
  raw, reward, *_ = env.step(actions)
  obs = cast(dict[str, torch.Tensor], raw)
  assert torch.isfinite(reward).all()
  assert obs["actor"].shape == (3, 51)
  assert obs["critic"].shape == (3, 74)
  assert obs["amp"].shape == (3, 5, 52)
  torch.testing.assert_close(obs["amp"][:, -1, -3:], robot.data.root_link_lin_vel_b)
  torch.testing.assert_close(
    obs["critic"][:, -4:], robot.data.joint_vel[:, command.state.joints]
  )
  assert all(torch.isfinite(v).all() for v in command.state.values.values())


def test_support_hysteresis_and_partial_reset(roller_play):
  env = roller_play
  command = env.command_manager.get_term("twist")
  state = command.state
  moving = torch.ones(3, dtype=torch.bool, device=env.device)
  left = torch.tensor([[2.0, 2, 0, 0]], device=env.device).expand(3, -1)
  right = left.flip(1)
  state._support(left, moving, env.step_dt)
  assert not state.values["support_switch_rate"].any()
  for _ in range(27):
    state._support(left + right, moving, env.step_dt)
  ids = torch.tensor([0, 2], device=env.device)
  env.reset(env_ids=ids)
  state._support(right, moving, env.step_dt)
  assert state.values["support_switch_rate"].tolist() == [0, 50, 0]
  assert state.values["switch_interval"][1].item() == pytest.approx(0.56)
  state._support(left * 0, moving, env.step_dt)
  state._support(left, moving, env.step_dt)
  assert not state.values["support_switch_rate"].any()
  state._support(right, ~moving, env.step_dt)
  assert not state.side.any() and not state.single_time.any()


def _expert(path: Path):
  # Reverse both sets of joints to exercise name mapping into interleaved XML order.
  frames = 12
  bodies = ("trunk_base", "ankle_l_v1", "ankle_r_v1", "hip_l", "hip_l_2")
  pose = [0, 0, -0.33, -0.25, 0.58, -0.349, 0.349, 0, 0, 0, 0, -0.33, -0.25, 0.58]
  shape = (frames, len(bodies), 1)
  np.savez(
    path,
    fps=50,
    body_names=bodies,
    joint_names=MICRODUCK_ACTUATED_JOINTS[::-1],
    joint_pos=np.tile(pose[::-1], (frames, 1)),
    joint_vel=np.zeros((frames, 14)),
    passive_joint_names=WHEEL_JOINTS[::-1],
    passive_joint_pos=np.tile([4.0, 3, 2, 1], (frames, 1)),
    passive_joint_vel=np.tile([41.0, 13, 12, 11], (frames, 1)),
    body_pos_w=np.tile([3.0, 4.0, 0.13253], shape),
    body_quat_w=np.tile([1.0, 0, 0, 0], shape),
    body_lin_vel_w=np.tile([0.22, 0, 0], shape),
    body_ang_vel_w=np.zeros((frames, len(bodies), 3)),
  )


@pytest.mark.parametrize("task", [TASK, RECOVERY])
def test_roller_training_reference_resets(tmp_path, task):
  path = tmp_path / "expert.npz"
  _expert(path)
  cfg = load_env_cfg(task)
  if task.endswith("-Recovery"):
    cfg.events["recovery_start"].params.update(
      start_probs=(0.0,) * 5, bank_size=8, lean_prob=0.0, varied=False
    )
  cfg.scene.num_envs = 4
  cfg.seed = 42
  twist = cfg.commands["twist"]
  assert isinstance(twist, RollerVelocityCommandCfg)
  twist.rel_standing_envs = 0
  twist.ranges.lin_vel_x = (0.22, 0.22)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.reference_start_probability = 1
  agent = load_rl_cfg(task)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  agent.logger = "tensorboard"
  agent.upload_model = False
  agent.num_steps_per_env = 6
  assert isinstance(agent.algorithm, AmpPpoCfg)
  agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 1
  amp = agent.algorithm.amp
  amp.dataset.motion_dir = str(path)
  amp.hidden_dims = (16, 8)
  amp.batch_size = 8
  amp.replay_capacity = 48
  amp.discriminator_updates = 1
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=get_test_device()))
  try:
    cls = load_runner_cls(task)
    assert cls is not None
    runner = cls(env, asdict(agent), str(tmp_path), str(env.device))
    runner.learn(1)
    assert isinstance(runner.alg, AmpPPO)
    command = env.unwrapped.command_manager.get_term("twist")
    assert isinstance(command, RollerVelocityCommand)
    assert command.sampler is not None
    assert command.sampler is runner.alg.sampler
    assert command.sampler.dataset.windows.shape == (4, 260)
    assert runner.alg.replay.size > 0 and runner.alg.disc_optimizer.state
    robot = command.robot
    sim = env.unwrapped.sim
    dofs = robot.indexing.joint_v_adr[command.state.joints]
    damping = sim.model.dof_damping[:, dofs] / 5e-8
    assert damping.min() >= 0.8 and damping.max() <= 1.2 and damping.std() > 0
    ids = torch.tensor([1, 3], device=env.device)
    before = sim.data.qpos[:].clone()
    with torch.inference_mode():
      env.unwrapped.reset(env_ids=ids)
    torch.testing.assert_close(sim.data.qpos[[0, 2]], before[[0, 2]])
    root = robot.data.root_link_pos_w[ids] - env.unwrapped.scene.env_origins[ids]
    torch.testing.assert_close(root, root.new_tensor([[0, 0, 0.13253]] * 2))
    pos = robot.data.joint_pos[ids][:, command.state.joints]
    vel = robot.data.joint_vel[ids][:, command.state.joints]
    torch.testing.assert_close(pos, pos.new_tensor([[1, 2, 3, 4]] * 2))
    torch.testing.assert_close(vel, vel.new_tensor([[11, 12, 13, 41]] * 2))
    if isinstance(command, RollerRecoveryVelocityCommand):
      with torch.inference_mode():
        _check_ground_starts(env.unwrapped, command, ids)
      command.recovery.levels[:] = 3
      path = str(tmp_path / "roller_recovery.pt")
      runner.save(path)
      command.recovery.levels.zero_()
      runner.load(path)
      assert command.recovery.levels.tolist() == [3] * 4
      assert not runner._demo_pending
    # No standstill clip is present, so an unmatched command uses the default pose.
    command.cfg.rel_standing_envs = 1
    with torch.inference_mode():
      env.unwrapped.reset(env_ids=ids)
    assert not robot.data.joint_vel[ids].any()
    assert not command.metrics["reference_start"][ids].any()
  finally:
    env.close()


def _check_ground_starts(env, command: RollerRecoveryVelocityCommand, ids):
  event = env.event_manager.get_term_cfg("recovery_start")
  event.params.update(start_probs=(0, 0, 1, 0, 0), full_prob=1.0, previous_prob=0.0)
  state = command.recovery
  data = command.robot.data
  other = torch.tensor([0, 2], device=env.device)
  pose = env.sim.data.qpos[other].clone()
  obs, _ = env.reset(env_ids=ids)
  torch.testing.assert_close(env.sim.data.qpos[other], pose)
  assert state.active.tolist() == [False, True, False, True]
  assert (state.forward[ids] < -0.99).all()
  assert not data.joint_pos[ids][:, command.state.joints].any()
  assert not data.joint_vel[ids].any()
  assert not command.metrics["reference_start"][ids].any()
  assert not command.command[ids].any()
  assert not obs["amp_context"][ids, :, 4].any()
  remaining = command.time_left.clone()
  obs, reward, done, _, _ = env.step(torch.zeros(4, 14, device=env.device))
  assert torch.isfinite(reward).all() and not done.any()
  assert obs["actor"].shape == (4, 51) and obs["critic"].shape == (4, 74)
  assert obs["amp"].shape == (4, 5, 52)
  assert not valid_windows(obs["amp_context"], done)[ids].any()
  torch.testing.assert_close(command.time_left[ids], remaining[ids])
  for name in (*SKATING_ONLY_REWARDS, "persistent_foot_offset"):
    assert not env.reward_manager.get_term(name)[ids].any()
  assert not command.state.mean_error[ids].any()
  assert not command.state.side[ids].any()
  assert not command.state.single_time[ids].any()
  # The old zero command mask must not suppress the next skating reset.
  event.params["start_probs"] = (0.0,) * 5
  env.reset(env_ids=ids)
  assert not state.active.any()
  assert command.metrics["reference_start"][ids].all()
  assert (data.joint_vel[ids][:, command.state.joints] > 0).all()
