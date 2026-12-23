"""Walk recovery gates, reset isolation, curriculum and checkpoint transfer."""

import math
from dataclasses import asdict
from pathlib import Path

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.amp.config.microduck.walk_env_cfgs import WALK_ONLY_REWARDS
from mjlab.tasks.amp.mdp.recovery import rewards
from mjlab.tasks.amp.mdp.recovery.microduck_cfg import FRONT_POSES
from mjlab.tasks.amp.mdp.recovery.state import RecoveryVelocityCommand, recovery_state
from mjlab.tasks.amp.rl.amp_ppo import valid_windows
from mjlab.tasks.amp.rl.recovery_demo import RecoveryDemoCfg, imitate_recovery
from mjlab.tasks.amp.rl.runner_microduck import MicroduckWalkRecoveryRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import get_checkpoint_path

WALK = "Mjlab-AMP-Flat-Microduck"
TASK = WALK + "-Walk-Recovery"


def test_recovery_is_opt_in():
  assert load_runner_cls(TASK) is MicroduckWalkRecoveryRunner
  assert load_rl_cfg(TASK).experiment_name == "microduck_amp_walk_recovery"
  for play in (False, True):
    cfg = load_env_cfg(TASK, play=play)
    walk = load_env_cfg(WALK, play=play)
    assert cfg.actions == walk.actions
    for name in ("actor", "critic", "amp"):
      assert cfg.observations[name] == walk.observations[name]
    assert set(cfg.terminations) == {"time_out", "recovery_timeout"}
    assert "com_upward_velocity" not in cfg.rewards
    assert "walk_fall" in cfg.rewards and "walk_falls" in cfg.metrics
    assert cfg.events["recovery_start"].params["full_prob"] == (1.0 if play else 0.1)
    for suffix in ("", "-Roller"):
      base = load_env_cfg(WALK + suffix, play=play)
      assert "recovery_start" not in base.events
      assert "walk_fall" not in base.rewards and "walk_falls" not in base.metrics
      assert set(base.terminations) == {"time_out", "fell_over", "base_height"}


@pytest.fixture
def env():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 4
  cfg.seed = 42
  cfg.events["recovery_start"].params.update(
    start_probs=(0.0,) * 5, bank_size=8, lean_prob=0.0, varied=False
  )
  instance = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    instance.reset()
    yield instance
  finally:
    instance.close()


def _pose(env, angle, height):
  half = math.radians(angle) / 2
  pose = torch.zeros(env.num_envs, 7, device=env.device)
  pose[:, :3] = env.scene.env_origins
  pose[:, 2] += height
  pose[:, 3] = math.cos(half)
  pose[:, 5] = math.sin(half)
  env.scene["robot"].write_root_link_pose_to_sim(pose)
  env.common_step_counter += 1
  return env.termination_manager.compute()


def test_recovery_transitions_and_timeout(env):
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, RecoveryVelocityCommand)
  state = cmd.state
  cmd.vel_command_b[:] = 0.1
  cmd.is_standing_env[:] = False
  remaining = cmd.time_left.clone()
  assert not _pose(env, 90, 0.10).any()
  cmd.compute(env.step_dt)
  torch.testing.assert_close(remaining, cmd.time_left)
  assert not cmd.command.any()
  assert state.tax.all()
  env.reward_manager.compute(env.step_dt)
  for term in ("track_linear_velocity", "track_angular_velocity", *WALK_ONLY_REWARDS):
    assert not env.reward_manager.get_term(term).any()
  assert (env.reward_manager.get_term("walk_fall") == -0.5).all()
  assert (state.down_steps == 1).all()
  assert not state.torque_rate.any()
  state.tilt_steps[:] = 23
  _pose(env, 90, 0.10)
  assert not state.armed.any()
  _pose(env, 90, 0.10)
  assert state.armed.all() and state.attempt.all()
  _pose(env, 30, 0.11)
  assert not state.attempt.any()
  assert state.tax.all() and (state.down_steps == 4).all()
  assert (state.orientation_progress > 0.86).all()
  assert not rewards.upright_progress(env).any()
  assert not rewards.height_progress(env).any()
  assert not rewards.walk_fall(env).any()
  _pose(env, 10, 0.085)
  assert not state.stable_steps.any()
  for _ in range(9):
    _pose(env, 10, 0.11)
  assert state.active.all() and not state.success.any()
  _pose(env, 10, 0.12)
  assert state.success.all() and not state.tax.any()
  assert not rewards.recovery_success(env).any()
  assert not state.walking.any()
  torch.testing.assert_close(cmd.command, torch.full_like(cmd.command, 0.1))
  torch.testing.assert_close(state.delta_height, torch.full_like(state.height, 0.005))
  _pose(env, 0, 0.12)
  assert not state.success.any() and state.walking.all()
  assert not state.armed.any()
  assert not _pose(env, 0, 0.07).any()
  assert state.tax.all()
  state.down_steps[:] = 398
  assert not _pose(env, 90, 0.09).any()
  assert _pose(env, 30, 0.09).all()


def test_walk_history_resume_requires_fresh_samples(env):
  state = recovery_state(env)
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, RecoveryVelocityCommand)
  cmd.vel_command_b.zero_()
  tracker = env.reward_manager.get_term_cfg("track_linear_velocity").func
  for angle in [0, 90, *([0] * state.settle_steps), 0, 0, 0]:
    _pose(env, angle, 0.12)
    env.episode_length_buf += 1
    env.reward_manager.compute(env.step_dt)
    obs = env.observation_manager.compute(update_history=True)
    if not state.walking.any():
      assert not tracker.mean_error.any()
    windows = valid_windows(obs["amp_context"], env.termination_manager.dones)
    if env.common_step_counter < state.settle_steps + 5:
      assert not windows.any()
    else:
      assert windows.all()


def test_partial_ground_resets_and_window_isolation(env):
  state = recovery_state(env)
  cfg = env.event_manager.get_term_cfg("recovery_start")
  cfg.params.update(previous_prob=0.0, full_prob=1.0)
  ids = torch.tensor([0, 2], device=env.device)
  other = torch.tensor([1, 3], device=env.device)
  _pose(env, 90, 0.06)
  before = env.sim.data.qpos[other].clone()
  data = mujoco.MjData(env.sim.mj_model)
  for kind in range(1, 6):
    probs = tuple(int(i == kind) for i in range(1, 6))
    cfg.params["start_probs"] = probs
    obs, _ = env.reset(env_ids=ids)
    torch.testing.assert_close(env.sim.data.qpos[other], before)
    assert (state.down_steps[other] == 1).all() and not state.down_steps[ids].any()
    assert (state.start_pose[ids] == kind).all()
    assert not state.delta_height[ids].any()
    assert (state.needs_roll[ids] == (kind >= 3)).all()
    if kind >= 4:
      _, _, _, lateral = state._pose(env, ids)
      torch.testing.assert_close(
        lateral, torch.full_like(lateral, -1 if kind == 4 else 1)
      )
    assert not obs["amp_context"][ids, :, 4].any()
    assert not obs["actor"][ids, -3:].any()
    assert not env.sim.data.qvel[ids].any()
    for row in env.sim.data.qpos[ids].cpu().numpy():
      data.qpos[:] = row
      mujoco.mj_fwdPosition(env.sim.mj_model, data)
      assert data.ncon == 0
    if kind == 2:
      assert (state.height[ids] > 0.085).all()
    if kind == 3:
      assert (state.height[ids] < 0.06).all()

  action = torch.zeros((4, 14), device=env.device)
  obs, reward, done, _, _ = env.step(action)
  assert not done[ids].any()
  assert torch.isfinite(reward).all()
  assert all(torch.isfinite(x).all() for x in obs.values())
  assert not valid_windows(obs["amp_context"], done)[ids].any()
  tracker = env.reward_manager.get_term_cfg("track_linear_velocity").func
  assert not tracker.mean_error[ids].any()


def test_amp_excludes_whole_recovery_windows():
  context = torch.ones(4, 3, 5)
  context[:, :, 3] = torch.arange(3)
  context[0, 0, 4] = context[1, 1, 4] = context[2, 2, 4] = 0
  done = torch.zeros(4, dtype=torch.bool)
  assert valid_windows(context, done).tolist() == [False, False, False, True]
  assert valid_windows(context[..., :4], done).all()


def test_walk_transfer_and_resume(env, tmp_path: Path):
  cfg = load_rl_cfg(TASK)
  cfg.upload_model = False
  runner = MicroduckWalkRecoveryRunner(
    RslRlVecEnvWrapper(env), asdict(cfg), device=str(env.device)
  )
  model = runner.alg.save()
  model.update(iter=8000, infos={"env_state": {"common_step_counter": 192024}})
  source = tmp_path / "walk.pt"
  torch.save(model, source)
  path = get_checkpoint_path(tmp_path / "new", checkpoint=str(source))
  assert get_checkpoint_path(tmp_path.parent, tmp_path.name, "walk.pt") == path
  with pytest.raises(FileNotFoundError):
    get_checkpoint_path(tmp_path, checkpoint=str(tmp_path / "missing.pt"))
  runner.load(str(path))
  state = recovery_state(env)
  assert state.start_step == env.common_step_counter == 192024
  assert runner._demo_pending
  state.levels[:] = state.levels.new_tensor([2, 4, 1, 0])
  state.trials[:] = 180
  env.common_step_counter += 2500 * 24
  saved = tmp_path / "recovery.pt"
  runner.save(str(saved))
  state.start_step = 0
  state.levels.zero_()
  state.trials.zero_()
  runner.load(str(saved))
  env.reset()
  assert state.start_step == 192024
  assert state.levels.tolist() == [2, 4, 1, 0]
  assert state.trials.tolist() == [180] * 4
  assert not runner._demo_pending

  # Old policies contain only the two v2 ladders. Transfer once, then
  # initialize all four directions rather than silently reusing these levels.
  model["infos"]["recovery_curriculum"] = {"levels": [9, 9], "start_step": 0}
  torch.save(model, source)
  runner.load(str(source))
  assert runner._demo_pending and not state.levels.any()
  assert state.start_step == 192024


def test_sampled_start_and_first_attempt(env):
  event = env.event_manager.get_term_cfg("recovery_start")
  event.params.update(start_probs=(0, 1, 0, 0, 0), previous_prob=0.0, full_prob=0.0)
  env.reset()
  state = recovery_state(env)
  assert (state.start_level == 0).all()
  tilt = state.cos_tilt.acos().rad2deg()
  assert ((tilt >= 32) & (tilt <= 45)).all()
  _pose(env, 35, 0.08)
  assert state.attempt.all()
  assert not rewards.walk_fall(env).any()
  _pose(env, 30, 0.09)
  assert (rewards.upright_progress(env) > 0).all()
  assert (rewards.height_progress(env) > 0).all()
  for _ in range(state.settle_steps):
    _pose(env, 5, 0.115)
  assert state.success.all() and not state.active.any()
  assert not rewards.recovery_success(env).any()
  assert not state.resolved.any()
  _pose(env, 30, 0.11)
  assert state.resolved.all() and not state.held.any()
  assert not rewards.upright_progress(env).any()
  for _ in range(state.confirm_steps):
    _pose(env, 5, 0.115)
    assert not rewards.recovery_success(env).any()
  env.reset()
  for _ in range(state.confirm_steps - 1):
    _pose(env, 5, 0.115)
    assert not rewards.recovery_success(env).any()
  _pose(env, 5, 0.115)
  assert state.resolved.all() and state.held.all()
  assert rewards.recovery_success(env).all()
  assert not state.success.any()
  _pose(env, 5, 0.115)
  assert not rewards.recovery_success(env).any()


def test_repeated_rolls_only_pay_for_sampled_start(env):
  """Reproduce the v3 exploit in a mixed batch, including a partial reset."""
  state = recovery_state(env)
  event = env.event_manager.get_term_cfg("recovery_start")
  event.params.update(start_probs=(0, 0, 1, 0, 0), previous_prob=0.0, full_prob=1.0)
  ids = torch.tensor([0, 2], device=env.device)
  env.reset(env_ids=ids)
  sampled = state.start_pose == 3
  forces = state.head.data.force_history
  assert forces is not None
  forces[:, 0, :, 2] = 1.0
  for cycle in range(3):
    eligible = sampled & (cycle == 0)
    _pose(env, -90, 0.06)
    assert torch.equal(state.walk_fall, ~eligible)
    _pose(env, -90, 0.06)
    assert state.supported.all()
    assert torch.equal(rewards.head_support(env).bool(), eligible)
    assert not state.walk_fall.any()
    _pose(env, 90, 0.10)
    assert torch.equal(rewards.upright_progress(env) > 0, eligible)
    for _ in range(state.prone_steps - 1):
      _pose(env, 90, 0.10)
    assert state.prone.all()
    assert torch.equal(rewards.rolled_prone(env).bool(), eligible)
    for _ in range(state.arm_steps):
      _pose(env, 90, 0.10)
    _pose(env, 0, 0.115)
    assert torch.equal(rewards.height_progress(env) > 0, eligible)
    assert torch.equal(rewards.upright_progress(env) > 0, eligible)
    for _ in range(state.settle_steps - 1):
      _pose(env, 0, 0.115)
    assert rewards.recovered(env).all()
    assert not rewards.recovery_success(env).any()
    for _ in range(state.confirm_steps - state.settle_steps):
      _pose(env, 0, 0.115)
    assert torch.equal(rewards.recovery_success(env).bool(), eligible)
    assert not state.active.any()


def test_promotion_ignores_incomplete_and_other_levels(env):
  state = recovery_state(env)
  params = env.curriculum_manager.get_term_cfg("recovery").params
  params.update(min_samples=1, min_iterations=2, promote_rate=0.5)
  env.common_step_counter = 2 * 24
  state.start_pose[:] = state.start_pose.new_tensor([2, 3, 3, 2])
  state.resolved[:] = True
  state.resolved[1] = False
  state.start_level[3] = len(FRONT_POSES) - 1
  state.held[0] = True
  env.reset()
  assert state.levels.tolist() == [1, 0, 0, 0]
  assert state.trials.tolist() == [0, 1, 0, 0]
  assert state.full_trials.tolist() == [1, 0, 0, 0]
  assert state.full_wins.tolist() == [0, 0, 0, 0]


def test_recovery_variance_follows_shuffled_samples(env):
  cfg = load_rl_cfg(TASK)
  runner = MicroduckWalkRecoveryRunner(
    RslRlVecEnvWrapper(env), asdict(cfg), device=str(env.device)
  )
  actor = runner.alg.get_policy()
  obs = runner.env.get_observations()
  obs["amp_context"][1::2, -1, 4] = 0
  action = actor(obs, stochastic_output=True)
  log_prob = actor.get_output_log_prob(action)
  torch.testing.assert_close(actor.output_std[0], actor.output_std[2])
  expected = actor.output_std[0].square() + 0.35**2
  torch.testing.assert_close(actor.output_std[1].square(), expected)
  actor(obs.flip(0), stochastic_output=True)
  torch.testing.assert_close(
    actor.get_output_log_prob(action.flip(0)), log_prob.flip(0)
  )
  torch.testing.assert_close(actor(obs), actor(obs.select("actor")))


def test_demo_does_not_leak_into_ppo(env):
  cfg = asdict(load_rl_cfg(TASK))
  runner = MicroduckWalkRecoveryRunner(
    RslRlVecEnvWrapper(env), cfg, device=str(env.device)
  )
  demo = RecoveryDemoCfg(**cfg["demo"])
  demo.rollout_steps = 2
  demo.updates = 1
  state = recovery_state(env)
  assert not imitate_recovery(runner.env, runner.alg.get_policy(), demo)
  assert env.common_step_counter == 0 and not env.episode_length_buf.any()
  assert not state.active.any() and not state.full_trials.any()
  assert runner.alg.storage.step == 0


def test_head_support_must_precede_prone_and_standing(env):
  event = env.event_manager.get_term_cfg("recovery_start")
  event.params.update(start_probs=(0, 0, 1, 0, 0), previous_prob=0.0, full_prob=1.0)
  env.reset()
  state = recovery_state(env)
  forces = state.head.data.force_history
  assert forces is not None
  forces.zero_()
  forces[:2, 0, :, 2] = 0.5
  forces[2, 0, :, 2] = 0.4
  _pose(env, -90, 0.06)
  assert not state.supported.any()
  forces[1].zero_()
  _pose(env, -90, 0.06)
  assert rewards.head_support(env).tolist() == [1, 0, 0, 0]
  forces[:, 0, :, 2] = 1.0  # Late head contact in prone cannot earn support.
  for _ in range(2):
    _pose(env, 90, 0.11)
    assert not rewards.head_support(env).any()
    assert not rewards.rolled_prone(env).any()
    assert not rewards.height_progress(env).any()
  _pose(env, 90, 0.11)
  assert rewards.rolled_prone(env).tolist() == [1, 0, 0, 0]
  _pose(env, 90, 0.11)
  assert not rewards.rolled_prone(env).any()
  for _ in range(state.settle_steps):
    _pose(env, 0, 0.115)
  assert state.success.tolist() == [True, False, False, False]
  assert not state.active.any()
  for _ in range(state.confirm_steps - state.settle_steps):
    _pose(env, 0, 0.115)
  assert state.held.tolist() == [True, False, False, False]
  assert state.resolved.all()
  env.reset(env_ids=torch.tensor([0, 2], device=env.device))
  assert not state.supported.any() and not state.prone.any()
  assert state.resolved.tolist() == [False, True, False, True]


def test_leaning_prone_stall_requires_new_progress(env):
  event = env.event_manager.get_term_cfg("recovery_start")
  event.params.update(start_probs=(0, 1, 0, 0, 0), lean_prob=1.0)
  env.reset()
  state = recovery_state(env)
  assert state.leaning.all() and not state.needs_roll.any()
  assert (state.forward > 0.7).all()
  _pose(env, 55, 0.10)
  for _ in range(state.stall_steps - 1):
    _pose(env, 54.5, 0.10)
  assert not rewards.prone_stall(env).any()
  _pose(env, 55, 0.10)
  assert rewards.prone_stall(env).all()
  _pose(env, 49, 0.10)
  assert not rewards.prone_stall(env).any()


def test_natural_roll_does_not_carry_over(env):
  state = recovery_state(env)
  _pose(env, -90, 0.08)
  assert state.needs_roll.all()
  for _ in range(state.settle_steps):
    _pose(env, 0, 0.115)
  assert not state.active.any()
  _pose(env, 90, 0.1)
  assert not state.needs_roll.any()
  assert (state.down_steps == 1).all()


def test_immediate_refall_cancels_stand_bonus_until_reset(env):
  event = env.event_manager.get_term_cfg("recovery_start")
  event.params.update(start_probs=(0, 1, 0, 0, 0), previous_prob=0.0, full_prob=1.0)
  env.reset()
  state = recovery_state(env)
  for _ in range(state.settle_steps):
    _pose(env, 0, 0.115)
  assert state.confirming.all()
  _pose(env, 90, 0.08)
  assert state.walk_fall.all() and not state.initial_recovery.any()
  assert state.resolved.all() and not state.held.any()
  for _ in range(state.confirm_steps):
    _pose(env, 0, 0.115)
    assert not rewards.recovery_success(env).any()
    assert not rewards.upright_progress(env).any()
    assert not rewards.height_progress(env).any()
  env.reset(env_ids=torch.tensor([1, 3], device=env.device))
  assert state.initial_recovery.tolist() == [False, True, False, True]
  for _ in range(state.confirm_steps):
    _pose(env, 0, 0.115)
  assert rewards.recovery_success(env).tolist() == [0, 1, 0, 1]
