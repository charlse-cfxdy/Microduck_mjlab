"""Walking and roller Microduck conversion, servo actions, and tracking interfaces."""

from dataclasses import asdict, replace

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from conftest import get_test_device

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg, bam_init
from mjlab.asset_zoo.robots import MICRODUCK_ACTUATED_JOINTS, get_microduck_robot_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.scripts.microduck.csv_to_npz_microduck import (
  CSV_COLUMNS,
  MicroduckCsvMotionLoader,
  convert_motion,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.microduck.env_cfgs import (
  ROLLER_BODY_NAMES,
  TRACKED_BODY_NAMES,
)
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands_microduck import (
  WHEEL_JOINT_NAMES,
  MicroduckRollerMotionCommand,
)
from mjlab.tasks.tracking.rl.runner_microduck import (
  MicroduckMotionTrackingOnPolicyRunner,
)

TASK = "Mjlab-Tracking-Flat-Microduck"
NO_STATE = TASK + "-No-State-Estimation"
ROLLER = TASK + "-Roller"
ROLLER_NO_STATE = ROLLER + "-No-State-Estimation"
TASKS = (TASK, NO_STATE, ROLLER, ROLLER_NO_STATE)


def _samples():
  # Nonzero translation and yaw exercise the world/local velocity conversion.
  t = np.arange(7) / 30
  rows = np.zeros((len(t), 21))
  rows[:, 0] = 0.1 * t
  rows[:, 2] = 0.11
  rows[:, 5] = np.sin(t / 2)
  rows[:, 6] = np.cos(t / 2)
  rows[:, 7:] = np.arange(14) * 0.005
  rows[:, 7 + 5] += t * 0.2
  return rows


@pytest.fixture(scope="module")
def motion_path(tmp_path_factory):
  root = tmp_path_factory.mktemp("microduck")
  # Shuffle the named CSV so accidental positional indexing cannot pass.
  np.savetxt(
    root / "input.csv",
    _samples()[:, ::-1],
    delimiter=",",
    header=",".join(CSV_COLUMNS[::-1]),
    comments="",
  )
  path = root / "motion.npz"
  convert_motion(root / "input.csv", path, root_z_offset=0.005)
  return path


@pytest.fixture(scope="module")
def roller_path(tmp_path_factory):
  root = tmp_path_factory.mktemp("microduck-roller")
  rows = _samples()
  rows[:, 0] = 0.15 * np.arange(len(rows)) / 30
  rows[:, 1] = -2 * rows[:, 0]  # Lateral slip must not contribute to spin.
  rows[:, 2] = 0.16
  rows[:, 3:7] = [0, 0, 0, 1]
  np.savetxt(root / "roller.csv", rows, delimiter=",")
  path = root / "roller.npz"
  convert_motion(root / "roller.csv", path, rollers=True)
  return path


def test_roller_conversion(roller_path):
  with np.load(roller_path) as data:
    assert tuple(data["joint_names"]) == MICRODUCK_ACTUATED_JOINTS
    assert tuple(data["passive_joint_names"]) == WHEEL_JOINT_NAMES
    assert data["joint_pos"].shape == (11, 14)
    assert data["passive_joint_vel"].shape == (11, 4)
    assert data["body_pos_w"].shape == (11, 19, 3)
    np.testing.assert_allclose(data["body_pos_w"][:, 0, 2], 0.16)
    np.testing.assert_allclose(data["joint_pos"][0], _samples()[0, 7:])
    np.testing.assert_allclose(data["passive_joint_pos"][0], 0)
    rates = data["passive_joint_vel"]
    np.testing.assert_allclose(
      np.diff(data["passive_joint_pos"], axis=0), (rates[:-1] + rates[1:]) / 100
    )
    # The wheel angular velocities in the reference include the estimated spin.
    for i, name in enumerate(("tire", "tire_2", "tire_3", "tire_4")):
      index = list(data["body_names"]).index(name)
      magnitude = np.linalg.norm(data["body_ang_vel_w"][:, index], axis=1)
      np.testing.assert_allclose(magnitude, rates[:, i], atol=1e-5)


@pytest.mark.parametrize("speed", [-0.15, 0.15])
def test_wheel_speed_with_ankle_rotation(tmp_path, speed):
  t = np.arange(7) / 30
  rows = np.zeros((len(t), 21))
  rows[:, 0] = speed * t
  rows[:, 1] = 0.24 * t
  rows[:, 2] = 0.16
  rows[:, 6] = 1
  rows[:, CSV_COLUMNS.index("left_ankle")] = t * 0.3
  source = tmp_path / "wheels.csv"
  np.savetxt(source, rows, delimiter=",")
  data = convert_motion(source, source.with_suffix(".npz"), rollers=True)
  # When the ankle is level a +Y axle rolling along +X spins positively.
  np.testing.assert_allclose(data["passive_joint_vel"][:, 2:], speed / 0.015, atol=1e-5)
  for i, name in enumerate(("tire", "tire_2")):
    index = list(data["body_names"]).index(name)
    expected = data["body_lin_vel_w"][:, index, 0] / 0.015
    np.testing.assert_allclose(data["body_ang_vel_w"][:, index, 1], expected, atol=1e-5)
    ankle = list(data["body_names"]).index("ankle_l_v1")
    np.testing.assert_allclose(
      data["passive_joint_vel"][:, i],
      expected - data["body_ang_vel_w"][:, ankle, 1],
      atol=1e-5,
    )


def test_conversion_and_headerless_first_frame(motion_path, tmp_path):
  path = tmp_path / "headerless.csv"
  rows = _samples()
  np.savetxt(path, rows, delimiter=",")
  raw = MicroduckCsvMotionLoader(str(path), 30, 50, "cpu")
  assert raw.input_frames == len(rows)
  with np.load(motion_path, allow_pickle=False) as data:
    assert data["fps"].item() == 50
    assert tuple(data["joint_names"]) == MICRODUCK_ACTUATED_JOINTS
    assert tuple(data["body_names"]) == TRACKED_BODY_NAMES
    assert data["joint_pos"].shape == (11, 14)
    np.testing.assert_allclose(data["joint_pos"], raw.motion_dof_poss.numpy())
    np.testing.assert_allclose(data["joint_pos"][0], rows[0, 7:])
    np.testing.assert_allclose(data["joint_vel"][:, 5], 0.2, atol=1e-6)
    np.testing.assert_allclose(data["body_pos_w"][:, 0, 2], 0.115)
    np.testing.assert_allclose(data["body_lin_vel_w"][:, 0, 0], 0.1, atol=1e-6)
    np.testing.assert_allclose(data["body_ang_vel_w"][:, 0, 2], 1.0, atol=1e-5)
    np.testing.assert_allclose(
      data["body_quat_w"][-1, 0], rows[-1, [6, 3, 4, 5]], atol=1e-6
    )
    for key in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
      assert data[key].shape[:2] == (11, 15)
      assert np.isfinite(data[key]).all()


@pytest.mark.parametrize("fault", ["name", "width", "nan", "quaternion", "frames"])
def test_bad_csv_rejected(tmp_path, fault):
  rows = _samples()
  names = list(CSV_COLUMNS)
  if fault == "name":
    names[-1] = names[-2]
  elif fault == "width":
    rows = rows[:, :-1]
  elif fault == "nan":
    rows[1, 7] = np.nan
  elif fault == "quaternion":
    rows[0, 3:7] = 0
  else:
    rows = rows[:2]
  path = tmp_path / "bad.csv"
  np.savetxt(path, rows, header=",".join(names), comments="", delimiter=",")
  with pytest.raises(ValueError):
    MicroduckCsvMotionLoader(str(path), 30, 50, "cpu")


def test_microduck_registration_and_scene():
  assert microduck_task_ids() == list(TASKS)
  assert get_microduck_robot_cfg().spec_fn().geom("ground") is not None
  for task in TASKS:
    rollers = task in (ROLLER, ROLLER_NO_STATE)
    state = task in (TASK, ROLLER)
    assert load_runner_cls(task) is MicroduckMotionTrackingOnPolicyRunner
    experiment = "microduck_tracking_roller" if rollers else "microduck_tracking"
    assert load_rl_cfg(task).experiment_name == (
      experiment if state else experiment + "_no_state"
    )
    cfg = load_env_cfg(task)
    assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_type == "plane"
    assert cfg.events["bam_init"].func is bam_init
    assert cfg.viewer.body_name == "trunk_base"
    assert cfg.episode_length_s == 10
    assert not cfg.curriculum
    assert cfg.terminations["anchor_pos"].params["threshold"] == 0.1
    assert cfg.terminations["ee_body_pos"].params["threshold"] == 0.1
    assert cfg.terminations["ee_body_pos"].params["body_names"] == (
      "ankle_l_v1" if rollers else "ankle_left",
      "ankle_r_v1" if rollers else "ankle_right",
      "jaw_soft",
    )
    assert type(cfg.actions["joint_pos"]) is JointPositionActionCfg
    for name in ("motion_anchor_pos_b", "base_lin_vel"):
      assert (name in cfg.observations["actor"].terms) == state
      assert name in cfg.observations["critic"].terms


@pytest.mark.parametrize("task", TASKS)
def test_microduck_training_disturbances(task):
  cfg = load_env_cfg(task)
  push = cfg.events["push_robot"]
  assert push.interval_range_s == (6.0, 8.0)
  velocities = push.params["velocity_range"]
  assert velocities == {
    "x": (-0.3, 0.3),
    "y": (-0.3, 0.3),
    "z": (-0.1, 0.1),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
  }
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  assert velocities is not motion.velocity_range
  assert cfg.events["foot_friction"].params["ranges"] == (0.3, 1.2)
  assert cfg.events["encoder_bias"].params["bias_range"] == (-0.015, 0.015)
  actor = cfg.observations["actor"].terms
  for name in ("base_ang_vel", "motion_anchor_ori_b"):
    assert (actor[name].delay_min_lag, actor[name].delay_max_lag) == (0, 1)
    assert actor[name].delay_update_period == 64
  assert actor["joint_vel"].delay_min_lag == actor["joint_vel"].delay_max_lag == 1
  play = load_env_cfg(task, play=True)
  assert "push_robot" not in play.events and "imu_mount" not in play.events
  for group in (cfg.observations["critic"], play.observations["actor"]):
    assert not group.enable_corruption
    assert all(term.delay_max_lag == 0 for term in group.terms.values())


def test_microduck_randomization_and_partial_reset(motion_path):
  cfg = load_env_cfg(NO_STATE)
  cfg.scene.num_envs = 8
  cfg.seed = 42
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.motion_file = str(motion_path)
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
    for name in ("motion_anchor_ori_b", "base_ang_vel"):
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


@pytest.fixture(params=[(task, play) for task in TASKS for play in (False, True)])
def tracking_env(request, motion_path, roller_path):
  task, play = request.param
  cfg = load_env_cfg(task, play=play)
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.motion_file = str(
    roller_path if task in (ROLLER, ROLLER_NO_STATE) else motion_path
  )
  cfg.scene.num_envs = 8
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    yield env, task, play
  finally:
    env.close()


def test_tracking_reset_step_and_servo_order(tracking_env, motion_path, roller_path):
  env, task, play = tracking_env
  rollers = task in (ROLLER, ROLLER_NO_STATE)
  obs, _ = env.reset()
  assert obs["actor"].shape == (8, 85 if task in (TASK, ROLLER) else 79)
  assert obs["critic"].shape == (8, 220)
  assert env.step_dt == 0.02 and env.physics_dt == 0.005
  model = env.sim.mj_model
  assert np.count_nonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) == 1
  assert model.nu == 14 and model.nq == (25 if rollers else 21)
  command = env.command_manager.get_term("motion")
  assert isinstance(command, MotionCommand)
  assert command.command.shape == (8, 28)
  robot = command.robot
  assert command.cfg.body_names == (
    ROLLER_BODY_NAMES if rollers else TRACKED_BODY_NAMES
  )
  assert (
    tuple(robot.body_names[i] for i in command.body_indexes.tolist())
    == command.cfg.body_names
  )
  assert isinstance(robot.actuators[0].cfg, HD1910ActuatorCfg)
  assert robot.actuators[0].cfg.kp_fw == 5.0
  foot_expr = env.cfg.events["foot_friction"].params["asset_cfg"].geom_names
  assert len(robot.find_geoms(foot_expr)[0]) == (4 if rollers else 6)
  if rollers:
    assert isinstance(command, MicroduckRollerMotionCommand)
    assert not robot.data.encoder_bias[:, command.passive_ids].any()
    torch.testing.assert_close(
      robot.data.joint_vel[:, command.passive_ids],
      command.motion.passive_joint_vel[command.time_steps],
    )
  if play:
    assert set(env.cfg.terminations) == {"time_out"}
    assert command.cfg.sampling_mode == "start"
    wrong_path = motion_path if rollers else roller_path
    with pytest.raises(ValueError, match="passive_joint_names|Microduck-Roller"):
      replace(command.cfg, motion_file=str(wrong_path)).build(env)
    torch.testing.assert_close(
      command.robot_joint_pos, command.motion.joint_pos[0].expand(8, -1)
    )
  action = env.action_manager.get_term("joint_pos")
  assert isinstance(action, JointPositionAction)
  assert tuple(action.target_names) == MICRODUCK_ACTUATED_JOINTS
  active = action.target_ids
  raw = torch.linspace(-0.5, 0.5, 14, device=env.device).expand(8, -1)
  env.action_manager.process_action(raw)
  env.action_manager.apply_action()
  torch.testing.assert_close(
    robot.data.joint_pos_target[:, active],
    robot.data.default_joint_pos[:, active]
    + 0.25 * raw
    - robot.data.encoder_bias[:, active],
  )
  for _ in range(3):
    obs, reward, *_ = env.step(raw)
    assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
  assert (env.sim.model.dof_frictionloss[:, 6 + active] > 0).all()
  assert (env.sim.model.dof_damping[:, 6 + active] > 0).all()
  before = robot.data.joint_pos.clone()
  frames = command.time_steps.clone()
  ids = torch.tensor([1, 6], device=env.device)
  env.reset(env_ids=ids)
  untouched = [0, 2, 3, 4, 5, 7]
  torch.testing.assert_close(command.time_steps[untouched], frames[untouched])
  torch.testing.assert_close(robot.data.joint_pos[untouched], before[untouched])
  command.reset_to_frame(ids, 4)
  env.sim.forward()
  torch.testing.assert_close(
    robot.data.joint_pos[ids], command.simulation_joint_pos[ids]
  )
  torch.testing.assert_close(command.robot_joint_pos[ids], command.joint_pos[ids])
  torch.testing.assert_close(command.robot_body_pos_w[ids], command.body_pos_w[ids])
  torch.testing.assert_close(
    command.robot_body_lin_vel_w[ids], command.body_lin_vel_w[ids]
  )
  if isinstance(command, MicroduckRollerMotionCommand):
    assert command.simulation_joint_pos.shape == (8, 18)
    wheels = command.passive_ids
    # BAM updates the powered joints only. Wheels retain their XML bearing losses.
    for field in ("dof_frictionloss", "dof_damping"):
      actual = getattr(env.sim.model, field)[:, 6 + wheels]
      default = env.sim.get_default_field(field)[6 + wheels]
      torch.testing.assert_close(actual, default.expand_as(actual), rtol=0, atol=0)
    command.time_steps[ids] = command.motion.time_step_total - 1
    command._update_command(ids)
    torch.testing.assert_close(
      robot.data.joint_vel[ids][:, wheels],
      command.motion.passive_joint_vel[command.time_steps[ids]],
    )
    torch.testing.assert_close(robot.data.joint_pos[untouched], before[untouched])


@pytest.mark.parametrize("task", (NO_STATE, ROLLER_NO_STATE))
def test_ppo_and_exported_servo_metadata(task, motion_path, roller_path, tmp_path):
  cfg = load_env_cfg(task)
  if task == ROLLER_NO_STATE:
    motion_path = roller_path
  motion = cfg.commands["motion"]
  assert isinstance(motion, MotionCommandCfg)
  motion.motion_file = str(motion_path)
  cfg.scene.num_envs = 8
  agent = load_rl_cfg(task)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  agent.num_steps_per_env = 4
  agent.algorithm.num_learning_epochs = 1
  agent.algorithm.num_mini_batches = 2
  agent.logger = "tensorboard"
  agent.upload_model = False
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=get_test_device()))
  try:
    runner = MicroduckMotionTrackingOnPolicyRunner(
      env, asdict(agent), str(tmp_path), str(env.device)
    )
    runner.learn(1, init_at_random_ep_len=False)
    path = tmp_path / f"{tmp_path.name}.onnx"
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    assert metadata["joint_names"].split(",") == list(MICRODUCK_ACTUATED_JOINTS)
    assert len(metadata["default_joint_pos"].split(",")) == 14
    assert len(metadata["body_names"].split(",")) == 15
    assert metadata["actuator_type"] == "HD1910"
    assert metadata["bam_model"] == "m6"
    assert float(metadata["kp_fw"]) == 5.0 and float(metadata["vin"]) == 7.4
    assert "joint_stiffness" not in metadata and "joint_damping" not in metadata
    assert float(metadata["control_frequency"]) == 50
    assert metadata["action_offset_modes"].split(",") == ["default_joint_pos"] * 14
    assert [float(x) for x in metadata["action_scale"].split(",")] == [0.25] * 14
    obs = env.get_observations()
    with torch.no_grad():
      expected = runner.get_inference_policy()(obs)[:1].cpu().numpy()
    inputs = {
      "obs": obs["actor"][:1].cpu().numpy(),
      "time_step": np.array([[3]], dtype=np.float32),
    }
    result = [np.asarray(x) for x in session.run(None, inputs)]
    assert [x.shape for x in result[:3]] == [(1, 14)] * 3
    assert result[3].shape == (1, 15, 3)
    np.testing.assert_allclose(result[0], expected, atol=1e-5)
    with np.load(motion_path) as reference:
      np.testing.assert_allclose(result[1][0], reference["joint_pos"][3])
  finally:
    env.close()
