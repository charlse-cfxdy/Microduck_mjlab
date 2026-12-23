"""Microduck HD1910 training supply and physics-step command delay."""

import pytest
import torch
from conftest import (
  create_entity_from_fixture,
  get_test_device,
  initialize_entity,
)

from mjlab.actuator.servo_bam.Feetech.actuator import HD1910Actuator, HD1910ActuatorCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.tasks.registry import load_env_cfg


@pytest.mark.parametrize("task", microduck_task_ids(include_amp=True))
def test_microduck_servo_randomization_is_training_only(task):
  for play in (False, True):
    cfg = load_env_cfg(task, play=play)
    robot = cfg.scene.entities["robot"]
    assert robot.articulation is not None
    (servo,) = robot.articulation.actuators
    assert isinstance(servo, HD1910ActuatorCfg)
    assert (servo.model, servo.kp_fw, servo.vin) == ("m6", 5.0, 7.4)
    assert servo.vin_drop_resistance_range is None
    assert cfg.write_controls_on_reset == play
    if play:
      assert servo.vin_range is servo.vin_drop_gain_range is servo.vin_min is None
      assert servo.delay_min_lag == servo.delay_max_lag == 0
    else:
      assert servo.vin_range == (7.4, 8.0)
      assert servo.vin_drop_gain_range == (0.0, 0.2)
      assert servo.vin_min == 7.0
      assert cfg.sim.mujoco.timestep == 0.005
      assert (servo.delay_min_lag, servo.delay_max_lag) == (3, 6)
      assert servo.delay_hold_prob == servo.delay_update_period == 0


def test_voltage_drop_uses_last_load_and_resets_independently():
  device = get_test_device()
  cfg = HD1910ActuatorCfg(
    target_names_expr=("joint.*",),
    kp_fw=5.0,
    vin_range=(7.4, 8.0),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=7.0,
  )
  robot = create_entity_from_fixture("fixed_base_articulated", cfg)
  robot, sim = initialize_entity(robot, device, num_envs=4)
  sim.expand_model_fields(("dof_frictionloss", "dof_damping"))
  servo = robot.actuators[0]
  assert isinstance(servo, HD1910Actuator)
  assert servo.vin_drop_gain is not None
  supply, gain = servo.vin_tensor, servo.vin_drop_gain
  assert supply.min() >= 7.4 and supply.max() <= 8 and supply.std() > 0
  assert gain.min() >= 0 and gain.max() <= 0.2 and gain.std() > 0

  # Opposing saturated motors share a battery. Row 2 reaches the voltage floor.
  supply.fill_(7.4)
  gain[:, 0] = torch.tensor([0.1, 0.1, 0.2, 0.2], device=device)
  target = torch.tensor([2.0, -2.0], device=device).expand(4, 2)
  robot.set_joint_position_target(target)
  robot.write_data_to_sim()
  nominal = sim.data.ctrl[:].clone()
  assert (nominal[:, 0] > 1.0).all()
  torch.testing.assert_close(nominal[:, 0], -nominal[:, 1])
  expected = (7.4 - gain * nominal.abs().sum(dim=1, keepdim=True)).clamp_min(7.0)
  assert 7.0 < expected[0] < 7.4 and expected[2] == 7.0
  ids = torch.tensor([1, 3], device=device)
  robot.reset(ids)
  expected[ids] = 7.4
  robot.set_joint_position_target(target)
  robot.write_data_to_sim()
  torch.testing.assert_close(sim.data.ctrl[:], nominal * expected / 7.4)
  torch.testing.assert_close(supply, torch.full_like(supply, 7.4))
  torch.testing.assert_close(gain[ids], gain[[0, 2]])


def test_delayed_target_and_current_feedback():
  device = get_test_device()
  cfg = HD1910ActuatorCfg(
    target_names_expr=("joint.*",), kp_fw=5.0, delay_min_lag=3, delay_max_lag=3
  )
  robot = create_entity_from_fixture("fixed_base_articulated", cfg)
  robot, sim = initialize_entity(robot, device)
  zeros = torch.zeros(1, 2, device=device)
  robot.set_joint_position_target(zeros)
  robot.write_data_to_sim()
  robot.set_joint_position_target(zeros + 0.2)
  robot.write_joint_state_to_sim(zeros + 0.1, zeros)
  for _ in range(3):
    robot.write_data_to_sim()
    assert (sim.data.ctrl[:] < 0).all()
  robot.write_data_to_sim()
  assert (sim.data.ctrl[:] > 0).all()


def test_resets_do_not_add_physics_steps_to_the_servo_history():
  cfg = load_env_cfg("Mjlab-AMP-Flat-Microduck")
  cfg.scene.num_envs = 4
  cfg.terminations = {"time_out": cfg.terminations["time_out"]}
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    servo = env.scene["robot"].actuators[0]
    assert isinstance(servo, HD1910Actuator)
    delay = servo._delay_buffer
    assert delay is not None and not delay.is_initialized
    ids = torch.tensor([1, 3], device=env.device)
    env.episode_length_buf[ids] = env.max_episode_length - 1
    env.step(torch.ones(4, 14, device=env.device))
    expected = torch.tensor([4, 0, 4, 0], device=env.device)
    torch.testing.assert_close(delay._step_count, expected)
    assert not servo._previous_load[ids].any()
    before = servo._previous_load.clone()
    env.reset(env_ids=ids)
    torch.testing.assert_close(delay._step_count, expected)
    torch.testing.assert_close(servo._previous_load, before)
  finally:
    env.close()


def test_voltage_drop_models_are_mutually_exclusive():
  cfg = HD1910ActuatorCfg(
    target_names_expr=("joint.*",),
    vin_drop_gain_range=(0.0, 0.2),
    vin_drop_resistance_range=(0.0, 0.1),
  )
  with pytest.raises(ValueError, match="only one HD1910 voltage drop model"):
    create_entity_from_fixture("fixed_base_articulated", cfg)
