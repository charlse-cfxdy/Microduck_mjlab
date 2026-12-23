"""Reference residuals, named mappings and inherited position-action behavior."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.tracking.mdp.actions_parallel import ParallelJointPositionActionCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand


@pytest.fixture
def reference_env():
  robot = Mock(spec=Entity)
  robot.find_joints_by_actuator_names.return_value = (
    [0, 1, 2],
    ["hip", "motor_b", "motor_a"],
  )
  robot.data = SimpleNamespace(
    default_joint_pos=torch.tensor([[0.1, 0.2, 0.3]]).repeat(4, 1),
    encoder_bias=torch.tensor([[0.01, 0.02, 0.03]]).repeat(4, 1),
  )
  command = Mock(spec=MotionCommand)
  command.cfg = SimpleNamespace(entity_name="robot")
  command.joint_pos = torch.arange(1, 13, dtype=torch.float32).view(4, 3)
  env = Mock(spec=ManagerBasedRlEnv)
  env.num_envs = 4
  env.device = "cpu"
  env.scene = {"robot": robot}
  env.command_manager = Mock()
  env.command_manager.get_term.return_value = command
  return env


def make_action(env, **overrides):
  cfg = ParallelJointPositionActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    command_name="reference",
    reference_joint_names=("motor_a", "hip", "motor_b"),
    residual_joint_names=("motor_b", "motor_a", "hip"),
    scale={"hip": 0.5, "motor_b": 0.25, "motor_a": 2.0},
  )
  return replace(cfg, **overrides).build(env)


def test_named_residuals_scale_and_encoder_bias(reference_env):
  action = make_action(reference_env)
  raw = torch.tensor([[1, -2, 4], [0, 0, 0], [-1, 2, -4], [2, -1, -2]])
  expected = torch.tensor([[2.5, 2.5, 9], [5, 6, 4], [7.5, 9.5, -1], [12, 11.75, 6]])
  action.process_actions(raw)
  torch.testing.assert_close(action._processed_actions, expected)
  torch.testing.assert_close(action.raw_action, raw.float())
  action.apply_actions()
  robot = reference_env.scene["robot"]
  target = robot.set_joint_position_target.call_args.args[0]
  torch.testing.assert_close(target, expected - robot.data.encoder_bias)
  torch.testing.assert_close(
    robot.set_joint_position_target.call_args.kwargs["joint_ids"],
    torch.tensor([0, 1, 2]),
  )
  reference_env.command_manager.get_term.assert_called_once_with("reference")


@pytest.mark.parametrize("default_offset", [True, False])
def test_subset_retains_other_offsets(reference_env, default_offset):
  action = make_action(
    reference_env,
    residual_joint_names=("motor_b",),
    use_default_offset=default_offset,
    offset=0.6,
    scale=0.5,
  )
  action.process_actions(torch.ones(4, 3))
  expected = torch.tensor(
    [[0.6, 3.5, 0.8], [0.6, 6.5, 0.8], [0.6, 9.5, 0.8], [0.6, 12.5, 0.8]]
  )
  if not default_offset:
    expected[:, [0, 2]] = 1.1
  torch.testing.assert_close(action._processed_actions, expected)


def test_clipping_applies_after_reference_is_added(reference_env):
  action = make_action(reference_env, clip={"motor_a": (-0.5, 8), "hip": (-3, 10)})
  action.process_actions(
    torch.tensor([[1, -2, 4], [0, 0, 0], [-1, 2, -4], [2, -1, -2]])
  )
  torch.testing.assert_close(
    action._processed_actions,
    torch.tensor([[2.5, 2.5, 8], [5, 6, 4], [7.5, 9.5, -0.5], [10, 11.75, 6]]),
  )


def test_target_snapshot_and_partial_reset(reference_env):
  action = make_action(reference_env)
  command = reference_env.command_manager.get_term.return_value
  action.process_actions(torch.ones(4, 3))
  snapshot = action._processed_actions.clone()
  ids = torch.tensor([1, 3])
  command.joint_pos[ids] += 10
  action.reset(ids)
  torch.testing.assert_close(action.raw_action[ids], torch.zeros(2, 3))
  torch.testing.assert_close(action.raw_action[[0, 2]], torch.ones(2, 3))
  for _ in range(4):
    action.apply_actions()
    target = reference_env.scene["robot"].set_joint_position_target.call_args.args[0]
    torch.testing.assert_close(
      target, snapshot - reference_env.scene["robot"].data.encoder_bias
    )
  # Next control step picks up the new frames, not the preceding snapshot.
  action.process_actions(torch.zeros(4, 3))
  torch.testing.assert_close(
    action._processed_actions,
    torch.tensor([[2, 3, 1], [15, 16, 14], [8, 9, 7], [21, 22, 20]]).float(),
  )


@pytest.mark.parametrize(
  "overrides,match",
  [
    ({"reference_joint_names": ("hip", "hip")}, "unique"),
    ({"residual_joint_names": ("hip", "hip")}, "unique"),
    ({"residual_joint_names": ()}, "nonempty"),
    ({"residual_joint_names": ("unknown",)}, "missing from reference"),
    (
      {
        "reference_joint_names": ("hip", "motor_b", "extra"),
        "residual_joint_names": ("extra",),
      },
      "not controlled",
    ),
    (
      {"reference_joint_names": ("motor_a", "hip", "motor_b", "extra")},
      "shape",
    ),
  ],
)
def test_invalid_joint_mapping_rejected(reference_env, overrides, match):
  with pytest.raises(ValueError, match=match):
    make_action(reference_env, **overrides)


def test_reference_must_belong_to_controlled_entity(reference_env):
  command = reference_env.command_manager.get_term.return_value
  command.cfg.entity_name = "other_robot"
  with pytest.raises(ValueError, match="same entity"):
    make_action(reference_env)
