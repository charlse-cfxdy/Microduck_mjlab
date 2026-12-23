"""Export the Microduck servo settings alongside the AMP policies."""

from dataclasses import replace

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.tasks.amp.mdp.recovery.state import recovery_state
from mjlab.tasks.amp.mdp.roller_command import RollerVelocityCommand
from mjlab.tasks.amp.motion.motion_sampler import MotionSampler
from mjlab.tasks.amp.rl.amp_ppo import AmpPPO
from mjlab.tasks.amp.rl.recovery_demo import RecoveryDemoCfg, imitate_recovery
from mjlab.tasks.amp.rl.runner import AmpOnPolicyRunner


class MicroduckAmpRunner(AmpOnPolicyRunner):
  def _get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
    metadata = super()._get_export_metadata(run_name)
    env = self.env.unwrapped
    robot = env.scene["robot"]
    servo = robot.actuators[0].cfg
    assert isinstance(servo, HD1910ActuatorCfg)
    action = env.action_manager.get_term("joint_pos")
    assert isinstance(action, JointPositionAction)
    default_pos = robot.data.default_joint_pos[0, action.target_ids]
    # MuJoCo's passthrough motor gains (1, 0) are not servo PD gains.
    metadata.pop("joint_stiffness")
    metadata.pop("joint_damping")
    metadata.update(
      joint_names=list(action.target_names),
      default_joint_pos=default_pos.cpu().tolist(),
      actuator_type="HD1910",
      bam_model=servo.model,
      kp_fw=servo.kp_fw,
      vin=servo.vin,
      action_offset_modes=["default_joint_pos"] * env.action_manager.total_action_dim,
    )
    return metadata


class MicroduckRecoveryRunner(MicroduckAmpRunner):
  """Transfer older policies once and preserve four-direction progress on resume."""

  _curriculum_version = 3

  _demo_pending = False

  def save(self, path: str, infos=None) -> None:
    state = recovery_state(self.env.unwrapped)
    progress = {
      "version": self._curriculum_version,
      "start_step": state.start_step,
      "levels": state.levels.tolist(),
      "level_since": state.level_since.tolist(),
      "trials": state.trials.tolist(),
      "wins": state.wins.tolist(),
      "full_trials": state.full_trials.tolist(),
      "full_wins": state.full_wins.tolist(),
    }
    super().save(path, {**(infos or {}), "recovery_curriculum": progress})

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    infos = super().load(path, load_cfg, strict, map_location)
    if load_cfg is None or load_cfg.get("iteration"):
      env = self.env.unwrapped
      state = recovery_state(env)
      progress = (infos or {}).get("recovery_curriculum", {})
      if progress.get("version") != self._curriculum_version:
        progress = {}
      self._demo_pending = not progress and (
        load_cfg is None or bool(load_cfg.get("actor"))
      )
      state.start_step = progress.get("start_step", env.common_step_counter)
      for name in (
        "levels",
        "level_since",
        "trials",
        "wins",
        "full_trials",
        "full_wins",
      ):
        counter = getattr(state, name)
        counter.copy_(counter.new_tensor(progress.get(name, [0] * counter.numel())))
    return infos

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    state = recovery_state(self.env.unwrapped)
    state.steps_per_iteration = self.cfg["num_steps_per_env"]
    if self._demo_pending:
      actor = self.alg.get_policy()
      if imitate_recovery(self.env, actor, RecoveryDemoCfg(**self.cfg["demo"])):
        # Old Adam moments describe the walking network before imitation.
        for parameter in actor.mlp.parameters():
          self.alg.optimizer.state.pop(parameter, None)
      self._demo_pending = False
    # The wrapper's first reset precedes checkpoint loading.
    if self.env.unwrapped.common_step_counter > state.start_step:
      self.env.reset()
    super().learn(num_learning_iterations, init_at_random_ep_len)


class MicroduckWalkRecoveryRunner(MicroduckRecoveryRunner):
  """Recover on the walking model."""


class MicroduckRollerAmpRunner(MicroduckAmpRunner):
  """Attach reference starts before the first rollout, never during playback."""

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    command = self.env.unwrapped.command_manager.get_term("twist")
    assert isinstance(command, RollerVelocityCommand)
    if (
      isinstance(self.alg, AmpPPO)
      and command.reference_start_probability
      and command.sampler is None
    ):
      sampler = self.alg.prepare_sampler(command.robot.joint_names)
      if not sampler.conditional_sampling:
        # Turning off discriminator conditioning must not randomize reset speeds.
        sampler = MotionSampler(
          sampler.dataset,
          replace(self.alg.amp.sampler, conditional_sampling=True),
          self.alg.ranges,
        )
      command.sampler = sampler
      self.env.reset()
    super().learn(num_learning_iterations, init_at_random_ep_len)


class MicroduckRollerRecoveryRunner(MicroduckRollerAmpRunner, MicroduckRecoveryRunner):
  """Attach the skating sampler before collecting recovery demonstrations."""
