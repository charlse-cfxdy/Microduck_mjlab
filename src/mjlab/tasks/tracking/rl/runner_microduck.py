"""Export the Microduck servo settings alongside the tracking policy."""

from mjlab.actuator.servo_bam.Feetech import HD1910ActuatorCfg
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.tasks.tracking.rl.runner import MotionTrackingOnPolicyRunner


class MicroduckMotionTrackingOnPolicyRunner(MotionTrackingOnPolicyRunner):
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
      control_frequency=1 / env.step_dt,
      simulation_dt=env.physics_dt,
      action_offset_modes=["default_joint_pos"] * env.action_manager.total_action_dim,
    )
    return metadata
