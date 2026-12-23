"""Observation, action, and recovery logic for Microduck roller policies."""

from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
from bam import HD1910, configure_motors

ROOT = Path(__file__).resolve().parent
PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
COMMAND_LOW = np.array([-0.25, 0, -0.5])
COMMAND_HIGH = np.array([0.55, 0, 0.5])
START_ANGLES = {
  "standing": (0, 0, 0),
  "prone": (0, 90, 0),
  "supine": (0, -90, 0),
  "left": (90, 0, 0),
  "right": (-90, 0, 0),
}
OBSERVATIONS = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command"
FALL_COS = np.cos(np.deg2rad(40))
UPRIGHT_COS = np.cos(np.deg2rad(25))
SETTLE_STEPS = round(0.2 / CONTROL_DT)


class Policy:
  def __init__(self, path: Path) -> None:
    options = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    self.metadata = self.session.get_modelmeta().custom_metadata_map
    inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
    if [(arg.name, arg.shape, arg.type) for arg in inputs] != [
      ("obs", [1, 51], "tensor(float)")
    ] or [(arg.name, arg.shape, arg.type) for arg in outputs] != [
      ("actions", [1, 14], "tensor(float)")
    ]:
      raise ValueError("Expected ONNX float32 obs[1,51] and actions[1,14]")
    meta = self.metadata
    self.joint_names = tuple(meta["joint_names"].split(","))
    if (
      len(self.joint_names) != 14
      or len(set(self.joint_names)) != 14
      or meta["observation_names"] != OBSERVATIONS
      or meta["command_names"] != "twist"
      or meta["actuator_type"] != "HD1910"
      or meta["bam_model"] != "m6"
      or not np.isclose(float(meta["simulation_dt"]), PHYSICS_DT)
      or not np.isclose(float(meta["control_frequency"]), 1 / CONTROL_DT)
      or meta["action_offset_modes"].split(",") != ["default_joint_pos"] * 14
    ):
      raise ValueError("ONNX metadata does not match the Microduck roller contract")
    scales = [float(value) for value in meta["observation_terms_scale"].split(",")]
    history = [
      float(value) for value in meta["observation_terms_history_length"].split(",")
    ]
    if (
      scales != [1] * 6
      or history != [0] * 6
      or meta["observation_terms_clip"].split(",") != ["-inf;inf"] * 6
    ):
      raise ValueError("Expected unscaled, unclipped observations without history")
    self.home, self.scale = (
      np.array([float(value) for value in meta[key].split(",")])
      for key in ("default_joint_pos", "action_scale")
    )
    if any(
      v.shape != (14,) or not np.isfinite(v).all() for v in (self.home, self.scale)
    ):
      raise ValueError("Expected 14 finite target offsets and scales")
    self.vin = float(meta["vin"])
    self.kp_fw = float(meta["kp_fw"])
    if not (np.isfinite(self.vin) and self.vin > 0 and np.isfinite(self.kp_fw)):
      raise ValueError("Invalid HD1910 supply voltage or firmware gain")

  def infer(self, observation: np.ndarray) -> np.ndarray:
    if not np.isfinite(observation).all():
      raise FloatingPointError("Non-finite policy observation")
    result = self.session.run(["actions"], {"obs": observation})[0]
    action = np.asarray(result)[0]
    if not np.isfinite(action).all():
      raise FloatingPointError("Non-finite policy action")
    return action


class RollerSimulation:
  def __init__(self, policy: Policy, motor_lag: int, voltage_sag: float) -> None:
    spec = mujoco.MjSpec.from_file(str(ROOT / "assets/mjcf/scene.xml"))
    configure_motors(spec, policy.joint_names)
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    self.policy = policy
    self.motor = HD1910(
      self.model, policy.joint_names, policy.vin, policy.kp_fw, motor_lag, voltage_sag
    )
    self.trunk = self.model.body("trunk_base").id
    self.root = int(self.model.joint("trunk_base_freejoint").qposadr[0])
    self.ground = self.model.geom("terrain").id
    self.gyro = int(self.model.sensor("imu_ang_vel").adr[0])
    self.last_action = np.zeros(len(policy.joint_names), dtype=np.float32)
    self.recovering = False
    self.upright_steps = 0

  def reset(self, start: str) -> None:
    data = self.data
    mujoco.mj_resetData(self.model, data)
    self.motor.reset()
    self.last_action.fill(0)
    data.qpos[self.motor.qpos] = self.policy.home
    root = self.root
    data.qpos[root : root + 3] = (0, 0, 0.13253)
    if start != "standing":
      mujoco.mju_euler2Quat(
        data.qpos[root + 3 : root + 7], np.deg2rad(START_ANGLES[start]), "XYZ"
      )
      data.qpos[root + 2] = 0
      mujoco.mj_fwdPosition(self.model, data)
      ground = (data.contact.geom == self.ground).any(axis=1)
      if not ground.any():
        raise RuntimeError(f"Cannot place {start} start on the floor")
      data.qpos[root + 2] = 0.003 - data.contact.dist[ground].min()
    self.recovering = start != "standing"
    self.upright_steps = 0
    mujoco.mj_forward(self.model, data)

  def observation(self, command: np.ndarray) -> np.ndarray:
    data = self.data
    gravity = -data.xmat[self.trunk].reshape(3, 3)[2]
    return np.concatenate(
      (
        data.sensordata[self.gyro : self.gyro + 3],
        gravity,
        data.qpos[self.motor.qpos] - self.policy.home,
        data.qvel[self.motor.dofs],
        self.last_action,
        command,
      ),
      dtype=np.float32,
    ).reshape(1, 51)

  def step(self, requested_command: np.ndarray) -> np.ndarray:
    command = np.zeros(3) if self.recovering else requested_command
    self.last_action[:] = self.policy.infer(self.observation(command))
    target = self.policy.home + self.policy.scale * self.last_action
    previous_time = self.data.time
    for _ in range(DECIMATION):
      self.motor.apply(self.data, target)
      mujoco.mj_step(self.model, self.data)
    mujoco.mj_forward(self.model, self.data)
    if self.data.time <= previous_time or not np.isfinite(self.data.qpos).all():
      raise FloatingPointError("MuJoCo simulation diverged")
    tilt_cos = self.data.xmat[self.trunk, 8]
    height = self.data.qpos[self.root + 2]
    self.recovering |= bool(tilt_cos < FALL_COS or height < 0.09)
    upright = tilt_cos > UPRIGHT_COS and height > 0.103
    self.upright_steps = self.upright_steps + 1 if upright else 0
    if self.upright_steps >= SETTLE_STEPS:
      self.recovering = False
    return command
