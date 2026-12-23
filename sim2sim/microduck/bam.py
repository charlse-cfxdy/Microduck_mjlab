# Copyright 2025 Marc Duclusaud & Grégoire Passault
# Copyright 2026 ftservo
#
# Licensed under the Apache License, Version 2.0. See LICENSE-BAM.

"""Native MuJoCo implementation of the HD1910 BAM m6 actuator."""

import json
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

PARAMS = json.loads((Path(__file__).parent / "assets/m6.json").read_text())


def configure_motors(spec: mujoco.MjSpec, joint_names: tuple[str, ...]) -> None:
  motors = {motor.name: motor for motor in spec.actuators}
  if len(spec.actuators) != len(joint_names) or set(motors) != set(joint_names):
    raise ValueError("Policy and scene must specify the same 14 driven joints")
  for name in joint_names:
    motor = motors[name]
    joint = spec.joint(name)
    if (
      joint is None
      or joint.type != mujoco.mjtJoint.mjJNT_HINGE
      or motor.target != name
      or motor.trntype != mujoco.mjtTrn.mjTRN_JOINT
    ):
      raise ValueError(f"Expected a motor driving hinge joint {name!r}")
    motor.set_to_motor()
    motor.gear[:] = 0
    motor.gear[0] = 1
    motor.forcelimited = False
    motor.ctrllimited = False
    joint.armature = PARAMS["armature"]
    # MuJoCo 3.3 exposes scalar damping; newer releases expose three terms.
    joint.damping = np.zeros_like(joint.damping)
    joint.frictionloss = 0
    joint.solref_friction[:] = (-5e4, -2e2)
    joint.solimp_friction[:] = (0.99, 0.9999, 0.001, 0.5, 2)


class HD1910:
  def __init__(
    self,
    model: mujoco.MjModel,
    joint_names: tuple[str, ...],
    vin: float,
    kp_fw: float,
    lag: int,
    voltage_sag: float,
  ) -> None:
    self.model = model
    self.qpos = np.array([model.joint(name).qposadr[0] for name in joint_names])
    self.dofs = np.array([model.joint(name).dofadr[0] for name in joint_names])
    self.ctrl = np.array([model.actuator(name).id for name in joint_names])
    self.vin = vin
    self.kp_fw = kp_fw
    self.voltage_sag = voltage_sag
    self.targets: deque[np.ndarray] = deque(maxlen=lag + 1)
    self.previous_load = 0.0

  def reset(self) -> None:
    self.targets.clear()
    self.previous_load = 0.0
    self.model.dof_frictionloss[self.dofs] = 0
    self.model.dof_damping[self.dofs] = 0

  def apply(self, data: mujoco.MjData, target: np.ndarray) -> None:
    self.targets.append(target)
    p = PARAMS
    vel = data.qvel[self.dofs]
    error = self.targets[0] - data.qpos[self.qpos]
    pwm = np.clip(error * self.kp_fw * 0.163, -0.97, 0.97)
    vin = self.vin
    if self.voltage_sag:
      vin = max(7.0, vin - self.voltage_sag * self.previous_load)
    torque = (p["kt"] * vin * pwm - p["kt"] ** 2 * vel) / p["R"]
    self.previous_load = float(np.abs(torque).sum())

    # Exclude the actuator's own dry-friction constraint from gearbox load.
    dof_friction = data.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    friction_force = np.bincount(
      data.efc_id[dof_friction],
      weights=data.efc_force[dof_friction],
      minlength=self.model.nv,
    )
    external = (data.qfrc_constraint - data.qfrc_bias)[self.dofs] - friction_force[
      self.dofs
    ]
    previous = data.qfrc_actuator[self.dofs]
    stribeck = np.exp(-((np.abs(vel) / p["dtheta_stribeck"]) ** p["alpha"]))
    load = np.abs(
      external * p["load_friction_external"] - previous * p["load_friction_motor"]
    )
    stribeck_load = np.abs(
      external * p["load_friction_external_stribeck"]
      - previous * p["load_friction_motor_stribeck"]
    )
    quadratic = np.where(
      np.abs(previous) > np.abs(external),
      p["load_friction_external_quad"] * np.square(external),
      p["load_friction_motor_quad"] * np.square(previous),
    )
    self.model.dof_frictionloss[self.dofs] = (
      p["friction_base"]
      + load
      + stribeck * (p["friction_stribeck"] + stribeck_load + quadratic)
    )
    self.model.dof_damping[self.dofs] = p["friction_viscous"]
    data.ctrl[self.ctrl] = torque
