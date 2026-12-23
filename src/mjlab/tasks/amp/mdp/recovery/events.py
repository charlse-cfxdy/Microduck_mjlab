"""Precompute contact-free reset poses once on the compiled robot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .state import recovery_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers import EventTermCfg


class GroundStarts:
  """Crouch, four directions per level, then asymmetric prone starts."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    robot = env.scene["robot"]
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    floor = model.geom("terrain").id
    root = robot.indexing.free_joint_q_adr.cpu().numpy()
    joints = robot.indexing.joint_q_adr.cpu().numpy()
    default = robot.data.default_joint_pos[0].cpu().numpy()
    limits = robot.data.soft_joint_pos_limits[0].cpu().numpy()
    params = cfg.params
    crouch = default.copy()
    for name, angle in params["crouch_angles"].items():
      crouch[robot.joint_names.index(name)] = angle
    # Ground poses describe servo angles. Leave free-spinning wheels at rest.
    active, names = robot.find_joints_by_actuator_names(".*")
    if set(params["joint_noise"]) != set(names):
      raise ValueError("Expected joint noise for every active recovery joint")
    active_joints = joints[active]
    lower, upper = limits[active].T
    spread = np.zeros_like(default, dtype=float)
    spread[active] = [params["joint_noise"][name] for name in names]
    front = params["front_poses"]
    self.last_level = len(front) - 1
    self.lean_start = 1 + 4 * len(front)
    self.lean_count = len(params["lean_poses"])
    size = params["bank_size"]
    if size < 2 or not front or not self.lean_count:
      raise ValueError("Expected non-empty recovery profiles and bank_size >= 2")
    rng = np.random.default_rng(env.cfg.seed)
    banks = np.empty(
      (self.lean_start + self.lean_count, size, 5 + len(joints)), dtype=np.float32
    )
    bank_quat = np.empty(4)
    for index, bank in enumerate(banks):
      target = default.copy()
      roll, pitch = 0.0, 0.0
      level, direction = divmod(index - 1, 4)
      if index >= self.lean_start:
        roll, pitch, pose = params["lean_poses"][index - self.lean_start]
        target[active] = [pose[name] for name in names]
      elif index and direction == 0:
        _, angles = front[level]
        if angles:
          for group, angle in zip(params["pose_joints"], angles, strict=True):
            for name in group:
              target[robot.joint_names.index(name)] = angle
      elif index:
        roll, pitch = ((0, -90), (90, 0), (-90, 0))[direction - 1]

      # The first half is nominal. Increase the spread of the other half
      # independently for each direction as its curriculum advances.
      count = 0
      for _ in range(32 * size):
        pos = target
        noise = rng.uniform(-0.04, 0.04, len(joints))
        if not index:
          depth = rng.uniform(0.35, 1.0)
          pos = default + depth * (crouch - default)
          pitch = np.rad2deg(depth * params["crouch_pitch"] + rng.uniform(-0.1, 0.1))
        elif index < self.lean_start and direction == 0:
          pitch = rng.uniform(*front[level][0])
        tilt = np.array([roll, pitch, 0.0])
        if index >= self.lean_start:
          tilt[:2] += rng.uniform(-5, 5, 2)
        elif index and count >= size // 2:
          difficulty = (level + 1) / len(front)
          tilt[:2] += (
            rng.uniform(-1, 1, 2)
            * difficulty
            * (np.array([30, 20]) if direction == 0 else 16)
          )
          noise = rng.uniform(-1, 1, len(joints)) * spread * difficulty
        data.qpos[joints] = default
        data.qpos[active_joints] = np.clip((pos + noise)[active], lower, upper)
        data.qpos[root[:3]] = 0
        mujoco.mju_euler2Quat(bank_quat, np.deg2rad(tilt), "XYZ")
        data.qpos[root[3:]] = bank_quat
        mujoco.mj_fwdPosition(model, data)
        contacts = data.contact
        ground = (contacts.geom == floor).any(axis=1)
        if not ground.any():
          raise ValueError("Ground starts require robot collisions with the plane")
        if (contacts.dist[~ground] < 0).any():
          continue
        bank[count, 0] = -contacts.dist[ground].min()
        bank[count, 1:5] = bank_quat
        bank[count, 5:] = data.qpos[joints]
        count += 1
        if count == size:
          break
      if count < size:
        raise ValueError(f"Recovery pose bank {index} has persistent self-collisions")
    self.poses = torch.as_tensor(banks, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    crouch_angles: dict[str, float],
    crouch_pitch: float,
    bank_size: int,
    clearance: tuple[float, float],
    front_poses: tuple,
    lean_poses: tuple,
    joint_noise: dict[str, float],
    pose_joints: tuple,
    start_probs: tuple[float, ...],
    full_prob: float,
    previous_prob: float,
    lean_prob: float,
    varied: bool,
  ) -> None:
    del crouch_angles, crouch_pitch, front_poses, lean_poses, joint_noise, pose_joints
    state = recovery_state(env)
    if len(start_probs) != 5 or min(start_probs) < 0 or sum(start_probs) > 1:
      raise ValueError("Invalid recovery reset probabilities")
    if min(previous_prob, full_prob) < 0 or previous_prob + full_prob > 1:
      raise ValueError("Invalid recovery level probabilities")
    if not 0 <= lean_prob <= 1:
      raise ValueError("Invalid asymmetric prone probability")
    draw = torch.rand(len(env_ids), device=env.device)
    kind = torch.zeros_like(env_ids)
    total = 0.0
    for probability in start_probs:
      total += probability
      kind += draw >= total
    use = kind < len(start_probs)
    state.start_pose[env_ids] = torch.where(use, kind + 1, 0)
    state.leaning[env_ids] = False
    ids = env_ids[use]
    if not len(ids):
      return
    kind = kind[use]
    level = state.levels[(kind - 1).clamp_min(0)]
    mix = torch.rand(len(ids), device=env.device)
    level = (level - (mix < previous_prob).long()).clamp_min(0)
    level.masked_fill_(mix >= 1 - full_prob, self.last_level)
    state.start_level[ids] = level
    bank = torch.where(kind == 0, 0, 4 * level + kind)
    lean = (kind == 1) & (torch.rand_like(mix) < lean_prob)
    state.leaning[ids] = lean
    variant = torch.randint(self.lean_count, bank.shape, device=env.device)
    bank = torch.where(lean, self.lean_start + variant, bank)
    idx = torch.randint(
      bank_size if varied else bank_size // 2, bank.shape, device=env.device
    )
    pose = self.poses[bank, idx]
    yaw = torch.empty_like(pose[:, 0]).uniform_(-np.pi, np.pi)
    zero = torch.zeros_like(yaw)
    root = torch.zeros(len(ids), 13, device=env.device)
    root[:, :3] = env.scene.env_origins[ids]
    root[:, 2] += pose[:, 0] + torch.empty_like(yaw).uniform_(*clearance)
    root[:, 3:7] = quat_mul(quat_from_euler_xyz(zero, zero, yaw), pose[:, 1:5])
    robot = env.scene["robot"]
    robot.write_root_state_to_sim(root, env_ids=ids)
    robot.write_joint_state_to_sim(
      pose[:, 5:], torch.zeros_like(pose[:, 5:]), env_ids=ids
    )
