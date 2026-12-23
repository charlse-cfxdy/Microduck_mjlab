"""Convert walking or roller Microduck motion to a 50 Hz tracking reference."""

import csv
import math
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np
import torch
import tyro
import wandb

import mjlab
from mjlab.asset_zoo.robots import MICRODUCK_ACTUATED_JOINTS
from mjlab.scene import Scene
from mjlab.scripts.csv_to_npz import MotionLoader
from mjlab.tasks.tracking.config.microduck.env_cfgs import (
  microduck_flat_tracking_env_cfg,
)
from mjlab.tasks.tracking.mdp.commands_microduck import WHEEL_JOINT_NAMES
from mjlab.viewer.microduck.offscreen_renderer_microduck import (
  MicroduckOffscreenRenderer,
)
from mjlab.viewer.viewer_config import ViewerConfig

CSV_COLUMNS = (
  "root_pos_x",
  "root_pos_y",
  "root_pos_z",
  "root_rot_x",
  "root_rot_y",
  "root_rot_z",
  "root_rot_w",
  *MICRODUCK_ACTUATED_JOINTS,
)


class _WheelKinematics:
  """Estimate free wheel states for a flat floor from the 14-servo trajectory."""

  def __init__(self, model: mujoco.MjModel, frames: int, dt: float):
    self.dt = dt
    self.joints = [model.joint(f"robot/{name}").id for name in WHEEL_JOINT_NAMES]
    self.bodies = model.jnt_bodyid[self.joints]
    self.qpos_ids = model.jnt_qposadr[self.joints]
    self.qvel_ids = model.jnt_dofadr[self.joints]
    self.radii = np.array(
      [
        model.geom(f"{model.body(b).name}_rolling_cylinder").size[0]
        for b in self.bodies
      ]
    )
    self.pos = np.zeros((frames, len(self.joints)))
    self.vel = np.zeros_like(self.pos)

  def update(self, model: mujoco.MjModel, data: mujoco.MjData, frame: int) -> None:
    # At zero relative wheel speed the tire's angular velocity is the ankle's.
    # The wheel body origin coincides with its axle and cylinder center.
    data.qvel[self.qvel_ids] = 0
    mujoco.mj_comVel(model, data)
    velocity = np.empty(6)
    for j, (joint, body) in enumerate(zip(self.joints, self.bodies, strict=True)):
      mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0
      )
      axis = data.xaxis[joint]
      # Rolling direction = normalized (axle x world up). Ignore lateral slip.
      tangent = np.array([axis[1], -axis[0]])
      norm = np.linalg.norm(tangent)
      if norm > 1e-8:
        speed = velocity[3:5] @ tangent / norm
        self.vel[frame, j] = speed / self.radii[j] - velocity[:3] @ axis
    if frame:
      self.pos[frame] = self.pos[frame - 1] + (
        0.5 * self.dt * (self.vel[frame - 1] + self.vel[frame])
      )
    data.qpos[self.qpos_ids] = self.pos[frame]
    data.qvel[self.qvel_ids] = self.vel[frame]
    # Refresh wheel transforms for the saved body states and optional video.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


class MicroduckCsvMotionLoader(MotionLoader):
  """Support named columns or headerless data in the asset's servo order."""

  def _load_motion(self) -> None:
    start, end = self.line_range or (1, None)
    if start < 1 or (end is not None and start > end):
      raise ValueError("line_range must be a positive inclusive frame range")
    with open(self.motion_file, encoding="utf-8-sig", newline="") as stream:
      header = [name.strip() for name in next(csv.reader(stream), [])]
      if len(header) != len(CSV_COLUMNS):
        raise ValueError(f"Expected exactly these 21 CSV columns: {CSV_COLUMNS}")
      if set(header) != set(CSV_COLUMNS):
        # A numeric first row is frame one. Never drop it as a presumed header.
        try:
          np.asarray(header, dtype=float)
        except ValueError as error:
          raise ValueError(
            f"Invalid Microduck CSV header, expected {CSV_COLUMNS}"
          ) from error
        stream.seek(0)
        header = list(CSV_COLUMNS)
      values = np.loadtxt(
        stream,
        delimiter=",",
        ndmin=2,
        skiprows=start - 1,
        max_rows=None if end is None else end - start + 1,
      )
    if values.shape[1] != len(CSV_COLUMNS) or values.shape[0] < 3:
      raise ValueError("Expected at least 3 frames with 21 values each")
    values = values[:, [header.index(name) for name in CSV_COLUMNS]]
    motion = torch.as_tensor(values, dtype=torch.float32, device=self.device)
    if not torch.isfinite(motion).all():
      raise ValueError("CSV contains NaN or Inf")
    self.motion_base_poss_input = motion[:, :3]
    quat = motion[:, [6, 3, 4, 5]]  # XYZW to MuJoCo WXYZ.
    norms = torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
    if (norms < 1e-8).any():
      raise ValueError("CSV contains a zero quaternion")
    self.motion_base_rots_input = quat / norms
    self.motion_dof_poss_input = motion[:, 7:]
    self.input_frames = len(motion)
    self.duration = (self.input_frames - 1) * self.input_dt
    if self.duration < 2 * self.output_dt - 1e-9:
      raise ValueError("Need at least three output frames to compute velocities")


def convert_motion(
  input_file: Path,
  output_file: Path,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  root_z_offset: float = 0.0,
  device: str = "cpu",
  render: bool = False,
  line_range: tuple[int, int] | None = None,
  upload_to_wandb: bool = False,
  output_name: str | None = None,
  rollers: bool = False,
) -> dict[str, np.ndarray]:
  """Convert XYZ (m), XYZW, and 14 servo angles (rad) with an optional CSV header.

  Frame numbers in line_range are one-based and exclude the header. Add a
  constant root_z_offset in meters before FK (use 0.005 for dance.csv).
  Set rollers=True to use robot_rollers.xml and estimate passive wheel speeds.
  Optionally render a reference MP4 or upload the resulting motion to W&B.
  """
  cfg = microduck_flat_tracking_env_cfg(play=True, rollers=rollers)
  control_hz = 1 / (cfg.sim.mujoco.timestep * cfg.decimation)
  if not math.isfinite(input_fps) or input_fps <= 0 or output_fps != control_hz:
    raise ValueError(f"Use a positive input fps and {control_hz:g} Hz output")
  if not math.isfinite(root_z_offset):
    raise ValueError("root_z_offset must be finite")
  if output_file.suffix != ".npz":
    raise ValueError("output_file must end in .npz")
  motion = MicroduckCsvMotionLoader(
    str(input_file), input_fps, output_fps, device, line_range
  )
  scene = Scene(cfg.scene, device="cpu")
  model = scene.compile()
  robot = scene["robot"]
  joints = [model.joint(f"robot/{name}").id for name in MICRODUCK_ACTUATED_JOINTS]
  qpos_ids = model.jnt_qposadr[joints]
  qvel_ids = model.jnt_dofadr[joints]
  if model.nq != len(CSV_COLUMNS) + (len(WHEEL_JOINT_NAMES) if rollers else 0):
    raise ValueError("Expected a free-base Microduck with 14 servo joints")
  body_ids = [model.body(f"robot/{name}").id for name in robot.body_names]
  root = body_ids[0]
  data = mujoco.MjData(model)
  frames = motion.output_frames
  output = {
    "fps": np.array([output_fps]),
    "root_z_offset": np.array([root_z_offset]),
    "joint_names": np.array(MICRODUCK_ACTUATED_JOINTS),
    "body_names": np.array(robot.body_names),
    "joint_pos": motion.motion_dof_poss.cpu().numpy(),
    "joint_vel": motion.motion_dof_vels.cpu().numpy(),
  }
  wheels = _WheelKinematics(model, frames, motion.output_dt) if rollers else None
  if wheels is not None:
    output["passive_joint_names"] = np.array(WHEEL_JOINT_NAMES)
    output["passive_joint_pos"] = wheels.pos
    output["passive_joint_vel"] = wheels.vel
  for key, width in (
    ("body_pos_w", 3),
    ("body_quat_w", 4),
    ("body_lin_vel_w", 3),
    ("body_ang_vel_w", 3),
  ):
    output[key] = np.empty((frames, len(body_ids), width), dtype=np.float32)

  root_pos = motion.motion_base_poss.cpu().numpy()
  root_quat = motion.motion_base_rots.cpu().numpy()
  root_lin = motion.motion_base_lin_vels.cpu().numpy()
  root_ang = motion.motion_base_ang_vels.cpu().numpy()
  velocity = np.empty(6)
  output_file.parent.mkdir(parents=True, exist_ok=True)
  with ExitStack() as stack:
    renderer = writer = None
    if render:
      camera = replace(
        cfg.viewer, height=480, width=640, origin_type=ViewerConfig.OriginType.WORLD
      )
      renderer = MicroduckOffscreenRenderer(model, camera, scene)
      renderer.initialize()
      stack.callback(renderer.close)
      writer = stack.enter_context(
        media.VideoWriter(
          str(output_file.with_suffix(".mp4")), shape=(480, 640), fps=output_fps
        )
      )
    for i in range(frames):
      data.qpos[:3] = root_pos[i]
      data.qpos[2] += root_z_offset
      data.qpos[3:7] = root_quat[i]
      data.qpos[qpos_ids] = output["joint_pos"][i]
      data.qvel[:3] = root_lin[i]
      data.qvel[qvel_ids] = output["joint_vel"][i]
      mujoco.mj_kinematics(model, data)
      # Free-joint angular velocity is local. NPZ body velocities are world-frame.
      data.qvel[3:6] = data.xmat[root].reshape(3, 3).T @ root_ang[i]
      mujoco.mj_comPos(model, data)
      if wheels is not None:
        wheels.update(model, data, i)
      mujoco.mj_comVel(model, data)
      output["body_pos_w"][i] = data.xpos[body_ids]
      output["body_quat_w"][i] = data.xquat[body_ids]
      for j, body_id in enumerate(body_ids):
        mujoco.mj_objectVelocity(
          model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, velocity, 0
        )
        output["body_ang_vel_w"][i, j] = velocity[:3]
        output["body_lin_vel_w"][i, j] = velocity[3:]
      if renderer is not None and writer is not None:
        mujoco.mj_forward(model, data)
        renderer.update_native(data, root)
        writer.add_image(renderer.render())
  for key, value in output.items():
    if value.dtype.kind == "f" and not np.isfinite(value).all():
      raise ValueError(f"Nonfinite converted values in {key}")
  np.savez_compressed(output_file, allow_pickle=False, **output)
  print(
    f"Saved {frames} Microduck frames with Z offset {root_z_offset:g} m to {output_file}"
  )
  if upload_to_wandb:
    name = output_name or output_file.stem
    with wandb.init(project="csv_to_npz_microduck", name=name) as run:
      artifact = wandb.Artifact(name, type="motions")
      artifact.add_file(str(output_file), name="motion.npz")
      logged = run.log_artifact(artifact)
      run.link_artifact(logged, target_path=f"wandb-registry-motions/{name}")
  return output


def main():
  tyro.cli(convert_motion, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
  main()
