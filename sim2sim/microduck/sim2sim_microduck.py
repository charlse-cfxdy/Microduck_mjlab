"""Play a Microduck roller AMP policy in native MuJoCo on CPU."""

import argparse
import csv
import json
import math
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from queue import Empty, SimpleQueue
from weakref import ReferenceType

import mujoco.viewer
import numpy as np
from control import (
  COMMAND_HIGH,
  COMMAND_LOW,
  CONTROL_DT,
  START_ANGLES,
  Policy,
  RollerSimulation,
)

KEY_COMMANDS = {
  ord("W"): (0.05, 0, 0),
  ord("S"): (-0.05, 0, 0),
  ord("A"): (0, 0, 0.1),
  ord("D"): (0, 0, -0.1),
}


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--policy", type=Path, required=True, help="Path to an exported roller AMP ONNX"
  )
  parser.add_argument("--headless", action="store_true", help="Run without graphics")
  parser.add_argument("--duration", type=float, default=30, help="Simulated seconds")
  parser.add_argument("--vx", type=float, default=0.25, help="Forward command in m/s")
  parser.add_argument("--wz", type=float, default=0, help="Yaw command in rad/s")
  parser.add_argument("--start", choices=START_ANGLES, default="standing")
  parser.add_argument(
    "--motor-lag",
    type=int,
    choices=range(7),
    default=0,
    help="Command lag in 5 ms steps",
  )
  parser.add_argument(
    "--voltage-sag",
    type=float,
    default=0,
    help="Voltage drop in V per N m of motor load",
  )
  parser.add_argument("--csv", type=Path, help="Write control-rate state and actions")
  parser.add_argument("--metadata", action="store_true", help="Print ONNX metadata")
  args = parser.parse_args()
  if not args.policy.is_file():
    parser.error(f"ONNX policy file not found: {args.policy}")
  if not math.isfinite(args.duration) or args.duration <= 0:
    parser.error("--duration must be finite and positive")
  if not math.isfinite(args.vx) or not math.isfinite(args.wz):
    parser.error("--vx and --wz must be finite")
  if not 0 <= args.voltage_sag <= 0.2:
    parser.error("--voltage-sag must be between 0 and 0.2")
  return args


def close_viewer(viewer: mujoco.viewer.Handle) -> None:
  """Let the native render thread release its GLFW context before exit."""
  viewer.close()
  sim_ref = getattr(viewer, "_sim", None)
  if isinstance(sim_ref, ReferenceType):
    deadline = time.monotonic() + 5
    while sim_ref() is not None and time.monotonic() < deadline:
      time.sleep(0.005)


def main() -> None:
  args = parse_args()
  policy = Policy(args.policy)
  if args.metadata:
    print(json.dumps(policy.metadata, indent=2, ensure_ascii=False))
    return

  sim = RollerSimulation(policy, args.motor_lag, args.voltage_sag)
  sim.reset(args.start)
  requested = np.clip([args.vx, 0, args.wz], COMMAND_LOW, COMMAND_HIGH)
  keys: SimpleQueue[int] = SimpleQueue()
  print(f"{args.policy.name} | 200 Hz physics, 50 Hz policy | command {requested}")
  if not args.headless:
    print("W/S: forward speed, A/D: yaw, Space: zero command, R: reset.")

  with ExitStack() as stack:
    writer = None
    if args.csv:
      args.csv.parent.mkdir(parents=True, exist_ok=True)
      writer = csv.writer(stack.enter_context(args.csv.open("w", newline="")))
      writer.writerow(
        [
          "time",
          "episode_time",
          "base_x",
          "base_y",
          "base_z",
          "vx_requested",
          "wz_requested",
          "vx_policy",
          "wz_policy",
          "recovering",
          *(f"action_{name}" for name in policy.joint_names),
        ]
      )
    viewer = None
    if not args.headless:
      viewer = mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put)
      stack.callback(close_viewer, viewer)
      with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = sim.trunk
        viewer.cam.distance = 0.55
        viewer.cam.elevation = -12
        viewer.cam.azimuth = 120
        viewer.opt.geomgroup[3] = 0
        viewer.opt.sitegroup[3] = 0

    for step in range(math.ceil(args.duration / CONTROL_DT)):
      started = time.perf_counter()
      if viewer is not None and not viewer.is_running():
        break
      with viewer.lock() if viewer is not None else nullcontext():
        while True:
          try:
            key = keys.get_nowait()
          except Empty:
            break
          if key == ord("R"):
            sim.reset(args.start)
          elif key == ord(" "):
            requested.fill(0)
          elif key in KEY_COMMANDS:
            np.clip(
              requested + KEY_COMMANDS[key], COMMAND_LOW, COMMAND_HIGH, out=requested
            )
        recovering = sim.recovering
        command = sim.step(requested)
      if writer is not None:
        writer.writerow(
          [
            (step + 1) * CONTROL_DT,
            sim.data.time,
            *sim.data.qpos[sim.root : sim.root + 3],
            requested[0],
            requested[2],
            command[0],
            command[2],
            int(recovering),
            *sim.last_action,
          ]
        )
      if viewer is not None:
        viewer.sync()
        remaining = CONTROL_DT - (time.perf_counter() - started)
        if remaining > 0:
          time.sleep(remaining)
  base = sim.data.qpos[sim.root : sim.root + 3]
  print(
    f"Episode time {sim.data.time:.2f} s | base {base} | recovering {sim.recovering}"
  )


if __name__ == "__main__":
  main()
