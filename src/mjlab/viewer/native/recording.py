"""Encode freshly rendered physics states, independently of window refresh."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import BinaryIO

import imageio_ffmpeg
import numpy as np


class PhysicsFrameSampler:
  """Select distinct physics steps nearest the output frame timestamps."""

  def __init__(self, physics_dt: float, fps: int = 60):
    if not 0 < physics_dt <= 1 / fps:
      raise ValueError("Physics must run at least as fast as the recording frame rate")
    self.physics_dt = physics_dt
    self.fps = fps
    self.steps = 0
    self.frames = 0

  def step(self) -> bool:
    self.steps += 1
    target_time = (self.frames + 1) / self.fps
    if self.steps * self.physics_dt + 0.5 * self.physics_dt + 1e-10 < target_time:
      return False
    self.frames += 1
    return True


class NativeFrameRecorder:
  """Stream one freshly rendered RGB frame per selected physics state to FFmpeg.

  There is no screen capture, image interpolation, or encoder frame duplication.
  Paused frames may be supplied separately to show paused camera interaction.
  """

  FPS = 60

  def __init__(self, path: Path, physics_dt: float):
    self.path = path
    self.sampler = PhysicsFrameSampler(physics_dt, self.FPS)
    self.frame_count = 0
    self._shape: tuple[int, int, int] | None = None
    self._process: subprocess.Popen[bytes] | None = None
    self._stderr: BinaryIO | None = None

  @staticmethod
  def check_support() -> None:
    executable = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    if not Path(executable).is_file():
      raise RuntimeError("FFmpeg is required for native simulation recording")

  def _error_tail(self) -> str:
    if self._stderr is None:
      return ""
    self._stderr.seek(0, os.SEEK_END)
    self._stderr.seek(max(0, self._stderr.tell() - 4000))
    return self._stderr.read().decode(errors="replace").strip()

  def start(self, width: int, height: int) -> None:
    self.check_support()
    if width <= 0 or height <= 0:
      raise ValueError("Recording dimensions must be positive")
    self._shape = (height, width, 3)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    executable = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    self._stderr = tempfile.TemporaryFile()
    try:
      self._process = subprocess.Popen(
        [
          executable,
          "-hide_banner",
          "-loglevel",
          "error",
          "-n",
          "-f",
          "rawvideo",
          "-pixel_format",
          "rgb24",
          "-video_size",
          f"{width}x{height}",
          "-framerate",
          str(self.FPS),
          "-i",
          "pipe:0",
          "-an",
          "-vf",
          "pad=ceil(iw/2)*2:ceil(ih/2)*2",
          "-filter_threads",
          "1",
          "-c:v",
          "libx264",
          "-preset",
          "veryfast",
          "-crf",
          "20",
          "-threads",
          "4",
          "-pix_fmt",
          "yuv420p",
          "-vsync",
          "0",
          "-movflags",
          "+faststart",
          str(self.path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=self._stderr,
        start_new_session=True,
        bufsize=0,
      )
    except BaseException:
      self._stderr.close()
      self._stderr = None
      raise
    print(f"[INFO] Recording rendered physics states at {self.FPS} fps: {self.path}")

  def check_running(self) -> None:
    if self._process is not None and self._process.poll() is not None:
      raise RuntimeError(f"FFmpeg encoding stopped:\n{self._error_tail()}")

  def write_frame(self, frame: np.ndarray) -> None:
    if frame.shape != self._shape or frame.dtype != np.uint8:
      raise ValueError(f"Expected uint8 RGB frame with shape {self._shape}")
    if self._process is None or self._process.stdin is None:
      raise RuntimeError("Recorder is not running")
    self.check_running()
    # A blocking pipe is intentional: encoding pressure slows simulation rather
    # than skipping physics samples or inventing output frames.
    remaining = memoryview(np.ascontiguousarray(frame)).cast("B")
    try:
      while remaining:
        written = self._process.stdin.write(remaining)
        if not written:
          raise BrokenPipeError("FFmpeg input pipe closed")
        remaining = remaining[written:]
    except OSError as error:
      raise RuntimeError(
        f"Cannot encode simulation frame:\n{self._error_tail()}"
      ) from error
    self.frame_count += 1

  def stop(self) -> None:
    """Close rawvideo input and flush the encoder; safe to call repeatedly."""
    process = self._process
    self._process = None
    if process is None:
      return
    try:
      if process.stdin is not None:
        try:
          process.stdin.close()
        except BrokenPipeError:
          pass
        process.stdin = None
      try:
        process.communicate(timeout=20)
      except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
        try:
          process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
          process.kill()
          process.communicate()
      if self.frame_count == 0:
        print("[INFO] No simulation frames were recorded")
        return
      if process.returncode != 0 or not self.path.exists():
        raise RuntimeError(
          f"Failed to save simulation recording:\n{self._error_tail()}"
        )
      print(f"[INFO] Saved {self.frame_count} rendered frames: {self.path}")
    finally:
      if self._stderr is not None:
        self._stderr.close()
        self._stderr = None
