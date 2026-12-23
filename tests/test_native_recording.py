"""Simulation-time native recording, distinct physics states and encoder cleanup."""

import importlib
import json
import os
import shutil
import subprocess
from unittest.mock import MagicMock

import glfw
import mediapy as media
import mujoco
import numpy as np
import pytest
import tyro
from conftest import get_test_device, make_scene_and_sim

import mjlab
from mjlab.scripts.play import PlayConfig, run_play
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer.native.recording import NativeFrameRecorder, PhysicsFrameSampler
from mjlab.viewer.native.renderer import GlfwRgbRenderer
from mjlab.viewer.native.viewer import NativeMujocoViewer
from mjlab.viewer.viewer_config import ViewerConfig


@pytest.mark.parametrize("flag", ["--record_video", "--record-video"])
@pytest.mark.parametrize("enabled", [True, False])
def test_record_video_cli(flag, enabled):
  cfg = tyro.cli(PlayConfig, args=[flag, str(enabled)], config=mjlab.TYRO_FLAGS)
  assert cfg.record_video is enabled
  assert PlayConfig().record_video is False


@pytest.mark.parametrize(
  "cfg",
  [
    PlayConfig(record_video=True, viewer="viser"),
    PlayConfig(record_video=True, viewer="native", agent="zero"),
  ],
)
def test_recording_requires_native_and_checkpoint(cfg):
  with pytest.raises(ValueError, match="native viewer and a trained agent"):
    run_play("unused-task", cfg)


def test_physics_sampling_has_sixty_distinct_states_per_second():
  sampler = PhysicsFrameSampler(0.005)
  selected = [step for step in range(1, 201) if sampler.step()]
  assert len(selected) == len(set(selected)) == 60
  assert selected[:6] == [3, 7, 10, 13, 17, 20]
  ideal = np.arange(1, 61) / 60
  actual = np.asarray(selected) * 0.005
  assert np.max(np.abs(ideal - actual)) <= 1 / 600 + 1e-10


def test_encoder_backpressure_does_not_change_sampling_schedule():
  sampler = PhysicsFrameSampler(0.005)
  # A slow host may process these at arbitrary wall times; all physics steps
  # still pass through the sampler, including four per policy action.
  selected = []
  for control_step in range(50):
    for substep in range(4):
      if sampler.step():
        selected.append((control_step, substep))
  assert len(selected) == len(set(selected)) == 60
  assert sampler.frames == 60


def test_slow_physics_cannot_be_presented_as_genuine_sixty_fps():
  with pytest.raises(ValueError, match="Physics must run at least"):
    PhysicsFrameSampler(0.02)


def test_viewer_closes_window_if_encoder_finalization_fails():
  env = MagicMock()
  viewer = NativeMujocoViewer(env, MagicMock())
  handle = MagicMock()
  recorder = MagicMock()
  viewer.viewer = handle
  viewer._recorder = recorder
  recorder.stop.side_effect = RuntimeError("encoder failure")
  with pytest.raises(RuntimeError, match="encoder failure"):
    viewer.close()
  handle.close.assert_called_once()
  viewer.close()
  recorder.stop.assert_called_once()


def test_glfw_renderer_cleans_up_failed_initialization(monkeypatch):
  if not os.environ.get("DISPLAY"):
    pytest.skip("GLFW needs a display")
  assert glfw.init()
  model = mujoco.MjModel.from_xml_string("<mujoco/>")
  render_context = MagicMock()
  monkeypatch.setattr(mujoco, "MjrContext", MagicMock(return_value=render_context))
  monkeypatch.setattr(
    mujoco, "mjr_setBuffer", MagicMock(side_effect=RuntimeError("buffer failure"))
  )
  with pytest.raises(RuntimeError, match="buffer failure"):
    GlfwRgbRenderer(model, height=64, width=64)
  render_context.free.assert_called_once()
  assert not glfw.get_current_context()


def test_physics_rendering_records_motion_despite_slow_window_refresh(
  tmp_path, monkeypatch
):
  """200 real integrations -> 60 distinct images, with only two window syncs."""
  if not os.environ.get("DISPLAY"):
    pytest.skip("The native viewer needs a display")
  if shutil.which("ffprobe") is None:
    pytest.skip("ffprobe is unavailable")
  xml = (
    '<mujoco><worldbody><light pos="0 0 3"/>'
    '<geom type="plane" size="5 5 .1" rgba=".3 .4 .5 1"/>'
    '<body name="box" pos="0 0 .5"><freejoint/>'
    '<geom type="box" size=".2 .3 .4" rgba=".9 .2 .1 1"/>'
    "</body></worldbody></mujoco>"
  )
  scene, sim = make_scene_and_sim(
    get_test_device(),
    xml,
    (),
    num_envs=1,
    sim_cfg=SimulationCfg(
      mujoco=MujocoCfg(timestep=0.005, gravity=(0, 0, 0)), nconmax=16, njmax=20
    ),
  )
  sim.data.qvel[0, 0] = 2.0
  env = MagicMock()
  env.cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(1, 0, 0.5),
    distance=4,
    elevation=-25,
    azimuth=90,
  )
  env.num_envs = env.unwrapped.num_envs = 1
  env.unwrapped.sim = sim
  env.unwrapped.scene = scene
  env.unwrapped.physics_dt = 0.005
  env.unwrapped.step_dt = 0.02
  env.unwrapped.reward_manager.get_active_iterable_terms.return_value = []
  output = tmp_path / "physics.mp4"
  native = NativeMujocoViewer(
    env,
    MagicMock(),
    recording_path=output,
    recording_width=320,
    recording_height=240,
  )
  native._show_debug_vis = False
  # The play entry point defaults to EGL, which can fail alongside the native
  # desktop context. Recording must bypass that global backend altogether.
  default_context = MagicMock(side_effect=AssertionError("Default GL backend used"))
  gl_context = importlib.import_module("mujoco.rendering.classic.gl_context")
  monkeypatch.setattr(gl_context, "GLContext", default_context)
  positions = []

  def observe():
    assert isinstance(recorder, NativeFrameRecorder)
    if len(positions) < recorder.sampler.frames:
      positions.append(float(sim.data.qpos[0, 0]))

  try:
    native.setup()
    recorder = native._recorder
    assert isinstance(recorder, NativeFrameRecorder)
    sim.add_post_step_callback(observe)
    for step in range(200):
      sim.step()
      if step in (99, 199):
        native.sync_env_to_viewer()
    assert recorder.sampler.frames == recorder.frame_count == 60
    default_context.assert_not_called()
    assert len(positions) == 60 and np.all(np.diff(positions) > 0)
    assert native.viewer is not None
    native.viewer.close()
    native.close()
    native.close()
    # The callback is detached; further physics must not access a closed renderer.
    sim.remove_post_step_callback(observe)
    assert not sim._post_step_callbacks
    sim.step()
  finally:
    native.close()
  info = json.loads(
    subprocess.run(
      [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,codec_name,nb_frames",
        "-of",
        "json",
        str(output),
      ],
      capture_output=True,
      text=True,
      check=True,
    ).stdout
  )["streams"][0]
  assert info["codec_name"] == "h264"
  assert info["r_frame_rate"] == "60/1" and int(info["nb_frames"]) == 60
  frames = media.read_video(str(output))
  assert len(frames) == 60
  movement = np.mean(np.abs(np.diff(frames.astype(float), axis=0)), axis=(1, 2, 3))
  assert np.all(movement > 0.01), movement
