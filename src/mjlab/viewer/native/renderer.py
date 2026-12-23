"""RGB rendering with an explicit GLFW context for native viewer recordings."""

import ctypes

import glfw
import mujoco
import numpy as np
from mujoco.glfw import GLContext


class GlfwRgbRenderer:
  """Render physics states without using MuJoCo's process-wide EGL backend.

  The hidden GLFW context uses the same window system as the native viewer.
  All GL resources are freed while their owning context is current.
  """

  def __init__(self, model: mujoco.MjModel, height: int, width: int):
    self._model = model
    self._scene = mujoco.MjvScene(model, maxgeom=10000)
    self._rect = mujoco.MjrRect(0, 0, width, height)
    self._shape = (height, width, 3)
    self._gl_context: GLContext | None = None
    self._mjr_context: mujoco.MjrContext | None = None
    previous = glfw.get_current_context()
    try:
      self._gl_context = GLContext(width, height)
      self._gl_context.make_current()
      if not glfw.get_current_context():
        raise RuntimeError("Failed to create the GLFW recording context")
      self._mjr_context = mujoco.MjrContext(
        model, mujoco.mjtFontScale.mjFONTSCALE_150.value
      )
      mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr_context)
    except BaseException:
      self.close()
      raise
    finally:
      glfw.make_context_current(previous)

  @property
  def scene(self) -> mujoco.MjvScene:
    return self._scene

  def update_scene(
    self,
    data: mujoco.MjData,
    *,
    camera: str | mujoco.MjvCamera,
    scene_option: mujoco.MjvOption,
  ) -> None:
    if isinstance(camera, str):
      camera_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
      if camera_id < 0:
        raise ValueError(f"The camera {camera!r} does not exist")
      camera = mujoco.MjvCamera()
      camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
      camera.fixedcamid = camera_id
    mujoco.mjv_updateScene(
      self._model,
      data,
      scene_option,
      None,
      camera,
      mujoco.mjtCatBit.mjCAT_ALL,
      self._scene,
    )

  def render(self) -> np.ndarray:
    if self._gl_context is None or self._mjr_context is None:
      raise RuntimeError("The GLFW recording renderer is closed")
    previous = glfw.get_current_context()
    try:
      self._gl_context.make_current()
      pixels = np.empty(self._shape, dtype=np.uint8)
      mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr_context)
      mujoco.mjr_render(self._rect, self._scene, self._mjr_context)
      mujoco.mjr_readPixels(pixels, None, self._rect, self._mjr_context)
      return np.flipud(pixels).copy()
    finally:
      glfw.make_context_current(previous)

  def close(self) -> None:
    gl_context = self._gl_context
    if gl_context is None:
      return
    previous = glfw.get_current_context()
    try:
      gl_context.make_current()
      current = glfw.get_current_context()
      if (
        ctypes.cast(previous, ctypes.c_void_p).value
        == ctypes.cast(current, ctypes.c_void_p).value
      ):
        # Initialization failures can close while our own context is current.
        # Restoring that window after free() would bind a destroyed context.
        previous = None
      if self._mjr_context is not None:
        self._mjr_context.free()
        self._mjr_context = None
    finally:
      gl_context.free()
      self._gl_context = None
      glfw.make_context_current(previous)
