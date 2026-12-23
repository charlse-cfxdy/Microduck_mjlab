"""Offscreen preview of Microduck motion from native MuJoCo kinematics."""

import mujoco

from mjlab.viewer.offscreen_renderer import OffscreenRenderer


class MicroduckOffscreenRenderer(OffscreenRenderer):
  def update_native(self, data: mujoco.MjData, anchor_body_id: int) -> None:
    """Track the trunk of a single, already forwarded reference frame."""
    self._cam.lookat[:] = data.xpos[anchor_body_id]
    self.renderer.update_scene(data, camera=self._cam, scene_option=self._opt)
