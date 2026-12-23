"""Camera and visual scale for Microduck playback and reference videos."""

import mujoco

from mjlab.viewer.viewer_config import ViewerConfig


def microduck_scene_visuals(spec: mujoco.MjSpec) -> None:
  """Keep the native viewer's world axes below the walking robot's trunk."""
  spec.visual.scale.framelength = 0.65
  spec.visual.scale.framewidth = 0.04


def microduck_viewer_config() -> ViewerConfig:
  return ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="trunk_base",
    distance=0.55,
    elevation=-12.0,
    azimuth=120.0,
    fovy=50.0,
  )
