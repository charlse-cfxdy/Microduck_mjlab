"""Play Microduck with the native or Viser backend."""

from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.scripts.play import main as play_main
from mjlab.viewer.microduck.native_viewer_microduck import MicroduckNativeMujocoViewer
from mjlab.viewer.microduck.viser_viewer_microduck import MicroduckViserPlayViewer


def main():
  play_main(
    microduck_task_ids(include_amp=True),
    prog="play-microduck",
    native_viewer_cls=MicroduckNativeMujocoViewer,
    viser_viewer_cls=MicroduckViserPlayViewer,
  )


if __name__ == "__main__":
  main()
