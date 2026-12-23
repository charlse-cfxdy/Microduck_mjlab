"""Inspect generated terrain with the Microduck asset."""

from functools import partial

from mjlab.scripts.visualize_terrain import main as visualize_main
from mjlab.tasks.tracking.config.microduck.env_cfgs import microduck_tracking_robot_cfg


def main():
  visualize_main(
    {
      "None": None,
      "Microduck": microduck_tracking_robot_cfg,
      "Microduck Roller": partial(microduck_tracking_robot_cfg, rollers=True),
    }
  )


if __name__ == "__main__":
  main()
