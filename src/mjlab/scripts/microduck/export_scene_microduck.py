"""Export the Microduck asset or one of its task scenes."""

import tyro

import mjlab
from mjlab.scripts.export_scene import ExportSceneCfg, export_scene
from mjlab.scripts.microduck._cli_microduck import microduck_task_ids


def main():
  cfg = tyro.cli(
    ExportSceneCfg,
    default=ExportSceneCfg(target="microduck"),
    config=mjlab.TYRO_FLAGS,
  )
  if cfg.target not in ["microduck", *microduck_task_ids(include_amp=True)]:
    raise ValueError("Choose microduck or a registered Microduck task")
  export_scene(cfg)


if __name__ == "__main__":
  main()
