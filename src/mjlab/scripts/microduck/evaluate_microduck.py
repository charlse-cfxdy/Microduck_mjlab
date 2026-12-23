"""Evaluate local or W&B Microduck tracking checkpoints."""

from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.tasks.tracking.scripts.evaluate import main as evaluate_main


def main():
  evaluate_main(microduck_task_ids())


if __name__ == "__main__":
  main()
