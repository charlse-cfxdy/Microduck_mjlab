"""Train Microduck through the shared training and resume implementation."""

from mjlab.scripts.microduck._cli_microduck import microduck_task_ids
from mjlab.scripts.train import main as train_main


def main():
  train_main(microduck_task_ids(include_amp=True), prog="train-microduck")


if __name__ == "__main__":
  main()
