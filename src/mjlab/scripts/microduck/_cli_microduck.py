"""Task filtering shared by the dedicated Microduck command-line tools."""

import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks


def microduck_task_ids(*, include_amp: bool = False) -> list[str]:
  """The reference-motion evaluator only accepts tracking tasks."""
  prefixes = ("Mjlab-Tracking-Flat-Microduck",)
  if include_amp:
    prefixes += ("Mjlab-AMP-Flat-Microduck",)
  return [t for t in list_tasks() if t.startswith(prefixes)]
