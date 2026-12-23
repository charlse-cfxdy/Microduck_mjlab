"""Register walking and roller Microduck tracking with and without state estimation."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl.runner_microduck import (
  MicroduckMotionTrackingOnPolicyRunner,
)

from .env_cfgs import microduck_flat_tracking_env_cfg
from .rl_cfg import microduck_tracking_ppo_runner_cfg

for rollers, model_suffix in ((False, ""), (True, "-Roller")):
  for has_state, suffix in ((True, ""), (False, "-No-State-Estimation")):
    register_mjlab_task(
      task_id=f"Mjlab-Tracking-Flat-Microduck{model_suffix}{suffix}",
      env_cfg=microduck_flat_tracking_env_cfg(has_state, rollers=rollers),
      play_env_cfg=microduck_flat_tracking_env_cfg(
        has_state, play=True, rollers=rollers
      ),
      rl_cfg=microduck_tracking_ppo_runner_cfg(has_state, rollers=rollers),
      runner_cls=MicroduckMotionTrackingOnPolicyRunner,
    )
