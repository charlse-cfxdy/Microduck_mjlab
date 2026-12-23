"""Register walking and skating independently of motion tracking."""

from mjlab.tasks.amp.rl.runner_microduck import (
  MicroduckAmpRunner,
  MicroduckRollerAmpRunner,
  MicroduckRollerRecoveryRunner,
  MicroduckWalkRecoveryRunner,
)
from mjlab.tasks.registry import register_mjlab_task

from .rl_cfg import (
  microduck_amp_ppo_runner_cfg,
  microduck_roller_recovery_ppo_runner_cfg,
  microduck_walk_recovery_ppo_runner_cfg,
)
from .roller_env_cfgs import (
  microduck_roller_flat_amp_env_cfg,
  microduck_roller_recovery_env_cfg,
)
from .walk_env_cfgs import microduck_flat_amp_env_cfg, microduck_walk_recovery_env_cfg

register_mjlab_task(
  task_id="Mjlab-AMP-Flat-Microduck",
  env_cfg=microduck_flat_amp_env_cfg(),
  play_env_cfg=microduck_flat_amp_env_cfg(play=True),
  rl_cfg=microduck_amp_ppo_runner_cfg(),
  runner_cls=MicroduckAmpRunner,
)

register_mjlab_task(
  task_id="Mjlab-AMP-Flat-Microduck-Walk-Recovery",
  env_cfg=microduck_walk_recovery_env_cfg(),
  play_env_cfg=microduck_walk_recovery_env_cfg(play=True),
  rl_cfg=microduck_walk_recovery_ppo_runner_cfg(),
  runner_cls=MicroduckWalkRecoveryRunner,
)

register_mjlab_task(
  task_id="Mjlab-AMP-Flat-Microduck-Roller",
  env_cfg=microduck_roller_flat_amp_env_cfg(),
  play_env_cfg=microduck_roller_flat_amp_env_cfg(play=True),
  rl_cfg=microduck_amp_ppo_runner_cfg(rollers=True),
  runner_cls=MicroduckRollerAmpRunner,
)

register_mjlab_task(
  task_id="Mjlab-AMP-Flat-Microduck-Roller-Recovery",
  env_cfg=microduck_roller_recovery_env_cfg(),
  play_env_cfg=microduck_roller_recovery_env_cfg(play=True),
  rl_cfg=microduck_roller_recovery_ppo_runner_cfg(),
  runner_cls=MicroduckRollerRecoveryRunner,
)
