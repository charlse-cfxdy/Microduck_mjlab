"""Microduck AMP training and checkpoint settings."""

from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.amp.mdp.recovery.microduck_cfg import BRACE, TURN
from mjlab.tasks.amp.rl.config import amp_runner_cfg
from mjlab.tasks.amp.rl.recovery_demo import RecoveryDemoCfg

from .roller_env_cfgs import (
  ROLLER_RISE,
  ROLLER_TUCK,
  microduck_roller_amp_cfg,
)
from .walk_env_cfgs import TUCK, microduck_amp_cfg


def microduck_amp_ppo_runner_cfg(*, rollers: bool = False) -> RslRlOnPolicyRunnerCfg:
  if rollers:
    cfg = amp_runner_cfg("microduck_amp_roller", microduck_roller_amp_cfg())
  else:
    cfg = amp_runner_cfg("microduck_amp", microduck_amp_cfg())
  # With 0.25 rad per action unit this starts exploration at 0.125 rad.
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg["init_std"] = 0.5
  cfg.algorithm.entropy_coef = 0.003
  cfg.save_interval = 1000
  return cfg


@dataclass(kw_only=True)
class RecoveryRunnerCfg(RslRlOnPolicyRunnerCfg):
  demo: RecoveryDemoCfg


def _with_recovery(
  cfg: RslRlOnPolicyRunnerCfg, demo: RecoveryDemoCfg
) -> RecoveryRunnerCfg:
  cfg.actor.class_name = "mjlab.tasks.amp.rl.recovery_actor:RecoveryActor"
  assert cfg.actor.distribution_cfg is not None
  cfg.actor.distribution_cfg.update(
    class_name="mjlab.tasks.amp.rl.recovery_actor:RecoveryGaussian",
    recovery_std=0.35,
  )
  return RecoveryRunnerCfg(**vars(cfg), demo=demo)


def microduck_walk_recovery_ppo_runner_cfg() -> RecoveryRunnerCfg:
  cfg = microduck_amp_ppo_runner_cfg()
  cfg.experiment_name = "microduck_amp_walk_recovery"
  return _with_recovery(cfg, RecoveryDemoCfg(brace=BRACE, turn=TURN, tuck=TUCK.copy()))


def microduck_roller_recovery_ppo_runner_cfg() -> RecoveryRunnerCfg:
  cfg = microduck_amp_ppo_runner_cfg(rollers=True)
  cfg.experiment_name += "_recovery"
  demo = RecoveryDemoCfg(
    brace=BRACE,
    turn=TURN,
    tuck=ROLLER_TUCK.copy(),
    front_steps=29,
    rise=ROLLER_RISE.copy(),
    rise_steps=12,
    rollout_steps=156,
    calibrate_obs=True,
    updates=3000,
  )
  return _with_recovery(cfg, demo)
