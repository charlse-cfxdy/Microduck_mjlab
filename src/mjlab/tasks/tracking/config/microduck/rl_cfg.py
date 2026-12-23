"""Microduck PPO settings with separate experiments for the two actor inputs."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg


def microduck_tracking_ppo_runner_cfg(
  has_state_estimation: bool = True,
  *,
  rollers: bool = False,
) -> RslRlOnPolicyRunnerCfg:
  experiment = "microduck_tracking_roller" if rollers else "microduck_tracking"
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True),
    experiment_name=experiment if has_state_estimation else f"{experiment}_no_state",
    save_interval=1000,
    num_steps_per_env=24,
    max_iterations=8_000,
  )
