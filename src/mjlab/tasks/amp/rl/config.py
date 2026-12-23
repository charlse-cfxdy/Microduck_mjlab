"""AMP options shared across robot-specific PPO configurations."""

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.amp.motion.motion_dataset import MotionDatasetCfg
from mjlab.tasks.amp.motion.motion_sampler import MotionSamplerCfg


@dataclass(kw_only=True)
class AmpCfg:
  dataset: MotionDatasetCfg
  sampler: MotionSamplerCfg
  enabled: bool = True
  """Set False for an ordinary PPO baseline in the same velocity environment."""
  task_weight: float = 0.6
  style_scale: float = 2.0
  hidden_dims: tuple[int, ...] = (1024, 512)
  learning_rate: float = 5e-5
  discriminator_updates: int | None = None
  """Optimizer steps per rollout. None follows the PPO minibatch count."""
  gradient_penalty: float = 10.0
  max_grad_norm: float = 0.5
  replay_capacity: int = 200_000
  batch_size: int = 1024


@dataclass(kw_only=True)
class AmpPpoCfg(RslRlPpoAlgorithmCfg):
  class_name: str = "mjlab.tasks.amp.rl.amp_ppo:AmpPPO"
  amp: AmpCfg


def amp_runner_cfg(experiment_name: str, amp: AmpCfg) -> RslRlOnPolicyRunnerCfg:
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
    algorithm=AmpPpoCfg(amp=amp, entropy_coef=0.01),
    experiment_name=experiment_name,
    save_interval=500,
    max_iterations=30_000,
  )
