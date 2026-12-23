"""PPO with a separately trained least-squares motion prior."""

from dataclasses import asdict
from typing import TYPE_CHECKING, cast

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.utils import reduce_gradients_in_buckets
from tensordict import TensorDict

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.amp.mdp.velocity_command import UniformVelocityCommandCfg
from mjlab.tasks.amp.motion.motion_dataset import MotionDataset, MotionDatasetCfg
from mjlab.tasks.amp.motion.motion_loader import MotionSpec
from mjlab.tasks.amp.motion.motion_sampler import MotionSampler, MotionSamplerCfg

from .config import AmpCfg
from .discriminator import Discriminator
from .replay_buffer import ReplayBuffer

if TYPE_CHECKING:
  from torch.distributed import distributed_c10d as dist
else:
  import torch.distributed as dist


def valid_windows(context: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
  """Reject discontinuities and any frame excluded by the optional task mask."""
  steps = context[:, :, 3]
  commands = context[:, :, :3]
  complete = (steps.diff(dim=1) == 1).all(1)
  if context.shape[-1] == 5:
    complete &= context[:, :, 4].bool().all(1)
  constant = (commands == commands[:, :1]).all(dim=(1, 2))
  return complete & constant & ~dones.bool()


class AmpPPO(PPO):
  """Keep PPO storage, advantage calculation and optimization in RSL-RL."""

  amp: AmpCfg
  spec: MotionSpec
  ranges: tuple[tuple[float, float], ...]
  style_scale: float
  discriminator: Discriminator
  disc_optimizer: torch.optim.Adam

  @staticmethod
  def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPO:
    options = cfg["algorithm"].copy()
    params = options.pop("amp").copy()
    if not params.pop("enabled"):
      options["class_name"] = "PPO"
      return PPO.construct_algorithm(obs, env, {**cfg, "algorithm": options}, device)

    algo = PPO.construct_algorithm(obs, env, {**cfg, "algorithm": options}, device)
    assert isinstance(algo, AmpPPO)
    base = cast(RslRlVecEnvWrapper, env).unwrapped
    state = base.observation_manager.get_term_cfg("amp", "state")
    asset = state.params["asset_cfg"]
    twist = base.command_manager.get_term_cfg("twist")
    assert isinstance(twist, UniformVelocityCommandCfg)
    ranges = twist.ranges
    algo.ranges = (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
    history, frame_dim = cast(torch.Tensor, obs["amp"]).shape[1:]
    algo.spec = MotionSpec(
      root_body=base.scene[asset.name].body_names[0],
      joints=tuple(asset.joint_names),
      key_bodies=tuple(asset.body_names),
      history_length=history,
      step_dt=base.step_dt,
      include_root_lin_vel=state.params.get("include_root_lin_vel", False),
    )
    algo.amp = AmpCfg(
      dataset=MotionDatasetCfg(**params.pop("dataset")),
      sampler=MotionSamplerCfg(**params.pop("sampler")),
      **params,
    )
    if not 0 <= algo.amp.task_weight <= 1 or algo.amp.batch_size < 1:
      raise ValueError("Invalid AMP task weight or batch size")
    if (
      algo.amp.discriminator_updates is not None and algo.amp.discriminator_updates < 1
    ):
      raise ValueError("AMP discriminator_updates must be positive")
    algo.style_scale = algo.amp.style_scale
    if base.cfg.scale_rewards_by_dt:
      algo.style_scale *= base.step_dt
    algo.discriminator = Discriminator(frame_dim, history, algo.amp.hidden_dims).to(
      device
    )
    algo.disc_optimizer = torch.optim.Adam(
      algo.discriminator.parameters(), lr=algo.amp.learning_rate
    )
    return algo

  def train_mode(self) -> None:
    super().train_mode()
    self.prepare_sampler()

  def prepare_sampler(self, reset_joints: tuple[str, ...] = ()) -> MotionSampler:
    """Share a single expert library with optional reference-state resets."""
    if not hasattr(self, "sampler") or (
      reset_joints and self.sampler.dataset.reset_states is None
    ):
      data = MotionDataset(
        self.amp.dataset, self.spec, self.device, reset_joints=reset_joints
      )
      self.sampler = MotionSampler(data, self.amp.sampler, self.ranges)
      self.replay = ReplayBuffer(
        self.amp.replay_capacity, data.windows.shape[1], self.device
      )
      print(
        f"[AMP] {len(data.windows)} expert windows from {self.amp.dataset.motion_dir}"
      )
    return self.sampler

  def process_env_step(
    self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
  ) -> None:
    context = cast(torch.Tensor, obs["amp_context"])
    windows = cast(torch.Tensor, obs["amp"]).flatten(1)
    ready = valid_windows(context, dones)
    bins, supported = self.sampler.lookup(context[:, -1, :3])
    # Coverage selects the expert distribution, not eligibility for AMP.
    ids = ready.nonzero().flatten()
    self.replay.insert(windows[ids], bins[ids])
    style = self.discriminator.style_reward(windows) * self.style_scale
    mixed = torch.where(
      ready, torch.lerp(style, rewards, self.amp.task_weight), rewards
    )
    extras.setdefault("log", {}).update(
      {
        "AMP/task_reward": rewards.mean(),
        "AMP/style_reward": (style * ready).mean(),
        "AMP/mixed_reward": mixed.mean(),
        "AMP/ready_fraction": ready.float().mean(),
        "AMP/matched_fraction": supported.float().mean(),
        "AMP/fallback_fraction": (ready & ~supported).float().mean(),
      }
    )
    super().process_env_step(obs, mixed, dones, extras)

  def update(self) -> dict[str, float]:
    losses = super().update()
    ready = self.replay.size > 0
    if self.is_multi_gpu:
      # All workers must enter the same normalization and gradient collectives.
      available = torch.tensor(int(ready), device=self.device)
      dist.all_reduce(available, op=dist.ReduceOp.MIN)
      ready = bool(available.item())
    if not ready:
      return losses
    stats = []
    updates = self.amp.discriminator_updates
    if updates is None:
      updates = self.num_learning_epochs * self.num_mini_batches
    for _ in range(updates):
      policy, bins = self.replay.sample(self.amp.batch_size)
      expert = self.sampler.sample(bins)
      loss, gp = self.discriminator.loss(policy, expert, self.amp.gradient_penalty)
      self.disc_optimizer.zero_grad(set_to_none=True)
      loss.backward()
      if self.is_multi_gpu:
        reduce_gradients_in_buckets(
          self.discriminator.parameters(),
          self.gpu_world_size,
          self.grad_reduce_bucket_mb,
        )
      torch.nn.utils.clip_grad_norm_(
        self.discriminator.parameters(), self.amp.max_grad_norm, error_if_nonfinite=True
      )
      self.disc_optimizer.step()
      stats.append(torch.stack((loss.detach(), gp.detach())))
    disc_loss, penalty = torch.stack(stats).mean(0).tolist()
    return {**losses, "amp_discriminator": disc_loss, "amp_gradient_penalty": penalty}

  def broadcast_parameters(self) -> None:
    super().broadcast_parameters()
    for tensor in self.discriminator.state_dict().values():
      dist.broadcast(tensor, src=0)

  def _feature_spec(self) -> dict:
    layout = asdict(self.spec)
    if not self.spec.include_root_lin_vel:
      # Preserve the feature layout saved by existing Walk checkpoints.
      layout.pop("include_root_lin_vel")
    return {"version": 1, **layout}

  def save(self) -> dict:
    return {
      **super().save(),
      "amp_feature_spec": self._feature_spec(),
      "amp_discriminator": self.discriminator.state_dict(),
      "amp_optimizer": self.disc_optimizer.state_dict(),
    }

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    if load_cfg is None or load_cfg.get("amp"):
      if loaded_dict.get("amp_feature_spec") != self._feature_spec():
        raise ValueError("Checkpoint has a missing or incompatible AMP feature layout")
      self.discriminator.load_state_dict(
        loaded_dict["amp_discriminator"], strict=strict
      )
      if load_cfg is None or load_cfg.get("optimizer"):
        self.disc_optimizer.load_state_dict(loaded_dict["amp_optimizer"])
    return super().load(loaded_dict, load_cfg, strict)
