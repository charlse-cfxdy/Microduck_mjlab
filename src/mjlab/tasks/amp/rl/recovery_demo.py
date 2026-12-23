"""One-time imitation of successful simulated starts before on-policy learning."""

from dataclasses import dataclass, field

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization

from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.amp.mdp.recovery.state import recovery_state


@dataclass(kw_only=True)
class RecoveryDemoCfg:
  brace: tuple[dict[str, float], ...]
  turn: tuple[dict[str, float], ...]
  tuck: dict[str, float]
  brace_steps: int = 16
  turn_steps: int = 19
  align_steps: int = 17
  lean_steps: int = 9
  front_steps: int = 19
  rise: dict[str, float] = field(default_factory=dict)
  rise_steps: int = 0
  rollout_steps: int = 147
  calibrate_obs: bool = False
  updates: int = 1500
  batch_size: int = 2048
  learning_rate: float = 5e-4


def _target(action: JointPositionAction, angles: dict[str, float]) -> torch.Tensor:
  """Invert the configured position targets in actor order."""
  assert isinstance(action.offset, torch.Tensor)
  target = action.offset.clone()
  for name, angle in angles.items():
    target[:, action.target_names.index(name)] = angle
  return (target - action.offset) / action.scale


@torch.no_grad()
def _calibrate_obs(normalizer: EmpiricalNormalization, samples: torch.Tensor) -> None:
  """Mix the two populations equally, retaining the checkpoint's sample count."""
  # Upright-only policies can have almost constant gravity and neck features.
  # Merge moments locally before imitation. PPO broadcasts the trained actor.
  variance, mean = torch.var_mean(samples, dim=0, correction=0, keepdim=True)
  stats = dict(normalizer.named_buffers())
  delta = mean - stats["_mean"]
  stats["_mean"].add_(delta * 0.5)
  stats["_var"].lerp_(variance, 0.5).add_(delta.square() * 0.25)
  stats["_std"].copy_(stats["_var"].sqrt())


@torch.no_grad()
def _collect(
  env: RslRlVecEnvWrapper, actor: MLPModel, cfg: RecoveryDemoCfg
) -> tuple[torch.Tensor, torch.Tensor] | None:
  base = env.unwrapped
  state = recovery_state(base)
  action = base.action_manager.get_term("joint_pos")
  assert isinstance(action, JointPositionAction)
  tuck = _target(action, cfg.tuck)
  rise = _target(action, cfg.rise) if cfg.rise_steps else None
  event = base.event_manager.get_term_cfg("recovery_start")
  original = event.params
  step = base.common_step_counter
  # Include the old gait and the transition back to locomotion in the fit.
  event.params = {
    **original,
    "start_probs": (0.0, 0.25, 0.125, 0.125, 0.125),
    "lean_prob": 0.25,
    "varied": True,
    "previous_prob": 0.0,
    "full_prob": 1.0,
  }
  try:
    obs, _ = env.reset()
    kind = state.start_pose.clone()
    roll = kind >= 3
    turn_end = cfg.brace_steps + cfg.turn_steps
    tuck_start = torch.where(
      roll, turn_end + cfg.align_steps, state.leaning.long() * cfg.lean_steps
    )
    rise_start = tuck_start + cfg.front_steps
    brace = torch.zeros_like(tuck)
    turn = torch.zeros_like(tuck)
    for i, (hold, rotate) in enumerate(zip(cfg.brace, cfg.turn, strict=True), 3):
      use = (kind == i)[:, None]
      brace = torch.where(use, _target(action, hold), brace)
      turn = torch.where(use, _target(action, rotate), turn)
    observations, targets = [], []
    valid = torch.ones_like(roll)
    for t in range(cfg.rollout_steps):
      target = actor(obs)
      # Center the joints before tucking when a leg is trapped under the
      # body. A normal prone start goes straight to the original tuck.
      if t < turn_end + cfg.align_steps + cfg.front_steps + cfg.rise_steps:
        aligning = (kind == 2) & (t < tuck_start)
        target = torch.where(aligning[:, None], 0.0, target)
        if t < turn_end + cfg.align_steps:
          phase = brace if t < cfg.brace_steps else turn if t < turn_end else 0.0
          target = torch.where(roll[:, None], phase, target)
        tucking = (kind >= 2) & (t >= tuck_start) & (t < rise_start)
        target = torch.where(tucking[:, None], tuck, target)
        if rise is not None:
          rising = (kind >= 2) & (t >= rise_start) & (t < rise_start + cfg.rise_steps)
          target = torch.where(rising[:, None], rise, target)
      observations.append(obs["actor"].clone())
      targets.append(target)
      obs, _, done, _ = env.step(target)
      valid &= ~done.bool()
      if t == turn_end + cfg.align_steps - 1:
        valid &= ~roll | state.prone
    keep = valid & ~state.active & ((kind == 0) | state.held)
    counts = torch.stack([(keep & (kind == i)).sum() for i in range(2, 6)]).tolist()
    print(f"[Recovery] Kept prone, supine, right, left demonstrations {counts}")
    if not sum(counts):
      print("[Recovery] No successful demonstrations. Skipping imitation.")
      return None
    x = torch.stack(observations)[:, keep].flatten(0, 1)
    y = torch.stack(targets)[:, keep].flatten(0, 1)
    if cfg.calibrate_obs and isinstance(actor.obs_normalizer, EmpiricalNormalization):
      _calibrate_obs(actor.obs_normalizer, x)
    return actor.obs_normalizer(x), y
  finally:
    # Demonstrations are outside the PPO curriculum and rollout buffer.
    event.params = original
    base.common_step_counter = step
    state.resolved.zero_()
    state.step = -1
    env.reset()


def imitate_recovery(
  env: RslRlVecEnvWrapper, actor: MLPModel, cfg: RecoveryDemoCfg
) -> bool:
  """Fit the actor mean, optionally calibrating its input before the fit."""
  if cfg.updates <= 0:
    return False
  data = _collect(env, actor, cfg)
  if data is None:
    return False
  x, y = data
  optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=cfg.learning_rate)
  for _ in range(cfg.updates):
    indices = torch.randint(len(y), (cfg.batch_size,), device=x.device)
    loss = (actor.mlp(x[indices]) - y[indices]).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
      actor.mlp.parameters(), 10.0, error_if_nonfinite=True
    )
    optimizer.step()
  optimizer.zero_grad(set_to_none=True)
  print(f"[Recovery] Imitation finished after {cfg.updates} updates")
  return True
