"""Velocity tracking, posture and foot-contact rewards for AMP locomotion."""

import torch

from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse, yaw_quat


def track_velocity_xy(
  env: ManagerBasedRlEnv, std: float, std_y: float | None = None
) -> torch.Tensor:
  """Track body-frame velocity, optionally using a narrower lateral tolerance."""
  cmd = env.command_manager.get_command("twist")
  assert cmd is not None
  error = env.scene["robot"].data.root_link_lin_vel_b[:, :2] - cmd[:, :2]
  if std_y is None:
    std_y = std
  if std <= 0 or std_y <= 0:
    raise ValueError("Velocity tracking widths must be positive")
  return torch.exp(-((error[:, 0] / std).square() + (error[:, 1] / std_y).square()))


def track_yaw_rate(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  cmd = env.command_manager.get_command("twist")
  assert cmd is not None
  error = env.scene["robot"].data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
  return torch.exp(-error.square() / std**2)


class _CommandWindow:
  """Rolling sum for each environment's current constant velocity command."""

  def __init__(self, env: ManagerBasedRlEnv, window_steps: int, channels: int):
    if window_steps < 1:
      raise ValueError("window_steps must be positive")
    self._history = torch.zeros(window_steps, env.num_envs, channels, device=env.device)
    self._sum = torch.zeros_like(self._history[0])
    self._count = torch.zeros(env.num_envs, 1, device=env.device)
    self._command = torch.zeros(env.num_envs, 3, device=env.device)
    self._index = 0
    self._step = -1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._count[env_ids] = 0
    self._sum[env_ids] = 0

  def _update(self, step: int, cmd: torch.Tensor, sample: torch.Tensor) -> None:
    if self._step == step:
      return
    n = self._history.shape[0]
    changed = (self._command != cmd).any(dim=1, keepdim=True)
    self._command.copy_(cmd)
    self._sum.masked_fill_(changed, 0)
    self._count.masked_fill_(changed, 0)
    # Old entries are ignored until this environment has refilled the ring.
    oldest = self._history[self._index]
    self._sum.sub_(torch.where(self._count == n, oldest, 0.0))
    self._sum.add_(sample)
    oldest.copy_(sample)
    self._count.add_(1).clamp_max_(n)
    self._index = (self._index + 1) % n
    self._step = step


class WindowedVelocityTracking(_CommandWindow):
  """Score mean body velocity over a gait window, with immediate stop feedback."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    if not 0 <= params["instant_weight"] <= 1:
      raise ValueError("Expected instant_weight in [0, 1]")
    widths = [params["std"]]
    if not params.get("yaw", False):
      widths.append(params.get("std_y", params["std"]))
    if min(widths) <= 0:
      raise ValueError("Velocity tracking widths must be positive")
    super().__init__(env, params["window_steps"], len(widths))
    self._width = torch.tensor(widths, device=env.device)

  @property
  def mean_error(self) -> torch.Tensor:
    """Signed error in physical units since the last reset or command change."""
    return self._sum / self._count.clamp_min(1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    window_steps: int,
    instant_weight: float,
    std: float,
    std_y: float | None = None,
    yaw: bool = False,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command("twist")
    assert cmd is not None
    data = env.scene["robot"].data
    if yaw:
      error = data.root_link_ang_vel_b[:, 2:3] - cmd[:, 2:3]
    else:
      error = data.root_link_lin_vel_b[:, :2] - cmd[:, :2]
    self._update(env.common_step_counter, cmd, error)

    instant = torch.exp(-(error / self._width).square().sum(-1))
    averaged = torch.exp(-(self.mean_error / self._width).square().sum(-1))
    moving = (cmd != 0).any(dim=1)
    return torch.where(moving, torch.lerp(averaged, instant, instant_weight), instant)


class WindowedForwardBias(_CommandWindow):
  """Penalize persistent foot offset (m) or trunk roll and pitch (rad) in a stride."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    if params["tolerance"] < 0 or params["scale"] <= 0:
      raise ValueError("Expected nonnegative tolerance and positive scale")
    if params["quantity"] not in ("foot_offset", "trunk_tilt"):
      raise ValueError("Expected foot_offset or trunk_tilt")
    channels = 1 if params["quantity"] == "foot_offset" else 2
    super().__init__(env, params["window_steps"], channels)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    quantity: str,
    window_steps: int,
    min_forward_speed: float,
    max_lateral_speed: float,
    max_yaw_rate: float,
    tolerance: float,
    scale: float,
  ) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    data = env.scene[asset_cfg.name].data
    if quantity == "foot_offset":
      # Only remove yaw. Vertical foot separation must not affect the offset.
      left, right = data.body_link_pos_w[:, asset_cfg.body_ids].unbind(dim=1)
      sample = quat_apply_inverse(yaw_quat(data.root_link_quat_w), left - right)[:, :1]
    else:
      roll, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
      sample = torch.stack((roll, pitch), dim=-1)
    self._update(env.common_step_counter, cmd, sample)

    # A partial stride can look biased even when the two feet alternate normally.
    active = (
      (cmd[:, 0] > min_forward_speed)
      & (cmd[:, 1].abs() < max_lateral_speed)
      & (cmd[:, 2].abs() < max_yaw_rate)
      & (self._count[:, 0] == window_steps)
    )
    excess = (self._sum.abs() / window_steps - tolerance).clamp_min(0)
    return torch.where(active, (excess / scale).square().sum(-1), 0.0)


def vertical_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_lin_vel_b[:, 2].square()


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Penalize roll and pitch rates of the selected root in world coordinates."""
  data = env.scene[asset_cfg.name].data
  return data.body_link_ang_vel_w[:, asset_cfg.body_ids, :2].square().sum((1, 2))


def stand_still_joint_deviation_l1(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
  yaw_threshold: float,
) -> torch.Tensor:
  """Return to the default pose only when both translation and yaw are small."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  standing = (command[:, :2].norm(dim=-1) < command_threshold) & (
    command[:, 2].abs() < yaw_threshold
  )
  deviation = mdp.joint_pos_rel(env, asset_cfg=asset_cfg).abs().sum(dim=-1)
  return deviation * standing


def _feet_in_contact(
  env: ManagerBasedRlEnv, sensor_name: str, contact_threshold: float
) -> torch.Tensor:
  """Catch brief stance contacts using each foot's recent net forces."""
  sensor: ContactSensor = env.scene[sensor_name]
  forces = sensor.data.force_history
  assert forces is not None
  return forces.norm(dim=-1).amax(dim=-1) > contact_threshold


def feet_slide(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str,
  contact_threshold: float,
) -> torch.Tensor:
  """Penalize horizontal sole speed on static ground, including at standstill."""
  contacts = _feet_in_contact(env, sensor_name, contact_threshold)
  data = env.scene[asset_cfg.name].data
  speed = data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
  return (speed * contacts).sum(dim=-1)


def swing_feet_clearance(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str,
  contact_threshold: float,
  target_height: float,
  velocity_threshold: float,
) -> torch.Tensor:
  """Penalize low, moving swing soles relative to the local flat ground."""
  if target_height <= 0 or velocity_threshold <= 0:
    raise ValueError("Swing height and velocity threshold must be positive")
  contacts = _feet_in_contact(env, sensor_name, contact_threshold)
  data = env.scene[asset_cfg.name].data
  height = data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  velocity = (
    data.site_lin_vel_w[:, asset_cfg.site_ids] - data.root_link_lin_vel_w[:, None]
  )
  rotation = data.root_link_quat_w[:, None].expand(-1, velocity.shape[1], -1)
  speed = quat_apply_inverse(rotation, velocity)[..., :2].norm(dim=-1)
  deficit = (1 - height / target_height).clamp(0, 1)
  moving = (speed / velocity_threshold - 1).clamp(0, 1)
  return (deficit * moving * ~contacts).sum(dim=-1)


def feet_air_time_positive_biped(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
  threshold: float,
  yaw_threshold: float | None = None,
) -> torch.Tensor:
  """Reward single support during translation and optionally in-place turns."""
  sensor: ContactSensor = env.scene[sensor_name]
  air = sensor.data.current_air_time
  stance = sensor.data.current_contact_time
  assert air is not None and stance is not None
  if stance.shape[1] != 2:
    raise ValueError("Biped air time requires one contact channel per foot")
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = command[:, :2].norm(dim=-1) > command_threshold
  if yaw_threshold is not None:
    moving |= command[:, 2].abs() > yaw_threshold
  contact = stance > 0
  single_stance = contact[:, 0] ^ contact[:, 1]
  duration = torch.where(contact, stance, air).amin(dim=-1)
  return duration.clamp_max(threshold) * (single_stance & moving)


def foot_landings(
  env: ManagerBasedRlEnv, sensor_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return a touchdown mask and the preceding air times, ignoring initial stance."""
  sensor: ContactSensor = env.scene[sensor_name]
  air = sensor.data.last_air_time
  assert air is not None
  return sensor.compute_first_contact(env.step_dt) & (air > 0), air


def short_swing_landings(
  env: ManagerBasedRlEnv, sensor_name: str, min_air_time: float
) -> torch.Tensor:
  """Charge for very brief swings once at touchdown, without prescribing a gait."""
  if min_air_time <= 0:
    raise ValueError("Minimum swing duration must be positive")
  landed, air = foot_landings(env, sensor_name)
  # last_air_time includes the physics substep that detected touchdown.
  duration = (air - env.physics_dt).clamp_min(0)
  return ((1 - duration / min_air_time).clamp_min(0) * landed).sum(-1)


def undesired_contacts(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  return found.sum(-1).float()


def contact_fraction(
  env: ManagerBasedRlEnv, sensor_name: str, force_threshold: float
) -> torch.Tensor:
  """Fraction of monitored body/substep pairs with contact above threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  forces = sensor.data.force_history
  assert forces is not None
  return (forces.norm(dim=-1) > force_threshold).float().mean(dim=(1, 2))
