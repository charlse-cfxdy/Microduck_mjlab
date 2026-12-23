"""Sample body-frame twist commands held over each AMP reference window."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from viser import Icon

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class UniformVelocityCommand(CommandTerm):
  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    fractions = (
      cfg.rel_longitudinal_envs,
      cfg.rel_lateral_envs,
      cfg.rel_yaw_envs,
      cfg.rel_forward_envs,
    )
    if not all(0 <= p <= 1 for p in fractions) or sum(fractions) > 1:
      raise ValueError("Invalid single-axis command fractions, expected sum <= 1")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_world_env = torch.zeros_like(self.is_heading_env)
    self.is_forward_env = torch.zeros_like(self.is_heading_env)

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    # Set by create_gui() when the viewer is active.
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: dict[int, viser.GuiSliderHandle] = {}
    self._joystick_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  def _update_metrics(self) -> None:
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_vel_xy"] += (
      torch.norm(
        self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1
      )
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
      / max_command_step
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) < self.cfg.rel_standing_envs

    self.is_world_env[env_ids] = r.uniform_(0.0, 1.0) < self.cfg.rel_world_envs
    if self.cfg.enable_single_axis_sampling:
      self._sample_single_axis(env_ids, r.uniform_(0.0, 1.0))
    else:
      self.is_forward_env[env_ids] = False
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    # Forward-only commands are a separate, positive-speed subset.
    if self.cfg.enable_single_axis_sampling and self.cfg.rel_forward_envs > 0:
      fwd_ids = env_ids[self.is_forward_env[env_ids]]
      self.vel_command_b[fwd_ids, 0] = (
        self.vel_command_b[fwd_ids, 0].abs().clamp(min=0.3)
      )
      self.vel_command_b[fwd_ids, 1:] = 0.0
      self.is_heading_env[fwd_ids] = False
      self.is_world_env[fwd_ids] = False

  def _sample_single_axis(self, env_ids: torch.Tensor, split: torch.Tensor) -> None:
    """Reserve disjoint parts of the same draw for each single-axis command."""
    self.is_forward_env[env_ids] = split >= 1.0 - self.cfg.rel_forward_envs
    # Keep the sampled sign and speed. If an axis is disabled, leave its share
    # in the mixed distribution instead of generating extra standing commands.
    x_end = self.cfg.rel_longitudinal_envs
    y_end = x_end + self.cfg.rel_lateral_envs
    yaw_end = y_end + self.cfg.rel_yaw_envs
    if yaw_end > 0:
      vx, vy, wz = self.vel_command_b[env_ids].unbind(-1)
      x_only = (split < x_end) & (vx != 0)
      y_only = (split >= x_end) & (split < y_end) & (vy != 0)
      yaw_only = (split >= y_end) & (split < yaw_end) & (wz != 0)
      single = x_only | y_only | yaw_only
      self.vel_command_b[env_ids, 0] = vx.masked_fill(y_only | yaw_only, 0.0)
      self.vel_command_b[env_ids, 1] = vy.masked_fill(x_only | yaw_only, 0.0)
      self.vel_command_b[env_ids, 2] = wz.masked_fill(x_only | y_only, 0.0)
      self.is_heading_env[env_ids] &= ~single
      self.is_world_env[env_ids] &= ~single

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    if self.cfg.init_velocity_prob > 0.0:
      assert isinstance(env_ids, torch.Tensor)
      r = torch.empty(len(env_ids), device=self.device)
      init_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob]
      if len(init_ids) > 0:
        # Resolve standing, heading and world-frame envs so the command read below
        # is the one they will receive. Derived kinematics are stale here, so the
        # heading comes from qpos.
        quat_w = self._env.sim.data.qpos[:, self.robot.indexing.free_joint_q_adr[3:7]]
        forward_w = quat_apply(quat_w, self.robot.data.forward_vec_b)
        heading_w = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        self._resolve_command(heading_w, init_ids)
        # Start these envs already moving at the commanded planar velocity.
        # Safe pre-forward: the body-frame write reads orientation from qpos.
        vel_b = torch.zeros(len(init_ids), 6, device=self.device)
        vel_b[:, :2] = self.vel_command_b[init_ids, :2]
        vel_b[:, 5] = self.vel_command_b[init_ids, 2]
        self.robot.write_root_link_velocity_b_to_sim(vel_b, env_ids=init_ids)
    return extras

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # Pure function of the current state; refreshing all envs is safe.
    del env_ids
    self._resolve_command(self.robot.data.heading_w)

  def _resolve_command(
    self, heading_w: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    scope = torch.zeros_like(self.is_heading_env)
    scope[slice(None) if env_ids is None else env_ids] = True
    cmd = self.vel_command_b
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - heading_w)
      yaw = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error,
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
      cmd[:, 2] = torch.where(self.is_heading_env & scope, yaw, cmd[:, 2])
    if self.cfg.rel_world_envs > 0:
      is_world = self.is_world_env & scope
      cos_h, sin_h = torch.cos(heading_w), torch.sin(heading_w)
      vx_w, vy_w = self.vel_command_w[:, 0], self.vel_command_w[:, 1]
      cmd[:, 0] = torch.where(is_world, cos_h * vx_w + sin_h * vy_w, cmd[:, 0])
      cmd[:, 1] = torch.where(is_world, -sin_h * vx_w + cos_h * vy_w, cmd[:, 1])

    is_standing = (self.is_standing_env & scope).unsqueeze(-1)
    self.vel_command_b.masked_fill_(is_standing, 0.0)
    self.vel_command_w.masked_fill_(is_standing, 0.0)

  # GUI.

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Create velocity joystick sliders in the Viser viewer."""
    ranges = self.cfg.ranges

    axes = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
    sliders: dict[int, viser.GuiSliderHandle] = {}

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for index, label in enumerate(axes):
        lo, hi = getattr(ranges, label)
        # Fixed axes (e.g. no lateral motion) have no valid slider interval.
        if lo == hi:
          continue
        max_val = hi if hi > 0 else abs(lo)
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=max_val,
          step=0.1,
          min=min(0.1, max_val),
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-max_val,
          max=max_val,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders[index] = slider

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders.values():
          s.value = 0.0

    # Store GUI state for compute() override.
    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    super().compute(dt, env_ids)
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, s in self._joystick_sliders.items():
        self.vel_command_b[idx, i] = s.value

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    """Draw commanded (blue/green) and measured (cyan/light green) velocities."""
    data = self.robot.data
    origins = data.root_link_pos_w.cpu().numpy()
    rotations = matrix_from_quat(data.root_link_quat_w).cpu().numpy()
    targets = self.command.cpu().numpy()
    linear = data.root_link_lin_vel_b.cpu().numpy()
    angular = data.root_link_ang_vel_b.cpu().numpy()
    scale = self.cfg.viz.scale
    offset = np.array([0.0, 0.0, self.cfg.viz.z_offset])
    for i in visualizer.get_env_indices(self.num_envs):
      rotation = rotations[i]
      start = origins[i] + rotation @ offset
      for xy, yaw, xy_color, yaw_color in (
        (targets[i, :2], targets[i, 2], (0.2, 0.2, 0.6, 0.6), (0.2, 0.6, 0.2, 0.6)),
        (linear[i, :2], angular[i, 2], (0.0, 0.6, 0.6, 0.7), (0.6, 1.0, 0.4, 0.7)),
      ):
        end_xy = start + scale * (rotation[:, :2] @ xy)
        end_yaw = start + scale * rotation[:, 2] * yaw
        visualizer.add_arrow(start, end_xy, color=xy_color, width=0.015)
        visualizer.add_arrow(start, end_yaw, color=yaw_color, width=0.015)


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  enable_single_axis_sampling: bool = True
  """Reserve single-axis and forward-only commands. Standing is independent."""
  rel_longitudinal_envs: float = 0.0
  """Fraction of non-standing samples reserved for pure forward/backward motion."""
  rel_lateral_envs: float = 0.0
  """Disjoint fraction of non-standing samples reserved for pure lateral motion."""
  rel_yaw_envs: float = 0.0
  """Disjoint fraction of non-standing samples reserved for turning in place."""
  rel_heading_envs: float = 1.0
  rel_world_envs: float = 0.0
  """Fraction of environments that use world-frame velocity commands.
  World-frame envs sample linear velocity in world frame and rotate to body
  frame each step, so the command direction stays fixed in the world."""
  rel_forward_envs: float = 0.0
  """Fraction of environments that receive forward-only commands (positive
  lin_vel_x, zero lin_vel_y and ang_vel_z). Increases training coverage for
  straight-line walking, which is important for stair climbing."""
  init_velocity_prob: float = 0.0
  """Probability that an env starts its episode already moving at its sampled
  planar command velocity. Applied on reset only."""

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None

  ranges: Ranges

  @dataclass
  class VizCfg:
    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
