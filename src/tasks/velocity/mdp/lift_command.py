"""Lift-one-leg command.

command = [lift_left, lift_right, height]   (shape [num_envs, 3])
  [0, 0, 0]  no lift: normal velocity tracking
  [1, 0, h]  stand on the right leg, hold the LEFT foot >= h metres up
  [0, 1, h]  stand on the left leg, hold the RIGHT foot >= h metres up

While a lift is active the twist (velocity) command is forced to "stand", so the robot
is never asked to walk and balance on one leg at the same time.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

__all__ = ["LiftLegCommand", "LiftLegCommandCfg", "lift_active"]


class LiftLegCommand(CommandTerm):
  cfg: LiftLegCommandCfg

  def __init__(self, cfg: LiftLegCommandCfg, env):
    super().__init__(cfg, env)
    self.lift_cmd = torch.zeros(self.num_envs, 3, device=self.device)
    self.metrics["lift_active_frac"] = torch.zeros(self.num_envs, device=self.device)
    self._held = False

  @property
  def command(self) -> torch.Tensor:
    return self.lift_cmd

  @property
  def active(self) -> torch.Tensor:
    return (self.lift_cmd[:, 0] + self.lift_cmd[:, 1]) > 0.5

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self._held:
      return
    n = len(env_ids)
    r = torch.rand(n, device=self.device)
    lift = r < self.cfg.rel_lift_envs
    left = lift & (torch.rand(n, device=self.device) < 0.5)
    right = lift & ~left
    h = torch.empty(n, device=self.device).uniform_(*self.cfg.height_range)
    self.lift_cmd[env_ids, 0] = left.float()
    self.lift_cmd[env_ids, 1] = right.float()
    self.lift_cmd[env_ids, 2] = h * lift.float()

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # Force the twist command to "stand" wherever a lift is active.
    twist = self._env.command_manager.get_term(self.cfg.twist_command_name)
    ids = self.active.nonzero(as_tuple=False).flatten()
    if len(ids) > 0:
      twist.is_standing_env[ids] = True
      twist.is_heading_env[ids] = False
      if hasattr(twist, "is_turn90_env"):
        twist.is_turn90_env[ids] = False
      twist.vel_command_b[ids] = 0.0
      twist.vel_command_w[ids] = 0.0

  def _update_metrics(self) -> None:
    max_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    self.metrics["lift_active_frac"] += self.active.float() / max_step

  # --- direct control (challenges / scripted play) ------------------------------
  def hold(self) -> None:
    self._held = True
    self.time_left[:] = 1e9

  def set_lift(self, side: str | None, height: float = 0.03, env_ids=slice(None)) -> None:
    """side: 'left', 'right' or None (no lift)."""
    self.lift_cmd[env_ids] = 0.0
    if side is not None:
      self.lift_cmd[env_ids, 0 if side.startswith("l") else 1] = 1.0
      self.lift_cmd[env_ids, 2] = float(height)


@dataclass(kw_only=True)
class LiftLegCommandCfg(CommandTermCfg):
  twist_command_name: str = "twist"
  rel_lift_envs: float = 0.35
  """Share of resampled envs that get a lift command (split evenly left / right)."""
  height_range: tuple[float, float] = (0.035, 0.06)
  """Target clearance (m). Trained a little above 3 cm so 3 cm is met with margin."""

  def build(self, env) -> LiftLegCommand:
    return LiftLegCommand(self, env)


def lift_active(env, command_name: str = "lift") -> torch.Tensor:
  """Bool mask [num_envs]; all False if the task has no lift command."""
  if command_name not in env.command_manager.active_terms:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return env.command_manager.get_term(command_name).active