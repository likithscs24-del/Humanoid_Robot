"""Velocity command with a small-command deadband and optional 90-degree turn commands.

* Commands whose total magnitude is <= 0.1 are zeroed, so "stand" and "walk" are
  clearly separated (the phase observation and gait rewards use the same threshold).
* `rel_turn90_envs` (default 0, so the plain velocity task is unchanged): that share of
  resampled envs gets a turn-in-place command. The heading target is the robot's
  current heading +-90 degrees, the linear velocity is zero, and the yaw rate comes from
  the heading controller (stiffness x heading error, clipped to ranges.ang_vel_z).
* `hold()` / `release()` let a script (challenges, play) freeze the command so it is
  never resampled, and `set_turn()` / `set_velocity()` / `set_stand()` write it directly.
"""

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand as _MjlabCommand,
)
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommandCfg as _MjlabCommandCfg,
)
from mjlab.utils.lab_api.math import wrap_to_pi

__all__ = ["UniformVelocityCommand", "UniformVelocityCommandCfg"]


class UniformVelocityCommand(_MjlabCommand):
  cfg: "UniformVelocityCommandCfg"

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.is_turn90_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.metrics["error_heading_turn90"] = torch.zeros(self.num_envs, device=self.device)
    self._held = False

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self._held:
      return
    super()._resample_command(env_ids)
    cmd = self.vel_command_b[env_ids]
    active = ((torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > 0.1).unsqueeze(1)
    self.vel_command_b[env_ids] *= active
    self.vel_command_w[env_ids] *= active

    # 90-degree turns in place.
    self.is_turn90_env[env_ids] = False
    if self.cfg.rel_turn90_envs > 0.0:
      r = torch.rand(len(env_ids), device=self.device)
      turn_ids = env_ids[r < self.cfg.rel_turn90_envs]
      if len(turn_ids) > 0:
        sign = torch.where(torch.rand(len(turn_ids), device=self.device) < 0.5, -1.0, 1.0)
        self.heading_target[turn_ids] = wrap_to_pi(
          self.robot.data.heading_w[turn_ids] + sign * torch.pi / 2
        )
        self.vel_command_b[turn_ids] = 0.0
        self.vel_command_w[turn_ids] = 0.0
        self.is_heading_env[turn_ids] = True
        self.is_standing_env[turn_ids] = False
        self.is_world_env[turn_ids] = False
        self.is_forward_env[turn_ids] = False
        self.is_turn90_env[turn_ids] = True

  def _update_metrics(self) -> None:
    super()._update_metrics()
    max_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    err = torch.abs(wrap_to_pi(self.heading_target - self.robot.data.heading_w))
    self.metrics["error_heading_turn90"] += err * self.is_turn90_env.float() / max_step

  # --- direct control (used by challenges/ and scripted play) -------------------
  def hold(self) -> None:
    """Stop automatic resampling; the command keeps whatever is written to it."""
    self._held = True
    self.time_left[:] = 1e9

  def set_stand(self, env_ids=slice(None)) -> None:
    self.is_standing_env[env_ids] = True
    self.is_heading_env[env_ids] = False
    self.is_turn90_env[env_ids] = False
    self.vel_command_b[env_ids] = 0.0
    self.vel_command_w[env_ids] = 0.0

  def set_velocity(self, vx: float, vy: float, wz: float, env_ids=slice(None)) -> None:
    self.is_standing_env[env_ids] = False
    self.is_heading_env[env_ids] = False
    self.is_turn90_env[env_ids] = False
    self.is_world_env[env_ids] = False
    self.vel_command_b[env_ids] = torch.tensor([vx, vy, wz], device=self.device)

  def set_turn(self, heading_target: float, env_ids=slice(None)) -> None:
    """Turn in place to an absolute heading (rad, world frame)."""
    self.is_standing_env[env_ids] = False
    self.is_world_env[env_ids] = False
    self.is_heading_env[env_ids] = True
    self.is_turn90_env[env_ids] = True
    self.vel_command_b[env_ids, :2] = 0.0
    self.heading_target[env_ids] = float(heading_target)


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(_MjlabCommandCfg):
  rel_turn90_envs: float = 0.0
  """Share of resampled envs that get a +-90 degree turn-in-place command."""

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)