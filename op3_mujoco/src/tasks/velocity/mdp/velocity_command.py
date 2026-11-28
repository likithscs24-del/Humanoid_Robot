"""Velocity command with a small-command deadband.

Commands whose total magnitude is <= 0.1 are zeroed, so "stand" and "walk" are
clearly separated (the phase observation and gait rewards use the same threshold).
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

__all__ = ["UniformVelocityCommand", "UniformVelocityCommandCfg"]


class UniformVelocityCommand(_MjlabCommand):
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cmd = self.vel_command_b[env_ids]
    active = ((torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > 0.1).unsqueeze(1)
    self.vel_command_b[env_ids] *= active
    self.vel_command_w[env_ids] *= active


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(_MjlabCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)
