from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["phase", "foot_height_flat"]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _total_command(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
  """sin/cos of the gait clock; zeros when the command is a stand command."""
  global_phase = (env.episode_length_buf * env.step_dt) % period / period
  out = torch.stack(
    (torch.sin(2 * torch.pi * global_phase), torch.cos(2 * torch.pi * global_phase)),
    dim=1,
  )
  stand = (_total_command(env, command_name) <= 0.1).unsqueeze(1)
  return torch.where(stand, torch.zeros_like(out), out)


def foot_height_flat(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Foot site height above the env origin (valid on flat ground)."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]


def foot_height_terrain(env: ManagerBasedRlEnv, sensor_name: str, offset: float = 0.0) -> torch.Tensor:
  """Sole height above the terrain right under each foot [B, 2] (left, right).

  Uses a TerrainHeightSensor whose ray origins sit `offset` m above the soles, so this is
  correct on slopes and bumps, not only on flat ground.
  """
  return env.scene[sensor_name].data.heights - offset


__all__ += ["foot_height_terrain"]