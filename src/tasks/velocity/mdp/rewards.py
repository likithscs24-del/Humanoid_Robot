from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from .observations import _total_command

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["body_orientation_l2", "feet_gait", "feet_clearance_flat", "stand_still"]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def body_orientation_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Squared xy of gravity in the body frame (0 when upright)."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
  g = asset.data.gravity_vec_w[:, None, :].expand(-1, quat.shape[1], -1)
  g_b = quat_apply_inverse(quat, g)
  return g_b[..., :2].square().sum(dim=-1).mean(dim=-1)


def feet_gait(
  env: ManagerBasedRlEnv,
  period: float,
  offset: list[float],
  threshold: float,
  command_threshold: float,
  command_name: str,
  sensor_name: str,
) -> torch.Tensor:
  """Fraction of feet whose contact state matches a periodic stance/swing schedule."""
  sensor: ContactSensor = env.scene[sensor_name]
  in_contact = sensor.data.current_contact_time > 0  # [B, F]
  t = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
  offs = torch.as_tensor(offset, device=env.device, dtype=t.dtype).view(1, -1)
  should_stance = ((t + offs) % 1.0) < threshold
  reward = (should_stance == in_contact).float().mean(dim=1)
  return reward * (_total_command(env, command_name) > command_threshold).float()


def feet_clearance_flat(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """|foot height - target| weighted by foot speed (flat-ground version)."""
  asset: Entity = env.scene[asset_cfg.name]
  h = asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  v = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  cost = torch.sum(torch.abs(h - target_height) * v, dim=1)
  return cost * (_total_command(env, command_name) > command_threshold).float()


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared deviation from the default pose, only for stand commands."""
  asset: Entity = env.scene[asset_cfg.name]
  diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  cost = torch.sum(diff.square(), dim=1)
  return cost * (_total_command(env, command_name) <= command_threshold).float()
