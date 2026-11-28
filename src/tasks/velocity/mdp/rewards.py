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


##
# Lift-one-leg terms (used by all OP3 tasks: Flat, Incline, Rough).
##

from mjlab.tasks.velocity.mdp.rewards import variable_posture as _variable_posture  # noqa: E402
from mjlab.utils.lab_api.string import resolve_matching_names_values  # noqa: E402

from .lift_command import lift_active  # noqa: E402

__all__ += ["lift_foot_height", "lift_stance_contact", "lift_foot_overshoot",
            "stand_still_no_lift", "variable_posture_lift"]


def _lift_targets(env: ManagerBasedRlEnv, command_name: str):
  cmd = env.command_manager.get_command(command_name)  # [B, 3]
  return cmd[:, 0] > 0.5, cmd[:, 1] > 0.5, cmd[:, 2]


def _lifted_foot_height(env, command_name, sensor_name, offset):
  left, right, target = _lift_targets(env, command_name)
  h = env.scene[sensor_name].data.heights - offset  # [B, 2] above terrain
  return left, right, target, torch.where(left, h[:, 0], h[:, 1])


def lift_foot_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  sensor_name: str,
  offset: float = 0.0,
) -> torch.Tensor:
  """exp(-(shortfall/std)^2) for the commanded foot; 1 once it is at/above the target.
  Height is measured above the terrain under the foot (TerrainHeightSensor)."""
  left, right, target, h = _lifted_foot_height(env, command_name, sensor_name, offset)
  shortfall = torch.clamp(target - h, min=0.0)
  return torch.exp(-(shortfall / std) ** 2) * (left | right).float()


def lift_foot_overshoot(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  offset: float = 0.0,
  margin: float = 0.03,
) -> torch.Tensor:
  """Penalty (m) for lifting the foot more than `margin` above the target."""
  left, right, target, h = _lifted_foot_height(env, command_name, sensor_name, offset)
  return torch.clamp(h - target - margin, min=0.0) * (left | right).float()


def lift_stance_contact(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
) -> torch.Tensor:
  """1 when the stance foot is on the ground and the lifted foot is not."""
  sensor: ContactSensor = env.scene[sensor_name]
  contact = sensor.data.current_contact_time > 0  # [B, 2] = (left, right)
  left, right, _ = _lift_targets(env, command_name)
  ok_left_up = left & ~contact[:, 0] & contact[:, 1]
  ok_right_up = right & ~contact[:, 1] & contact[:, 0]
  return (ok_left_up | ok_right_up).float()


def stand_still_no_lift(
  env: ManagerBasedRlEnv,
  command_name: str,
  lift_command_name: str = "lift",
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """stand_still, switched off while a lift is commanded."""
  cost = stand_still(env, command_name, command_threshold, asset_cfg)
  return cost * (~lift_active(env, lift_command_name)).float()


class variable_posture_lift(_variable_posture):
  """mjlab's variable_posture, but with a looser per-joint std while a leg is lifted."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    _, _, std_lift = resolve_matching_names_values(
      data=cfg.params["std_lift"], list_of_strings=joint_names
    )
    self.std_lift = torch.tensor(std_lift, device=env.device, dtype=torch.float32)

  def __call__(self, env, std_standing, std_walking, std_running, std_lift, asset_cfg,
               command_name, lift_command_name="lift", walking_threshold=0.5,
               running_threshold=1.5):
    del std_lift
    base = super().__call__(env, std_standing, std_walking, std_running, asset_cfg,
                            command_name, walking_threshold, running_threshold)
    asset: Entity = env.scene[asset_cfg.name]
    err2 = torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids]
                        - self.default_joint_pos[:, asset_cfg.joint_ids])
    lifted = torch.exp(-torch.mean(err2 / self.std_lift**2, dim=1))
    return torch.where(lift_active(env, lift_command_name), lifted, base)


def feet_clearance_terrain(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str,
  sensor_name: str,
  offset: float = 0.0,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """|foot height above terrain - target| weighted by foot speed (works on any terrain).
  asset_cfg.site_names: the foot sites whose horizontal speed weights the cost."""
  asset: Entity = env.scene[asset_cfg.name]
  h = env.scene[sensor_name].data.heights - offset
  v = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  cost = torch.sum(torch.abs(h - target_height) * v, dim=1)
  return cost * (_total_command(env, command_name) > command_threshold).float()


__all__ += ["feet_clearance_terrain"]