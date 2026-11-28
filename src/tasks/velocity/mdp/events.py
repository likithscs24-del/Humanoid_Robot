from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["hold_default_posture"]


def hold_default_posture(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
) -> None:
  """Set position targets of uncontrolled joints (OP3 head/arms) to their defaults.

  mjlab zeroes all actuator targets on reset and the action term only writes the
  joints it controls, so without this the arms would be driven to 0 (T-pose).
  """
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  joint_ids = asset_cfg.joint_ids
  if not isinstance(joint_ids, slice):
    joint_ids = torch.as_tensor(joint_ids, device=env.device, dtype=torch.long)
  default = asset.data.default_joint_pos[env_ids][:, joint_ids]
  asset.set_joint_position_target(default, joint_ids=joint_ids, env_ids=env_ids)
