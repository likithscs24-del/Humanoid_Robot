from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["hold_default_posture", "push_strength"]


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


def push_strength(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  stages: list[dict],
) -> dict[str, torch.Tensor]:
  """Curriculum: make the random pushes stronger as training goes on.

  stages: [{"step": env_steps, "x": max m/s forward/back, "y": max m/s sideways}, ...]
  The last stage whose "step" has been reached sets the push range (uniform in [-max, max]).
  """
  del env_ids  # Unused.
  rng = env.event_manager.get_term_cfg(event_name).params["velocity_range"]
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      rng["x"] = (-stage["x"], stage["x"])
      rng["y"] = (-stage["y"], stage["y"])
  return {"push_x_max": torch.tensor(rng["x"][1]), "push_y_max": torch.tensor(rng["y"][1])}