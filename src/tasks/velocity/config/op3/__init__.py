from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import robotis_op3_env_cfg
from .rl_cfg import robotis_op3_ppo_runner_cfg

# Only flat ground for now. To add slopes / rough ground later: ("flat", "incline", "rough")
for terrain in ("flat",):
  register_mjlab_task(
    task_id=f"Robotis-OP3-{terrain.capitalize()}",
    env_cfg=robotis_op3_env_cfg(terrain),
    play_env_cfg=robotis_op3_env_cfg(terrain, play=True),
    rl_cfg=robotis_op3_ppo_runner_cfg(terrain),
    runner_cls=VelocityOnPolicyRunner,
  )
