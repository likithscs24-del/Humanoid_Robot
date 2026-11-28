from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import robotis_op3_flat_env_cfg, robotis_op3_skills_env_cfg
from .rl_cfg import robotis_op3_ppo_runner_cfg, robotis_op3_skills_ppo_runner_cfg

register_mjlab_task(
  task_id="Robotis-OP3-Flat",
  env_cfg=robotis_op3_flat_env_cfg(),
  play_env_cfg=robotis_op3_flat_env_cfg(play=True),
  rl_cfg=robotis_op3_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Robotis-OP3-Skills",
  env_cfg=robotis_op3_skills_env_cfg(),
  play_env_cfg=robotis_op3_skills_env_cfg(play=True),
  rl_cfg=robotis_op3_skills_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
