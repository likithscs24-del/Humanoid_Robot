from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import robotis_op3_env_cfg, robotis_op3_push_env_cfg
from .rl_cfg import robotis_op3_ppo_runner_cfg

# Robotis-OP3-Flat
for terrain in ("flat",):
  register_mjlab_task(
    task_id=f"Robotis-OP3-{terrain.capitalize()}",
    env_cfg=robotis_op3_env_cfg(terrain),
    play_env_cfg=robotis_op3_env_cfg(terrain, play=True),
    rl_cfg=robotis_op3_ppo_runner_cfg(terrain),
    runner_cls=VelocityOnPolicyRunner,
  )

# Robotis-OP3-Push: flat ground with strong pushes (balance / recovery steps)
register_mjlab_task(
  task_id="Robotis-OP3-Push",
  env_cfg=robotis_op3_push_env_cfg(),
  play_env_cfg=robotis_op3_push_env_cfg(play=True),
  rl_cfg=robotis_op3_ppo_runner_cfg("push"),
  runner_cls=VelocityOnPolicyRunner,
)

# Robotis-OP3-Push-Incline: strong pushes on slopes (balance + walking uphill/downhill)
register_mjlab_task(
  task_id="Robotis-OP3-Push-Incline",
  env_cfg=robotis_op3_push_env_cfg(terrain="incline"),
  play_env_cfg=robotis_op3_push_env_cfg(play=True, terrain="incline"),
  rl_cfg=robotis_op3_ppo_runner_cfg("incline_push"),
  runner_cls=VelocityOnPolicyRunner,
)