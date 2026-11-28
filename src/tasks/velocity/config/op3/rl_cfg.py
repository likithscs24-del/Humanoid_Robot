"""RL configuration for the ROBOTIS OP3 tasks (RSL-RL PPO).

All tasks save to the same experiment folder, logs/rsl_rl/op3_skills/,
with the terrain in the run name: logs/rsl_rl/op3_skills/<date_time>_flat/
"""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

EXPERIMENT = "op3_skills"


def robotis_op3_ppo_runner_cfg(terrain: str = "flat") -> RslRlOnPolicyRunnerCfg:
  """PPO settings shared by every OP3 task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name=EXPERIMENT,   # -> logs/rsl_rl/op3_skills/
    run_name=terrain,             # -> <date_time>_flat
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=3001,
  )