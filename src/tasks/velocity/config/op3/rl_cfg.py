"""RL configuration for the ROBOTIS OP3 velocity task (RSL-RL PPO)."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def robotis_op3_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for the OP3 velocity task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 128, 64),  # smaller than G1 (12 actions instead of 29)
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
    experiment_name="op3_velocity",  # -> logs/rsl_rl/op3_velocity/<date_time>/
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=6001,
  )


def robotis_op3_skills_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same PPO settings, separate log folder: logs/rsl_rl/op3_skills/."""
  cfg = robotis_op3_ppo_runner_cfg()
  cfg.experiment_name = "op3_skills"
  cfg.max_iterations = 3001  # fine-tuning on top of a walking policy
  return cfg