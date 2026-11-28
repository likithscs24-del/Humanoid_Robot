"""PPO training for OP3 locomotion (Stable-Baselines3, CPU-friendly).

    python -m src.training.train                     # uses config/training.yaml
    python -m src.training.train --timesteps 200000 --n-envs 4 --run-name test
    python -m src.training.train --resume logs/sb3/op3_walk/<date_time>/model_100000_steps.zip

Logs use the same layout as the mjlab/RSL-RL pipeline (scripts/train.py):
    logs/sb3/op3_<task>/<date_time>[_<run_name>]/
        model_<steps>_steps.zip   checkpoints
        model_final.zip           final policy
        vecnormalize.pkl          observation/reward normalisation statistics
        params/training.yaml      exact configs used (plus robot.yaml, simulation.yaml)
        PPO_1/events.out.tfevents.*  tensorboard
"""
from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime

from ..motion.joint_control import PROJECT_ROOT, load_config


def make_env(cfg, rank, seed):
    def _f():
        from stable_baselines3.common.monitor import Monitor

        from .environment import OP3Env
        env = OP3Env(cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int)
    ap.add_argument("--n-envs", type=int)
    ap.add_argument("--resume", type=str)
    ap.add_argument("--task", choices=["walk", "stand"])
    ap.add_argument("--run-name", type=str, default="")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    cfg = load_config("training")
    if args.task:
        cfg["env"]["task"] = args.task
    p = cfg["ppo"]
    n_envs = args.n_envs or p["n_envs"]
    total = args.timesteps or p["total_timesteps"]
    run = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.join(PROJECT_ROOT, "logs", "sb3", f"op3_{cfg['env']['task']}", run)
    ckpt_dir = log_dir
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    import yaml
    with open(os.path.join(log_dir, "params", "training.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    for name in ("robot", "simulation"):
        shutil.copy(os.path.join(PROJECT_ROOT, "config", f"{name}.yaml"),
                    os.path.join(log_dir, "params", f"{name}.yaml"))
    print(f"[INFO] Logging experiment in directory: {log_dir}")

    Vec = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    venv = Vec([make_env(cfg, i, p["seed"]) for i in range(n_envs)])
    stats_path = os.path.join(ckpt_dir, "vecnormalize.pkl")
    resume_stats = os.path.join(os.path.dirname(os.path.abspath(args.resume)), "vecnormalize.pkl") \
        if args.resume else None
    if resume_stats and os.path.exists(resume_stats):
        venv = VecNormalize.load(resume_stats, venv)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    try:
        import tensorboard  # noqa: F401
        tb = log_dir
    except ImportError:
        tb = None

    if args.resume:
        model = PPO.load(args.resume, env=venv, tensorboard_log=tb)
    else:
        model = PPO(
            "MlpPolicy", venv, learning_rate=p["learning_rate"], n_steps=p["n_steps"],
            batch_size=p["batch_size"], n_epochs=p["n_epochs"], gamma=p["gamma"],
            gae_lambda=p["gae_lambda"], clip_range=p["clip_range"], ent_coef=p["ent_coef"],
            policy_kwargs=dict(net_arch=dict(pi=p["policy_net"], vf=p["policy_net"]),
                               log_std_init=p.get("log_std_init", -1.0)),
            tensorboard_log=tb, seed=p["seed"], verbose=1,
        )

    class SaveNorm(CheckpointCallback):
        def _on_step(self):
            ok = super()._on_step()
            if self.n_calls % self.save_freq == 0:
                venv.save(stats_path)
            return ok

    cb = SaveNorm(save_freq=max(1, cfg["checkpoint"]["save_freq"] // n_envs),
                  save_path=ckpt_dir, name_prefix="model")
    model.learn(total_timesteps=total, callback=cb, reset_num_timesteps=not args.resume)
    model.save(os.path.join(ckpt_dir, "model_final"))
    venv.save(stats_path)
    venv.close()
    print("saved", os.path.join(ckpt_dir, "model_final.zip"))


if __name__ == "__main__":
    main()
