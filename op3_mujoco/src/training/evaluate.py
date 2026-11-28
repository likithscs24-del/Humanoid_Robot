"""Evaluate a trained policy, or the zero-residual baseline (pure gait + balance).

    python -m src.training.evaluate --baseline --episodes 5
    python -m src.training.evaluate --model logs/sb3/op3_walk/<date_time>/model_final.zip --render
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..motion.joint_control import PROJECT_ROOT, load_config
from .environment import OP3Env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str)
    ap.add_argument("--baseline", action="store_true", help="zero action = gait generator only")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    cfg = load_config("training")
    env = OP3Env(cfg, render_mode="human" if args.render else None)
    policy, norm = None, None
    if not args.baseline:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        policy = PPO.load(args.model)
        stats = os.path.join(os.path.dirname(args.model), "vecnormalize.pkl")
        if os.path.exists(stats):
            norm = VecNormalize.load(stats, DummyVecEnv([lambda: OP3Env(cfg)]))
            norm.training = False

    results = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=ep)
        x0, ret, steps, done, info = env.data.qpos[0], 0.0, 0, False, {}
        while not done:
            if policy is None:
                a = np.zeros(12)
            else:
                o = norm.normalize_obs(obs[None]) if norm else obs[None]
                a, _ = policy.predict(o, deterministic=True)
                a = a[0]
            obs, r, term, trunc, info = env.step(a)
            ret += r
            steps += 1
            done = term or trunc
        dur = steps * env.mc.control_dt
        res = dict(episode=ep, return_=ret, seconds=dur, distance=env.data.qpos[0] - x0,
                   mean_speed=(env.data.qpos[0] - x0) / dur, fell=bool(term),
                   reason=info.get("termination", ""))
        results.append(res)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}))
    out_dir = os.path.dirname(os.path.abspath(args.model)) if args.model else \
        os.path.join(PROJECT_ROOT, cfg["log_dir"])
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "evaluation.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("falls:", sum(r["fell"] for r in results), "/", len(results),
          "| mean speed: %.3f m/s" % np.mean([r["mean_speed"] for r in results]))
    env.close()


if __name__ == "__main__":
    main()
