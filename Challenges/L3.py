"""Challenge L3: steer and resist. Needs L2.py in the same folder (model loading).

  a  forward 2 m, turn 90 deg left on the spot, forward 1 m, stop;
     within 90 s, ending within 0.3 m of the target
  b  walk 3 m within 60 s with a sideways push of 0.2 m/s every 4 s
  c  command 0.25 m/s, walk 3 m within 20 s

All tests run one after another (a, then b, then c) in the same window.
Each test starts with 2 s of standing and measures from where the robot is at that moment.
If the robot falls, that test fails and the robot is put back on its feet for the next one.

    python Challenges/L3.py                       # viewer, all three tests
    python Challenges/L3.py --headless            # no window, score only
    python Challenges/L3.py --test b              # only one test
    options: --model path/to/model.pt   --steer (heading correction, off by default)
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from L2 import ROOT, load

SETTLE = 2.0                 # s standing before a test and after each stop
FALL_TILT, FALL_Z = 0.8, 0.15
TURN_MARGIN = np.radians(3)  # stop turning slightly early to allow for overshoot
K_HEADING, MAX_YAW = 1.5, 0.3
PUSH_DV, PUSH_EVERY = 0.2, 4.0
LIMIT = {"a": 90.0, "b": 60.0, "c": 20.0}
DEFAULT_MODEL = "model_6000.pt"   # <- the model L3 uses


def find_model(path):
    """--model if given, else model_6000.pt from the newest op3_velocity run (then op3_skills)."""
    if path is not None:
        return path
    logs = ROOT / "logs" / "rsl_rl"
    for experiment in ("op3_velocity", "op3_skills"):
        found = sorted((logs / experiment).glob(f"*/{DEFAULT_MODEL}"), key=lambda p: p.parent.name)
        if found:
            return found[-1]
    sys.exit(f"[L3] no {DEFAULT_MODEL} in {logs}/op3_velocity or op3_skills - pass --model path/to/model.pt")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class L3Test:
    """Acts as the policy: judges the robot, sets the command, returns actions."""

    def __init__(self, test, args, env, policy):
        self.test, self.args, self.env, self.policy = test, args, env, policy
        self.base = env.unwrapped
        self.robot = self.base.scene["robot"]
        self.twist = self.base.command_manager.get_term("twist")
        self.dt = self.base.step_dt
        # segments: (kind, amount, command)
        if test == "a":
            self.plan = [("walk", 2.0, args.vx_a), ("stop", SETTLE, 0),
                         ("turn", np.pi / 2, args.turn_rate), ("stop", SETTLE, 0),
                         ("walk", 1.0, args.vx_a), ("stop", SETTLE, 0)]
        else:
            self.plan = [("walk", 3.0, args.vx_b if test == "b" else 0.25),
                         ("stop", SETTLE, 0)]
        self.calls = 0
        self.index = -1          # -1 = settling before the start
        self.passed = None
        self.fell = False
        self.log = []
        self.pushes = 0
        self.walk_time = None

    @property
    def t(self):
        return self.calls * self.dt

    def say(self, msg):
        print(f"[L3{self.test}] t={self.t:.2f}s {msg}", flush=True)

    def next_segment(self, pos, yaw):
        self.index += 1
        if self.index == len(self.plan):
            return self.finish(pos, yaw)
        kind, amount, value = self.plan[self.index]
        self.seg_t, self.seg_pos, self.seg_yaw = self.t, pos[:2], yaw
        self.turned, self.last_yaw = 0.0, yaw
        self.say(f"{kind} {np.degrees(amount):.0f} deg" if kind == "turn" else
                 f"walk {amount:.0f} m at {value:.2f} m/s" if kind == "walk" else "stop")

    def judge(self, pos, yaw, tilt):
        if tilt > FALL_TILT or pos[2] < FALL_Z:
            self.fell = True
            return self.finish(pos, yaw, "robot fell")
        if self.index < 0:
            if self.t >= SETTLE:
                self.start, self.yaw0, self.start_t = pos[:2], yaw, self.t
                self.next_push = self.t + PUSH_EVERY
                self.next_segment(pos, yaw)
            return

        kind, amount, _ = self.plan[self.index]
        # time limit applies until the last movement is complete
        moving = any(s[0] != "stop" for s in self.plan[self.index:])
        if moving and self.t - self.start_t > LIMIT[self.test]:
            return self.finish(pos, yaw, f"time limit {LIMIT[self.test]:.0f} s exceeded")

        if kind == "walk":
            heading = np.array([np.cos(self.seg_yaw), np.sin(self.seg_yaw)])
            done = float((pos[:2] - self.seg_pos) @ heading) >= amount
        elif kind == "turn":
            self.turned += wrap(yaw - self.last_yaw)
            self.last_yaw = yaw
            done = self.turned >= amount - TURN_MARGIN
        else:
            done = self.t - self.seg_t >= amount
        if done:
            if kind == "walk":
                self.walk_time = self.t - self.start_t
                self.walk_dist = float(np.linalg.norm(pos[:2] - self.start))
            if kind == "turn":
                shift = np.linalg.norm(pos[:2] - self.seg_pos)
                self.say(f"turned {np.degrees(self.turned):.0f} deg, moved {shift:.2f} m")
            self.next_segment(pos, yaw)

    def command(self, yaw):
        if self.passed is not None or self.index < 0:
            return 0.0, 0.0, 0.0
        kind, _, value = self.plan[self.index]
        if kind == "turn":
            return 0.0, 0.0, value
        if kind == "walk":
            wz = 0.0
            if self.args.steer:
                wz = float(np.clip(-K_HEADING * wrap(yaw - self.seg_yaw), -MAX_YAW, MAX_YAW))
            return value, 0.0, wz
        return 0.0, 0.0, 0.0

    def push(self, yaw):
        """Test b: change the base velocity sideways by PUSH_DV."""
        if (self.test != "b" or self.passed is not None or self.index < 0
                or self.plan[self.index][0] != "walk" or self.t < self.next_push):
            return
        sign = {"left": 1, "right": -1,
                "alternate": 1 if self.pushes % 2 == 0 else -1}[self.args.push_side]
        vel = self.robot.data.root_link_vel_w.clone()
        vel[:, 0] += -np.sin(yaw) * sign * PUSH_DV
        vel[:, 1] += np.cos(yaw) * sign * PUSH_DV
        self.robot.write_root_link_velocity_to_sim(vel)
        self.pushes += 1
        self.next_push += PUSH_EVERY
        self.say(f"push to the {'left' if sign > 0 else 'right'}")

    def finish(self, pos, yaw, reason=None):
        extra = []
        ok = reason is None
        if self.test == "a" and hasattr(self, "start"):
            c, s = np.cos(self.yaw0), np.sin(self.yaw0)
            target = self.start + 2.0 * np.array([c, s]) + 1.0 * np.array([-s, c])
            error = float(np.linalg.norm(pos[:2] - target))
            ok = ok and error <= 0.3
            extra.append(f"distance from target {error:.2f} m (limit 0.30), "
                         f"final heading {np.degrees(wrap(yaw - self.yaw0)):.0f} deg")
        if self.walk_time is not None:
            extra.append(f"walking finished at {self.walk_time:.1f} s "
                         f"(limit {LIMIT[self.test]:.0f} s)")
        if self.test == "c" and hasattr(self, "start"):
            if self.walk_time:
                dist, dur = self.walk_dist, self.walk_time
            else:  # did not finish the 3 m: use the distance covered so far
                dist = float(np.linalg.norm(pos[:2] - self.start))
                dur = max(self.t - self.start_t, 1e-6)
            extra.append(f"average speed {dist / dur:.3f} m/s over {dist:.2f} m in {dur:.1f} s "
                         f"(commanded 0.25 m/s, needed 0.15 m/s)")
        if self.test == "b":
            extra.append(f"pushes applied: {self.pushes}")
        if reason:
            extra.append(f"reason: {reason}")
        self.passed = bool(ok)
        print("\n" + "=" * 60)
        print(f" L3({self.test}) {'PASS' if ok else 'FAIL'}   "
              f"heading correction {'on' if self.args.steer else 'off'}")
        for line in extra:
            print("   " + line)
        print("=" * 60, flush=True)
        self.save_log()

    def save_log(self):
        out = ROOT / "challenges" / "logs"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"L3{self.test}_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "cmd_vx", "cmd_vy", "cmd_yaw", "x", "y", "z", "yaw"])
            w.writerows(self.log)
        print(f"log -> {path}")

    def __call__(self, _obs=None):
        d = self.robot.data
        pos = d.root_link_pos_w[0].cpu().numpy().copy()
        yaw = float(d.heading_w[0])
        tilt = float(np.arccos(np.clip(-float(d.projected_gravity_b[0, 2]), -1.0, 1.0)))
        if self.passed is None:
            self.judge(pos, yaw, tilt)
        cmd = self.command(yaw)
        if self.passed is None:
            self.log.append([round(self.t, 3), *cmd, *pos, yaw])
        self.twist.vel_command_b[0] = torch.tensor(cmd, device=self.base.device)
        self.base.observation_manager.compute(update_history=True)
        with torch.inference_mode():
            actions = self.policy(self.env.get_observations())
        self.push(yaw)  # takes effect in the following physics step
        self.calls += 1
        return actions


class L3Run:
    """Runs the tests one after another without resetting the environment.
    Used as the viewer's policy, and called step by step in headless mode."""

    def __init__(self, names, args, env, policy):
        self.names, self.args, self.env, self.policy = names, args, env, policy
        self.restart()

    def restart(self):
        self.i = 0
        self.results = {}
        self.done = False
        self.current = L3Test(self.names[0], self.args, self.env, self.policy)

    def reset(self):  # Enter in the viewer restarts all tests
        self.restart()

    def stand_up(self):
        """After a fall: put the robot back at the start pose, standing."""
        base = self.env.unwrapped
        robot = base.scene["robot"]
        state = robot.data.default_root_state.clone()
        state[:, :3] += base.scene.env_origins
        robot.write_root_state_to_sim(state)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                       robot.data.default_joint_vel.clone())
        print("[L3] robot put back on its feet for the next test", flush=True)

    def summary(self):
        print("\n" + "  ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in self.results.items()))
        if len(self.names) == 3:
            print("L3 PASSED" if all(self.results.values()) else "L3 not passed")
        if not self.args.headless:
            print("[L3] all tests done - close the window to quit (Enter runs them again)")

    def __call__(self, obs=None):
        actions = self.current(obs)
        if not self.done and self.current.passed is not None:
            self.results[self.current.test] = self.current.passed
            if self.i + 1 < len(self.names):
                if self.current.fell:
                    self.stand_up()
                self.i += 1
                print(f"\n[L3] --- next test: {self.names[self.i]} ---", flush=True)
                self.current = L3Test(self.names[self.i], self.args, self.env, self.policy)
            else:
                self.done = True
                self.summary()
        return actions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", choices=("a", "b", "c", "all"), default="all")
    ap.add_argument("--model", type=Path, default=None,
                    help="model file (default: newest logs/rsl_rl/op3_velocity/<run>/model_6000.pt)")
    ap.add_argument("--headless", action="store_true", help="no window, print the score only")
    ap.add_argument("--steer", action="store_true", help="correct heading while walking")
    ap.add_argument("--vx-a", type=float, default=0.15, help="walk speed in test a")
    ap.add_argument("--vx-b", type=float, default=0.15, help="walk speed in test b")
    ap.add_argument("--turn-rate", type=float, default=0.3, help="rad/s in test a")
    ap.add_argument("--push-side", choices=("alternate", "left", "right"), default="alternate")
    args = ap.parse_args()
    args.model = find_model(args.model)
    if not args.model.is_file():
        sys.exit(f"[L3] model not found: {args.model}")
    print(f"[L3] using model {args.model}")

    env, policy = load(args)
    names = "abc" if args.test == "all" else args.test
    run = L3Run(names, args, env, policy)
    try:
        if args.headless:
            env.reset()
            while not run.done:
                actions = run()
                with torch.inference_mode():
                    env.step(actions)
        else:
            from mjlab.viewer import NativeMujocoViewer
            NativeMujocoViewer(env, run).run()  # close the window when done
    finally:
        env.close()

    if not run.done:
        run.summary()
    sys.exit(0 if run.results and all(run.results.values()) else 1)


if __name__ == "__main__":
    main()