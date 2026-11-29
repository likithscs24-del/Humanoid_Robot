"""Challenge L4 (any two of three). Needs L2.py in the same folder (model loading).

  b  walk 2 m up a 5 degree slope, within 60 s
  c  while standing, survive a forward and a backward push of 0.7 m/s (recovery steps allowed)
  (a, rough ground, is not used)

Scene: a ramp lane along +x (flat start, 5 degree incline, platform at the top) for test b;
test c runs on flat ground behind the start. By default b then c run one after another in
the same window. Before each test the robot is placed at its start, stands 2 s, then goes.

Model: by default the newest model from the push training
(logs/rsl_rl/op3_skills/<date>_push/), else model_6000.pt. Or pass --model (file or run folder).

    python Challenges/L4.py                       # viewer, b then c
    python Challenges/L4.py --headless            # no window, score only
    python Challenges/L4.py --test c              # only one test (b or c), or e.g. cb
    options: --model path/to/model.pt or run folder  --vx 0.15  --no-steer (b)
             --push-duration 0.1  --no-recover (c)

(b) controller (as in L3, plus drift correction): a P controller holds the start heading
(turn rate = -1.5 x heading error) and the robot is pulled back to the lane centre line
by a small turn bias and a small sideways command. --no-steer walks straight open loop.
(c) pushes: a real force on the torso for --push-duration seconds, sized so the whole
robot gains 0.7 m/s: force = mass x 0.7 / duration. The force, duration, impulse and the
measured speed change are printed.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import torch

import L2
from L2 import ROOT

# (b) ramp: flat start, then a 5 degree incline along +x
SLOPE = np.radians(5.0)
RAMP_X = 0.4                 # m, where the incline begins
RAMP_LENGTH = 2.0            # m along the slope
PLATFORM_LENGTH = 1.5        # m, level ground at the top
TOP_WALK = 0.5               # m walked on the platform before the run ends
RAMP_WIDTH = 2.0             # m
CLIMB = 2.0                  # m to walk, measured along the slope
CLIMB_LIMIT = 60.0           # s

# (c) pushes
PUSH_DV = 0.7                # m/s, speed change the push must give the whole robot
PUSH_DURATION = 0.10         # s, how long the push force is applied (--push-duration)
PUSHES = ((3.0, +1, "forward"), (8.0, -1, "backward"))
PUSH_END = 13.0              # s, robot must be upright and at rest by now
REST_SPEED = 0.05            # m/s, averaged over the last second
C_START_X = -1.5             # m, flat ground behind the ramp where (c) runs
RECOVER_S = 3.0              # s after a push during which the script may command catching steps
K_RECOVER = 0.6              # walk command per m/s of torso velocity
MAX_FWD, MAX_BACK, MAX_SIDE = 0.30, 0.15, 0.10   # m/s, the trained command range
DEADBAND = 0.10              # commands this small count as "stand" for the policy

TOP_X = RAMP_X + RAMP_LENGTH * np.cos(SLOPE)   # where the platform begins
TOP_Z = RAMP_LENGTH * np.sin(SLOPE)            # platform height
LANE_Y = {"b": 0.0, "c": 0.0}
START_X = {"b": 0.0, "c": C_START_X}

SETTLE = 2.0
FALL_TILT, FALL_HEIGHT = 0.8, 0.15
# (b) controller: heading hold as in L3, plus drift correction back to the lane centre
K_HEADING, MAX_YAW = 1.5, 0.3     # rad/s per rad of heading error, max turn rate (as in L3)
K_SIDE_YAW = 1.0                  # rad/s of turn per m of sideways offset (steers back to the line)
K_SIDE_VEL, MAX_SIDE_VEL = 0.5, 0.05   # sideways command m/s per m of offset, max m/s
PUSH_RUNS = "*_flat"              # <- push-training runs (newest one is used by default)
DEFAULT_MODEL = "model_11999.pt"   # <- fallback if there is no push run yet


def newest_model(folder):
    found = sorted(folder.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return found[-1] if found else None


def find_model(path):
    """--model file or run folder (newest model in it); else the newest push-training model;
    else model_6000.pt."""
    if path is not None:
        if path.is_dir():
            found = newest_model(path)
            if found is None:
                sys.exit(f"[L4] no model_*.pt in {path}")
            return found
        return path
    logs = ROOT / "logs" / "rsl_rl"
    for run in sorted((logs / "op3_skills").glob(PUSH_RUNS), key=lambda p: p.name, reverse=True):
        found = newest_model(run)
        if found is not None:
            return found
    for experiment in ("op3_velocity", "op3_skills"):
        found = sorted((logs / experiment).glob(f"*/{DEFAULT_MODEL}"), key=lambda p: p.parent.name)
        if found:
            return found[-1]
    sys.exit(f"[L4] no push-training model and no {DEFAULT_MODEL} in {logs} - pass --model")


def add_ramp(spec):
    """Add the incline (rising along +x) and a level platform at its top."""
    half_l, half_w, half_t = RAMP_LENGTH / 2, RAMP_WIDTH / 2, 0.05
    c, s = np.cos(SLOPE), np.sin(SLOPE)
    spec.worldbody.add_geom(
        name="ramp",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_l, half_w, half_t],
        pos=[RAMP_X + c * half_l + s * half_t, 0.0, s * half_l - c * half_t],
        quat=[np.cos(SLOPE / 2), 0.0, -np.sin(SLOPE / 2), 0.0],
        rgba=[0.55, 0.45, 0.35, 1.0],
    )
    spec.worldbody.add_geom(
        name="platform",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[PLATFORM_LENGTH / 2, half_w, TOP_Z / 2],
        pos=[TOP_X + PLATFORM_LENGTH / 2, 0.0, TOP_Z / 2],
        rgba=[0.45, 0.50, 0.55, 1.0],
    )


def build_scene(spec):
    add_ramp(spec)


def ground_height(test, x, y):
    if test == "b":
        return float(np.clip((x - RAMP_X) * np.tan(SLOPE), 0.0, TOP_Z))
    return 0.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def place_robot(env, x, y, z=0.0):
    """Put the robot standing at (x, y) on ground of height z, facing +x, at rest."""
    base = env.unwrapped
    robot = base.scene["robot"]
    state = robot.data.default_root_state.clone()
    state[:, :3] += base.scene.env_origins
    state[:, 0] += x
    state[:, 1] += y
    state[:, 2] += z
    robot.write_root_state_to_sim(state)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                   robot.data.default_joint_vel.clone())


class L4Test:
    """Acts as the policy: judges the robot, sets the command, returns actions."""

    def __init__(self, test, args, env, policy):
        self.test, self.args, self.env, self.policy = test, args, env, policy
        self.base = env.unwrapped
        self.robot = self.base.scene["robot"]
        self.twist = self.base.command_manager.get_term("twist")
        self.dt = self.base.step_dt
        self.lane_y = LANE_Y[test]
        self.calls = 0
        self.passed = None
        self.next_push = 0
        self.last_push_t = None
        self.speeds = []
        self.max_tilt = 0.0
        self.max_side = 0.0
        self.progress = 0.0
        self.done_time = None
        self.final_side = 0.0
        self.yaw0 = None
        self.push_left = 0        # policy steps the current push force still has to act
        self.push_info = []       # one dict per push (for the result)
        bodies = [i for i in range(self.base.sim.mj_model.nbody)
                  if self.base.sim.mj_model.body(i).name.startswith("robot/")]
        self.body_mass = torch.tensor(self.base.sim.mj_model.body_mass[bodies], dtype=torch.float32,
                                      device=self.base.device)
        self.mass = float(self.body_mass.sum())
        self.torso_id = self.robot.find_bodies("body_link")[0]
        self.log = []

    @property
    def t(self):
        return self.calls * self.dt

    def say(self, msg):
        print(f"[L4{self.test}] t={self.t:.2f}s {msg}", flush=True)

    def judge(self, pos, vel, tilt):
        if self.calls < 3:   # the robot was just placed; the position updates after a physics step
            return
        if tilt > FALL_TILT or pos[2] - ground_height(self.test, pos[0], pos[1]) < FALL_HEIGHT:
            return self.finish("robot fell")
        if self.t < SETTLE:  # standing still before the start: nothing else to judge yet
            return
        self.max_tilt = max(self.max_tilt, tilt)
        side = abs(pos[1] - self.lane_y)
        self.max_side = max(self.max_side, side)
        self.final_side = pos[1] - self.lane_y
        if self.test == "b":
            if side > RAMP_WIDTH / 2:
                return self.finish("walked off the side")
            along = float(np.clip((pos[0] - RAMP_X) / np.cos(SLOPE), 0.0, CLIMB))
            self.progress = max(self.progress, along)
            if self.done_time is None and self.progress >= CLIMB - 1e-6:
                self.done_time = self.t - SETTLE
                self.say(f"climbed {CLIMB:.0f} m in {self.done_time:.1f} s, walking onto the platform")
            if pos[0] >= TOP_X + TOP_WALK:
                return self.finish()
            if self.t - SETTLE > CLIMB_LIMIT:
                return self.finish(f"time limit {CLIMB_LIMIT:.0f} s exceeded")
        else:
            if self.t >= PUSH_END - 1.0:
                self.speeds.append(float(np.linalg.norm(vel[:2])))
            if self.t >= PUSH_END:
                rest = float(np.mean(self.speeds))
                return self.finish(None if rest <= REST_SPEED else
                                   f"still moving at the end ({rest:.2f} m/s)")

    def recover(self, vel, yaw):
        """(c): walk along with the push so the policy takes catching steps, then stand."""
        if (self.args.no_recover or self.last_push_t is None
                or self.t - self.last_push_t > RECOVER_S):
            return 0.0, 0.0, 0.0
        c, s = np.cos(yaw), np.sin(yaw)
        vx_b = c * vel[0] + s * vel[1]
        vy_b = -s * vel[0] + c * vel[1]
        cx = float(np.clip(K_RECOVER * vx_b, -MAX_BACK, MAX_FWD))
        cy = float(np.clip(K_RECOVER * vy_b, -MAX_SIDE, MAX_SIDE))
        if abs(cx) + abs(cy) <= DEADBAND:
            return 0.0, 0.0, 0.0
        return cx, cy, 0.0

    def command(self, pos, vel, yaw):
        if self.passed is not None or self.t < SETTLE:
            return 0.0, 0.0, 0.0
        if self.test == "c":
            return self.recover(vel, yaw)
        if self.yaw0 is None:
            self.yaw0 = yaw                       # heading to hold (the start heading)
        if self.args.no_steer:
            return self.args.vx, 0.0, 0.0
        # (b) controller: L3 heading hold + drift correction back to the lane centre line
        side = pos[1] - self.lane_y               # sideways offset, + = left of the line
        wz = float(np.clip(-K_HEADING * wrap(yaw - self.yaw0) - K_SIDE_YAW * side,
                           -MAX_YAW, MAX_YAW))
        pull = float(np.clip(-K_SIDE_VEL * side, -MAX_SIDE_VEL, MAX_SIDE_VEL))  # world +y
        rel = wrap(yaw - self.yaw0)
        vx = self.args.vx + pull * np.sin(rel)    # sideways pull expressed in the robot frame
        vy = pull * np.cos(rel)
        return float(vx), float(vy), wz

    def com_velocity(self):
        """Whole-robot centre-of-mass velocity (world frame, x y z)."""
        v = self.robot.data.body_com_lin_vel_w[0]          # [bodies, 3]
        return (self.body_mass[:, None] * v).sum(0) / self.body_mass.sum()

    def push(self, yaw):
        """(c): apply each push as a force on the torso for PUSH_DURATION seconds."""
        if self.test != "c":
            return
        if self.push_left > 0:                    # a push is active
            self.push_left -= 1
            if self.push_left == 0:               # end of the push: remove the force
                zero = torch.zeros((1, 1, 3), device=self.base.device)
                self.robot.write_external_wrench_to_sim(zero, zero, body_ids=self.torso_id)
                info = self.push_info[-1]
                d = (self.com_velocity() - info["v_before"]).cpu().numpy()
                info["dv_measured"] = float(d[0] * info["dir"][0] + d[1] * info["dir"][1])
                self.say(f"{info['name']} push ended: measured speed change "
                         f"{info['dv_measured']:+.2f} m/s")
            return
        if self.passed is not None or self.next_push >= len(PUSHES):
            return
        when, sign, name = PUSHES[self.next_push]
        if self.t >= when:
            steps = max(1, int(round(self.args.push_duration / self.dt)))
            duration = steps * self.dt
            force = self.mass * PUSH_DV / duration        # N, so the whole robot gains PUSH_DV
            direction = (sign * np.cos(yaw), sign * np.sin(yaw))
            f = torch.tensor([[[force * direction[0], force * direction[1], 0.0]]],
                             dtype=torch.float32, device=self.base.device)
            self.robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=self.torso_id)
            self.push_left = steps
            self.push_info.append(dict(name=name, t=self.t, force=force, duration=duration,
                                       impulse=force * duration, dir=direction,
                                       v_before=self.com_velocity(), dv_measured=None))
            self.next_push += 1
            self.last_push_t = self.t
            self.say(f"{name} push: {force:.1f} N for {duration:.3f} s "
                     f"(impulse {force * duration:.2f} N s, dv {PUSH_DV} m/s on {self.mass:.2f} kg)")

    def finish(self, reason=None):
        if self.test == "b":
            # (b) is judged on the climb itself; the platform walk is extra
            self.passed = self.done_time is not None and self.done_time <= CLIMB_LIMIT
        else:
            self.passed = reason is None
        print("\n" + "=" * 60)
        print(f" L4({self.test}) {'PASS' if self.passed else 'FAIL'}")
        if self.test == "b":
            steer = "heading + drift control " + ("off" if self.args.no_steer else "on")
            print(f"   climbed {self.progress:.2f} m of {CLIMB:.0f} m, "
                  f"total walk time {max(0.0, self.t - SETTLE):.1f} s, {steer}")
            print(f"   sideways drift: max {self.max_side:.2f} m, at the end {self.final_side:+.2f} m")
        else:
            print(f"   pushes applied: {self.next_push} of {len(PUSHES)}, "
                  f"max tilt {np.degrees(self.max_tilt):.0f} deg, "
                  f"recovery steps {'off' if self.args.no_recover else 'on'}")
            for p in self.push_info:
                measured = ("n/a" if p["dv_measured"] is None
                            else f"{abs(p['dv_measured']):.2f} m/s")
                print(f"   {p['name']:8s} push at t={p['t']:.2f} s: force {p['force']:.1f} N, "
                      f"duration {p['duration']:.3f} s, impulse {p['impulse']:.2f} N s, "
                      f"measured speed change {measured}")
        if reason:
            print(f"   reason: {reason} at t={self.t:.2f} s")
        print("=" * 60, flush=True)
        out = ROOT / "challenges" / "logs"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"L4{self.test}_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "cmd_vx", "cmd_vy", "cmd_yaw", "x", "y", "z", "yaw", "tilt"])
            w.writerows(self.log)
        print(f"log -> {path}")

    def __call__(self, _obs=None):
        d = self.robot.data
        pos = d.root_link_pos_w[0].cpu().numpy().copy()
        vel = d.root_link_lin_vel_w[0].cpu().numpy().copy()
        yaw = float(d.heading_w[0])
        tilt = float(np.arccos(np.clip(-float(d.projected_gravity_b[0, 2]), -1.0, 1.0)))
        if self.passed is None:
            self.judge(pos, vel, tilt)
        cmd = self.command(pos, vel, yaw)
        if self.passed is None:
            self.log.append([round(self.t, 3), *cmd, *pos, yaw, tilt])
        self.twist.vel_command_b[0] = torch.tensor(cmd, device=self.base.device)
        self.base.observation_manager.compute(update_history=True)
        with torch.inference_mode():
            actions = self.policy(self.env.get_observations())
        self.push(yaw)  # takes effect in the following physics step
        self.calls += 1
        return actions


class L4Run:
    """Runs the tests one after another in one environment (the scene has the ramp).
    Used as the viewer's policy, and called step by step in headless mode."""

    def __init__(self, names, args, env, policy):
        self.names, self.args, self.env, self.policy = names, args, env, policy
        self.restart()

    def restart(self):
        self.i = 0
        self.results = {}
        self.done = False
        self.current = self.make(self.names[0])

    def reset(self):  # Enter in the viewer restarts all tests
        self.restart()

    def make(self, name):
        x, y = START_X[name], LANE_Y[name]
        place_robot(self.env, x, y)
        lane = {"b": "ramp lane", "c": "flat ground"}[name]
        print(f"[L4] robot placed at the start of the {lane} ({x:.1f}, {y:.1f}) for test {name}", flush=True)
        return L4Test(name, self.args, self.env, self.policy)

    def summary(self):
        print("\n" + "  ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in self.results.items()))
        passed = sum(self.results.values())
        print(f"L4: {passed} of {len(self.results)} passed (two needed)"
              + ("  -> L4 PASSED" if passed >= 2 else ""))
        if not self.args.headless:
            print("[L4] all tests done - close the window to quit (Enter runs them again)")

    def __call__(self, obs=None):
        actions = self.current(obs)
        if not self.done and self.current.passed is not None:
            self.results[self.current.test] = self.current.passed
            if self.i + 1 < len(self.names):
                self.i += 1
                print(f"\n[L4] --- next test: {self.names[self.i]} ---", flush=True)
                self.current = self.make(self.names[self.i])
            else:
                self.done = True
                self.summary()
        return actions


def load_with_scene(args):
    original = L2.load_env_cfg

    def with_scene(*a, **k):
        cfg = original(*a, **k)
        cfg.scene.spec_fn = build_scene
        return cfg

    L2.load_env_cfg = with_scene
    try:
        return L2.load(args)
    finally:
        L2.load_env_cfg = original


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=str, default="bc",
                    help="which tests to run, in order: bc (default), cb, b, c, or all (= bc)")
    ap.add_argument("--model", type=Path, default=None,
                    help="model file or run folder (default: newest push-training model, else model_6000.pt)")
    ap.add_argument("--headless", action="store_true", help="no window, print the score only")
    ap.add_argument("--vx", type=float, default=0.15, help="forward command on the slope (b)")
    ap.add_argument("--no-steer", action="store_true",
                    help="(b) walk straight without heading hold and drift correction")
    ap.add_argument("--push-duration", type=float, default=PUSH_DURATION,
                    help="(c) how long each push force acts, s (force = mass x 0.7 / duration)")
    ap.add_argument("--no-recover", action="store_true",
                    help="(c) no catching steps after a push - the robot must absorb it standing")
    args = ap.parse_args()
    test = args.test.lower()
    names = "bc" if test == "all" else "".join(k for k in test if k in "bc")
    if not names:
        sys.exit(f"[L4] --test {args.test!r}: use b, c, bc, cb or all")
    args.model = find_model(args.model)
    if not args.model.is_file():
        sys.exit(f"[L4] model not found: {args.model}")
    print(f"[L4] using model {args.model}")
    print(f"[L4] tests: {' then '.join(names)}")

    env, policy = load_with_scene(args)
    run = L4Run(names, args, env, policy)
    try:
        if args.headless:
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
    sys.exit(0 if run.results and sum(run.results.values()) >= min(2, len(run.results)) else 1)


if __name__ == "__main__":
    main()