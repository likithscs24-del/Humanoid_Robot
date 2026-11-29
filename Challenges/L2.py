"""Challenge L2: walk 3 m at 0.10 m/s, then stop and stand still for 5 s.

Uses your mjlab / rsl_rl model (task Robotis-OP3-Flat).
Put this file in <project>/challenges/ and the model at <project>/model.pt, then:

    python challenges/L2.py                        # viewer, command 0.10 m/s
    python challenges/L2.py --headless             # score only
    python challenges/L2.py --model path/to/model.pt
    python challenges/L2.py --vx 0.15              # diagnostic only, not the official speed
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
import src.tasks  # noqa: E402, F401  (registers Robotis-OP3-Flat)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Robotis-OP3-Flat"

# pass criteria
CMD_VX = 0.10            # m/s
TARGET = 3.0             # m
WALK_LIMIT = 40.0        # s
MAX_DRIFT = 0.3          # m
MIN_STEPS = 5            # per foot
STAND_TIME = 5.0         # s

# sequence
SETTLE = 2.0             # s standing before the walk
STOP_TIME = 2.0          # s allowed to come to rest after the stop command

# judging thresholds (not defined by the task sheet - adjust to the official grader)
MIN_CLEARANCE = 0.008    # m, a step must lift the foot this high
MIN_AIR = 0.08           # s, and keep it off the floor this long
MIN_STRIDE = 0.015       # m, and move it forward this far
MAX_SLIDE = 0.25         # share of foot travel allowed while touching the floor
MAX_FLIGHT = 0.04        # s with both feet off the floor
STILL_RADIUS = 0.03      # m the torso may wander while standing
FALL_TILT = 0.8          # rad

# steering to stay on the start line
K_SIDE, K_HEADING, MAX_YAW = 1.0, 1.5, 0.3


class Foot:
    def __init__(self, xy):
        self.prev = xy
        self.start = xy
        self.air = False
        self.air_time = self.peak = self.slide = self.swing = 0.0
        self.steps = 0

    def update(self, contact, height, xy, forward, dt):
        moved = float(np.linalg.norm(xy - self.prev))
        if contact:
            if self.air:  # touchdown
                self.swing += moved
                stride = float((xy - self.start) @ forward)
                if self.peak >= MIN_CLEARANCE and self.air_time >= MIN_AIR and stride >= MIN_STRIDE:
                    self.steps += 1
                self.air = False
            else:
                self.slide += moved
        else:
            if not self.air:  # lift-off
                self.air, self.start = True, self.prev
                self.air_time = self.peak = 0.0
            self.air_time += dt
            self.peak = max(self.peak, height)
            self.swing += moved
        self.prev = xy

    @property
    def slide_ratio(self):
        total = self.slide + self.swing
        return self.slide / total if total > 1e-6 else 0.0


class L2Challenge:
    """Acts as the policy: each call judges the robot, sets the command, returns actions."""

    def __init__(self, args, env, policy):
        self.args, self.env, self.policy = args, env, policy
        self.base = env.unwrapped
        self.robot = self.base.scene["robot"]
        self.sensor = self.base.scene["feet_ground_contact"]
        self.twist = self.base.command_manager.get_term("twist")
        self.dt = self.base.step_dt
        self.sites = self.robot.find_sites(("l_foot", "r_foot"), preserve_order=True)[0]
        names = list(self.sensor.primary_names)
        self.contact_id = [next(i for i, n in enumerate(names) if n.split("/")[-1].startswith(s))
                           for s in ("l_", "r_")]
        self.calls = 0
        self.stage = "settle"
        self.feet = None
        self.walk_time = self.reason = self.passed = None
        self.fell = False
        self.distance = self.drift = self.flight = self.max_flight = self.stood = 0.0
        self.log = []

    @property
    def t(self):
        return self.calls * self.dt

    def say(self, msg):
        print(f"[L2] t={self.t:.2f}s {msg}", flush=True)

    def state(self):
        d = self.robot.data
        pos = d.root_link_pos_w[0].cpu().numpy().copy()
        yaw = float(d.heading_w[0])
        feet = d.site_pos_w[0, self.sites].cpu().numpy().copy()
        found = self.sensor.data.found[0].cpu().numpy().reshape(-1)
        contact = [bool(found[i] > 0) for i in self.contact_id]
        tilt = float(np.arccos(np.clip(-float(d.projected_gravity_b[0, 2]), -1.0, 1.0)))
        return pos, yaw, feet, contact, tilt

    def command(self, pos, yaw):
        if self.stage != "walk":
            return 0.0, 0.0, 0.0
        turn = 0.0
        if not self.args.no_steer:
            side = float((pos[:2] - self.origin) @ self.left)
            error = (yaw - self.yaw0 + np.pi) % (2 * np.pi) - np.pi
            turn = float(np.clip(-K_SIDE * side - K_HEADING * error, -MAX_YAW, MAX_YAW))
        return self.args.vx, 0.0, turn

    def judge(self, pos, yaw, feet, contact, tilt):
        if self.stage == "settle":
            if tilt > FALL_TILT:
                self.fell = True
                return self.finish("robot fell before walking")
            if self.t >= SETTLE:
                self.origin, self.yaw0 = pos[:2], yaw
                self.fwd = np.array([np.cos(yaw), np.sin(yaw)])
                self.left = np.array([-np.sin(yaw), np.cos(yaw)])
                self.rest = feet[:, 2]  # foot height when standing
                self.feet = [Foot(feet[i, :2]) for i in range(2)]
                self.stage, self.t0 = "walk", self.t
                self.say(f"walk command {self.args.vx:.2f} m/s")
            return

        if tilt > FALL_TILT or pos[2] < 0.15:
            self.fell = True
            return self.finish(f"robot fell during '{self.stage}'")

        rel = pos[:2] - self.origin
        self.drift = max(self.drift, abs(float(rel @ self.left)))
        self.flight = 0.0 if any(contact) else self.flight + self.dt
        self.max_flight = max(self.max_flight, self.flight)

        if self.stage == "walk":
            self.distance = float(rel @ self.fwd)
            for i, foot in enumerate(self.feet):
                foot.update(contact[i], float(feet[i, 2] - self.rest[i]), feet[i, :2],
                            self.fwd, self.dt)
            elapsed = self.t - self.t0
            if elapsed > WALK_LIMIT:
                self.finish(f"only {self.distance:.2f} m after {WALK_LIMIT:.0f} s")
            elif self.distance >= TARGET:
                self.walk_time, self.stage, self.t0 = elapsed, "stopping", self.t
                self.say(f"reached {TARGET:.0f} m in {elapsed:.1f} s, stop command")
        elif self.stage == "stopping":
            if self.t - self.t0 >= STOP_TIME:
                self.stage, self.t0, self.anchor = "standing", self.t, pos[:2]
                self.say(f"standing still check ({STAND_TIME:.0f} s)")
        elif self.stage == "standing":
            wander = float(np.linalg.norm(pos[:2] - self.anchor))
            if wander > STILL_RADIUS or not all(contact):
                self.finish(f"moved while standing (wander {wander * 100:.1f} cm, contact {contact})")
            else:
                self.stood = self.t - self.t0
                if self.stood >= STAND_TIME:
                    self.finish(None)

    def finish(self, reason):
        self.reason, self.stage = reason, "done"
        steps = [f.steps for f in self.feet] if self.feet else [0, 0]
        slide = [f.slide_ratio for f in self.feet] if self.feet else [0.0, 0.0]
        walked = self.feet is not None
        checks = [
            (f"Walk {TARGET:.0f} m within {WALK_LIMIT:.0f} s", self.walk_time is not None),
            (f"Sideways drift <= {MAX_DRIFT} m", walked and self.drift <= MAX_DRIFT),
            (f"At least {MIN_STEPS} steps per foot", min(steps) >= MIN_STEPS),
            ("No sliding / shuffling", walked and min(steps) > 0 and max(slide) <= MAX_SLIDE),
            ("No hopping", walked and self.max_flight <= MAX_FLIGHT),
            (f"Stand still for {STAND_TIME:.0f} s", self.stood >= STAND_TIME),
            ("No fall", not self.fell),
        ]
        passed = sum(bool(ok) for _, ok in checks)
        self.passed = passed == len(checks)
        print("\n" + "=" * 60)
        print(f" L2 RESULT   command {self.args.vx:.2f} m/s")
        print("=" * 60)
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"         distance {self.distance:.2f} m, max drift {self.drift:.2f} m")
        print(f"         steps L/R {steps[0]}/{steps[1]}, "
              f"slide L/R {slide[0] * 100:.0f}/{slide[1] * 100:.0f} %")
        print(f"         longest flight {self.max_flight:.2f} s, stood {self.stood:.2f} s")
        if reason:
            print(f"         reason: {reason}")
        print(f"  SCORE {passed}/{len(checks)}  ->  "
              f"{'CHALLENGE PASSED' if self.passed else 'not passed'}")
        if abs(self.args.vx - CMD_VX) > 1e-9:
            print(f"  NOTE: not the official {CMD_VX:.2f} m/s command")
        print("=" * 60)
        self.save_log()

    def save_log(self):
        out = ROOT / "challenges" / "logs"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"L2_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "stage", "cmd_vx", "cmd_yaw", "x", "y", "z", "yaw",
                        "left_contact", "right_contact"])
            w.writerows(self.log)
        print(f"log -> {path}")

    def __call__(self, _obs=None):
        pos, yaw, feet, contact, tilt = self.state()
        if self.passed is None:
            self.judge(pos, yaw, feet, contact, tilt)
        cmd = self.command(pos, yaw)
        if self.passed is None:
            self.log.append([round(self.t, 3), self.stage, cmd[0], cmd[2], *pos, yaw, *contact])
        self.twist.vel_command_b[0] = torch.tensor(cmd, device=self.base.device)
        self.base.observation_manager.compute(update_history=True)  # include the new command
        self.calls += 1
        with torch.inference_mode():
            return self.policy(self.env.get_observations())


def model_inputs(path):
    """Number of actor inputs the model was trained with (47 = walking-only, 50 = with lift)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["actor_state_dict"]["mlp.0.weight"].shape[1]


def match_model(cfg, n_inputs):
    """Make the task's observations match the model, and keep extra commands switched off."""
    if n_inputs == 47:
        # older walking-only model: remove the lift command (3 inputs) from the task
        cfg.commands.pop("lift", None)
        for group in cfg.observations.values():
            group.terms.pop("lift_command", None)
        for name in [n for n in cfg.rewards if n.startswith("lift_")]:
            cfg.rewards.pop(name)
    elif n_inputs == 50:
        # current model: keep the lift input, but never command a lift during L2
        cfg.commands["lift"].rel_lift_envs = 0.0
        cfg.commands["lift"].resampling_time_range = (1e9, 1e9)
    else:
        sys.exit(f"[L2] model has {n_inputs} inputs; expected 47 or 50")
    twist = cfg.commands["twist"]
    if hasattr(twist, "rel_turn90_envs"):
        twist.rel_turn90_envs = 0.0  # no automatic 90-degree turn commands


def load(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_env_cfg(TASK, play=True)
    n_inputs = model_inputs(args.model)
    match_model(cfg, n_inputs)
    print(f"[L2] model {args.model} ({n_inputs} inputs)")
    cfg.scene.num_envs = 1
    # identical start each run: no pushes or randomisation
    for name in ("push_robot", "foot_friction", "encoder_bias", "base_com"):
        cfg.events.pop(name, None)
    cfg.events["reset_base"].params["pose_range"] = {}
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    cfg.terminations = {}  # no automatic reset; this script detects falls
    twist = cfg.commands["twist"]  # only this script sets the command
    twist.heading_command = False
    twist.ranges.heading = None
    twist.resampling_time_range = (1e9, 1e9)
    twist.rel_standing_envs = twist.rel_heading_envs = 0.0
    twist.rel_world_envs = twist.rel_forward_envs = twist.init_velocity_prob = 0.0
    twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = twist.ranges.ang_vel_z = (0.0, 0.0)

    agent = asdict(load_rl_cfg(TASK))
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device),
                             clip_actions=agent["clip_actions"])
    env.reset()
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, agent, device=device)
    runner.load(str(args.model), load_cfg={"actor": True}, strict=True, map_location=device)
    return env, runner.get_inference_policy(device=device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path,
                    default=ROOT / "logs" / "rsl_rl" / "op3_velocity" / "2026-11-28_15-30-05" / "model_6000.pt")    
    ap.add_argument("--headless", action="store_true", help="no viewer")
    ap.add_argument("--vx", type=float, default=CMD_VX, help="forward command, m/s")
    ap.add_argument("--no-steer", action="store_true", help="no yaw corrections")
    args = ap.parse_args()
    if not args.model.is_file():
        sys.exit(f"[L2] model not found: {args.model}")

    env, policy = load(args)
    challenge = L2Challenge(args, env, policy)
    try:
        if args.headless:
            while True:
                actions = challenge()
                if challenge.passed is not None:
                    break
                with torch.inference_mode():
                    env.step(actions)
        else:
            from mjlab.viewer import NativeMujocoViewer
            NativeMujocoViewer(env, challenge).run()  # close the window when done
    finally:
        env.close()
    sys.exit(0 if challenge.passed else 1)


if __name__ == "__main__":
    main()