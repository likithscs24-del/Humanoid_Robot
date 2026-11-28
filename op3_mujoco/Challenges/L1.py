"""Challenge L1: push recovery + single-leg balance on flat ground.

Timeline (t = 0 when the robot has been placed standing on the floor):
  t = 4 s   forward push on the torso   -> robot must stay up
  t = 8 s   backward push on the torso  -> robot must stay up
  t = 10 s  weight moves onto the left leg automatically (once the robot is still
            again after the backward push)
  t = 11 s  RIGHT foot starts rising, >= 3 cm within 0.5 s, held 5 s, put down
  then      weight moves onto the right leg, LEFT foot >= 3 cm for 5 s, put down
  finally   stand for 2 s and print the score
No keyboard input is needed: everything runs on its own.

Controller: the hand-tuned lower-body controller (src/motion), not an RL policy.
Head and arms are not controlled (held in the arms-down pose).

    python challenges/L1.py                       # viewer
    python challenges/L1.py --headless            # no window, prints the score
    python challenges/L1.py --push-force 14 --lift-height 0.03 --hold 5
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from src.motion.joint_control import build_model, load_config  # noqa: E402
from src.motion.motion_controller import Mode, MotionController  # noqa: E402

FWD_PUSH_T = 4.0
BACK_PUSH_T = 8.0
LIFT_T = 11.0                # the first foot starts rising at this time
SHIFT_S = 1.0                # weight shift onto the stance leg, done just before LIFT_T
RAISE_S = 0.5                # time to raise / lower a foot
STANCE_CONTACT_TOL = 0.002   # stance sole must stay within 2 mm of the floor
FINAL_STAND_S = 2.0


class Stage:
    STAND = "stand"
    AFTER_FWD_PUSH = "after forward push"
    AFTER_BACK_PUSH = "after backward push (waiting to stabilise)"
    WAIT_LIFT = "stable - waiting for t = 10 s (weight shift) / 11 s (lift)"
    LIFT_RIGHT = "lifting right leg"
    LIFT_LEFT = "lifting left leg"
    FINAL = "final stand"
    DONE = "done"
    FAILED = "FELL"


class StabilityMonitor:
    """'Stable' = tilt error < 0.02 rad, |gyro| < 0.05 rad/s, drift < 0.01 m/s for 1 s."""

    def __init__(self, hold_s=1.0, tilt=0.02, rate=0.05, speed=0.01):
        self.hold_s, self.tilt, self.rate, self.speed = hold_s, tilt, rate, speed
        self.timer = 0.0

    def update(self, imu, ref_rp, base_vel_xy, dt):
        ok = (np.hypot(imu.rpy[0] - ref_rp[1], imu.rpy[1] - ref_rp[0]) < self.tilt
              and np.linalg.norm(imu.gyro) < self.rate
              and np.linalg.norm(base_vel_xy) < self.speed)
        self.timer = self.timer + dt if ok else 0.0
        return self.timer >= self.hold_s


class L1Challenge:
    def __init__(self, args):
        self.args = args
        self.model = build_model(load_config("simulation"))
        self.data = mujoco.MjData(self.model)
        self.mc = MotionController(self.model)
        self.mc.reset(self.data)
        self.t0 = self.data.time
        self.dt = self.mc.control_dt
        self.stage = Stage.STAND
        self.stab = StabilityMonitor()
        self.log = []
        # results
        self.res = dict(fwd_push_survived=None, back_push_survived=None,
                        stabilise_time_s=None, right=None, left=None, fell=False)
        self._lift_stats = None
        self._final_t = None

    # ------------------------------------------------------------------
    @property
    def t(self):
        return self.data.time - self.t0

    def _push(self, t_start, sign):
        """Apply a push along the torso's heading (sign +1 forward, -1 backward)."""
        if t_start <= self.t < t_start + self.args.push_duration:
            R = self.data.xmat[1].reshape(3, 3)
            fwd = np.array([R[0, 0], R[1, 0], 0.0])
            fwd /= np.linalg.norm(fwd)
            self.data.xfrc_applied[1, :3] = sign * self.args.push_force * fwd
            return True
        return False

    def _start_lift(self, side):
        self.mc.single.shift_time = SHIFT_S
        self.mc.single.lift_time = RAISE_S
        self.mc.lift_leg(side, self.args.lift_height, self.args.hold)
        self._lift_stats = dict(side=side, hold_time=0.0, best_run=0.0, run=0.0,
                                min_clear=np.inf, stance_lost=0.0)

    def _track_lift(self):
        st, s = self._lift_stats, self.mc.single
        if s.phase.name == "LIFT" and st.get("raise_at") is None:
            st["raise_at"] = self.t
            self._announce(f"t={self.t:.2f}s {st['side']} foot rising")
        if s.phase.name == "HOLD" and s.hold_started and st.get("up_at") is None:
            st["up_at"] = self.t
            self._announce(f"t={self.t:.2f}s {st['side']} foot up "
                           f"({s.sole_height(self.data, st['side'][0]) * 100:.1f} cm), holding {self.args.hold:.0f} s")
        if s.phase.name == "HOLD" and s.hold_started:
            lift_side = st["side"][0]
            stance_side = "l" if lift_side == "r" else "r"
            clear = s.sole_height(self.data, lift_side)
            stance_h = s.sole_height(self.data, stance_side)
            st["min_clear"] = min(st["min_clear"], clear)
            st["hold_time"] += self.dt
            if clear >= self.args.lift_height and stance_h < STANCE_CONTACT_TOL:
                st["run"] += self.dt
                st["best_run"] = max(st["best_run"], st["run"])
            else:
                st["run"] = 0.0
            if stance_h >= STANCE_CONTACT_TOL:
                st["stance_lost"] += self.dt

    # ------------------------------------------------------------------
    def tick(self):
        d, mc = self.data, self.mc
        d.xfrc_applied[1, :3] = 0.0
        pushing = self._push(FWD_PUSH_T, +1) or self._push(BACK_PUSH_T, -1)

        mode = mc.step(d, record=False)
        imu = mc._last_info["imu"]

        if mode is Mode.FALLEN and self.stage not in (Stage.FAILED, Stage.DONE):
            self.res["fell"] = True
            if self.res["fwd_push_survived"] is None and self.t >= FWD_PUSH_T:
                self.res["fwd_push_survived"] = False
            elif self.res["back_push_survived"] is None and self.t >= BACK_PUSH_T:
                self.res["back_push_survived"] = False
            self._announce(f"FELL at t={self.t:.2f}s ({mc.fall.direction}) during '{self.stage}'")
            self.stage = Stage.FAILED

        st = self.stage
        if st == Stage.STAND and self.t >= FWD_PUSH_T:
            self._announce(f"t={self.t:.2f}s forward push {self.args.push_force:.1f} N "
                           f"for {self.args.push_duration:.2f} s")
            self.stage = Stage.AFTER_FWD_PUSH
        elif st == Stage.AFTER_FWD_PUSH and self.t >= BACK_PUSH_T:
            self.res["fwd_push_survived"] = True
            self._announce(f"t={self.t:.2f}s backward push {self.args.push_force:.1f} N "
                           f"for {self.args.push_duration:.2f} s")
            self.stage = Stage.AFTER_BACK_PUSH
            self.stab.timer = 0.0
        elif st == Stage.AFTER_BACK_PUSH and not pushing:
            if self.stab.update(imu, (mc.balance.pitch_ref, mc.balance.roll_ref), d.qvel[:2], self.dt):
                self.res["back_push_survived"] = True
                self.res["stabilise_time_s"] = self.t - BACK_PUSH_T - self.args.push_duration
                self._announce(f"t={self.t:.2f}s stable again "
                               f"({self.res['stabilise_time_s']:.2f} s after the push)")
                self.stage = Stage.WAIT_LIFT
        elif st == Stage.WAIT_LIFT and self.t >= LIFT_T - SHIFT_S:
            # if the robot only settled after 10 s, the lift starts as soon as it is still
            late = " (robot settled late)" if self.t > LIFT_T - SHIFT_S + self.dt else ""
            self._announce(f"t={self.t:.2f}s shifting weight to the left leg; right foot rises at "
                           f"t={max(LIFT_T, self.t + SHIFT_S):.2f}s{late}")
            self._start_lift("right")
            self.stage = Stage.LIFT_RIGHT
        elif st in (Stage.LIFT_RIGHT, Stage.LIFT_LEFT):
            self._track_lift()
            if mc.mode is Mode.STAND:  # sequence finished
                side = self._lift_stats["side"]
                self.res[side] = dict(self._lift_stats)
                self._announce(f"t={self.t:.2f}s {side} leg done: "
                               f"{self._lift_stats['best_run']:.2f} s continuously >= "
                               f"{self.args.lift_height * 100:.1f} cm "
                               f"(min {self._lift_stats['min_clear'] * 100:.2f} cm)")
                if st == Stage.LIFT_RIGHT:
                    self._start_lift("left")
                    self.stage = Stage.LIFT_LEFT
                else:
                    self.stage = Stage.FINAL
                    self._final_t = self.t
        elif st == Stage.FINAL and self.t - self._final_t >= FINAL_STAND_S:
            self.stage = Stage.DONE

        self.log.append([round(self.t, 4), self.stage, mc.mode.name, d.qpos[0], d.qpos[1], d.qpos[2],
                         imu.rpy[0], imu.rpy[1], imu.rpy[2],
                         mc.single.sole_height(d, "l"), mc.single.sole_height(d, "r"),
                         d.xfrc_applied[1, 0], d.xfrc_applied[1, 1]])
        return self.stage

    def _announce(self, msg):
        print(f"[L1] {msg}", flush=True)

    # ------------------------------------------------------------------
    def score(self):
        a, r = self.args, self.res
        need = a.hold - 1e-6

        def leg_ok(x):
            return x is not None and x["best_run"] >= need and x["stance_lost"] == 0.0

        checks = [
            ("Survive forward push at 4 s", bool(r["fwd_push_survived"])),
            ("Survive backward push at 8 s", bool(r["back_push_survived"])),
            ("Stabilise after the backward push", r["stabilise_time_s"] is not None),
            (f"Right foot >= {a.lift_height * 100:.0f} cm for {a.hold:.0f} s (left foot down)", leg_ok(r["right"])),
            (f"Left foot >= {a.lift_height * 100:.0f} cm for {a.hold:.0f} s (right foot down)", leg_ok(r["left"])),
            ("No fall during the whole run", not r["fell"]),
        ]
        print("\n" + "=" * 66)
        print(f" L1 RESULT   push {a.push_force:.1f} N x {a.push_duration:.2f} s   "
              f"lift {a.lift_height * 100:.1f} cm x {a.hold:.1f} s")
        print("=" * 66)
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if r["stabilise_time_s"] is not None:
            print(f"         time to stabilise: {r['stabilise_time_s']:.2f} s")
        for side in ("right", "left"):
            x = r[side]
            if x:
                print(f"         {side}: {x['best_run']:.2f} s continuous, "
                      f"min clearance {x['min_clear'] * 100:.2f} cm, "
                      f"stance foot lifted {x['stance_lost']:.2f} s")
        passed = sum(ok for _, ok in checks)
        print(f"  SCORE {passed}/{len(checks)}  ->  {'CHALLENGE PASSED' if passed == len(checks) else 'not passed'}")
        print("=" * 66)
        return passed == len(checks)

    def save_log(self):
        out_dir = os.path.join(ROOT, "challenges", "logs")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"L1_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "stage", "mode", "x", "y", "z", "roll", "pitch", "yaw",
                        "left_sole_h", "right_sole_h", "push_fx", "push_fy"])
            w.writerows(self.log)
        print(f"log -> {os.path.relpath(path, ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no viewer")
    ap.add_argument("--push-force", type=float, default=14.0, help="N (default 14)")
    ap.add_argument("--push-duration", type=float, default=0.06, help="s (default 0.06)")
    ap.add_argument("--lift-height", type=float, default=0.03, help="m (default 0.03)")
    ap.add_argument("--hold", type=float, default=5.0, help="s per leg (default 5)")
    ap.add_argument("--timeout", type=float, default=120.0, help="s of sim time before giving up")
    args = ap.parse_args()

    ch = L1Challenge(args)
    print(f"[L1] start: robot standing, pushes at {FWD_PUSH_T:.0f} s and {BACK_PUSH_T:.0f} s, "
          f"leg lifts at {LIFT_T:.0f} s")

    def finished():
        return ch.stage in (Stage.DONE, Stage.FAILED) or ch.t > args.timeout

    if args.headless:
        while not finished():
            ch.tick()
    else:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(ch.model, ch.data) as v:
            v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.0, -10, 120
            while v.is_running() and not finished():
                start = time.time()
                ch.tick()
                v.cam.lookat[:] = ch.data.qpos[:3]
                v.sync()
                time.sleep(max(0.0, ch.dt - (time.time() - start)))
            # keep the window open for a moment on the final pose
            end = time.time() + 2.0
            while v.is_running() and time.time() < end:
                ch.mc.step(ch.data)
                v.sync()
                time.sleep(ch.dt)

    if ch.t > args.timeout and ch.stage not in (Stage.DONE, Stage.FAILED):
        print(f"[L1] timeout after {args.timeout:.0f} s in stage '{ch.stage}'")
    ok = ch.score()
    ch.save_log()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()