"""Challenge L1 with the trained RL policy: push recovery + single-leg balance.

Timeline (t = 0 when the robot is standing at the origin):
  t = 4 s   forward push on the torso   -> must stay up
  t = 8 s   backward push on the torso  -> must stay up
  t = 10 s  lift command RIGHT (once the robot is still again): the policy shifts its
            weight onto the left leg and raises the right foot (about 1 s), so the foot
            comes up around t = 11 s. Once it is >= 3 cm up with the left foot on the
            ground it must stay there for 5 s in a row
  then      stand for 1.5 s, then the same with the LEFT foot
  finally   stand for 2 s and print the score
Everything runs on its own (no keyboard input).

Model: model_9000.pt from logs/rsl_rl/op3_skills/ (the newest run that has one).
Use --checkpoint to pick another model. Runs on flat ground in the mjlab simulator,
so run it from the venv-mjlab environment.

    python challenges/L1.py                                   # native viewer
    python challenges/L1.py --headless                        # no window, prints the score
    python challenges/L1.py --checkpoint logs/rsl_rl/op3_skills/<run>/model_8000.pt
    python challenges/L1.py --push-force 14 --lift-height 0.03 --hold 5
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from op3_policy import LOG_ROOT, ROOT, PolicyRobot, run  # noqa: E402

DEFAULT_MODEL = "model_9000.pt"   # <- the model L1 uses (looked up in logs/rsl_rl/op3_skills/)
FWD_PUSH_T, BACK_PUSH_T, LIFT_T = 4.0, 8.0, 10.0
BETWEEN_LEGS_S, FINAL_STAND_S = 1.5, 2.0
LIFT_TIMEOUT_S = 10.0          # give up on a leg if 5 s in a row is not reached by then
STABLE_TILT, STABLE_RATE, STABLE_SPEED, STABLE_FOR = math.radians(3), 0.1, 0.03, 0.5


def default_checkpoint() -> Path:
  """Newest logs/rsl_rl/op3_skills/<run>/model_9000.pt."""
  found = sorted((LOG_ROOT / "op3_skills").glob(f"*/{DEFAULT_MODEL}"), key=lambda p: p.parent.name)
  if not found:
    raise FileNotFoundError(
      f"No {DEFAULT_MODEL} in {LOG_ROOT / 'op3_skills'}/*/ - train further, or pass --checkpoint."
    )
  return found[-1]


class L1:
  def __init__(self, args):
    self.a = args
    self.restart()

  def restart(self):
    self.stage = "stand"
    self.finished = False
    self._t_stage = 0.0
    self._stable_timer = 0.0
    self.res = dict(fwd=None, back=None, settle_s=None, right=None, left=None, fell=False,
                    lift_skipped=False)
    self.log = []

  def say(self, robot, msg):
    print(f"[L1] t={robot.t:5.2f}s  {msg}", flush=True)

  # -------------------------------------------------------------- per-step logic
  def tick(self, r: PolicyRobot):
    a, t = self.a, r.t
    # pushes along the robot's current heading
    h = r.heading()
    fwd = (math.cos(h), math.sin(h), 0.0)
    if FWD_PUSH_T <= t < FWD_PUSH_T + a.push_duration:
      r.push(tuple(a.push_force * c for c in fwd))
    elif BACK_PUSH_T <= t < BACK_PUSH_T + a.push_duration:
      r.push(tuple(-a.push_force * c for c in fwd))
    else:
      r.clear_push()

    if r.fallen() and self.stage not in ("done", "fell"):
      self.res["fell"] = True
      if t >= FWD_PUSH_T and self.res["fwd"] is None:
        self.res["fwd"] = False
      elif t >= BACK_PUSH_T and self.res["back"] is None:
        self.res["back"] = False
      self.say(r, f"FELL during '{self.stage}'")
      self.stage, self.finished = "fell", True
      r.stand()
      return

    lh, rh = r.foot_heights()
    lc, rc = r.foot_contacts()
    self.log.append([round(t, 3), self.stage, *r.base_pos(), r.heading(), r.tilt(), lh, rh, int(lc), int(rc)])

    st = self.stage
    if st == "stand" and t >= FWD_PUSH_T:
      self.say(r, f"forward push {a.push_force:.1f} N for {a.push_duration:.2f} s")
      self.stage = "after_fwd"
    elif st == "after_fwd" and t >= BACK_PUSH_T:
      self.res["fwd"] = True
      self.say(r, f"backward push {a.push_force:.1f} N for {a.push_duration:.2f} s")
      self.stage = "after_back"
    elif st == "after_back" and t >= BACK_PUSH_T + a.push_duration:
      w = r.ang_vel()
      v = r.lin_vel()
      still = (r.tilt() < STABLE_TILT and math.hypot(w[0], w[1]) < STABLE_RATE
               and math.hypot(v[0], v[1]) < STABLE_SPEED)
      self._stable_timer = self._stable_timer + r.dt if still else 0.0
      if self._stable_timer >= STABLE_FOR and self.res["settle_s"] is None:
        self.res["back"] = True
        self.res["settle_s"] = t - BACK_PUSH_T - a.push_duration
        self.say(r, f"stable again ({self.res['settle_s']:.2f} s after the push)")
      if t >= LIFT_T and self.res["settle_s"] is not None:
        if not r.can_lift:
          self.say(r, "model has no lift skill (older walking-only model) - skipping the leg lifts")
          self.res["lift_skipped"] = True
          self._finish(r)
        else:
          self._start_leg(r, "right")
    elif st in ("lift_right", "lift_left"):
      side = st.split("_")[1]
      s = self.res[side]
      up_h, down_c = (rh, lc) if side == "right" else (lh, rc)
      if up_h >= a.lift_height and down_c:
        if s["run"] == 0.0:
          self.say(r, f"{side} foot up ({up_h * 100:.1f} cm) - holding")
        s["run"] += r.dt
        s["best"] = max(s["best"], s["run"])
        s["max_h"] = max(s["max_h"], up_h)
      else:
        if s["run"] > 0:
          self.say(r, f"{side} foot below {a.lift_height * 100:.0f} cm or stance foot off the ground "
                      f"after {s['run']:.2f} s - timer restarts")
        s["run"] = 0.0
      if s["best"] >= a.hold or t - self._t_stage > LIFT_TIMEOUT_S:
        self.say(r, f"{side} leg done: {s['best']:.2f} s continuously >= {a.lift_height * 100:.0f} cm")
        r.stand()
        self.stage, self._t_stage = f"between_{side}", t
    elif st == "between_right" and t - self._t_stage >= BETWEEN_LEGS_S:
      self._start_leg(r, "left")
    elif st == "between_left" and t - self._t_stage >= BETWEEN_LEGS_S:
      self._finish(r)
    elif st == "final" and t - self._t_stage >= FINAL_STAND_S:
      self.stage, self.finished = "done", True

  def _start_leg(self, r, side):
    cmd_h = self.a.lift_height + self.a.command_margin
    self.say(r, f"lift {side} leg (command {cmd_h * 100:.1f} cm, need >= "
                f"{self.a.lift_height * 100:.0f} cm for {self.a.hold:.0f} s)")
    r.lift(side, cmd_h)
    self.res[side] = dict(best=0.0, run=0.0, max_h=0.0)
    self.stage, self._t_stage = f"lift_{side}", r.t

  def _finish(self, r):
    r.stand()
    self.stage, self._t_stage = "final", r.t

  # -------------------------------------------------------------- result
  def report(self):
    a, res = self.a, self.res

    def leg_ok(x):
      return x is not None and x["best"] >= a.hold - 1e-6

    checks = [
      ("Survive forward push at 4 s", bool(res["fwd"])),
      ("Survive backward push at 8 s", bool(res["back"])),
      ("Stabilise after the backward push", res["settle_s"] is not None),
      (f"Right foot >= {a.lift_height * 100:.0f} cm for {a.hold:.0f} s (left foot down)", leg_ok(res["right"])),
      (f"Left foot >= {a.lift_height * 100:.0f} cm for {a.hold:.0f} s (right foot down)", leg_ok(res["left"])),
      ("No fall during the whole run", not res["fell"]),
    ]
    print("\n" + "=" * 70)
    print(f" L1 (RL policy)   push {a.push_force:.1f} N x {a.push_duration:.2f} s   "
          f"lift {a.lift_height * 100:.1f} cm x {a.hold:.1f} s")
    print("=" * 70)
    for name, ok in checks:
      print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if res["settle_s"] is not None:
      print(f"         time to stabilise: {res['settle_s']:.2f} s")
    for side in ("right", "left"):
      x = res[side]
      if x:
        print(f"         {side}: best {x['best']:.2f} s in a row, max height {x['max_h'] * 100:.1f} cm")
    if res["lift_skipped"]:
      print("         lifts skipped: train Robotis-OP3-Flat with --init-from <this model> (see README)")
    passed = sum(ok for _, ok in checks)
    print(f"  SCORE {passed}/{len(checks)}  ->  {'CHALLENGE PASSED' if passed == len(checks) else 'not passed'}")
    print("=" * 70)
    out = ROOT / "challenges" / "logs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"L1_policy_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
    with open(path, "w", newline="") as f:
      w = csv.writer(f)
      w.writerow(["t", "stage", "x", "y", "z", "heading", "tilt", "left_foot_h", "right_foot_h",
                  "left_contact", "right_contact"])
      w.writerows(self.log)
    print(f"log -> {path.relative_to(ROOT)}")
    return passed == len(checks)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", type=str, default=None,
                  help=f"model file (default: newest op3_skills/<run>/{DEFAULT_MODEL})")
  ap.add_argument("--headless", action="store_true")
  ap.add_argument("--device", type=str, default=None)
  ap.add_argument("--push-force", type=float, default=14.0, help="N (default 14.0)")
  ap.add_argument("--push-duration", type=float, default=0.08, help="s (default 0.08)")
  ap.add_argument("--lift-height", type=float, default=0.03, help="m to reach (default 0.03)")
  ap.add_argument("--command-margin", type=float, default=0.01,
                  help="commanded height = lift-height + margin (default 0.01)")
  ap.add_argument("--hold", type=float, default=5.0, help="s per leg (default 5)")
  ap.add_argument("--timeout", type=float, default=90.0)
  args = ap.parse_args()

  robot = PolicyRobot(args.checkpoint or default_checkpoint(), args.device)
  print("[L1]", robot.describe())
  ch = L1(args)
  run(ch, robot, args.headless, args.timeout)
  if args.headless:
    if not ch.finished:
      print(f"[L1] timeout after {args.timeout:.0f} s in stage '{ch.stage}'")
    sys.exit(0 if ch.report() else 1)


if __name__ == "__main__":
  main()