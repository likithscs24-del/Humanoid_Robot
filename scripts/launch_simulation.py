"""Run the OP3 lower-body controller.

    python scripts/launch_simulation.py                      # viewer, stand 2 s then walk
    python scripts/launch_simulation.py --mode stand
    python scripts/launch_simulation.py --headless --seconds 10 --step-x 0.03 --push 4
    python scripts/launch_simulation.py --headless --no-balance   # compare without feedback

Headless runs save a CSV log in experiments/motion_tests or experiments/balance_tests.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mujoco  # noqa: E402

from src.motion.joint_control import PROJECT_ROOT, build_model, load_config  # noqa: E402
from src.motion.motion_controller import Mode, MotionController  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stand", "walk"], default="walk")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--step-x", type=float, default=0.03)
    ap.add_argument("--step-y", type=float, default=0.0)
    ap.add_argument("--step-yaw", type=float, default=0.0)
    ap.add_argument("--push", type=float, default=0.0, help="lateral push (N) at t=5 s for 0.1 s")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    sim_cfg = load_config("simulation")
    model = build_model(sim_cfg)
    data = mujoco.MjData(model)
    mc = MotionController(model, sim_cfg=sim_cfg)
    mc.balance.enabled = not args.no_balance
    mc.reset(data)
    t0 = data.time

    def tick():
        t = data.time - t0
        if args.mode == "walk" and mc.mode is Mode.STAND and t > 2.0:
            mc.walk(args.step_x, args.step_y, args.step_yaw)
        data.xfrc_applied[1, :3] = 0
        if args.push and 5.0 <= t < 5.1:
            data.xfrc_applied[1, 1] = args.push
        return mc.step(data, record=True)

    n = int(args.seconds / mc.control_dt)
    if args.headless:
        for _ in range(n):
            if tick() is Mode.FALLEN:
                print(f"FALLEN at t={data.time - t0:.2f}s, direction={mc.fall.direction}")
                break
        sub = "balance_tests" if args.push or args.mode == "stand" else "motion_tests"
        out = os.path.join(PROJECT_ROOT, "experiments", sub,
                           (f"{args.mode}_x{args.step_x}" if args.mode == "walk" else "stand") + f"_push{args.push}{'_nobal' if args.no_balance else ''}.csv")
        keys = ["t", "x", "y", "z", "roll", "pitch", "yaw", "margin", "fz", "phase", "mode"]
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys + ["com_x", "com_y", "zmp_x", "zmp_y"])
            for r in mc.log:
                z = r["zmp"] if r["zmp"] is not None else (float("nan"),) * 2
                w.writerow([r[k] for k in keys] + [r["com"][0], r["com"][1], z[0], z[1]])
        last = mc.log[-1]
        print(f"t={last['t']:.2f}s  x={last['x']:.3f} m  y={last['y']:.3f} m  yaw={last['yaw']:.2f} rad  "
              f"mode={last['mode']}  log -> {os.path.relpath(out, PROJECT_ROOT)}")
        return

    from mujoco import viewer as mj_viewer
    v = sim_cfg.get("viewer", {})
    with mj_viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = v.get("camera_distance", 1.2)
        viewer.cam.elevation = v.get("camera_elevation", -15)
        viewer.cam.azimuth = v.get("camera_azimuth", 140)
        for _ in range(n):
            if not viewer.is_running():
                break
            start = time.time()
            tick()
            viewer.cam.lookat[:] = data.qpos[:3]
            viewer.sync()
            if v.get("realtime", True):
                time.sleep(max(0.0, mc.control_dt - (time.time() - start)))


if __name__ == "__main__":
    main()
