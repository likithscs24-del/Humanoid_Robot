"""Put the OP3 in its standing pose and print it.

The model has no keyframes, so this script computes one. Use --xml to print a <keyframe>
block you can paste into your own copy of op3.xml.

    python scripts/reset_robot.py
    python scripts/reset_robot.py --xml
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from src.motion.joint_control import LEG_JOINTS, build_model  # noqa: E402
from src.motion.motion_controller import MotionController  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", action="store_true")
    args = ap.parse_args()
    m = build_model()
    d = mujoco.MjData(m)
    mc = MotionController(m)
    mc.reset(d)
    for _ in range(250):  # 2 s with balance active
        mc.step(d)
    com = mc.com.position(d)
    print(f"base height {d.qpos[2]:.4f} m, CoM {np.round(com, 4)}, "
          f"stability margin {mc.com.stability_margin(d) * 1000:.1f} mm")
    for j, q in zip(LEG_JOINTS, mc.last_q):
        print(f"  {j:12s} {q:+.4f}")
    if args.xml:
        qpos = " ".join(f"{v:.5f}" for v in d.qpos)
        ctrl = " ".join(f"{v:.5f}" for v in d.ctrl)
        print(f'<keyframe>\n  <key name="stand" qpos="{qpos}"\n       ctrl="{ctrl}"/>\n</keyframe>')


if __name__ == "__main__":
    main()
