"""Checks for the leg model and IK (head and arms are not tested: they are not controlled).

  1. model metadata: nq/nv/nu, actuator <-> joint mapping, added sensors
  2. IK vs MuJoCo forward kinematics on random foot targets (should be ~1e-16 m)
  3. joint sign check: +0.2 rad on each leg joint, reports how the foot moves
  4. servo tracking: hold the robot in the air and step each leg joint, measure error

    python scripts/test_joints.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from src.motion.joint_control import LEG_JOINTS, JointController, JointMap, build_model  # noqa: E402
from src.motion.leg_control import YAW_TO_ROLL, FootTarget, leg_ik  # noqa: E402


def foot_rel(model, data, side):
    sg = 1 if side == "l" else -1
    b = model.body(f"{side}_ank_roll_link").id
    return data.xpos[b] - data.xpos[1] - (np.array([0, sg * 0.035, 0]) + YAW_TO_ROLL)


def main():
    m = build_model()
    d = mujoco.MjData(m)
    jm = JointMap(m)
    print(f"[1] nq={m.nq} nv={m.nv} nu={m.nu} mass={m.body_subtreemass[1]:.3f} kg  dt={m.opt.timestep}")
    for j in LEG_JOINTS:
        assert m.actuator_trnid[jm.act[j], 0] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    print("    leg actuators map 1:1 to joints; sensors:", [m.sensor(i).name for i in range(m.nsensor)])

    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(1000):
        ts = [FootTarget(*rng.uniform([-.05, -.04, -.19, -.3, -.2, -.2], [.05, .04, -.14, .3, .2, .2]))
              for _ in range(2)]
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[jm.leg_qpos] = np.concatenate([leg_ik(ts[0], True), leg_ik(ts[1], False)])
        mujoco.mj_kinematics(m, d)
        for t, s in zip(ts, "lr"):
            err = max(err, np.abs(foot_rel(m, d, s) - [t.x, t.y, t.z]).max())
    print(f"[2] IK/FK max position error over 1000 targets: {err:.2e} m", "OK" if err < 1e-9 else "FAIL")

    print("[3] +0.2 rad per joint -> ankle displacement (mm) [dx, dy, dz]")
    for j in LEG_JOINTS:
        d.qpos[:] = 0
        d.qpos[3] = 1
        mujoco.mj_kinematics(m, d)
        p0 = foot_rel(m, d, j[0])
        d.qpos[jm.qpos[j]] = 0.2
        mujoco.mj_kinematics(m, d)
        print(f"    {j:12s}", np.round((foot_rel(m, d, j[0]) - p0) * 1000, 1))

    print("[4] servo step response (robot fixed in the air, 0.3 rad step away from the other leg, 0.3 s)")
    jc = JointController(m)
    for j in LEG_JOINTS:
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 1.0
        i = LEG_JOINTS.index(j)
        q = np.zeros(12)
        # step direction that stays inside the limits and does not hit the other leg
        sgn = -1.0 if j in ("l_hip_roll", "r_knee") else 1.0
        q[i] = 0.3 * sgn
        for _ in range(150):
            jc.set_leg_targets(d, q)
            d.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]
            d.qvel[:6] = 0
            mujoco.mj_step(m, d)
        print(f"    {j:12s} reached {d.qpos[jm.qpos[j]]:+.3f} rad (target {q[i]:+.3f})")


if __name__ == "__main__":
    main()
