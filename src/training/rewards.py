from __future__ import annotations

import mujoco
import numpy as np

from .observations import torso_linvel_body


class RewardFunction:
    """Weighted sum of terms; weights come from config/training.yaml -> rewards."""

    def __init__(self, weights: dict, target_height: float):
        self.w = weights
        self.target_height = target_height

    def __call__(self, data, imu, jc, com, action, last_action, command, task="walk"):
        v = torso_linvel_body(data)
        terms = {}
        if task == "walk":
            terms["forward_velocity"] = np.exp(-((v[0] - command[0]) ** 2) / 0.01)
            terms["lateral_velocity"] = (v[1] - command[1]) ** 2
        else:
            terms["forward_velocity"] = np.exp(-(v[0] ** 2 + v[1] ** 2) / 0.005)
            terms["lateral_velocity"] = 0.0
        terms["alive"] = 1.0
        terms["upright"] = -imu.gravity_body[2]  # 1 when upright
        terms["height"] = np.exp(-((data.qpos[2] - self.target_height) ** 2) / 0.0004)
        terms["action_rate"] = float(np.sum((action - last_action) ** 2))
        terms["torque"] = float(np.sum(jc.leg_torques(data) ** 2))
        terms["joint_limit"] = float(jc.limit_violation(data))
        # foot slip: horizontal speed of a foot that is in contact
        slip = 0.0
        cts = com.foot_contacts(data)
        for side, bid in com.foot_bodies.items():
            if cts[side]:
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(com.model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)
                slip += float(np.sum(vel[3:5] ** 2))
        terms["foot_slip"] = slip
        total = sum(self.w.get(k, 0.0) * val for k, val in terms.items())
        return float(total), terms
