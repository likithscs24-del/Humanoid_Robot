"""Analytic leg inverse kinematics for the OP3 (6 DOF per leg).

Chain (from op3.xml), per leg, with s = +1 for left and -1 for right:
  body_link --(0, s*0.035, 0)--> hip_yaw  [axis -z]
            --(-0.024, 0, -0.0285)--> hip_roll [axis -x]
            --(0.0241, s*0.019, 0)--> hip_pitch [axis +y left / -y right]
            --(0, 0, -0.11015)--> knee [axis +y left / -y right]
            --(0, 0, -0.11)--> ank_pitch [axis -y left / +y right]
            --(-0.0241, -s*0.019, 0)--> ank_roll [axis +x]
            --> sole 0.0305 below the ankle-roll axis

Mirrored pitch axes mean the right leg's pitch joints are the negation of the left's.
Foot targets are the ankle-roll-axis point, relative to the hip-roll-axis point
of that leg at zero yaw, expressed in the torso frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

L_THIGH = 0.11015
L_SHANK = 0.11
HIP_YAW_Y = 0.035
YAW_TO_ROLL = np.array([-0.024, 0.0, -0.0285])
ROLL_TO_PITCH_X = 0.0241
ANKLE_TO_SOLE = 0.0305
LEG_MAX = L_THIGH + L_SHANK  # 0.22015


@dataclass
class FootTarget:
    x: float = 0.0        # forward (m)
    y: float = 0.0        # lateral, + = left (m)
    z: float = -0.20      # down is negative (m)
    yaw: float = 0.0      # foot yaw about +z (rad)
    pitch: float = 0.0    # foot pitch about +y relative to torso (rad)
    roll: float = 0.0     # foot roll about +x relative to torso (rad)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def leg_ik(t: FootTarget, left: bool) -> np.ndarray:
    """Return [hip_yaw, hip_roll, hip_pitch, knee, ank_pitch, ank_roll] for one leg."""
    s = 1.0 if left else -1.0
    hip_roll_pt = np.array([0.0, s * HIP_YAW_Y, 0.0]) + YAW_TO_ROLL
    target = hip_roll_pt + np.array([t.x, t.y, t.z])

    # hip yaw: axis -z, so joint = -foot_yaw; express target in the yawed frame
    q_yaw = -t.yaw
    yaw_pt = np.array([0.0, s * HIP_YAW_Y, 0.0])
    p = _rot_z(t.yaw).T @ (target - yaw_pt) - YAW_TO_ROLL  # relative to hip-roll axis

    # hip roll: axis -x. Leg plane vector v=(vx,0,vz) rotated by R_x(-q_roll)
    q_hroll = -np.arctan2(p[1], -p[2])
    vz = -np.hypot(p[1], p[2])
    vx = p[0]

    # remove the two x-offsets (roll->pitch, ankle pitch->roll); total sagittal pitch = foot pitch
    th = t.pitch
    o2x, o2z = -ROLL_TO_PITCH_X * np.cos(th), ROLL_TO_PITCH_X * np.sin(th)
    sx = vx - ROLL_TO_PITCH_X - o2x
    sz = vz - o2z

    # 2-link planar IK (left-leg convention, rotation about +y)
    u, w = -sx, -sz
    d2 = u * u + w * w
    c = np.clip((d2 - L_THIGH**2 - L_SHANK**2) / (2 * L_THIGH * L_SHANK), -1.0, 1.0)
    k = np.arccos(c)
    a = np.arctan2(u, w) - np.arctan2(L_SHANK * np.sin(k), L_THIGH + L_SHANK * np.cos(k))
    ank_p = a + k - th

    # ankle roll: axis +x; foot flat (relative to torso) when q_aroll = q_hroll, plus requested roll
    q_aroll = q_hroll + t.roll

    if left:
        return np.array([q_yaw, q_hroll, a, k, ank_p, q_aroll])
    return np.array([q_yaw, q_hroll, -a, -k, -ank_p, q_aroll])


class LegController:
    """Turns foot targets (plus an optional torso pitch lean) into 12 joint targets."""

    def __init__(self, robot_cfg: dict):
        st = robot_cfg["stand"]
        self.hip_height = st["hip_height"]
        self.torso_pitch = st.get("torso_pitch", 0.0)
        self.stand_x = st.get("foot_x", 0.0)
        self.stand_y = st.get("foot_y", 0.0)

    def stand_targets(self):
        f = FootTarget(self.stand_x, self.stand_y, -self.hip_height)
        return f, FootTarget(self.stand_x, -self.stand_y, -self.hip_height)

    def solve(self, left: FootTarget, right: FootTarget, torso_pitch: float | None = None):
        """Foot targets are given in a gravity-aligned hip frame; the torso is leaned by
        `torso_pitch` (forward positive), so targets are rotated into the torso frame."""
        beta = self.torso_pitch if torso_pitch is None else torso_pitch
        out = []
        for ft, is_left in ((left, True), (right, False)):
            if beta != 0.0:
                c, s_ = np.cos(beta), np.sin(beta)
                # torso pitched forward by beta == feet rotated by -beta about +y in torso frame
                x = c * ft.x - s_ * ft.z
                z = s_ * ft.x + c * ft.z
                ft = FootTarget(x, ft.y, z, ft.yaw, ft.pitch - beta, ft.roll)
            out.append(leg_ik(ft, is_left))
        return np.concatenate(out)
