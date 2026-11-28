"""Torso-attitude balance feedback applied to foot targets.

Two strategies, each driven by a PID on IMU pitch / roll (gyro used as the D term):
  * ankle strategy: tilt the feet relative to the torso (foot pitch / roll)
  * hip strategy:   shift the feet relative to the torso (foot x / y), which moves the CoM
                    back over the support area
Optionally the measured ZMP (contact CoP) is pulled toward the support centre.
This mirrors the gyro-feedback balance in the ROBOTIS OP3 walking module, but works on
foot targets so the sign conventions of the mirrored joints are handled by the IK.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..motion.leg_control import FootTarget
from .pid_controller import PID


@dataclass
class BalanceGains:
    """Defaults come from a push-recovery sweep in simulation (see README, "Balance tuning").
    Integral terms and the hip (CoM shift) P-terms reduced push tolerance in that sweep,
    so they default to zero but remain available."""
    ankle_pitch_kp: float = 0.3
    ankle_pitch_ki: float = 0.0
    ankle_pitch_kd: float = 0.1
    ankle_roll_kp: float = 0.3
    ankle_roll_ki: float = 0.0
    ankle_roll_kd: float = 0.1
    hip_pitch_kp: float = 0.0     # m of foot shift per rad of tilt
    hip_pitch_kd: float = 0.0
    hip_roll_kp: float = 0.0
    hip_roll_kd: float = 0.008
    zmp_kp: float = 0.0           # m/m, 0 disables ZMP feedback
    max_angle: float = 0.25       # rad
    max_shift: float = 0.03       # m


class BalanceController:
    def __init__(self, gains: BalanceGains | None = None, pitch_ref: float = 0.0, roll_ref: float = 0.0):
        g = gains or BalanceGains()
        self.g = g
        self.pitch_ref, self.roll_ref = pitch_ref, roll_ref
        self.ankle_pitch = PID(g.ankle_pitch_kp, g.ankle_pitch_ki, g.ankle_pitch_kd, g.max_angle,
                               i_limit=0.1)
        self.ankle_roll = PID(g.ankle_roll_kp, g.ankle_roll_ki, g.ankle_roll_kd, g.max_angle,
                              i_limit=0.1)
        self.hip_pitch = PID(g.hip_pitch_kp, 0.0, g.hip_pitch_kd, g.max_shift)
        self.hip_roll = PID(g.hip_roll_kp, 0.0, g.hip_roll_kd, g.max_shift)
        self.enabled = True
        self.last = {}

    def calibrate(self, imu):
        """Use the settled standing attitude as the reference (absorbs servo sag)."""
        self.pitch_ref, self.roll_ref = float(imu.rpy[1]), float(imu.rpy[0])

    def reset(self):
        for p in (self.ankle_pitch, self.ankle_roll, self.hip_pitch, self.hip_roll):
            p.reset()

    def compute(self, imu, dt: float, zmp_err_xy: np.ndarray | None = None):
        """Returns corrections dict: dx, dy, dpitch, droll (applied to both feet)."""
        if not self.enabled:
            self.last = dict(dx=0.0, dy=0.0, dpitch=0.0, droll=0.0)
            return self.last
        e_p = imu.rpy[1] - self.pitch_ref
        e_r = imu.rpy[0] - self.roll_ref
        wr, wp = imu.gyro[0], imu.gyro[1]
        # With a flat foot, torso pitch in the world = -(foot pitch relative to torso).
        # Torso pitched forward (+): raise foot pitch (rotates the torso back, i.e. toes press
        # down) and move the feet forward under the CoM.
        dx = self.hip_pitch(e_p, dt, wp)
        dpitch = self.ankle_pitch(e_p, dt, wp)
        # Torso rolled +x (leaning right): roll the feet the same way and move them right.
        dy = -self.hip_roll(e_r, dt, wr)
        droll = self.ankle_roll(e_r, dt, wr)
        if zmp_err_xy is not None and self.g.zmp_kp:
            dx += self.g.zmp_kp * zmp_err_xy[0]
            dy += self.g.zmp_kp * zmp_err_xy[1]
        self.last = dict(dx=dx, dy=dy, dpitch=dpitch, droll=droll)
        return self.last

    @staticmethod
    def apply(c: dict, left: FootTarget, right: FootTarget, stance_weight=(1.0, 1.0)):
        """Apply corrections; stance_weight lets the gait reduce ankle feedback on a swing foot."""
        out = []
        for ft, w in zip((left, right), stance_weight):
            out.append(replace(ft, x=ft.x + c["dx"], y=ft.y + c["dy"],
                               pitch=ft.pitch + w * c["dpitch"], roll=ft.roll + w * c["droll"]))
        return out[0], out[1]
