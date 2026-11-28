"""Zero Moment Point.

Two estimates:
  * measured ZMP: centre of pressure of the floor contact forces (what F/T or FSR sensors give)
  * model ZMP:    linear inverted pendulum  p = c_xy - (z_c / g) * c_xy_ddot
"""
from __future__ import annotations

import numpy as np

from .center_of_mass import CenterOfMass

G = 9.81


class ZMPCalculator:
    def __init__(self, com: CenterOfMass, acc_lpf_hz: float = 10.0):
        self.com = com
        self.acc_lpf_hz = acc_lpf_hz
        self.reset()

    def reset(self):
        self._prev_v = None
        self._acc = np.zeros(2)

    def measured(self, data):
        """Returns (zmp_xy or None, per-foot CoP dict, total normal force)."""
        cts = self.com.foot_contacts(data)
        num, tot, per_foot = np.zeros(2), 0.0, {}
        for side, lst in cts.items():
            f = sum(fz for _, fz in lst)
            if f > 1e-3:
                per_foot[side] = sum(p[:2] * fz for p, fz in lst) / f
            num += sum((p[:2] * fz for p, fz in lst), np.zeros(2))
            tot += f
        return (num / tot if tot > 1e-3 else None), per_foot, tot

    def lipm(self, data, dt: float):
        c = self.com.position(data)
        v = self.com.velocity(data)[:2]
        if self._prev_v is not None:
            raw = (v - self._prev_v) / dt
            a = dt / (dt + 1.0 / (2 * np.pi * self.acc_lpf_hz))
            self._acc += a * (raw - self._acc)
        self._prev_v = v
        return c[:2] - (c[2] / G) * self._acc

    @staticmethod
    def capture_point(com_xy, com_vel_xy, com_height):
        """Instantaneous capture point; stepping here brings the LIPM to rest."""
        return com_xy + com_vel_xy * np.sqrt(com_height / G)
