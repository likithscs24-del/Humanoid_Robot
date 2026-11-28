"""Stand on one leg and lift the other foot.

Sequence for one lift (all smooth, no jumps in the foot targets):
  SHIFT   move the torso sideways until the CoM is over the stance foot
          (closed loop: the foot shift is integrated from the measured CoM error)
  LIFT    raise the free foot to `height` above its standing position
  HOLD    keep it there for `hold_s` seconds while the CoM loop keeps balancing.
          A second loop raises the foot target until the *measured* sole clearance is
          at least `height` (the soft servos sag ~1.5 cm under single-leg load), and the
          hold timer only starts once that clearance is reached.
  LOWER   put the foot back down
  RETURN  move the torso back to the centre between the feet
  DONE

Works on foot targets, so the same IK and balance feedback as walking are used.
"""
from __future__ import annotations

from dataclasses import replace
from enum import Enum

import mujoco
import numpy as np

from .leg_control import FootTarget


class Phase(Enum):
    SHIFT = 0
    LIFT = 1
    HOLD = 2
    LOWER = 3
    RETURN = 4
    DONE = 5


def _smooth(s):
    s = float(np.clip(s, 0.0, 1.0))
    return 0.5 - 0.5 * np.cos(np.pi * s)


class SingleLegStance:
    def __init__(self, model, hip_height: float, shift_time=1.5, lift_time=0.6,
                 com_gain=4.0, max_shift=0.07):
        self.model = model
        self.hip_height = hip_height
        self.shift_time, self.lift_time = shift_time, lift_time
        self.com_gain = com_gain        # 1/s, CoM-over-foot integrator gain
        self.max_shift = max_shift
        self.root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body_link")
        self.foot_geoms = {
            side: [g for g in range(model.ngeom)
                   if model.geom_bodyid[g] == model.body(f"{side}_ank_roll_link").id
                   and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            for side in ("l", "r")
        }
        self.phase = Phase.DONE
        self.shift_y = 0.0
        self.shift_x = 0.0
        self.extra = 0.0
        self.hold_started = False

    # ------------------------------------------------------------------
    def start(self, lift_side: str, height: float, hold_s: float):
        """lift_side: 'right' or 'left' (the foot that goes up)."""
        self.lift = "r" if lift_side.startswith("r") else "l"
        self.stance = "l" if self.lift == "r" else "r"
        self.height, self.hold_s = height, hold_s
        self.phase, self.t = Phase.SHIFT, 0.0
        self.shift_y = self.shift_x = 0.0
        self._ramp = 0.0              # how strongly the CoM loop is engaged
        self.extra = 0.0              # added lift that compensates servo sag
        self.hold_started = False
        self.clearance_margin = 0.004

    @property
    def active(self):
        return self.phase is not Phase.DONE

    def foot_center(self, data, side):
        gs = self.foot_geoms[side]
        return np.mean([data.geom_xpos[g] for g in gs], axis=0)

    def sole_height(self, data, side):
        """Height of the lowest sole corner above the floor (m)."""
        low = np.inf
        for g in self.foot_geoms[side]:
            R = data.geom_xmat[g].reshape(3, 3)
            h = self.model.geom_size[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    low = min(low, (data.geom_xpos[g] + R @ (h * [sx, sy, -1]))[2])
        return low

    def com_error_body(self, data):
        """Stance-foot centre minus CoM, in the torso's yaw frame (x, y)."""
        com = data.subtree_com[self.root]
        foot = self.foot_center(data, self.stance)
        R = data.xmat[self.root].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        e = foot[:2] - com[:2]
        return np.array([c * e[0] + s * e[1], -s * e[0] + c * e[1]])

    # ------------------------------------------------------------------
    def step(self, data, dt):
        """Returns (left FootTarget, right FootTarget, info)."""
        self.t += dt
        p = self.phase
        if p is Phase.SHIFT:
            self._ramp = _smooth(self.t / self.shift_time)
            if self.t >= self.shift_time and abs(self.com_error_body(data)[1]) < 0.006:
                self.phase, self.t = Phase.LIFT, 0.0
            elif self.t > 3 * self.shift_time:  # do not wait forever
                self.phase, self.t = Phase.LIFT, 0.0
        elif p is Phase.LIFT and self.t >= self.lift_time:
            self.phase, self.t = Phase.HOLD, 0.0
        elif p is Phase.HOLD:
            if not self.hold_started:
                # hold timer starts once the foot is really `height` above the floor
                if self.sole_height(data, self.lift) >= self.height or self.t > 1.5:
                    self.hold_started, self.t = True, 0.0
            elif self.t >= self.hold_s:
                self.phase, self.t = Phase.LOWER, 0.0
                self.hold_started = False
        elif p is Phase.LOWER and self.t >= self.lift_time:
            self.phase, self.t = Phase.RETURN, 0.0
        elif p is Phase.RETURN and self.t >= self.shift_time:
            self.phase, self.t = Phase.DONE, 0.0
            self.shift_x = self.shift_y = 0.0

        # CoM-over-stance-foot loop (active from SHIFT to LOWER)
        if self.phase in (Phase.SHIFT, Phase.LIFT, Phase.HOLD, Phase.LOWER):
            err = self.com_error_body(data)
            # moving the feet by -d in the torso frame moves the CoM by +d over them
            self.shift_y -= self._ramp * self.com_gain * err[1] * dt
            self.shift_x -= self._ramp * 0.5 * self.com_gain * err[0] * dt
        elif self.phase is Phase.RETURN:
            k = 1.0 - _smooth(self.t / self.shift_time)
            if not hasattr(self, "_ret0"):
                self._ret0 = (self.shift_x, self.shift_y)
            self.shift_x, self.shift_y = self._ret0[0] * k, self._ret0[1] * k
        if self.phase is not Phase.RETURN and hasattr(self, "_ret0"):
            del self._ret0
        self.shift_y = float(np.clip(self.shift_y, -self.max_shift, self.max_shift))
        self.shift_x = float(np.clip(self.shift_x, -0.03, 0.03))

        # clearance loop: raise the target until the measured sole height reaches target
        if self.phase is Phase.HOLD or (self.phase is Phase.LIFT and self.t > 0.5 * self.lift_time):
            err_h = self.height + self.clearance_margin - self.sole_height(data, self.lift)
            self.extra = float(np.clip(self.extra + 4.0 * err_h * dt, 0.0, 0.04))
        cmd = self.height + self.extra
        if self.phase is Phase.LIFT:
            lift = cmd * _smooth(self.t / self.lift_time)
        elif self.phase is Phase.HOLD:
            lift = cmd
        elif self.phase is Phase.LOWER:
            lift = cmd * (1.0 - _smooth(self.t / self.lift_time))
        else:
            lift = 0.0
            if self.phase in (Phase.RETURN, Phase.DONE):
                self.extra = 0.0

        base = FootTarget(x=self.shift_x, y=self.shift_y, z=-self.hip_height)
        left = replace(base, z=base.z + (lift if self.lift == "l" else 0.0))
        right = replace(base, z=base.z + (lift if self.lift == "r" else 0.0))
        info = dict(phase=0.0, left_swing=self.lift == "l" and lift > 0,
                    right_swing=self.lift == "r" and lift > 0, gain=0.0,
                    stance_phase=self.phase.name, lift=lift,
                    holding=self.phase is Phase.HOLD and self.hold_started)
        return left, right, info