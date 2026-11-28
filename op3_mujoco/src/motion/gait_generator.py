"""Parametric biped gait, similar in spirit to the ROBOTIS OP3 online walking module.

One gait period T contains two steps. Within each half period:
  [double support | single support (one foot swings) | double support]
with the double-support share set by `dsp_ratio`. The torso sways laterally over the
stance foot (implemented by shifting both feet in the torso frame), the swing foot lifts
with a half-sine profile, and stance feet slide backward linearly so the torso advances.
All outputs are FootTarget objects relative to each hip, gravity-aligned.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .leg_control import FootTarget


@dataclass
class GaitParams:
    period: float = 0.6         # s, two steps (tuned in sim, see README)
    dsp_ratio: float = 0.25     # share of each half-period spent in double support
    step_x: float = 0.03        # m per step, forward
    step_y: float = 0.0         # m per step, lateral
    step_yaw: float = 0.0       # rad per step
    foot_height: float = 0.02   # m swing clearance
    sway_y: float = 0.015       # m lateral body sway amplitude
    sway_phase: float = 0.0     # phase lead of sway (fraction of period)
    hip_height: float = 0.20    # m
    stance_width: float = 0.0   # extra lateral foot spread (m)
    ramp_time: float = 1.0      # s to fade step / sway amplitude in and out


def _smooth(s):
    """0->1 with zero velocity at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s)


class GaitGenerator:
    def __init__(self, params: GaitParams | None = None):
        self.p = params or GaitParams()
        self.t = 0.0
        self.active = False
        self.gain = 0.0  # ramp 0..1

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def reset(self):
        self.t, self.gain, self.active = 0.0, 0.0, False

    @property
    def phase(self):
        return (self.t / self.p.period) % 1.0

    def _swing_profile(self, local):
        """local in [0,1) within a half period -> (swing progress s in [0,1], in_swing)."""
        d = self.p.dsp_ratio / 2
        if local < d:
            return 0.0, False
        if local > 1 - d:
            return 1.0, False
        return (local - d) / (1 - 2 * d), True

    def step(self, dt: float):
        p = self.p
        target_gain = 1.0 if self.active else 0.0
        rate = dt / max(p.ramp_time, 1e-6)
        self.gain = float(np.clip(self.gain + np.clip(target_gain - self.gain, -rate, rate), 0, 1))
        if self.gain > 0.0:
            self.t += dt
        else:
            self.t = 0.0
        return self.targets()

    def targets(self):
        """Returns (left FootTarget, right FootTarget, info dict)."""
        p, g = self.p, self.gain
        ph = self.phase
        first_half = ph < 0.5          # left foot swings in the first half, right in the second
        local = (ph % 0.5) * 2.0
        s, in_swing = self._swing_profile(local)

        # lateral sway: torso over right foot during the first half => feet shift +y
        sway = g * p.sway_y * np.sin(2 * np.pi * (ph + p.sway_phase))

        feet = {}
        for side in ("left", "right"):
            swinging = (side == "left") == first_half
            sgn = 1.0 if side == "left" else -1.0
            prog = _smooth(s)
            if swinging:
                x = g * p.step_x * (prog - 0.5)
                y_step = g * p.step_y * (prog - 0.5)
                yaw = g * p.step_yaw * (prog - 0.5)
                lift = g * p.foot_height * np.sin(np.pi * s) if in_swing else 0.0
            else:
                # stance: slides front -> back while the other foot swings; it holds still in
                # double support so neither foot slips while both are loaded
                x = g * p.step_x * (0.5 - prog)
                y_step = g * p.step_y * (0.5 - prog)
                yaw = g * p.step_yaw * (0.5 - prog)
                lift = 0.0
            feet[side] = FootTarget(x=x, y=sway + y_step + sgn * p.stance_width,
                                    z=-p.hip_height + lift, yaw=yaw)
            feet[side + "_swing"] = swinging and in_swing
        info = dict(phase=ph, sway=sway, left_swing=feet["left_swing"],
                    right_swing=feet["right_swing"], gain=g)
        return feet["left"], feet["right"], info
