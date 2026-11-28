from __future__ import annotations

import numpy as np


class PID:
    """PID with derivative-on-measurement option, filtered D term, clamped integral and output."""

    def __init__(self, kp=0.0, ki=0.0, kd=0.0, out_limit=np.inf, i_limit=np.inf,
                 d_lpf_hz: float | None = 20.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit, self.i_limit = out_limit, i_limit
        self.d_lpf_hz = d_lpf_hz
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev_err = None
        self.d = 0.0

    def __call__(self, error: float, dt: float, rate: float | None = None) -> float:
        """`rate`: measured derivative of the error (e.g. gyro); avoids differentiating noise."""
        self.i = float(np.clip(self.i + error * dt, -self.i_limit, self.i_limit))
        if rate is not None:
            d_raw = rate
        elif self.prev_err is None:
            d_raw = 0.0
        else:
            d_raw = (error - self.prev_err) / dt
        self.prev_err = error
        if self.d_lpf_hz:
            a = dt / (dt + 1.0 / (2 * np.pi * self.d_lpf_hz))
            self.d += a * (d_raw - self.d)
        else:
            self.d = d_raw
        u = self.kp * error + self.ki * self.i + self.kd * self.d
        return float(np.clip(u, -self.out_limit, self.out_limit))
