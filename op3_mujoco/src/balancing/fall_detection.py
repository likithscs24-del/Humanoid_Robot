from __future__ import annotations

from enum import Enum

import numpy as np


class FallState(Enum):
    STABLE = 0
    WARNING = 1
    FALLEN = 2


class FallDetector:
    """Classifies the robot as stable / about to fall / fallen.

    Thresholds are in terms of torso tilt (rad), torso height (m, standing ~0.26 m) and
    tilt rate (rad/s). `direction` reports which way it is going: forward/backward/left/right.
    """

    def __init__(self, warn_tilt=0.35, fall_tilt=0.8, min_height=0.17, warn_rate=3.0,
                 debounce_steps=3):
        self.warn_tilt, self.fall_tilt = warn_tilt, fall_tilt
        self.min_height, self.warn_rate = min_height, warn_rate
        self.debounce = debounce_steps
        self.reset()

    def reset(self):
        self.state = FallState.STABLE
        self._count = 0
        self.direction = None

    def update(self, imu, torso_height: float) -> FallState:
        r, p = imu.rpy[0], imu.rpy[1]
        tilt = np.hypot(r, p)
        rate = np.hypot(imu.gyro[0], imu.gyro[1])
        if abs(p) >= abs(r):
            self.direction = "forward" if p > 0 else "backward"
        else:
            self.direction = "right" if r > 0 else "left"

        if tilt > self.fall_tilt or torso_height < self.min_height:
            self._count += 1
            if self._count >= self.debounce:
                self.state = FallState.FALLEN
        else:
            self._count = 0
            if self.state is not FallState.FALLEN:
                self.state = FallState.WARNING if (tilt > self.warn_tilt or rate > self.warn_rate) \
                    else FallState.STABLE
        return self.state
