from __future__ import annotations

import numpy as np


def is_terminated(data, imu, cfg: dict) -> tuple[bool, str]:
    if data.qpos[2] < cfg.get("min_torso_height", 0.17):
        return True, "low_height"
    if np.hypot(imu.rpy[0], imu.rpy[1]) > cfg.get("max_tilt_rad", 0.8):
        return True, "tilt"
    if not np.all(np.isfinite(data.qpos)):
        return True, "nan"
    return False, ""
