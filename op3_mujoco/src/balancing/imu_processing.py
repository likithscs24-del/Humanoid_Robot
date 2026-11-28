"""IMU processing for the torso site.

The menagerie model has no sensors, so build_model() adds gyro / accelerometer /
framequat on the `torso` site. This module turns them into filtered roll, pitch,
yaw and angular rates. Two orientation sources are available:
  * 'quat'          ground-truth orientation from the framequat sensor (sim only)
  * 'complementary' gyro + accelerometer fusion, which is what the real OP3 must use
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


def quat_to_euler(q):
    """wxyz quaternion -> (roll, pitch, yaw), ZYX convention."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


@dataclass
class ImuState:
    rpy: np.ndarray
    gyro: np.ndarray
    acc: np.ndarray
    gravity_body: np.ndarray  # unit gravity vector in the torso frame (useful as an RL observation)


class ImuProcessor:
    def __init__(self, model, mode: str = "quat", gyro_lpf_hz: float = 30.0,
                 comp_alpha: float = 0.98, gyro_noise: float = 0.0, acc_noise: float = 0.0,
                 rng: np.random.Generator | None = None):
        self.mode = mode
        self.gyro_lpf_hz = gyro_lpf_hz
        self.alpha = comp_alpha
        self.gyro_noise, self.acc_noise = gyro_noise, acc_noise
        self.rng = rng or np.random.default_rng()
        self._adr = {}
        for name in ("imu_gyro", "imu_acc", "imu_quat"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                raise RuntimeError(f"sensor {name} missing: load the model with build_model()")
            self._adr[name] = (model.sensor_adr[sid], model.sensor_dim[sid])
        self.reset()

    def reset(self):
        self._gyro_f = None
        self._rp = None
        self._yaw = 0.0

    def _read(self, data, name):
        a, n = self._adr[name]
        return data.sensordata[a:a + n].copy()

    def update(self, data, dt: float) -> ImuState:
        gyro = self._read(data, "imu_gyro")
        acc = self._read(data, "imu_acc")
        if self.gyro_noise:
            gyro += self.rng.normal(0, self.gyro_noise, 3)
        if self.acc_noise:
            acc += self.rng.normal(0, self.acc_noise, 3)

        # first-order low-pass on the gyro
        if self._gyro_f is None:
            self._gyro_f = gyro
        else:
            a = dt / (dt + 1.0 / (2 * np.pi * self.gyro_lpf_hz))
            self._gyro_f = self._gyro_f + a * (gyro - self._gyro_f)

        true_rpy = quat_to_euler(self._read(data, "imu_quat"))
        if self.mode == "quat":
            rpy = true_rpy
        else:
            # accelerometer tilt (valid when not accelerating much)
            ax, ay, az = acc
            acc_roll = np.arctan2(ay, az)
            acc_pitch = np.arctan2(-ax, np.hypot(ay, az))
            if self._rp is None:
                self._rp = np.array([acc_roll, acc_pitch])
            pred = self._rp + gyro[:2] * dt
            self._rp = self.alpha * pred + (1 - self.alpha) * np.array([acc_roll, acc_pitch])
            self._yaw += gyro[2] * dt
            rpy = np.array([self._rp[0], self._rp[1], self._yaw])

        r, p = rpy[0], rpy[1]
        g_body = np.array([-np.sin(p), np.sin(r) * np.cos(p), np.cos(r) * np.cos(p)])
        return ImuState(rpy=rpy, gyro=self._gyro_f.copy(), acc=acc, gravity_body=-g_body)
