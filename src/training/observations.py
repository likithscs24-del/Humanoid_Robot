"""Observation vector for the leg policy (head and arms are excluded).

Layout (49 values):
  0:3    gravity direction in torso frame   (IMU)
  3:6    angular velocity, torso frame       (IMU gyro)
  6:9    linear velocity, torso frame        (privileged: sim only, drop for sim-to-real)
  9:21   leg joint positions minus stand pose (12)
  21:33  leg joint velocities (12)
  33:45  previous action (12)
  45:47  gait phase as sin, cos
  47:49  velocity command (vx, vy)
"""
from __future__ import annotations

import numpy as np

OBS_DIM = 49


def torso_linvel_body(data):
    R = data.xmat[1].reshape(3, 3)  # body_link world rotation
    return R.T @ data.qvel[0:3]


def build_observation(data, imu, jc, q_stand, last_action, phase, command, privileged=True):
    q = jc.leg_positions(data) - q_stand
    qd = jc.leg_velocities(data)
    v = torso_linvel_body(data) if privileged else np.zeros(3)
    obs = np.concatenate([
        imu.gravity_body, imu.gyro * 0.25, v * 2.0, q, qd * 0.05, last_action,
        [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], np.asarray(command) * 5.0,
    ]).astype(np.float32)
    return obs
