"""Gymnasium environment for OP3 lower-body locomotion.

Action: 12 leg joint values in [-1, 1].
  residual mode -> added (x action_scale) to the gait generator + balance targets, so the
                   policy starts from a walking baseline and learns corrections
  absolute mode -> joint targets = stand pose + action x action_scale
Head and arm servos are held at the fixed posture; they are not part of the action space.
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..motion.gait_generator import GaitParams
from ..motion.joint_control import build_model, load_config
from ..motion.motion_controller import MotionController, Mode
from .observations import OBS_DIM, build_observation
from .rewards import RewardFunction
from .termination import is_terminated


class OP3Env(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, train_cfg: dict | None = None, render_mode=None):
        super().__init__()
        self.cfg = train_cfg or load_config("training")
        e = self.cfg["env"]
        self.task = e["task"]
        self.action_mode = e["action_mode"]
        self.action_scale = e["action_scale"]
        self.command = np.array(e["target_velocity"], dtype=float)
        self.init_noise = e["init_noise"]
        self.push = e.get("push", {"enabled": False})

        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.mc = MotionController(self.model, gait=GaitParams())
        self.mc.fall.fall_tilt = 10.0  # termination handles falls during training
        self.q_stand = self.mc.legs.solve(*self.mc.legs.stand_targets())
        self.reward_fn = RewardFunction(self.cfg["rewards"], target_height=0.255)
        self.max_steps = int(e["episode_seconds"] / self.mc.control_dt)

        self.action_space = spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.render_mode = render_mode
        self._renderer = None
        self._viewer = None

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.mc.reset(self.data)
        if self.init_noise:
            # perturb the settled joint angles; servos pull them back toward the targets
            self.data.qpos[self.mc.jc.map.leg_qpos] += self.np_random.normal(0, self.init_noise, 12)
            mujoco.mj_forward(self.model, self.data)
        if self.task == "walk" and self.action_mode == "residual":
            self.mc.walk()
        self.steps = 0
        self.last_action = np.zeros(12)
        self.imu_state = self.mc.imu.update(self.data, self.mc.control_dt)
        return self._obs(), {}

    def _obs(self):
        return build_observation(self.data, self.imu_state, self.mc.jc, self.q_stand,
                                 self.last_action, self.mc.gait.phase, self.command)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        if self.push.get("enabled") and self.steps > 0 and \
                self.steps % int(self.push["interval_s"] / self.mc.control_dt) == 0:
            ang = self.np_random.uniform(0, 2 * np.pi)
            self.data.xfrc_applied[1, :2] = self.push["force_n"] * np.array([np.cos(ang), np.sin(ang)])
        elif self.steps % 10 == 0:
            self.data.xfrc_applied[1, :3] = 0

        if self.action_mode == "residual":
            self.mc.step(self.data, residual=action * self.action_scale)
        else:
            q = self.q_stand + action * self.action_scale
            self.mc.jc.set_leg_targets(self.data, q, self.mc.control_dt)
            self.mc.gait.t += self.mc.control_dt
            for _ in range(self.mc.n_sub):
                mujoco.mj_step(self.model, self.data)
        self.imu_state = self.mc._last_info["imu"] if self.action_mode == "residual" \
            else self.mc.imu.update(self.data, self.mc.control_dt)

        reward, terms = self.reward_fn(self.data, self.imu_state, self.mc.jc, self.mc.com,
                                       action, self.last_action, self.command, self.task)
        self.last_action = action
        self.steps += 1
        terminated, why = is_terminated(self.data, self.imu_state, self.cfg["termination"])
        truncated = self.steps >= self.max_steps
        info = {"reward_terms": terms, "x": float(self.data.qpos[0])}
        if terminated:
            info["termination"] = why
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._renderer.update_scene(self.data, camera=-1)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
        if self._renderer is not None:
            self._renderer.close()
