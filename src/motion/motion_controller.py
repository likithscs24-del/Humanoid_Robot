"""Top-level lower-body controller: gait -> balance -> IK -> servos.

Head and arms are intentionally not controlled; JointController holds them at the fixed
posture from config/robot.yaml.
"""
from __future__ import annotations

from enum import Enum

import mujoco
import numpy as np

from ..balancing.balance_controller import BalanceController, BalanceGains
from ..balancing.center_of_mass import CenterOfMass
from ..balancing.fall_detection import FallDetector, FallState
from ..balancing.imu_processing import ImuProcessor
from ..balancing.zmp_calculator import ZMPCalculator
from .gait_generator import GaitGenerator, GaitParams
from .joint_control import JointController, load_config
from .leg_control import LegController
from .single_leg_stance import SingleLegStance


class Mode(Enum):
    STAND = 0
    WALK = 1
    FALLEN = 2
    SINGLE_LEG = 3


def reset_to_stand(model, data, jc: JointController, legs: LegController, q_legs=None, settle_s=0.5):
    """Place the robot in the standing pose with soles on the floor, then let it settle."""
    mujoco.mj_resetData(model, data)
    if q_legs is None:
        q_legs = legs.solve(*legs.stand_targets())
    data.qpos[jc.map.leg_qpos] = q_legs
    for j, v in jc.fixed.items():
        data.qpos[jc.map.qpos[j]] = v
    # torso lean
    beta = legs.torso_pitch
    data.qpos[3:7] = [np.cos(beta / 2), 0, np.sin(beta / 2), 0]
    data.qpos[2] = 0.3
    mujoco.mj_kinematics(model, data)
    # drop the base so the lowest sole corner is 1 mm above the floor
    lowest = np.inf
    for side in ("l", "r"):
        gid_list = [g for g in range(model.ngeom)
                    if model.geom_bodyid[g] == model.body(f"{side}_ank_roll_link").id
                    and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        for g in gid_list:
            R = data.geom_xmat[g].reshape(3, 3)
            h = model.geom_size[g]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    corner = data.geom_xpos[g] + R @ (h * np.array([sx, sy, -1]))
                    lowest = min(lowest, corner[2])
    data.qpos[2] -= lowest - 0.001
    data.ctrl[jc.map.leg_act] = q_legs
    jc.hold_fixed_posture(data)
    jc.reset()
    mujoco.mj_forward(model, data)
    for _ in range(int(settle_s / model.opt.timestep)):
        mujoco.mj_step(model, data)


class MotionController:
    def __init__(self, model, robot_cfg=None, sim_cfg=None, gait: GaitParams | None = None,
                 gains: BalanceGains | None = None, imu_mode="quat"):
        self.model = model
        self.robot_cfg = robot_cfg or load_config("robot")
        self.sim_cfg = sim_cfg or load_config("simulation")
        self.control_dt = self.sim_cfg["control"]["control_dt"]
        self.n_sub = max(1, int(round(self.control_dt / model.opt.timestep)))
        self.jc = JointController(model, self.robot_cfg)
        self.legs = LegController(self.robot_cfg)
        gp = gait or GaitParams(hip_height=self.legs.hip_height)
        self.gait = GaitGenerator(gp)
        self.imu = ImuProcessor(model, mode=imu_mode)
        self.com = CenterOfMass(model)
        self.zmp = ZMPCalculator(self.com)
        # attitude reference is re-calibrated after every reset (see reset())
        self.balance = BalanceController(gains, pitch_ref=self.legs.torso_pitch)
        self.fall = FallDetector()
        self.single = SingleLegStance(model, hip_height=self.legs.hip_height)
        self.mode = Mode.STAND
        self.log = []
        self.last_q = None
        self.heading_kp = 0.25      # rad of step yaw per rad of heading error
        self.heading_ref = None
        self._yaw_cmd = 0.0

    # ------------------------------------------------------------------
    def reset(self, data):
        reset_to_stand(self.model, data, self.jc, self.legs)
        self.gait.reset()
        self.imu.reset()
        self.zmp.reset()
        self.balance.reset()
        self.balance.calibrate(self.imu.update(data, self.control_dt))
        self.imu.reset()
        self.fall.reset()
        self.mode = Mode.STAND
        self.log.clear()

    def walk(self, step_x=None, step_y=None, step_yaw=None):
        p = self.gait.p
        if step_x is not None: p.step_x = step_x
        if step_y is not None: p.step_y = step_y
        if step_yaw is not None: p.step_yaw = step_yaw
        self._yaw_cmd = p.step_yaw
        self.heading_ref = None
        self.gait.start()
        self.mode = Mode.WALK

    def stand(self):
        self.gait.stop()
        self.mode = Mode.STAND

    def lift_leg(self, side: str, height: float = 0.03, hold_s: float = 5.0):
        """Stand on one leg and lift `side` ('left'/'right') by `height` m for `hold_s` s."""
        self.gait.reset()
        self.single.start(side, height, hold_s)
        self.mode = Mode.SINGLE_LEG

    # ------------------------------------------------------------------
    def compute_targets(self, data, residual=None):
        """One control tick: returns the 12 leg joint targets (before clamping)."""
        dt = self.control_dt
        imu = self.imu.update(data, dt)
        torso_h = data.qpos[2]
        if self.fall.update(imu, torso_h) is FallState.FALLEN:
            self.mode = Mode.FALLEN
        # heading hold: when no turn is commanded, steer step yaw to keep the start heading
        if self.mode is Mode.WALK and self._yaw_cmd == 0.0 and self.heading_kp:
            if self.heading_ref is None:
                self.heading_ref = imu.rpy[2]
            err = np.arctan2(np.sin(imu.rpy[2] - self.heading_ref), np.cos(imu.rpy[2] - self.heading_ref))
            self.gait.p.step_yaw = float(np.clip(-self.heading_kp * err, -0.1, 0.1))
        if self.mode is Mode.SINGLE_LEG:
            left, right, info = self.single.step(data, dt)
            if not self.single.active:
                self.mode = Mode.STAND
        else:
            left, right, info = self.gait.step(dt)
        corr = self.balance.compute(imu, dt)
        w = (0.3 if info["left_swing"] else 1.0, 0.3 if info["right_swing"] else 1.0)
        left, right = self.balance.apply(corr, left, right, w)
        q = self.legs.solve(left, right)
        if residual is not None:
            q = q + residual
        self._last_info = dict(info, imu=imu, corr=corr)
        return q

    def step(self, data, residual=None, record=False):
        """Run one control tick plus n_sub physics substeps."""
        if self.mode is Mode.FALLEN:
            q = self.last_q if self.last_q is not None else self.jc.leg_positions(data)
        else:
            q = self.compute_targets(data, residual)
        self.last_q = self.jc.set_leg_targets(data, q, self.control_dt)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, data)
        if record:
            imu = self._last_info["imu"]
            zmp, _, fz = self.zmp.measured(data)
            self.log.append(dict(t=data.time, x=data.qpos[0], y=data.qpos[1], z=data.qpos[2],
                                 roll=imu.rpy[0], pitch=imu.rpy[1], yaw=imu.rpy[2],
                                 com=self.com.position(data), zmp=zmp, fz=fz,
                                 margin=self.com.stability_margin(data),
                                 phase=self._last_info["phase"], mode=self.mode.name))
        return self.mode