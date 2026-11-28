"""Model loading and low-level joint control for the ROBOTIS OP3.

Facts taken from the model metadata dump:
  * 1 free joint (base) + 20 hinge joints, nq=27, nv=26, nu=20
  * every actuator is a position servo (kp=21.1, force +-5 Nm, ctrl +-pi)
  * hinge joints have limited=False -> limits are enforced here in software
  * the model ships with no sensors and no keyframes -> sensors are added at load time
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

HEAD_JOINTS = ["head_pan", "head_tilt"]
ARM_JOINTS = ["l_sho_pitch", "l_sho_roll", "l_el", "r_sho_pitch", "r_sho_roll", "r_el"]
LEFT_LEG = ["l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ank_pitch", "l_ank_roll"]
RIGHT_LEG = ["r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll"]
LEG_JOINTS = LEFT_LEG + RIGHT_LEG


def load_config(name: str) -> dict:
    path = os.path.join(PROJECT_ROOT, "config", f"{name}.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(sim_cfg: dict | None = None) -> mujoco.MjModel:
    """Load scene.xml and add the IMU / foot sensors the menagerie model lacks."""
    sim_cfg = sim_cfg or load_config("simulation")
    spec = mujoco.MjSpec.from_file(os.path.join(PROJECT_ROOT, sim_cfg["model_path"]))

    phys = sim_cfg.get("physics", {})
    spec.option.timestep = phys.get("timestep", 0.002)
    integ = phys.get("integrator", "euler").lower()
    spec.option.integrator = {
        "euler": mujoco.mjtIntegrator.mjINT_EULER,
        "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
        "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    }[integ]

    s = sim_cfg.get("add_sensors", {})
    site = s.get("imu_site", "torso")
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    if s.get("gyro", True):
        spec.add_sensor(name="imu_gyro", type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname=site)
    if s.get("accelerometer", True):
        spec.add_sensor(name="imu_acc", type=S.mjSENS_ACCELEROMETER, objtype=O.mjOBJ_SITE, objname=site)
    if s.get("framequat", True):
        spec.add_sensor(name="imu_quat", type=S.mjSENS_FRAMEQUAT, objtype=O.mjOBJ_SITE, objname=site)
    if s.get("foot_touch", True):
        for side, sign in (("l", 1), ("r", -1)):
            body = spec.body(f"{side}_ank_roll_link")
            # touch site slightly larger than the foot box so it captures sole contacts
            body.add_site(name=f"{side}_foot_site", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[0.066, 0.041, 0.008], pos=[0.024, sign * 0.0125, -0.0265],
                          group=5)
            spec.add_sensor(name=f"{side}_foot_touch", type=S.mjSENS_TOUCH,
                            objtype=O.mjOBJ_SITE, objname=f"{side}_foot_site")
    return spec.compile()


@dataclass
class JointMap:
    """Name -> index lookup built from the compiled model (no hard-coded indices)."""
    model: mujoco.MjModel
    qpos: dict = field(default_factory=dict)
    dof: dict = field(default_factory=dict)
    act: dict = field(default_factory=dict)

    def __post_init__(self):
        m = self.model
        for j in HEAD_JOINTS + ARM_JOINTS + LEG_JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            self.qpos[j] = int(m.jnt_qposadr[jid])
            self.dof[j] = int(m.jnt_dofadr[jid])
            self.act[j] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{j}_act")
        self.leg_qpos = np.array([self.qpos[j] for j in LEG_JOINTS])
        self.leg_dof = np.array([self.dof[j] for j in LEG_JOINTS])
        self.leg_act = np.array([self.act[j] for j in LEG_JOINTS])


class JointController:
    """Writes position targets to the servos with limit clamping and rate limiting.

    Head and arm joints are not controlled: they are held at `fixed_posture`.
    """

    def __init__(self, model, robot_cfg: dict | None = None, max_rate: float = 8.0):
        self.model = model
        self.cfg = robot_cfg or load_config("robot")
        self.map = JointMap(model)
        self.max_rate = max_rate  # rad/s, OP3 XM430 no-load speed is ~ 4.8 rad/s at 12 V
        lim = self.cfg["joint_limits"]
        self.lower = np.array([lim[j][0] for j in LEG_JOINTS])
        self.upper = np.array([lim[j][1] for j in LEG_JOINTS])
        self.fixed = self.cfg["fixed_posture"]
        self._last = None

    def hold_fixed_posture(self, data):
        for j, v in self.fixed.items():
            data.ctrl[self.map.act[j]] = v

    def set_leg_targets(self, data, q: np.ndarray, dt: float | None = None):
        q = np.clip(np.asarray(q, dtype=float), self.lower, self.upper)
        if dt is not None and self._last is not None:
            step = self.max_rate * dt
            q = np.clip(q, self._last - step, self._last + step)
        self._last = q.copy()
        data.ctrl[self.map.leg_act] = q
        self.hold_fixed_posture(data)
        return q

    def reset(self):
        self._last = None

    # --- state readout -------------------------------------------------
    def leg_positions(self, data):
        return data.qpos[self.map.leg_qpos].copy()

    def leg_velocities(self, data):
        return data.qvel[self.map.leg_dof].copy()

    def leg_torques(self, data):
        return data.actuator_force[self.map.leg_act].copy()

    def limit_violation(self, data):
        q = self.leg_positions(data)
        return np.sum(np.maximum(0, self.lower - q) + np.maximum(0, q - self.upper))
