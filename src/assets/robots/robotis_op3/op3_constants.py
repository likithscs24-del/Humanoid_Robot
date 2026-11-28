"""ROBOTIS OP3 constants for mjlab.

Layout follows unitree_rl_mjlab (src/assets/robots/unitree_*/..._constants.py).

The menagerie op3.xml needs a few fixes before it can be used for RL; they are applied
in get_spec() so the menagerie files stay untouched:
  * its 20 <position> actuators are removed: mjlab builds its own from OP3_ARTICULATION
  * joints have no limits (limited=False): ranges are added from the OP3 hardware ranges
  * no sensors: an IMU (gyro, velocimeter, accelerometer) on the `torso` site and a
    subtree angular momentum sensor on `body_link` are added
  * collision geoms are unnamed: they are named <body>_collision<i> and the four sole
    boxes l_foot1/2_collision, r_foot1/2_collision
  * foot sites l_foot / r_foot are added under the soles, plus l_foot_ray / r_foot_ray
    2 cm above them as origins for the terrain-height sensor

Only the 12 leg joints are driven by the policy. Head and arm servos stay in the
articulation so they hold the default (arms-down) posture, but receive no actions.
"""

from copy import deepcopy
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from src import PROJECT_ROOT

##
# MJCF and assets.
##

OP3_XML: Path = PROJECT_ROOT / "mujoco_menagerie" / "robotis_op3" / "op3.xml"
FOOT_RAY_OFFSET = 0.02  # m, ray sites sit this far above the sole

OP3_LEG_JOINTS = (
  "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ank_pitch", "l_ank_roll",
  "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ank_pitch", "r_ank_roll",
)
# Head and arms: actuated so they hold their pose, but never in the action space.
OP3_POSTURE_JOINTS = (
  "head_pan", "head_tilt",
  "l_sho_pitch", "l_sho_roll", "l_el", "r_sho_pitch", "r_sho_roll", "r_el",
)

# Hardware-like joint ranges (rad). Same values as config/robot.yaml.
JOINT_RANGES = {
  "l_hip_yaw": (-0.8, 0.8), "r_hip_yaw": (-0.8, 0.8),
  "l_hip_roll": (-0.6, 0.6), "r_hip_roll": (-0.6, 0.6),
  "l_hip_pitch": (-1.8, 1.0), "r_hip_pitch": (-1.0, 1.8),
  "l_knee": (-0.1, 2.4), "r_knee": (-2.4, 0.1),
  "l_ank_pitch": (-1.4, 1.4), "r_ank_pitch": (-1.4, 1.4),
  "l_ank_roll": (-0.6, 0.6), "r_ank_roll": (-0.6, 0.6),
  # Not controlled, but given ranges so limit terms stay finite.
  "head_pan": (-1.5, 1.5), "head_tilt": (-1.0, 1.0),
  "l_sho_pitch": (-3.1, 3.1), "r_sho_pitch": (-3.1, 3.1),
  "l_sho_roll": (-1.6, 1.6), "r_sho_roll": (-1.6, 1.6),
  "l_el": (-2.5, 2.5), "r_el": (-2.5, 2.5),
}


def get_spec() -> mujoco.MjSpec:
  if not OP3_XML.exists():
    raise FileNotFoundError(
      f"{OP3_XML} not found. Clone mujoco_menagerie into the project root."
    )
  spec = mujoco.MjSpec.from_file(str(OP3_XML))

  # 1. Remove XML actuators; mjlab adds actuators from OP3_ARTICULATION.
  for act in list(spec.actuators):
    spec.delete(act)

  # 2. Joint ranges.
  for j in spec.joints:
    if j.name in JOINT_RANGES:
      j.range = JOINT_RANGES[j.name]
      j.limited = mujoco.mjtLimited.mjLIMITED_TRUE

  # 3. Name collision geoms and add foot sites.
  for body in spec.bodies:
    i = 0
    for g in body.geoms:
      cls = g.classname.name
      if cls == "foot":
        side = body.name[0]  # 'l' or 'r'
        i += 1
        g.name = f"{side}_foot{i}_collision"
      elif cls == "collision":
        i += 1
        g.name = f"{body.name}_collision{i}"
  for side, sign in (("l", 1.0), ("r", -1.0)):
    body = spec.body(f"{side}_ank_roll_link")
    body.add_site(name=f"{side}_foot", pos=[0.024, sign * 0.0125, -0.0305])
    # Ray origin for the terrain-height sensor: foot centre, FOOT_RAY_OFFSET above the sole
    # (a ray starting exactly at the sole could start inside the ground).
    body.add_site(name=f"{side}_foot_ray", pos=[0.024, sign * 0.0125, -0.0305 + FOOT_RAY_OFFSET])

  # 4. Sensors (names are prefixed with "robot/" by mjlab).
  S, O = mujoco.mjtSensor, mujoco.mjtObj
  spec.add_sensor(name="imu_ang_vel", type=S.mjSENS_GYRO, objtype=O.mjOBJ_SITE, objname="torso")
  spec.add_sensor(name="imu_lin_vel", type=S.mjSENS_VELOCIMETER, objtype=O.mjOBJ_SITE, objname="torso")
  spec.add_sensor(name="imu_lin_acc", type=S.mjSENS_ACCELEROMETER, objtype=O.mjOBJ_SITE, objname="torso")
  spec.add_sensor(name="root_angmom", type=S.mjSENS_SUBTREEANGMOM, objtype=O.mjOBJ_BODY, objname="body_link")
  return spec


##
# Actuator config.
##

# Dynamixel XM430 as modelled in op3.xml: <position kp=21.1 forcerange=+-5>,
# armature 0.045. Joint damping (1.084) and frictionloss (0.03) stay from the XML.
OP3_STIFFNESS = 21.1
OP3_DAMPING = 0.0
OP3_EFFORT_LIMIT = 5.0
OP3_ARMATURE = 0.045

OP3_LEG_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=OP3_LEG_JOINTS,
  stiffness=OP3_STIFFNESS,
  damping=OP3_DAMPING,
  effort_limit=OP3_EFFORT_LIMIT,
  armature=OP3_ARMATURE,
)
OP3_POSTURE_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=OP3_POSTURE_JOINTS,
  stiffness=OP3_STIFFNESS,
  damping=OP3_DAMPING,
  effort_limit=OP3_EFFORT_LIMIT,
  armature=OP3_ARMATURE,
)

##
# Keyframe config.
##

# Knees-bent standing pose from the analytic IK (hip-to-ankle height 0.20 m).
# The sole is 0.259 m below body_link, so spawn 3 mm above the floor.
HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.262),
  joint_pos={
    "l_hip_pitch": -0.431, "l_knee": 0.862, "l_ank_pitch": 0.431,
    "r_hip_pitch": 0.431, "r_knee": -0.862, "r_ank_pitch": -0.431,
    # Arms down, head level (held, not controlled).
    "l_sho_roll": 1.25, "r_sho_roll": -1.25,
    "l_el": -0.5, "r_el": 0.5,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FOOT_GEOMS = r"^(l|r)_foot[1-2]_collision$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision.*",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision.*": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (1.0,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(FOOT_GEOMS,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(1.0,),
)

##
# Final config.
##

OP3_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(OP3_LEG_ACTUATOR, OP3_POSTURE_ACTUATOR),
  soft_joint_pos_limit_factor=0.9,
)


def get_op3_robot_cfg() -> EntityCfg:
  """Get a fresh OP3 robot configuration instance."""
  return EntityCfg(
    init_state=deepcopy(HOME_KEYFRAME),
    collisions=(deepcopy(FULL_COLLISION),),
    spec_fn=get_spec,
    articulation=deepcopy(OP3_ARTICULATION),
  )


# Action scale: unitree_rl_mjlab uses 0.25 * effort / stiffness. With the OP3's soft
# servos that is only 0.059 rad, so the full effort/stiffness ratio is used instead
# (0.237 rad per unit action: the deflection at which a servo saturates).
OP3_ACTION_SCALE: dict[str, float] = {
  j: OP3_EFFORT_LIMIT / OP3_STIFFNESS for j in OP3_LEG_JOINTS
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_op3_robot_cfg())
  viewer.launch(robot.spec.compile())