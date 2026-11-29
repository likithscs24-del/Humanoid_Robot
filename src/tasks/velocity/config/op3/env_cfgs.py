"""ROBOTIS OP3 environment configurations: Flat, Incline, Rough and Push.

Every task has the same skills and the same observations:
  * walk / turn to a velocity command (forward, sideways, turning)
  * turn 90 degrees in place (heading commands)
  * lift one leg to a commanded height and balance on the other
  * recover from pushes
Only the ground (and for Push, the push strength) differs. Because the observations are
identical, a checkpoint from one task can be continued on another.
Head and arms are not controlled: their servos hold the arms-down pose.

Observation layout (actor 50 = 47 walking inputs + 3 lift-command inputs at the END),
so an older walking-only checkpoint (47 inputs) can be loaded with
`scripts/train.py <task> --init-from <model.pt>` (the new inputs start at 0).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef
from src.assets.robots import (
  FOOT_RAY_OFFSET,
  OP3_ACTION_SCALE,
  OP3_LEG_JOINTS,
  OP3_POSTURE_JOINTS,
  get_op3_robot_cfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

TORSO = "body_link"
FOOT_SITES = ("l_foot", "r_foot")
FOOT_RAY_SITES = ("l_foot_ray", "r_foot_ray")
FOOT_GEOMS = (r"^(l|r)_foot[1-2]_collision$",)


def robotis_op3_env_cfg(terrain: str = "flat", play: bool = False) -> ManagerBasedRlEnvCfg:
  """OP3 with all skills on `terrain` ("flat", "incline" or "rough")."""
  cfg = make_velocity_env_cfg(terrain)

  cfg.sim.contact_sensor_maxmatch = 64
  cfg.scene.entities = {"robot": get_op3_robot_cfg()}

  # ------------------------------------------------------------------ sensors
  for sensor in cfg.scene.sensors:
    if sensor.name == "foot_height_scan":
      sensor.frame = tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_RAY_SITES)
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree", pattern=r"^(l_ank_roll_link|r_ank_roll_link)$", entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=TORSO, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=TORSO, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, self_collision_cfg)

  # ------------------------------------------------------------------ actions
  # Policy drives the 12 leg servos only. Head and arm servos are in the
  # articulation but not in the action term, so they hold the default posture.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = OP3_LEG_JOINTS
  joint_pos_action.scale = OP3_ACTION_SCALE
  cfg.events["hold_posture"] = EventTermCfg(
    func=mdp.hold_default_posture,
    mode="reset",
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=OP3_POSTURE_JOINTS)},
  )

  # ------------------------------------------------------------------ commands
  cfg.viewer.body_name = TORSO
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.viz.z_offset = 0.35
  twist.rel_turn90_envs = 0.2               # 90 degree turns in place
  twist.heading_control_stiffness = 1.0
  twist.ranges.ang_vel_z = (-1.0, 1.0)      # a 90 degree turn then takes about 2 s
  cfg.commands["lift"] = mdp.LiftLegCommandCfg(
    resampling_time_range=(4.0, 8.0),
    rel_lift_envs=0.35,
    height_range=(0.035, 0.06),
  )

  # ------------------------------------------------------------------ observations
  cfg.observations["critic"].terms["foot_height"].params["offset"] = FOOT_RAY_OFFSET
  # Observe only the leg joints (head/arm joints are constant).
  for group in ("actor", "critic"):
    for term in ("joint_pos", "joint_vel"):
      cfg.observations[group].terms[term].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=OP3_LEG_JOINTS
      )
    # appended LAST, so older walking-only checkpoints can be warm-started
    cfg.observations[group].terms["lift_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "lift"},
      scale=(1.0, 1.0, 20.0),  # height 0.03 m -> 0.6, same order as the 0/1 flags
    )

  # ------------------------------------------------------------------ randomisation
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (TORSO,)
  cfg.events["reset_robot_joints"].params["asset_cfg"].joint_names = OP3_LEG_JOINTS

  # ------------------------------------------------------------------ rewards
  # Posture std per joint (rad): loose where the stride needs motion (hip pitch, knee),
  # tight for roll joints that keep lateral balance; looser still while a leg is lifted.
  legs = r"^(l|r)_(hip|knee|ank).*"
  pose = cfg.rewards["pose"]
  cfg.rewards["pose"] = RewardTermCfg(
    func=mdp.variable_posture_lift,
    weight=pose.weight,
    params={
      **pose.params,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(legs,)),
      "std_standing": {".*": 0.05},
      "std_walking": {
        r".*hip_pitch": 0.4, r".*knee": 0.4, r".*ank_pitch": 0.2,
        r".*hip_roll": 0.1, r".*hip_yaw": 0.1, r".*ank_roll": 0.08,
      },
      "std_running": {
        r".*hip_pitch": 0.5, r".*knee": 0.5, r".*ank_pitch": 0.25,
        r".*hip_roll": 0.15, r".*hip_yaw": 0.15, r".*ank_roll": 0.1,
      },
      "lift_command_name": "lift",
      "std_lift": {
        r".*hip_pitch": 0.5, r".*knee": 0.6, r".*ank_pitch": 0.4,
        r".*hip_roll": 0.3, r".*ank_roll": 0.3, r".*hip_yaw": 0.1,
      },
    },
  )
  ss = cfg.rewards["stand_still"]
  cfg.rewards["stand_still"] = RewardTermCfg(
    func=mdp.stand_still_no_lift, weight=ss.weight,
    params={**ss.params, "lift_command_name": "lift",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(legs,))},
  )
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = (TORSO,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TORSO,)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = FOOT_SITES
  cfg.rewards["foot_clearance"].params["offset"] = FOOT_RAY_OFFSET
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = FOOT_SITES
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 2.0},
  )
  lift_h = {"command_name": "lift", "sensor_name": "foot_height_scan", "offset": FOOT_RAY_OFFSET}
  cfg.rewards["lift_foot_height"] = RewardTermCfg(
    func=mdp.lift_foot_height, weight=2.0, params={**lift_h, "std": 0.01},
  )
  cfg.rewards["lift_stance_contact"] = RewardTermCfg(
    func=mdp.lift_stance_contact, weight=1.0,
    params={"command_name": "lift", "sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["lift_foot_overshoot"] = RewardTermCfg(
    func=mdp.lift_foot_overshoot, weight=-20.0, params={**lift_h, "margin": 0.03},
  )

  # ------------------------------------------------------------------ curriculum
  # Command ranges from the start (continuing from a walking policy). The terrain-level
  # curriculum (incline / rough) is kept from the base config.
  cfg.curriculum["command_vel"] = CurriculumTermCfg(
    func=mdp.commands_vel,
    params={
      "command_name": "twist",
      "velocity_stages": [
        {"step": 0, "lin_vel_x": (-0.15, 0.3), "lin_vel_y": (-0.1, 0.1), "ang_vel_z": (-1.0, 1.0)},
      ],
    },
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist.ranges.lin_vel_x = (-0.1, 0.2)
    twist.ranges.lin_vel_y = (-0.05, 0.05)
    twist.ranges.ang_vel_z = (-0.6, 0.6)
    if cfg.scene.terrain.terrain_generator is not None:
      # show all difficulty levels side by side
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.max_init_terrain_level = None

  return cfg


# Push training: flat ground, pushes that grow from 0.3 to 0.9 m/s (forward/back) during training.
PUSH_EVERY_S = (2.0, 4.0)          # seconds between pushes (base config: 5 - 6 s)
PUSH_STAGES = [                    # by training iteration (24 env steps per iteration)
  {"iter": 0,    "x": 0.30, "y": 0.15},
  {"iter": 400,  "x": 0.45, "y": 0.22},
  {"iter": 800,  "x": 0.60, "y": 0.30},
  {"iter": 1200, "x": 0.75, "y": 0.37},
  {"iter": 1600, "x": 0.90, "y": 0.45},
]
PUSH_STANDING_ENVS = 0.3           # share of robots commanded to stand (base: 0.1)


def robotis_op3_push_env_cfg(play: bool = False, terrain: str = "flat") -> ManagerBasedRlEnvCfg:
  """Strong pushes on `terrain` ("flat" or "incline"), to learn balance and recovery steps
  (standing and walking); on "incline" it also learns to walk up and down slopes."""
  cfg = robotis_op3_env_cfg(terrain, play)
  if play:
    return cfg  # play: no random pushes (scripts apply their own)
  push = cfg.events["push_robot"]
  push.interval_range_s = PUSH_EVERY_S
  first = PUSH_STAGES[0]
  push.params["velocity_range"]["x"] = (-first["x"], first["x"])
  push.params["velocity_range"]["y"] = (-first["y"], first["y"])
  cfg.curriculum["push_strength"] = CurriculumTermCfg(
    func=mdp.push_strength,
    params={
      "event_name": "push_robot",
      "stages": [{"step": st["iter"] * 24, "x": st["x"], "y": st["y"]} for st in PUSH_STAGES],
    },
  )
  cfg.commands["twist"].rel_standing_envs = PUSH_STANDING_ENVS
  # a catching step moves the legs away from the default pose: penalise that less
  cfg.rewards["stand_still"].weight *= 0.5
  return cfg


def robotis_op3_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return robotis_op3_env_cfg("flat", play)


def robotis_op3_incline_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return robotis_op3_env_cfg("incline", play)


def robotis_op3_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return robotis_op3_env_cfg("rough", play)