"""ROBOTIS OP3 velocity environment configurations (legs only; head and arms held)."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.assets.robots import (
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
FOOT_GEOMS = (r"^(l|r)_foot[1-2]_collision$",)


def robotis_op3_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create ROBOTIS OP3 flat-terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.contact_sensor_maxmatch = 64
  cfg.scene.entities = {"robot": get_op3_robot_cfg()}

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

  cfg.viewer.body_name = TORSO
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.35

  cfg.observations["critic"].terms["foot_height"].params["asset_cfg"].site_names = FOOT_SITES
  # Observe only the leg joints (head/arm joints are constant).
  for group in ("actor", "critic"):
    for term in ("joint_pos", "joint_vel"):
      cfg.observations[group].terms[term].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=OP3_LEG_JOINTS
      )

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (TORSO,)
  cfg.events["reset_robot_joints"].params["asset_cfg"].joint_names = OP3_LEG_JOINTS

  # Posture std per joint (rad): loose where the stride needs motion (hip pitch, knee),
  # tight for roll joints that keep lateral balance.
  legs = r"^(l|r)_(hip|knee|ank).*"
  cfg.rewards["pose"].params["asset_cfg"].joint_names = (legs,)
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch": 0.4, r".*knee": 0.4, r".*ank_pitch": 0.2,
    r".*hip_roll": 0.1, r".*hip_yaw": 0.1, r".*ank_roll": 0.08,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch": 0.5, r".*knee": 0.5, r".*ank_pitch": 0.25,
    r".*hip_roll": 0.15, r".*hip_yaw": 0.15, r".*ank_roll": 0.1,
  }
  cfg.rewards["stand_still"].params["asset_cfg"].joint_names = (legs,)

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = (TORSO,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TORSO,)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = FOOT_SITES
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = FOOT_SITES
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 2.0},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist_cmd.ranges.lin_vel_x = (-0.1, 0.2)
    twist_cmd.ranges.lin_vel_y = (-0.05, 0.05)
    twist_cmd.ranges.ang_vel_z = (-0.4, 0.4)

  return cfg


def robotis_op3_skills_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Walking + lift-one-leg + 90-degree turns, built on the flat velocity task.

  Observations are the velocity task's plus a 3-value lift command appended at the
  END of the actor and critic groups ([lift_left, lift_right, height]). Because the new
  inputs come last, a Robotis-OP3-Flat checkpoint can be loaded with
  `scripts/train.py Robotis-OP3-Skills --init-from <model.pt>` (new inputs start at 0).
  """
  cfg = robotis_op3_flat_env_cfg(play=play)

  # --- commands ---------------------------------------------------------------
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_turn90_envs = 0.2
  twist.heading_control_stiffness = 1.0
  twist.ranges.ang_vel_z = (-1.0, 1.0)  # a 90 degree turn then takes about 2 s
  cfg.commands["lift"] = mdp.LiftLegCommandCfg(
    resampling_time_range=(4.0, 8.0),
    rel_lift_envs=0.35,
    height_range=(0.035, 0.06),
  )

  # --- observations (appended last so old checkpoints can be warm-started) -----
  for group in ("actor", "critic"):
    cfg.observations[group].terms["lift_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "lift"},
      scale=(1.0, 1.0, 20.0),  # height 0.03 m -> 0.6, same order as the 0/1 flags
    )

  # --- rewards ----------------------------------------------------------------
  pose = cfg.rewards["pose"]
  cfg.rewards["pose"] = RewardTermCfg(
    func=mdp.variable_posture_lift,
    weight=pose.weight,
    params={
      **pose.params,
      "lift_command_name": "lift",
      # lifting a foot 3-6 cm needs ~0.3-0.5 rad more hip pitch / knee on that leg
      "std_lift": {
        r".*hip_pitch": 0.5, r".*knee": 0.6, r".*ank_pitch": 0.4,
        r".*hip_roll": 0.3, r".*ank_roll": 0.3, r".*hip_yaw": 0.1,
      },
    },
  )
  ss = cfg.rewards["stand_still"]
  cfg.rewards["stand_still"] = RewardTermCfg(
    func=mdp.stand_still_no_lift, weight=ss.weight,
    params={**ss.params, "lift_command_name": "lift"},
  )
  cfg.rewards["lift_foot_height"] = RewardTermCfg(
    func=mdp.lift_foot_height, weight=2.0,
    params={"command_name": "lift", "std": 0.01,
            "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
  )
  cfg.rewards["lift_stance_contact"] = RewardTermCfg(
    func=mdp.lift_stance_contact, weight=1.0,
    params={"command_name": "lift", "sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["lift_foot_overshoot"] = RewardTermCfg(
    func=mdp.lift_foot_overshoot, weight=-20.0,
    params={"command_name": "lift", "margin": 0.03,
            "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
  )

  # --- curriculum: the warm-started policy already walks, so use the full ranges ---
  if not play:
    cfg.curriculum = {
      "command_vel": CurriculumTermCfg(
        func=mdp.commands_vel,
        params={
          "command_name": "twist",
          "velocity_stages": [
            {"step": 0, "lin_vel_x": (-0.15, 0.3), "lin_vel_y": (-0.1, 0.1),
             "ang_vel_z": (-1.0, 1.0)},
          ],
        },
      ),
    }
  return cfg