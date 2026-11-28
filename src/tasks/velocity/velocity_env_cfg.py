"""Base velocity-tracking task configuration for three terrains: flat, incline, rough.

Same structure as unitree_rl_mjlab's velocity_env_cfg.py: a factory that returns a
ManagerBasedRlEnvCfg, which robot-specific configs (config/<robot>/env_cfgs.py)
then customise. Values marked "Set per-robot" are filled in by the robot config.
Speeds, heights, slopes, bumps and push strengths are sized for a ~0.3 m, 3 kg humanoid.

The observations are the same on every terrain (the policy is blind: no height map),
so one network can be trained on flat ground and then continued on incline / rough.
Foot heights come from a terrain-height sensor (rays under each foot), so foot
clearance and lift-height terms are measured from the ground under the foot.
"""

import math
from dataclasses import replace

import src.tasks.velocity.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import RingPatternCfg, TerrainHeightSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import flat as flat_tile
from mjlab.terrains.config import hf_pyramid_slope, hf_pyramid_slope_inv, random_rough, wave_terrain
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig
from src.tasks.velocity.mdp import UniformVelocityCommandCfg

GAIT_PERIOD = 0.6  # s, same period as the hand-tuned gait in src/motion/gait_generator.py
TERRAINS = ("flat", "incline", "rough")

# Terrain grids. Each tile is 4 x 4 m; rows get harder (difficulty 0 -> 1) and the
# terrain-level curriculum moves robots up a row when they walk far enough.
# slope_range is rise/run (0.25 = 14 deg); heights are metres (OP3 lifts its feet ~3 cm).
INCLINE_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(4.0, 4.0),
  border_width=8.0,
  num_rows=8,
  num_cols=10,
  curriculum=True,
  sub_terrains={
    "flat": flat_tile(proportion=0.1),
    "slope_up": hf_pyramid_slope(proportion=0.45, slope_range=(0.0, 0.25), platform_width=1.0),
    "slope_down": hf_pyramid_slope_inv(proportion=0.45, slope_range=(0.0, 0.25), platform_width=1.0),
  },
  add_lights=True,
)

ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(4.0, 4.0),
  border_width=8.0,
  num_rows=8,
  num_cols=10,
  curriculum=True,
  sub_terrains={
    "flat": flat_tile(proportion=0.1),
    "random_rough": random_rough(proportion=0.4, noise_range=(0.0, 0.02), noise_step=0.005),
    "waves": wave_terrain(proportion=0.2, amplitude_range=(0.0, 0.03), num_waves=6),
    "slope_up": hf_pyramid_slope(proportion=0.15, slope_range=(0.0, 0.15), platform_width=1.0),
    "slope_down": hf_pyramid_slope_inv(proportion=0.15, slope_range=(0.0, 0.15), platform_width=1.0),
  },
  add_lights=True,
)


def _terrain_cfg(terrain: str) -> TerrainEntityCfg:
  if terrain == "flat":
    return TerrainEntityCfg(terrain_type="plane")
  gen = {"incline": INCLINE_TERRAINS_CFG, "rough": ROUGH_TERRAINS_CFG}[terrain]
  return TerrainEntityCfg(terrain_type="generator", terrain_generator=replace(gen),
                          max_init_terrain_level=2)


def make_velocity_env_cfg(terrain: str = "flat") -> ManagerBasedRlEnvCfg:
  """Create base velocity tracking task configuration on `terrain` (flat/incline/rough)."""
  if terrain not in TERRAINS:
    raise ValueError(f"terrain must be one of {TERRAINS}, got {terrain!r}")
  uneven = terrain != "flat"

  ##
  # Sensors
  ##

  foot_height_scan = TerrainHeightSensorCfg(
    name="foot_height_scan",
    frame=(),  # Set per-robot: one ray-origin site per foot.
    pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=6),
    ray_alignment="yaw",
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # terrain only
    debug_vis=False,
  )

  ##
  # Observations
  ##

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "phase": ObservationTermCfg(
      func=mdp.phase,
      params={"period": GAIT_PERIOD, "command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  # The critic also sees privileged, noise-free simulator state.
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "phase": ObservationTermCfg(
      func=mdp.phase,
      params={"period": GAIT_PERIOD, "command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "foot_height": ObservationTermCfg(
      func=mdp.foot_height_terrain,
      params={"sensor_name": "foot_height_scan", "offset": 0.0},  # offset set per-robot
    ),
    "foot_air_time": ObservationTermCfg(
      func=mdp.foot_air_time,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_contact": ObservationTermCfg(
      func=mdp.foot_contact,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=mdp.foot_contact_forces,
      params={"sensor_name": "feet_ground_contact"},
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=1,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  ##
  # Metrics
  ##

  metrics = {
    "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),  # Set per-robot (OP3: legs only).
      scale=0.25,  # Override per-robot.
      use_default_offset=True,
    )
  }

  ##
  # Commands
  ##

  commands: dict[str, CommandTermCfg] = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 8.0),
      rel_standing_envs=0.1,
      heading_command=True,
      heading_control_stiffness=0.5,
      debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.15, 0.3),
        lin_vel_y=(-0.1, 0.1),
        ang_vel_z=(-0.6, 0.6),
        heading=(-math.pi, math.pi),
      ),
    )
  }

  ##
  # Events (resets, pushes, domain randomisation)
  ##

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.0, 0.0),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.02, 0.02),
        "velocity_range": (-0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 6.0),
      params={
        "velocity_range": {
          "x": (-0.15, 0.15),
          "y": (-0.15, 0.15),
          "z": (-0.1, 0.1),
          "roll": (-0.3, 0.3),
          "pitch": (-0.3, 0.3),
          "yaw": (-0.4, 0.4),
        },
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per-robot.
        "operation": "abs",
        "ranges": (0.4, 1.2),
        "shared_random": True,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "operation": "add",
        "ranges": {0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.01, 0.01)},
      },
    ),
  }

  ##
  # Rewards
  ##

  rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=mdp.track_linear_velocity,
      weight=1.0,
      params={"command_name": "twist", "std": 0.1},  # OP3 speeds are ~0.1-0.3 m/s
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity,
      weight=1.0,
      params={"command_name": "twist", "std": 0.5},
    ),
    "body_orientation_l2": RewardTermCfg(
      func=mdp.body_orientation_l2,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Set per-robot.
    ),
    "pose": RewardTermCfg(
      func=mdp.variable_posture,
      weight=1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),  # Set per-robot.
        "command_name": "twist",
        "std_standing": {},  # Set per-robot.
        "std_walking": {},  # Set per-robot.
        "std_running": {},  # Set per-robot.
        "walking_threshold": 0.05,
        "running_threshold": 0.25,
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Set per-robot.
    ),
    "angular_momentum": RewardTermCfg(
      func=mdp.angular_momentum_penalty,
      weight=-0.025,
      params={"sensor_name": "robot/root_angmom"},
    ),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "foot_gait": RewardTermCfg(
      func=mdp.feet_gait,
      weight=0.5,
      params={
        "period": GAIT_PERIOD,
        "offset": [0.0, 0.5],
        "threshold": 0.55,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": "feet_ground_contact",
      },
    ),
    "foot_clearance": RewardTermCfg(
      func=mdp.feet_clearance_terrain,
      weight=-1.0,
      params={
        "target_height": 0.03,
        "command_name": "twist",
        "command_threshold": 0.1,
        "sensor_name": "foot_height_scan",
        "offset": 0.0,  # Set per-robot.
        "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
      },
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-1e-3,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "stand_still": RewardTermCfg(
      func=mdp.stand_still,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),  # Set per-robot.
      },
    ),
  }

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": math.radians(60.0)},
    ),
  }
  if uneven:
    terminations["out_of_terrain_bounds"] = TerminationTermCfg(
      func=mdp.out_of_terrain_bounds, time_out=True
    )

  ##
  # Curriculum: start with slow commands, widen after 3000 iterations x 24 steps.
  ##

  curriculum = {
    "command_vel": CurriculumTermCfg(
      func=mdp.commands_vel,
      params={
        "command_name": "twist",
        "velocity_stages": [
          {"step": 0, "lin_vel_x": (-0.1, 0.15), "lin_vel_y": (-0.05, 0.05), "ang_vel_z": (-0.4, 0.4)},
          {"step": 3000 * 24, "lin_vel_x": (-0.15, 0.3), "lin_vel_y": (-0.1, 0.1), "ang_vel_z": (-0.6, 0.6)},
        ],
      },
    ),
  }
  if uneven:
    # move robots to harder rows when they walk far enough, easier rows when they don't
    curriculum["terrain_levels"] = CurriculumTermCfg(
      func=mdp.terrain_levels_vel, params={"command_name": "twist"}
    )

  ##
  # Assemble and return
  ##

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=_terrain_cfg(terrain),
      sensors=(foot_height_scan,),
      num_envs=1,
      extent=1.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=1.0,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=None,
      njmax=300,
      mujoco=MujocoCfg(
        timestep=0.002,  # from the model metadata
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=4,  # 4 x 2 ms = 8 ms policy step (OP3 control period)
    episode_length_s=20.0,
  )