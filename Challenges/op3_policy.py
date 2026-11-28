"""Run a trained OP3 policy (mjlab / RSL-RL checkpoint) under script control.

Shared helper for the challenge scripts (L1.py now, later ones can import it too).
The command terms are frozen (no random resampling) and the script writes them directly:
stand, walk, turn to a heading, lift a leg. Pushes are real forces on the torso
(xfrc_applied). Terminations are switched off, so the episode never resets by itself;
falls are detected here instead.

Checkpoint selection (when --checkpoint is not given): the newest model_<iter>.pt in
logs/rsl_rl/op3_skills/, else in logs/rsl_rl/op3_velocity/ (older walking-only models).

Terrain: `terrain="flat"` (default), "incline" or "rough" picks the world the challenge
runs in (tasks Robotis-OP3-Flat / -Incline / -Rough). Any op3_skills model works on any
terrain, because all three tasks have the same observations.

Network size tells what the model can do:
  50 actor inputs: walk, turn, lift a leg (current tasks)
  47 actor inputs: an older walking-only model (no lift command): it is run in the same
                   world with the lift command removed; robot.can_lift is False.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
import src.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

LOG_ROOT = ROOT / "logs" / "rsl_rl"
SKILLS_INPUTS, WALK_ONLY_INPUTS = 50, 47
TERRAINS = ("flat", "incline", "rough")
FALL_TILT = math.radians(50.0)
FALL_HEIGHT = 0.17


def _iter_of(p: Path) -> int:
  m = re.search(r"model_(\d+)\.pt$", p.name)
  return int(m.group(1)) if m else -1


def find_checkpoint() -> Path:
  for exp in ("op3_skills", "op3_velocity"):
    runs = sorted((LOG_ROOT / exp).glob("*/"), key=lambda d: d.name)
    for run in reversed(runs):
      models = sorted(run.glob("model_*.pt"), key=_iter_of)
      if models:
        return models[-1]
  raise FileNotFoundError(
    f"No checkpoint in {LOG_ROOT}/op3_skills or op3_velocity. Train first, or pass --checkpoint."
  )


def _load_agent_cfg(checkpoint: Path, task: str) -> dict:
  """Network settings the checkpoint was trained with (params/agent.yaml), else task defaults."""
  sys.path.insert(0, str(ROOT / "scripts"))
  from play import load_saved_agent_config  # same loader as scripts/play.py
  return load_saved_agent_config(checkpoint, asdict(load_rl_cfg(task)))


def _strip_lift(cfg) -> None:
  """Make a current task look like the old walking-only task (47 actor inputs)."""
  cfg.commands.pop("lift", None)
  for group in cfg.observations.values():
    group.terms.pop("lift_command", None)
  for name in [n for n in cfg.rewards if n.startswith("lift_")]:
    cfg.rewards.pop(name)


class PolicyRobot:
  def __init__(self, checkpoint: str | Path | None = None, device: str | None = None,
               terrain: str = "flat"):
    if terrain not in TERRAINS:
      raise ValueError(f"terrain must be one of {TERRAINS}")
    self.checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else find_checkpoint()
    self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(self.checkpoint, weights_only=False, map_location="cpu")
    n_in = ck["actor_state_dict"]["mlp.0.weight"].shape[1]
    if n_in not in (SKILLS_INPUTS, WALK_ONLY_INPUTS):
      raise ValueError(f"Checkpoint has {n_in} actor inputs; expected {SKILLS_INPUTS} "
                       f"(op3_skills) or {WALK_ONLY_INPUTS} (older walking-only model).")
    self.terrain = terrain
    self.task = f"Robotis-OP3-{terrain.capitalize()}"
    self.can_lift = n_in == SKILLS_INPUTS
    self.iteration = int(ck.get("iter", 0))

    cfg = load_env_cfg(self.task, play=True)
    if not self.can_lift:
      _strip_lift(cfg)
    cfg.scene.num_envs = 1
    cfg.terminations = {}  # never auto-reset; falls are detected by fallen()
    for name in ("push_robot",):
      cfg.events.pop(name, None)
    # deterministic start: at the origin, facing +x, no joint noise or encoder bias
    cfg.events["reset_base"].params["pose_range"] = {"x": (0, 0), "y": (0, 0), "z": (0, 0), "yaw": (0, 0)}
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    self._cfg = cfg

    self.base_env = ManagerBasedRlEnv(cfg=cfg, device=self.device)
    self.env = RslRlVecEnvWrapper(self.base_env)
    agent_cfg = _load_agent_cfg(self.checkpoint, self.task)
    runner_cls = load_runner_cls(self.task) or MjlabOnPolicyRunner
    runner = runner_cls(self.env, agent_cfg, device=self.device)
    runner.load(str(self.checkpoint), load_cfg={"actor": True}, strict=True, map_location=self.device)
    self.actor = runner.get_inference_policy(device=self.device)

    self.robot = self.base_env.scene["robot"]
    self.torso_id = self.robot.find_bodies("body_link")[0]
    self.foot_site_ids = self.robot.find_sites(("l_foot", "r_foot"), preserve_order=True)[0]
    self.contact = self.base_env.scene["feet_ground_contact"]
    self.twist = self.base_env.command_manager.get_term("twist")
    self.lift_term = self.base_env.command_manager.get_term("lift") if self.can_lift else None
    self.dt = self.base_env.step_dt
    self.reset()

  # ------------------------------------------------------------------ control
  def reset(self):
    self.env.reset()
    self.twist.hold()
    if self.lift_term is not None:
      self.lift_term.hold()
    self.stand()
    self.clear_push()
    self.steps = 0
    self.obs = self.env.get_observations()

  def stand(self):
    self.twist.set_stand()
    if self.lift_term is not None:
      self.lift_term.set_lift(None)

  def walk(self, vx=0.0, vy=0.0, wz=0.0):
    if self.lift_term is not None:
      self.lift_term.set_lift(None)
    self.twist.set_velocity(vx, vy, wz)

  def turn_to(self, heading: float):
    """Turn in place to an absolute world heading (rad)."""
    if self.lift_term is not None:
      self.lift_term.set_lift(None)
    self.twist.set_turn(math.atan2(math.sin(heading), math.cos(heading)))

  def lift(self, side: str, height: float):
    if not self.can_lift:
      raise RuntimeError("This is an older walking-only model (no lift skill). Train a current "
                         "task with --init-from <this model> to add it.")
    self.twist.set_stand()
    self.lift_term.set_lift(side, height)

  def push(self, force_xyz):
    f = torch.tensor(force_xyz, dtype=torch.float32, device=self.device).view(1, 1, 3)
    self.robot.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=self.torso_id)

  def clear_push(self):
    self.push((0.0, 0.0, 0.0))

  def act(self, obs=None):
    """Policy action for the current observation (also used as the viewer's policy)."""
    with torch.inference_mode():
      return self.actor(self.obs if obs is None else obs)

  def step(self):
    actions = self.act()
    self.obs, _, _, _ = self.env.step(actions)
    self.steps += 1

  # ------------------------------------------------------------------ state
  @property
  def t(self) -> float:
    return self.steps * self.dt

  def base_pos(self):
    return self.robot.data.root_link_pos_w[0].cpu().tolist()

  def heading(self) -> float:
    return float(self.robot.data.heading_w[0])

  def tilt(self) -> float:
    g = self.robot.data.projected_gravity_b[0]
    return float(torch.acos(torch.clamp(-g[2], -1.0, 1.0)))

  def ang_vel(self):
    return self.robot.data.root_link_ang_vel_b[0].cpu().tolist()

  def lin_vel(self):
    return self.robot.data.root_link_lin_vel_b[0].cpu().tolist()

  def foot_heights(self):
    """(left, right) height of the sole centre above the floor (m)."""
    h = self.robot.data.site_pos_w[0, self.foot_site_ids, 2] - self.base_env.scene.env_origins[0, 2]
    return float(h[0]), float(h[1])

  def foot_contacts(self):
    c = self.contact.data.current_contact_time[0] > 0
    return bool(c[0]), bool(c[1])

  def fallen(self) -> bool:
    return self.tilt() > FALL_TILT or self.base_pos()[2] < FALL_HEIGHT

  def describe(self) -> str:
    skills = "walk, turn, lift a leg" if self.can_lift else "walk, turn (older walking-only model)"
    return (f"policy {self.checkpoint.relative_to(ROOT) if self.checkpoint.is_relative_to(ROOT) else self.checkpoint}"
            f"  [terrain {self.terrain}, iteration {self.iteration}, skills: {skills}, device {self.device}]")


def wrap(a: float) -> float:
  return math.atan2(math.sin(a), math.cos(a))


def run(challenge, robot: PolicyRobot, headless: bool, timeout: float):
  """Drive `challenge.tick(robot)` every policy step, with or without the native viewer."""
  if headless:
    while not challenge.finished and robot.t < timeout:
      challenge.tick(robot)
      robot.step()
    return

  from mjlab.viewer import NativeMujocoViewer

  class _ViewerPolicy:
    """The viewer calls this every step; the challenge logic runs first."""

    def __call__(self, obs):
      if not challenge.finished and robot.t < timeout:
        challenge.tick(robot)
      elif not getattr(challenge, "_reported", False):
        challenge._reported = True
        challenge.report()
      robot.steps += 1
      return robot.act(obs)

    def reset(self):  # Enter in the viewer restarts the challenge
      robot.steps = 0
      robot.twist.hold()
      if robot.lift_term is not None:
        robot.lift_term.hold()
      robot.stand()
      robot.clear_push()
      challenge.restart()

  print("[INFO] Viewer: Space pauses, Enter restarts the challenge, close the window to quit.")
  NativeMujocoViewer(robot.env, _ViewerPolicy()).run()