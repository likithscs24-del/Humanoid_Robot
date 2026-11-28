"""Play a trained OP3 policy (or a zero / random agent).

Adapted from unitree_rl_mjlab/scripts/play.py (Apache-2.0). Differences:
  * imports OP3 tasks from src/tasks
  * motion-tracking options removed
  * `--viewer none` runs headless for --steps steps and prints how well the
    velocity command was tracked (useful on servers without a display)

Usage (from the project root):
  python scripts/play.py Robotis-OP3-Flat \\
      --checkpoint-file logs/rsl_rl/op3_velocity/<date_time>/model_6000.pt
  python scripts/play.py Robotis-OP3-Flat --checkpoint-file ... --video
  python scripts/play.py Robotis-OP3-Flat --agent zero          # stands on the default pose
  python scripts/play.py Robotis-OP3-Flat --checkpoint-file ... --viewer none --steps 1000
"""

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import tyro  # noqa: E402
import yaml  # noqa: E402

import mjlab  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  viewer: Literal["auto", "native", "viser", "none"] = "auto"
  steps: int = 1000
  """Number of policy steps for --viewer none."""
  no_terminations: bool = False
  """Disable all termination conditions."""


def load_saved_agent_config(checkpoint: Path, defaults: dict) -> dict:
  """Restore the network settings this checkpoint was trained with."""
  config_path = checkpoint.parent / "params" / "agent.yaml"
  if not config_path.is_file():
    return defaults

  class ConfigLoader(yaml.SafeLoader):
    pass

  # mjlab's dump_yaml writes tuples with a python/tuple tag; allow only that tag.
  ConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
  )
  saved = yaml.load(config_path.read_text(), Loader=ConfigLoader)
  if not isinstance(saved, dict):
    raise ValueError(f"Invalid agent configuration: {config_path}")

  def merge(base: dict, overrides: dict) -> dict:
    out = base.copy()
    for k, v in overrides.items():
      out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

  return merge(defaults, saved)


def run_headless(env: RslRlVecEnvWrapper, policy, steps: int) -> None:
  """Roll out without a viewer and report command tracking."""
  base = env.unwrapped
  robot = base.scene["robot"]
  obs = env.get_observations()
  err_v, err_w, falls = 0.0, 0.0, 0
  for _ in range(steps):
    with torch.inference_mode():
      actions = policy(obs)
    obs, _, dones, _ = env.step(actions)
    cmd = base.command_manager.get_command("twist")
    v = robot.data.root_link_lin_vel_b
    w = robot.data.root_link_ang_vel_b
    err_v += torch.norm(cmd[:, :2] - v[:, :2], dim=1).mean().item()
    err_w += torch.abs(cmd[:, 2] - w[:, 2]).mean().item()
    falls += int(dones.sum().item())
  print(f"[RESULT] steps={steps}  mean |v_cmd - v| = {err_v / steps:.3f} m/s  "
        f"mean |w_cmd - w| = {err_w / steps:.3f} rad/s  episode ends = {falls}")


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  runner_cfg = asdict(load_rl_cfg(task_id))
  dummy = cfg.agent in {"zero", "random"}

  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if not dummy:
    if cfg.checkpoint_file is None:
      raise ValueError("`--checkpoint-file` is required when `--agent trained`.")
    resume_path = Path(cfg.checkpoint_file).expanduser().resolve()
    if not resume_path.is_file():
      raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
    print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    log_dir = resume_path.parent
    runner_cfg = load_saved_agent_config(resume_path, runner_cfg)

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  record = cfg.video and not dummy
  if cfg.video and dummy:
    print("[WARN] Video recording needs a checkpoint (it is saved next to it).")
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array" if record else None)

  try:
    if record:
      assert log_dir is not None
      env = VideoRecorder(
        env,
        video_folder=log_dir / "videos" / "play",
        step_trigger=lambda step: step == 0,
        video_length=cfg.video_length,
        disable_logger=True,
      )
      print(f"[INFO] Recording video to {log_dir / 'videos' / 'play'}")

    env = RslRlVecEnvWrapper(env, clip_actions=runner_cfg["clip_actions"])
    if dummy:
      shape = env.unwrapped.action_space.shape
      if cfg.agent == "zero":
        def policy(obs):
          return torch.zeros(shape, device=env.unwrapped.device)
      else:
        def policy(obs):
          return 2 * torch.rand(shape, device=env.unwrapped.device) - 1
    else:
      runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
      runner = runner_cls(env, runner_cfg, device=device)
      runner.load(str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)

    viewer = cfg.viewer
    if viewer == "auto":
      viewer = "native" if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) else "viser"

    if viewer == "none" or (record and viewer == "viser" and cfg.steps):
      run_headless(env, policy, cfg.steps if not record else max(cfg.steps, cfg.video_length))
    elif viewer == "native":
      from mjlab.viewer import NativeMujocoViewer
      NativeMujocoViewer(env, policy).run()
    else:
      from mjlab.viewer import ViserPlayViewer
      print("[INFO] Open the viser URL printed below in a browser.")
      ViserPlayViewer(env, policy).run()
  finally:
    env.close()


def main():
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
