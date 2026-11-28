"""Train an OP3 policy with RSL-RL (PPO) on mjlab.

Adapted from unitree_rl_mjlab/scripts/train.py (Apache-2.0). Differences:
  * imports OP3 tasks from src/tasks, logs under <project>/logs
  * defaults to CPU when no CUDA GPU is present
  * motion-tracking (imitation) options removed: the OP3 has no tracking task yet

Usage (from the project root):
  python scripts/train.py Robotis-OP3-Flat --env.scene.num-envs 4096
  python scripts/train.py Robotis-OP3-Flat --env.scene.num-envs 4096 --video
  python scripts/train.py Robotis-OP3-Flat --agent.resume True             # latest run
  python scripts/train.py Robotis-OP3-Flat --agent.resume True \\
      --agent.load-run 2026-11-28_15-30-00 --agent.load-checkpoint model_1000.pt
  python scripts/train.py Robotis-OP3-Flat --gpu-ids 0 1                    # multi-GPU

  # start the Skills task (walk + lift a leg + 90 deg turns) from a trained walking model
  python scripts/train.py Robotis-OP3-Skills --env.scene.num-envs 2048 \
      --init-from logs/rsl_rl/op3_velocity/<date_time>/model_6000.pt
  # ... and continue it later like any run
  python scripts/train.py Robotis-OP3-Skills --env.scene.num-envs 2048 --agent.resume True

Logs: logs/rsl_rl/op3_velocity/<date_time>[_<run_name>]/
  model_<iter>.pt, policy.onnx, params/env.yaml, params/agent.yaml, events.out.tfevents.*
"""

import logging
import os
import sys
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import tyro  # noqa: E402

import mjlab  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.utils.gpu import select_gpus  # noqa: E402
from mjlab.utils.os import dump_yaml, get_checkpoint_path  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.utils.wrappers import VideoRecorder  # noqa: E402

LOG_ROOT = PROJECT_ROOT / "logs" / "rsl_rl"


def _default_gpus() -> list[int] | None:
  return [0] if torch.cuda.is_available() else None


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  init_from: str | None = None
  """Checkpoint to start from when the network grew new inputs (e.g. Flat -> Skills).
  Ignored when --agent.resume is used."""
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=_default_gpus)

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = replace(load_rl_cfg(task_id), logger="tensorboard")
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def run_train(
  task_id: str, cfg: TrainConfig, log_dir: Path, resume_path: Path | None = None
) -> None:
  if cfg.video and (cfg.video_interval <= 0 or cfg.video_length <= 0):
    raise ValueError("Video interval and length must be positive.")
  rank = int(os.environ.get("RANK", "0"))
  seed = cfg.agent.seed + rank
  if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
    device = "cpu"
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)  # match EGL to CUDA device
    device = f"cuda:{local_rank}"

  configure_torch_backends()
  cfg.agent.seed = seed
  cfg.env.seed = seed
  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")
  if device == "cpu":
    print("[WARN] No GPU: training runs on CPU and will be slow. Use a few envs to test.")

  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  if cfg.agent.resume and resume_path is None:
    resume_path = get_checkpoint_path(
      log_dir.parent, cfg.agent.load_run, cfg.agent.load_checkpoint
    )

  env = ManagerBasedRlEnv(
    cfg=cfg.env,
    device=device,
    render_mode="rgb_array" if cfg.video and rank == 0 else None,
  )

  try:
    if cfg.video and rank == 0:
      env = VideoRecorder(
        env,
        video_folder=Path(log_dir) / "videos" / "train",
        step_trigger=lambda step: step % cfg.video_interval == 0,
        video_length=cfg.video_length,
        disable_logger=True,
      )
      print("[INFO] Recording videos during training.")

    env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

    agent_cfg = asdict(cfg.agent)
    env_cfg = asdict(cfg.env)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner

    # RSL-RL mutates agent_cfg while building the runner: save the configs first.
    if rank == 0:
      dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
      dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

    runner = runner_cls(env, agent_cfg, str(log_dir), device)
    try:
      runner.add_git_repo_to_log(__file__)
    except Exception:
      pass  # project is not a git repository
    if resume_path is not None:
      print(f"[INFO]: Loading model checkpoint from: {resume_path}")
      runner.load(str(resume_path))
    elif cfg.init_from is not None:
      from src.tasks.velocity.rl.warm_start import warm_start

      init_path = Path(cfg.init_from).expanduser().resolve()
      if not init_path.is_file():
        raise FileNotFoundError(f"--init-from checkpoint not found: {init_path}")
      warm_start(runner, str(init_path), device)

    runner.learn(
      num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
    )
  finally:
    env.close()


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  log_root_path = (LOG_ROOT / args.agent.experiment_name).resolve()
  # Resolve the resume checkpoint before the new run directory exists, so
  # load_run='.*' cannot pick the new, empty directory.
  resume_path = (
    get_checkpoint_path(log_root_path, args.agent.load_run, args.agent.load_checkpoint)
    if args.agent.resume
    else None
  )
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  selected_gpus, num_gpus = select_gpus(args.gpu_ids)
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  if selected_gpus is not None or args.video:
    os.environ.setdefault("MUJOCO_GL", "egl")

  if num_gpus <= 1:
    run_train(task_id, args, log_dir, resume_path)
  else:
    import torchrunx

    logging.basicConfig(level=logging.INFO)
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      os.environ["TORCHRUNX_LOG_DIR"] = (
        args.torchrunx_log_dir
        if args.torchrunx_log_dir is not None
        else str(log_dir / "torchrunx")
      )
    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # rsl_rl initialises the process group
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir, resume_path)


def main():
  import mjlab.tasks  # noqa: F401  (built-in mjlab tasks)
  import src.tasks  # noqa: F401  (OP3 tasks)

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args
  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()