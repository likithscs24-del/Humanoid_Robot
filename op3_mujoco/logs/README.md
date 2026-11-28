# Training logs

Both training pipelines write one folder per run, named by start time.

```
logs/
├── rsl_rl/                                   # scripts/train.py  (mjlab + RSL-RL, GPU)
│   └── op3_velocity/                         # = agent.experiment_name
│       └── 2026-11-28_15-30-00[_<run_name>]/
│           ├── model_0.pt, model_100.pt, …   # checkpoint every save_interval iterations
│           ├── policy.onnx                   # latest policy exported for deployment
│           ├── params/env.yaml               # full environment config of this run
│           ├── params/agent.yaml             # full PPO / network config of this run
│           ├── events.out.tfevents.*         # tensorboard
│           ├── git/                          # code diff (only if the project is a git repo)
│           └── videos/train/, videos/play/   # with --video
└── sb3/                                      # python -m src.training.train  (SB3, CPU)
    └── op3_walk/  (or op3_stand/)
        └── 2026-11-28_15-30-00[_<run_name>]/
            ├── model_100000_steps.zip, …     # checkpoints
            ├── model_final.zip
            ├── vecnormalize.pkl              # needed to evaluate / resume
            ├── params/training.yaml, robot.yaml, simulation.yaml
            ├── PPO_1/events.out.tfevents.*   # tensorboard (if installed)
            └── evaluation.json               # written by src.training.evaluate
```

View curves for every run: `tensorboard --logdir logs`

This folder is git-ignored apart from this file.
