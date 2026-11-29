# OP3 MuJoCo: Setup, Training and Challenges

## Overview

This project teaches a simulated **ROBOTIS OP3** humanoid to walk using reinforcement learning,
then tests it on a set of challenges (L1 to L4): walking a set distance, steering, turning,
climbing a slope and surviving pushes.

**Robot.** The OP3 model comes from MuJoCo Menagerie (`op3.xml`). It has 20 servos; the
trained policy controls the **12 leg joints**, while the head and arm servos hold a fixed pose.

**Training.** Training uses `mjlab` (simulation environments) with **RSL-RL PPO**. About 1024
robots train in parallel. Each robot gets random walking commands (forward, sideways, turning
speed) and is rewarded for following them while staying upright with a clean gait. It is
penalised for falling, slipping and jerky motion. Random pushes, friction and start poses make
the result robust.

**Control architecture.** Control runs in three layers:

| Layer                           | Runs at           | What it does                                                                                                                     |
|---------------------------------|-------------------|----------------------------------------------------------------------------------------------------------------------------------|
| Challenge script                | every policy step | Sends velocity commands (walk, turn, stop), keeps the heading and lane, applies pushes, judges pass/fail                         |
| Learned policy (MLP 256-128-64) | 125 Hz (8 ms)     | Reads tilt, turning rate, gait phase, joint angles/speeds, last action and the command (47 inputs); outputs 12 leg-joint targets |
| Joint servos (PD)               | 500 Hz (2 ms)     | Drive each leg joint to its target (stiffness 21.1, torque limit 5 Nm)                                                           |

**Challenges.**

| Challenge | Controller                             | Tasks                                                               |
|-----------|----------------------------------------|---------------------------------------------------------------------|
| L1        | Hand-tuned (IK gait + balance control) | Survive forward/backward pushes, balance on one leg                 |
| L2        | Trained policy                         | Walk 3 m at 0.10 m/s with little drift, then stand still            |
| L3        | Trained policy + heading control       | Course with a 90° turn, walk with sideways pushes, walk at 0.25 m/s |
| L4        | Trained policy + heading/drift control | Walk up a 5° slope, survive 0.7 m/s pushes while standing           |

Each challenge prints PASS/FAIL with measured values and saves a CSV log in `challenges/logs/`.

**Challenge L1**

<table>
  <tr>
    <th align="center">Forward push</th>
    <th align="center">Backward push</th>
    <th align="center">Foot lift</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/forward_push.png" alt="Forward push" width="280"></td>
    <td align="center"><img src="docs/images/backward_push.png" alt="Backward push" width="280"></td>
    <td align="center"><img src="docs/images/foot_lift.png" alt="Foot lift" width="280"></td>
  </tr>
</table>

**Challenge 2**

<table>
  <tr>
    <th align="center">Forward motion (no hopping, shuffling, sliding)</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/motion.png" alt="Forward motion" width="400"></td>
  </tr>
</table>

**Challenge 3**

<table>
  <tr>
    <th align="center">Forward move and 90° turn</th>
    <th align="center">Walk with sideways push</th>
    <th align="center">Accelerated motion</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/3a.png" alt="Forward move and 90 degree turn" width="280"></td>
    <td align="center"><img src="docs/images/3b.png" alt="Walk with sideways push" width="280"></td>
    <td align="center"><img src="docs/images/3c.png" alt="Accelerated motion" width="280"></td>
  </tr>
</table>

**Challenge 4**

<table>
  <tr>
    <th align="center">Moving up an incline</th>
    <th align="center">Surviving a push with recovery steps</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/4b.png" alt="Moving up an incline" width="400"></td>
    <td align="center"><img src="docs/images/4c.png" alt="Surviving a push with recovery steps" width="400"></td>
  </tr>
</table>

**Project layout.**

```text
op3_mujoco/
├── mujoco_menagerie/robotis_op3/   robot model (step 2)
├── scripts/                        train.py, play.py
├── src/                            robot setup, tasks, rewards, observations
├── challenges/                     L1.py ... L4.py
├── docs/images/                    pictures used in this README
└── logs/rsl_rl/                    trained models (model_<iter>.pt)
```

## Steps for implementation

Train a walking policy for the ROBOTIS OP3 with `mjlab`, then run challenges L1 to L4.
Commands are for Linux / macOS.

## 1. Create the workspace

```bash
mkdir ~/op3_mujoco
cd ~/op3_mujoco
python3.14 -m venv mjlab-venv
source mjlab-venv/bin/activate
pip install mujoco numpy
```

Copy the project files (`scripts/`, `src/`, `challenges/`, `requirements.txt`, `requirements-mjlab.txt`) into `~/op3_mujoco`.

Whenever you open a new terminal, run:

```bash
cd ~/op3_mujoco
source mjlab-venv/bin/activate
```

## 2. Download the robot model

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie
git sparse-checkout set robotis_op3
cd ..
```

Check that this file exists: `mujoco_menagerie/robotis_op3/op3.xml`

## 3. Install the requirements

```bash
pip install --no-deps --ignore-requires-python mjlab==1.6.0
pip install -r requirements.txt
pip install -r requirements-mjlab.txt
```

## 4. Train

```bash
python scripts/train.py Robotis-OP3-Flat --env.scene.num-envs 1024 --agent.max-iterations 1000
```

| Option                   | Meaning                                                                  |
|--------------------------|--------------------------------------------------------------------------|
| `--env.scene.num-envs`   | Number of robots trained in parallel (lower it if you run out of memory) |
| `--agent.max-iterations` | Training length (eg:use about `6001` to get `model_6000.pt`)                |

Checkpoints are saved in `logs/rsl_rl/op3_velocity/<date_time>/`.

## 5. Play the trained model

```bash
python scripts/play.py Robotis-OP3-Flat --checkpoint-file logs/rsl_rl/op3_velocity/<date_time>/model_<iter>.pt
```

Replace `<date_time>` with your run folder, and `model_<iter>.pt` with a checkpoint that exists in it and '<iter>' with the no. of iterations.

## 6. Run the challenges

Save your model path once per terminal, using your own run folder:

```bash
MODEL=logs/rsl_rl/op3_velocity/2026-11-28_15-30-05/model_6000.pt
```

### L1: push recovery and single-leg balance

Uses the hand-tuned controller, so no model is needed.

```bash
python challenges/L1.py
```

### L2: walk 3 m, then stand still

```bash
python challenges/L2.py --model $MODEL
```

### L3: steer and resist

| Test | Task                                    |
|------|-----------------------------------------|
| `a`  | Walk 2 m, turn 90° left, walk 1 m, stop |
| `b`  | Walk 3 m with sideways pushes           |
| `c`  | Walk 3 m at 0.25 m/s                    |

```bash
python challenges/L3.py --test a --model $MODEL
```

### L4: slope and strong pushes

| Test| Task                                              |
|-----|----------------------------------------------------|
| `b` | Walk 2 m up a 5° slope                             |
| `c` | Survive forward and backward pushes while standing |

```bash
python challenges/L4.py --test b --model $MODEL
```

For L3 and L4, change `--test` to run a different test. `L3.py` and `L4.py` need `L2.py` in the same folder.

## Troubleshooting

| Problem                                         | Fix |
|-------------------------------------------------|-----------------------------------------------------------------------------|
| `op3.xml not found`                             | Repeat step 2 from the project root                                         |
| `ModuleNotFoundError`                           | Activate the virtual environment, then repeat step 3                        |
| `model not found` / `Checkpoint file not found` | Check the run folder and checkpoint name                                    |
| `No such file or directory` for a challenge     | Folder names are case-sensitive on Linux: use the exact name (`challenges`) |