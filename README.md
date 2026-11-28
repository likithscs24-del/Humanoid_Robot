<<<<<<< HEAD
# OP3 lower-body control in MuJoCo

This project controls the legs of the ROBOTIS OP3 humanoid in MuJoCo: analytic leg IK, a parametric walking gait, IMU balance feedback, ZMP and CoM monitoring, fall detection, and a PPO training setup. **Head and arm control are left out.** Those 8 servos hold a fixed posture: arms down, head level.

Everything below is based on the model metadata dump (`Model: op3 scene`, 20 actuators, 21 joints, 22 bodies, 51 geoms, dt 0.002 s). The numbers were checked against `op3.xml` from `mujoco_menagerie/robotis_op3`.

---

## 1. What the metadata says, and what it means for the build

| Metadata item | Value | What it means for the build |
|---|---|---|
| Joint 0 | `type 0` (free), qpos 0–6, dof 0–5 | The base floats. The robot is not fixed to the world, so balance is a real problem. qpos[0:3] is the position and qpos[3:7] is the wxyz quaternion. |
| Joints 1–20 | `type 3` (hinge), qpos 7–26, dof 6–25 | 20 revolute servos (Dynamixel XM430). 12 are legs: **joints 9–20 / qpos 15–26 / actuators 8–19**. |
| `limited: False`, `range: None` | every hinge | **The simulator has no joint limits.** Limits are enforced in software (`config/robot.yaml → joint_limits`, `JointController`). |
| Actuators 0–19 | ctrlrange ±π, same order as hinges | Position servos. `ctrl[i]` is a target angle in rad. From op3.xml: `kp = 21.1`, **force limit ±5 Nm**, joint damping 1.084, armature 0.045. |
| Sensors | **none** | There is no IMU and no foot sensing. `build_model()` adds gyro, accelerometer and framequat on the `torso` site, plus touch sensors under each foot. It uses `MjSpec`, so the menagerie files are not changed. |
| Sites | `torso` only | This is the IMU mount point, aligned with `body_link`. |
| Geoms | 51: floor plus 50 robot geoms (unnamed) | Visual meshes, collision meshes (`*c` names) and **two thin boxes per foot** (127 × 78 mm footprint). Only the boxes touch the floor in practice. |
| Timestep | 0.002 s (500 Hz) | The controller runs at 8 ms (125 Hz, the OP3's real control period), which is 4 physics substeps per control step. |
| Keyframes | 0 | There is no standing pose. `reset_to_stand()` computes one with IK and puts the soles on the floor. `scripts/reset_robot.py --xml` prints a `<keyframe>` you can paste into the model. |
| Mass | 3.147 kg (torso 1.349 kg, each leg ≈ 0.59 kg) | Each leg is almost 19 % of the robot's mass, so the CoM shifts a lot when a leg swings. The gait sways the torso over the stance foot to compensate. |

The first line of the dump (`scene\00world\00body_link…`) is MuJoCo's names buffer: every name, separated by null bytes. The empty entries are the unnamed geoms.

### Leg kinematics (from op3.xml)

```
body_link ─(0, ±0.035, 0)─► hip_yaw   axis −z
          ─(−0.024, 0, −0.0285)─► hip_roll  axis −x
          ─(0.0241, ±0.019, 0)─► hip_pitch axis +y (L) / −y (R)
          ─(0, 0, −0.11015)─► knee      axis +y (L) / −y (R)       thigh 110.15 mm
          ─(0, 0, −0.110)──► ank_pitch axis −y (L) / +y (R)       shank 110.0 mm
          ─(−0.0241, ∓0.019, 0)─► ank_roll  axis +x
          ─► sole 30.5 mm below the ankle-roll axis
```

* The hip and ankle axes do not intersect: there is a 24.1 mm x-offset and a 19 mm y-offset between the roll and pitch axes. The IK handles both exactly. The y-offsets cancel between hip and ankle.
* **The pitch axes are mirrored.** A left-leg pitch command has to be negated for the right leg. The IK hides this, and balance feedback works on foot targets so the signs stay correct.
* Leg length from hip roll to ankle roll is 220 mm. Standing uses a 200 mm hip height (knees bent about 0.9 rad), which puts the torso about 0.255 m off the floor.

### Servo realism

`kp = 21.1` with a 5 Nm cap is soft. Standing makes the knees sag about 0.03 rad under gravity, which tips the torso back about 0.05 rad. The controller deals with this by calibrating its attitude reference after the robot settles. Feed-forward gravity compensation is not included.

---

## 2. Architecture (head and arms excluded)

```
 GaitGenerator ──foot targets──► BalanceController ──► LegController (IK) ──► JointController ──► MuJoCo
  (phase, sway,        ▲          (ankle + hip PID       12 joint angles        clamp, rate-limit,
   swing, steps)       │           on IMU pitch/roll)                            hold head/arms
                       │                                                                │
                ImuProcessor ◄── gyro / acc / quat on torso site ◄──────────────────────┘
                CenterOfMass, ZMPCalculator ◄── contacts       FallDetector ──► MotionController (STAND/WALK/FALLEN)
```

| File | Role |
|---|---|
| `motion/joint_control.py` | Model loading with sensors added, name→index maps, servo targets with software limits and rate limiting, fixed head/arm posture |
| `motion/leg_control.py` | Exact analytic 6-DOF leg IK (checked against MuJoCo FK to 1e-16 m), torso-lean handling |
| `motion/gait_generator.py` | Parametric walk: period, double-support ratio, step x/y/yaw, foot lift, lateral sway, start/stop ramp |
| `motion/motion_controller.py` | Ties everything together at 125 Hz; heading hold; standing reset |
| `balancing/imu_processing.py` | Roll/pitch/yaw from framequat (sim) or a complementary filter (real robot), gyro low-pass, optional noise |
| `balancing/center_of_mass.py` | Whole-body CoM, CoM velocity, foot contacts, support polygon, stability margin |
| `balancing/zmp_calculator.py` | Measured ZMP (contact CoP), LIPM ZMP, capture point |
| `balancing/pid_controller.py` | PID with gyro-as-derivative input, filtered D term, anti-windup |
| `balancing/balance_controller.py` | Ankle strategy (foot pitch/roll) and hip strategy (foot shift), optional ZMP term |
| `balancing/fall_detection.py` | STABLE / WARNING / FALLEN with fall direction |
| `training/*` | SB3 pipeline (CPU): Gymnasium env (residual or absolute 12-D action), 49-D observation, rewards, termination, PPO train/evaluate |
| `assets/robots/robotis_op3/op3_constants.py` | mjlab robot config: fixes the menagerie model (actuators, joint ranges, sensors, geom names, foot sites) |
| `tasks/velocity/*` | mjlab pipeline (GPU): velocity-tracking task, MDP terms, runner, OP3 config `Robotis-OP3-Flat` |

---

## 3. Results in simulation (MuJoCo 3.x/4.x, implicitfast integrator)

`python scripts/test_joints.py`
* IK vs FK: max error 1.1e-16 m over 1000 random foot targets.
* All 12 leg servos track a 0.3 rad step within 0.3 s (robot held in the air).

`python scripts/launch_simulation.py --headless`, 10 s of walking after 2 s standing:

| Command | Distance | Lateral drift | Max roll | Torso height |
|---|---|---|---|---|
| step_x 0.03 m, 0.6 s period | 1.15 m (≈ 0.115 m/s) | 0.01 m | 0.040 rad | 0.250–0.259 m |
| step_x 0.04 m | 1.43 m (≈ 0.14 m/s) | 0.005 m | 0.049 rad | 0.251–0.260 m |
| step_yaw 0.1 rad/step | turns about 190° in 10 s | – | – | – |

### Balance tuning: largest 0.1 s push on the torso that the robot survives

| Situation | Balance off | Balance on |
|---|---|---|
| Standing, forward push | 16 N | 16 N |
| Standing, lateral push | 18 N | 18 N |
| Walking, forward push | 14 N | **18 N** |
| Walking, lateral push | 10 N | **16 N** |

The gains come from a sweep. Ankle P + D (gyro) helped. The integral terms and the hip-shift P term *reduced* push tolerance, so they default to 0 but are still in `BalanceGains`. With a 10 N push while walking, the robot recovers with balance on and falls without it (logs in `experiments/balance_tests/`).

The CoM-in-support-polygon margin goes negative during single support. That is expected for dynamic walking: the ZMP, not the CoM projection, is the stability criterion there, and both are logged.

---

## 4. Usage

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git   # provides robotis_op3/

python scripts/test_joints.py                       # model + IK + servo checks
python scripts/reset_robot.py --xml                 # standing pose / keyframe
python scripts/launch_simulation.py                 # viewer: stand, then walk
python scripts/launch_simulation.py --headless --push 10            # balance test, writes CSV
python scripts/launch_simulation.py --headless --push 10 --no-balance

python -m src.training.evaluate --baseline          # gait-only baseline in the RL env
python -m src.training.train --timesteps 2000000    # PPO, residual on top of the gait
python -m src.training.evaluate --model logs/sb3/op3_walk/<date_time>/model_final.zip --render
```

On macOS the viewer needs `mjpython scripts/launch_simulation.py`.

---

## 5. GPU training with mjlab + RSL-RL (unitree_rl_mjlab layout)

There is a second training pipeline, laid out like [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab). It runs thousands of robots in parallel on a GPU with MuJoCo Warp and trains with RSL-RL PPO. The policy learns joint targets directly; it does **not** start from the hand-tuned gait.

```
src/assets/robots/robotis_op3/op3_constants.py   robot: actuators, keyframe, collisions, action scale
src/tasks/__init__.py                            auto-registers every task package
src/tasks/velocity/velocity_env_cfg.py           base task: observations, rewards, events, curriculum
src/tasks/velocity/mdp/                          extra MDP terms (phase, feet_gait, posture hold, …)
src/tasks/velocity/rl/runner.py                  PPO runner + ONNX export at every save
src/tasks/velocity/config/op3/                   OP3 task "Robotis-OP3-Flat": env_cfgs.py, rl_cfg.py
scripts/train.py | play.py | list_envs.py        same command-line interface as unitree_rl_mjlab
logs/rsl_rl/op3_velocity/<date_time>/            model_<iter>.pt, policy.onnx, params/*.yaml
```

```bash
python -m venv venv-mjlab && source venv-mjlab/bin/activate
pip install -r requirements-mjlab.txt

python scripts/list_envs.py
python scripts/train.py Robotis-OP3-Flat --env.scene.num-envs 4096          # GPU
python scripts/train.py Robotis-OP3-Flat --env.scene.num-envs 16 --agent.max-iterations 5   # CPU smoke test
python scripts/train.py Robotis-OP3-Flat --env.scene.num-envs 4096 --agent.resume True
python scripts/play.py  Robotis-OP3-Flat --checkpoint-file logs/rsl_rl/op3_velocity/<date_time>/model_6000.pt
python scripts/play.py  Robotis-OP3-Flat --agent zero                       # default pose, no policy
tensorboard --logdir logs
```

What is OP3-specific compared with the Unitree G1 config:
* **Actions:** 12 leg joints only. Head and arm servos are actuated but get no actions; a reset event (`hold_default_posture`) keeps them at the arms-down pose.
* **Action scale:** 0.237 rad per unit (effort ÷ stiffness). Unitree's 0.25 × effort ÷ stiffness would give only 0.059 rad with these soft servos.
* **Model fixes in `get_spec()`:** XML actuators replaced, joint ranges added, IMU and angular-momentum sensors added, collision geoms named, foot sites added.
* **Scaled to a 3 kg robot:** command speeds up to 0.3 m/s (curriculum starts at 0.15), velocity-tracking std 0.1 m/s, foot clearance 3 cm, pushes ±0.15 m/s, gait period 0.6 s, control step 8 ms.
* **Flat ground only** for now. No rough-terrain task and no motion-tracking (imitation) task.

Checked here on CPU: the task builds, arms hold their pose, the robot stands with zero actions, training runs and writes checkpoints, ONNX and params, resume works, and play loads a checkpoint. CPU speed is about 300 steps/s, so real training needs a GPU. **No full training run has been done.**

## 6. How to take this further

1. **Train residuals.** The PPO pipeline has been smoke-tested. It runs, saves checkpoints and evaluates, but no full training run has been done. Turn on `push` in `training.yaml` for robustness.
2. **Feed-forward gravity compensation.** Add `tau_ff / kp` to the servo targets to remove the knee sag and allow a more upright posture.
3. **Sim-to-real.** Switch `ImuProcessor(mode="complementary")`, add gyro and accelerometer noise, drop the privileged velocity observation (`privileged=False`), randomize friction, mass and `kp`, and add a one-step action delay.
4. **ZMP preview control.** Replace the sinusoidal sway with a LIPM preview controller that tracks a planned ZMP. `ZMPCalculator` already gives the measured ZMP for feedback.
5. **Fall recovery and get-up.** These need the arms, so they come later if arm control is added back. `FallDetector.direction` already reports which way the robot falls.
=======
# Humanoid_Robot
>>>>>>> f285656fd908106d61b747d8164d7458ce72c536
