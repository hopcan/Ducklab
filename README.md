# Microduck Isaac Lab (`microduck_isaaclab`)

Isaac Lab 2.x external project for **Microduck** bipedal walking and closed-loop **snowboarding** RL training, aligned with the `mouth-v1` (65-D obs → 15 actions, 50 Hz) policy contract and **BAM M6** actuator model from `microduck_rl`.

## Project Layout

```text
microduck_isaaclab/
├── assets/microduck/                  # robot_groundcontact.xml + 86 STL meshes
├── config/extension.toml              # Isaac Sim extension metadata
├── source/microduck_isaaclab/
│   └── microduck_isaaclab/
│       ├── layout.py                  # mouth-v1 (65D / 15A) single source of truth
│       ├── actuators/                 # BAM M6 PyTorch core + Isaac Lab ActuatorBase wrapper
│       ├── assets/                    # ArticulationCfg & parametric SnowboardCfg
│       ├── physics/                   # Anisotropic snowboard drag & edging force model
│       └── tasks/                     # Velocity-Flat & Snowboard-Slope tasks + RSL-RL cfgs
├── scripts/
│   ├── convert_mjcf.py                # Server: MJCF -> USD
│   ├── build_snowboard_usd.py         # Server: attach snowboard + loop-closing D6 constraint
│   ├── check_robot.py                 # Server: headless smoke test
│   ├── train.py                       # Server: RSL-RL training
│   ├── play.py                        # Server: policy replay
│   └── export_onnx.py                 # Server: export [1,65]->[1,15] ONNX with normalizer
└── tests/                             # Pure-Python / PyTorch unit tests
```

## Server Setup (Linux + CUDA GPU)

> Assumes **Isaac Sim 4.5 / 5.0** and **Isaac Lab 2.x** are installed (via `isaaclab.sh` / conda / venv).

```bash
# 1. Install this package in editable mode into Isaac Lab's Python
/path/to/IsaacLab/isaaclab.sh -p -m pip install -e .

# 2. Convert MJCF -> USD
/path/to/IsaacLab/isaaclab.sh -p scripts/convert_mjcf.py \
    --input assets/microduck/robot_groundcontact.xml \
    --output assets/microduck/microduck.usd

# 3. Assemble parametric snowboard + loop-closing D6 joint
/path/to/IsaacLab/isaaclab.sh -p scripts/build_snowboard_usd.py \
    --input assets/microduck/microduck.usd \
    --output assets/microduck/microduck_snowboard.usd

# 4. Run physics & closed-loop smoke test (checks joint count, mass, settling stability)
/path/to/IsaacLab/isaaclab.sh -p scripts/check_robot.py \
    --usd assets/microduck/microduck_snowboard.usd --headless
```

## Training & Evaluation

```bash
# Baseline walking (65-D obs -> 15 actions, 50 Hz, BAM M6)
/path/to/IsaacLab/isaaclab.sh -p scripts/train.py \
    --task Microduck-Velocity-Flat-v0 --num_envs 2048 --headless

# Snowboard straight-glide on graded slopes
/path/to/IsaacLab/isaaclab.sh -p scripts/train.py \
    --task Microduck-Snowboard-Slope-v0 --num_envs 2048 --headless

# Replay
/path/to/IsaacLab/isaaclab.sh -p scripts/play.py \
    --task Microduck-Snowboard-Slope-v0 --num_envs 16 \
    --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt

# Export ONNX (bakes observation normalizer + layout metadata)
/path/to/IsaacLab/isaaclab.sh -p scripts/export_onnx.py \
    --task Microduck-Snowboard-Slope-v0 \
    --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt \
    --output policy.onnx
```

## Tuning the Snowboard

Edit defaults in `source/microduck_isaaclab/microduck_isaaclab/assets/snowboard_cfg.py` (length, width, thickness, mass, D6 stiffness/damping, low isotropic friction) and `physics/snowboard_forces.py` (forward drag, lateral slip damping, edge-angle carving gain), then re-run `scripts/build_snowboard_usd.py`.

## Unit Tests (No Isaac Sim Required)

```bash
pip install numpy torch pytest
pytest tests/ -v
```
