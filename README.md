# DuckLab — Microduck on Isaac Lab 3.1.0 (`uv`)

Isaac Lab **3.1.0** external project for **Microduck** bipedal walking and closed-loop **snowboarding** RL training, aligned with the `mouth-v1` (65-D obs → 15 actions, 50 Hz) policy contract and **BAM M6** actuator model from `microduck_rl`.

Managed completely with **`uv`** and **Python 3.12** (zero conda dependency, zero pollution of other environments).

## Key Highlights (Isaac Lab 3.1.0)

- **Multi-backend physics preset** (`tasks/physics_preset.py`):
  - Default: **`newton_mjwarp`** (Newton / NVIDIA Warp — **Kit-less**, no Isaac Sim required for training!)
  - Optional: **`ovphysx`** (standalone PhysX without Kit)
  - Optional: **`isaacsim_physx`** (Isaac Sim 6.3 PhysX backend via `--extra ov`)
- **Pure-PyTorch BAM M6 actuator** (`actuators/bam_m6.py`): battery sag, voltage control, back-EMF, Coulomb/Stribeck/load friction DR, 3–6 step command delay, metal-gear 1 A current limit.
- **Anisotropic snowboard force model** (`physics/snowboard_forces.py`): low forward drag along `+x`, strong lateral edge carving resistance along `+y` growing with roll/edge angle.

## Project Layout

```text
DuckLab/
├── assets/microduck/                  # robot_groundcontact.xml + 86 STL meshes
├── config/extension.toml              # Extension metadata (optional for Kit)
├── source/microduck_isaaclab/
│   └── microduck_isaaclab/
│       ├── layout.py                  # mouth-v1 (65D / 15A) single source of truth
│       ├── actuators/                 # BAM M6 PyTorch core + Isaac Lab ActuatorBase wrapper
│       ├── assets/                    # ArticulationCfg & parametric SnowboardCfg
│       ├── physics/                   # Anisotropic snowboard drag & edging force model
│       └── tasks/
│           ├── physics_preset.py      # Isaac Lab 3.1.0 multi-backend preset (Newton/OvPhysX/IsaacSim)
│           ├── mdp/                   # Shared obs, rewards, events
│           ├── velocity/              # Microduck-Velocity-Flat-v0
│           └── snowboard/             # Microduck-Snowboard-Slope-v0
├── scripts/
│   ├── convert_mjcf.py                # Optional (Isaac Sim / USD): MJCF -> USD
│   ├── build_snowboard_usd.py         # Optional (Isaac Sim / USD): attach snowboard + D6 loop
│   ├── check_robot.py                 # Smoke test (supports headless / Newton / USD)
│   ├── train.py                       # RSL-RL training (uv + Isaac Lab 3.1.0)
│   ├── play.py                        # Policy replay
│   └── export_onnx.py                 # Export [1,65]->[1,15] ONNX with normalizer
└── tests/                             # Pure-Python / PyTorch unit tests (no GPU/Isaac Sim needed)
```

## 1. Lightweight Local Setup (`uv`, Unit Tests Only)

```bash
cd DuckLab
uv venv --python 3.12 .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
pytest tests/ -v
```

## 2. Server Setup (Linux + CUDA GPU, `uv` + Isaac Lab 3.1.0)

Recommended server layout (keep `IsaacLab` and `Ducklab` as sibling directories):

```text
~/PanYiWei/
├── IsaacLab/    # v3.1.0
└── Ducklab/     # this repo
```

> Make sure conda `base` is deactivated (`conda deactivate`) before running commands, or invoke `.venv/bin/python` explicitly so tests never fall back to Anaconda's Python.

### Setup with Newton Backend + Lightweight MJCF Importer (Recommended)

```bash
cd ~/PanYiWei/IsaacLab

# Install Isaac Lab 3.1.0 + lightweight MJCF->USD importer (no full Isaac Sim needed)
uv sync --extra importers

# Mount Ducklab into IsaacLab/.venv (note: re-run this after any `uv sync`)
uv pip install --python .venv/bin/python -e ~/PanYiWei/Ducklab"[dev]"

# Run unit tests (should report 11 passed)
.venv/bin/python -m pytest ~/PanYiWei/Ducklab/tests/ -v
```

### Optional: Full Isaac Sim 6.3 / OvPhysX Backend

```bash
cd ~/PanYiWei/IsaacLab
uv sync --extra ov
uv pip install --python .venv/bin/python -e ~/PanYiWei/Ducklab"[dev]"
```

## 3. Asset Conversion (MJCF → USD + Closed-Loop Snowboard)

> In Isaac Lab 3.1.0, `mujoco_usd_converter` writes a `.usda` inside a generated subfolder (e.g. `robot_groundcontact_2/robot_groundcontact.usda`). Pass the exact printed output path into `build_snowboard_usd.py`.

```bash
cd ~/PanYiWei/IsaacLab

# 1. Convert MJCF -> USD (no AppLauncher / Kit needed)
.venv/bin/python ~/PanYiWei/Ducklab/scripts/convert_mjcf.py \
    --input ~/PanYiWei/Ducklab/assets/microduck/robot_groundcontact.xml \
    --output ~/PanYiWei/Ducklab/assets/microduck/microduck.usd

# 2. Assemble parametric snowboard + compliant loop-closing D6 constraint
.venv/bin/python ~/PanYiWei/Ducklab/scripts/build_snowboard_usd.py \
    --input ~/PanYiWei/Ducklab/assets/microduck/robot_groundcontact_2/robot_groundcontact.usda \
    --output ~/PanYiWei/Ducklab/assets/microduck/microduck_snowboard.usd

# 3. Headless smoke test (checks 15 joints, mass, settling stability)
.venv/bin/python ~/PanYiWei/Ducklab/scripts/check_robot.py \
    --usd ~/PanYiWei/Ducklab/assets/microduck/microduck_snowboard.usd \
    --steps 200 --headless
```

## 4. Training, Replay, Single-Duck Follow (`--watch_env`) & ONNX Export

All scripts share one codebase on **Isaac Lab 3.1.0** and switch physics backends via `--physics`:
- `--physics newton_mjwarp` (default, Kit-less Warp — works on NVIDIA Driver 550 with `warp +cu12` + `torch cu124`)
- `--physics ovphysx` (standalone PhysX without Kit)
- `--physics isaacsim_physx` (Isaac Sim 6.3 RTX color snow visuals; requires Driver ≥ 580 + `uv sync --extra ov`)

By default, visualization shows all parallel environments; pass **`--watch_env <idx>`** to lock a side-rear oblique follow camera onto one specific duck (e.g. `--watch_env 0`).

```bash
# Headless fast training (Newton MJWarp)
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/train.py --task Microduck-Snowboard-Slope-v0 --num_envs 2048 --max_iterations 3000 --physics newton_mjwarp --headless

# Live 3D training in browser (viser) following duck #0:
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/train.py --task Microduck-Snowboard-Slope-v0 --num_envs 64 --max_iterations 500 --physics newton_mjwarp --viz viser --watch_env 0

# Switch to Isaac Sim PhysX RTX (on Driver >= 580 with --extra ov):
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/train.py --task Microduck-Snowboard-Slope-v0 --num_envs 64 --max_iterations 500 --physics isaacsim_physx --watch_env 0

# Replay & record mp4 video following duck #0:
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/play.py --task Microduck-Snowboard-Slope-v0 --num_envs 4 --physics newton_mjwarp --watch_env 0 --video --video_length 300 --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt

# Export ONNX (bakes observation normalizer + layout=mouth-v1 metadata)
cd ~/PanYiWei/IsaacLab && .venv/bin/python ~/PanYiWei/Ducklab/scripts/export_onnx.py --task Microduck-Snowboard-Slope-v0 --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt --output ~/PanYiWei/Ducklab/policy.onnx
```

## 5. Steep & Long Downhill Slope Verification (`scripts/eval_steep_slope.py`)

Test a trained checkpoint on a customizable steep, long downhill track (default **15° slope, 40 m ramp + 10 m runout**) with live and summary metrics (distance, mean/peak speed, survival time, max lateral drift, completion rate):

```bash
# Single duck live 3D visualization in viser (15 deg, 40 m slope)
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_steep_slope.py --checkpoint ~/PanYiWei/IsaacLab/logs/rsl_rl/microduck_snowboard_slope/$(ls -t ~/PanYiWei/IsaacLab/logs/rsl_rl/microduck_snowboard_slope/ | head -n 1)/model_499.pt --slope_deg 15 --ramp_length 40 --num_envs 1 --viz viser

# 32-env headless batch stress test (18 deg, 40 m slope, optional --init_vel / --friction_scale)
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_steep_slope.py --checkpoint ~/PanYiWei/IsaacLab/logs/rsl_rl/microduck_snowboard_slope/$(ls -t ~/PanYiWei/IsaacLab/logs/rsl_rl/microduck_snowboard_slope/ | head -n 1)/model_499.pt --slope_deg 18 --ramp_length 40 --num_envs 32 --headless
```

## 6. Unified Glide + Carving + Edge-Brake Stop (`Microduck-Snowboard-Carve-v0`)

Single command-conditioned policy reusing `mouth-v1` `twist_cmd = [v_cmd, 0, yaw_rate_cmd]` (`v_cmd=0` triggers standing edge-brake stop, `yaw_rate_cmd` steers left/right carving):

```bash
# Train from scratch (or add --resume_checkpoint <slope_model.pt> to warm-start from Slope-v0)
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/train.py --task Microduck-Snowboard-Carve-v0 --num_envs 2048 --max_iterations 1500 --physics newton_mjwarp

# Evaluate scripted 14 s sequence (Straight -> Carve-L -> Carve-R -> Edge-Stop) in viser:
cd ~/PanYiWei/IsaacLab && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_carve_stop.py --checkpoint $(ls -t ~/PanYiWei/IsaacLab/logs/rsl_rl/microduck_snowboard_carve/$(ls -t ~/PanYiWei/IsaacLab/logs/rsl_rl/microduck_snowboard_carve/ | head -n 1)/model_*.pt | head -n 1) --num_envs 1 --viz viser
```

## Tuning the Snowboard

- Board geometry, mass, D6 loop compliance, low isotropic friction: `source/microduck_isaaclab/microduck_isaaclab/assets/snowboard_cfg.py`
- Anisotropic forward drag & lateral edge-carving gain: `source/microduck_isaaclab/microduck_isaaclab/physics/snowboard_forces.py`
