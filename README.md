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

Recommended server layout (keep `IsaacLab` and `DuckLab` as sibling directories):

```text
~/PanYiWei/
├── IsaacLab/    # v3.1.0
└── DuckLab/     # this repo
```

### Option A: Default Newton Backend (Recommended, No Isaac Sim Required)

```bash
# Install Isaac Lab 3.1.0 into its uv environment
cd ~/PanYiWei/IsaacLab
uv sync

# Mount DuckLab into the same uv environment (editable)
uv pip install -e ~/PanYiWei/DuckLab

# Run unit tests
uv run pytest ~/PanYiWei/DuckLab/tests/ -v

# Sanity check that Isaac Lab CLI works
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --viz newton
```

### Option B: With Isaac Sim 6.3 / OvPhysX Backend (for USD Conversion & Full Kit)

```bash
cd ~/PanYiWei/IsaacLab
uv sync --extra ov
uv pip install -e ~/PanYiWei/DuckLab
```

Or install Isaac Lab 3.1.0 wheel directly inside `DuckLab`'s own `.venv`:

```bash
cd ~/PanYiWei/DuckLab
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "isaaclab[all]==3.1.0" \
  --overrides "https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.1.0/tools/wheel_builder/uv-overrides.txt" \
  --index https://pypi.nvidia.com \
  --torch-backend cu130 \
  --index-strategy unsafe-best-match
uv pip install -e ".[dev]"
```

## 3. Asset Conversion (When Using USD / OvPhysX / IsaacSim PhysX)

```bash
uv run python scripts/convert_mjcf.py \
    --input assets/microduck/robot_groundcontact.xml \
    --output assets/microduck/microduck.usd

uv run python scripts/build_snowboard_usd.py \
    --input assets/microduck/microduck.usd \
    --output assets/microduck/microduck_snowboard.usd

uv run python scripts/check_robot.py \
    --usd assets/microduck/microduck_snowboard.usd --headless
```

## 4. Training, Replay & ONNX Export

```bash
# Baseline walking (Newton MJWarp backend by default, 50 Hz)
uv run python scripts/train.py \
    --task Microduck-Velocity-Flat-v0 --num_envs 2048 --physics newton_mjwarp --headless

# Snowboard straight-glide on graded slopes
uv run python scripts/train.py \
    --task Microduck-Snowboard-Slope-v0 --num_envs 2048 --physics newton_mjwarp --headless

# Switch to OvPhysX or IsaacSim PhysX without changing code:
uv run python scripts/train.py \
    --task Microduck-Snowboard-Slope-v0 --num_envs 2048 --physics ovphysx --headless

# Replay
uv run python scripts/play.py \
    --task Microduck-Snowboard-Slope-v0 --num_envs 16 \
    --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt

# Export ONNX (bakes observation normalizer + layout=mouth-v1 metadata)
uv run python scripts/export_onnx.py \
    --task Microduck-Snowboard-Slope-v0 \
    --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt \
    --output policy.onnx
```

## Tuning the Snowboard

- Board geometry, mass, D6 loop compliance, low isotropic friction: `source/microduck_isaaclab/microduck_isaaclab/assets/snowboard_cfg.py`
- Anisotropic forward drag & lateral edge-carving gain: `source/microduck_isaaclab/microduck_isaaclab/physics/snowboard_forces.py`
