# DuckLab (`isaaclab-2.x` 分支 — Isaac Sim 4.5 + Isaac Lab 2.1.0 RTX 彩色雪地版)

本分支专为 **NVIDIA Driver 550（CUDA 12.4）+ Isaac Sim 4.5 + Isaac Lab 2.1.0** 定制，提供完整彩色 RTX 渲染、雪白斜坡 PBR 材质 + 天空光照、WebRTC 远程实时观看及 `--video` 一键录制 `.mp4` 演示视频。

> 若需使用免 Isaac Sim 的 **Isaac Lab 3.1.0 + Newton (MJWarp)**，请切回 `main` 分支。

## 1. 服务器独立环境安装（不干扰现有 `~/PanYiWei/IsaacLab` 3.1.0）

建议在服务器新建独立目录 `~/PanYiWei/IsaacLab_2x` 和独立 Python 3.10 环境（`uv` 隔离）：

```bash
# 1. 新建独立 IsaacLab v2.1.0 目录与 Python 3.10 虚拟环境
cd ~/PanYiWei && git clone --branch v2.1.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git IsaacLab_2x && cd IsaacLab_2x && uv venv --python 3.10 .venv

# 2. 在该 .venv 中安装 PyTorch (CUDA 12.4) + Isaac Sim 4.5.0
cd ~/PanYiWei/IsaacLab_2x && uv pip install --python .venv/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
cd ~/PanYiWei/IsaacLab_2x && uv pip install --python .venv/bin/python "isaacsim[all,extscache]==4.5.0" --extra-index-url https://pypi.nvidia.com

# 3. 安装 Isaac Lab 2.1.0 + rsl_rl
cd ~/PanYiWei/IsaacLab_2x && source .venv/bin/activate && ./isaaclab.sh --install rsl_rl

# 4. 切换 Ducklab 到 isaaclab-2.x 分支并挂载进 .venv
cd ~/PanYiWei/Ducklab && git fetch && git checkout isaaclab-2.x && git pull
cd ~/PanYiWei/IsaacLab_2x && uv pip install --python .venv/bin/python -e ~/PanYiWei/Ducklab"[dev]"

# 5. 跑全套单元测试（14 passed）
cd ~/PanYiWei/IsaacLab_2x && .venv/bin/python -m pytest ~/PanYiWei/Ducklab/tests/ -v
```

## 2. 资产转换与单板闭环装配（彩色蓝色单板）

```bash
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/convert_mjcf.py --input ~/PanYiWei/Ducklab/assets/microduck/robot_groundcontact.xml --output ~/PanYiWei/Ducklab/assets/microduck/microduck.usd --headless
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/build_snowboard_usd.py --input ~/PanYiWei/Ducklab/assets/microduck/microduck.usd --output ~/PanYiWei/Ducklab/assets/microduck/microduck_snowboard.usd --headless
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/check_robot.py --usd ~/PanYiWei/Ducklab/assets/microduck/microduck_snowboard.usd --steps 200 --headless
```

## 3. 训练、WebRTC 实时观看 & 一键录 `.mp4`

**高速无头训练（推荐正式训练用）：**
```bash
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/train.py --task Microduck-Snowboard-Slope-v0 --num_envs 2048 --max_iterations 3000 --headless
```

**训练时 WebRTC 远程实时看彩色 RTX 画面：**
```bash
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/train.py --task Microduck-Snowboard-Slope-v0 --num_envs 64 --max_iterations 500 --headless --livestream 2
```

**回放并一键录制彩色雪地 `.mp4` 演示视频（无需显示器）：**
```bash
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/play.py --task Microduck-Snowboard-Slope-v0 --num_envs 4 --headless --video --video_length 300 --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt
```
视频自动保存在 `videos/play/`，下载到本地即可直接播放。

## 4. 导出真机 ONNX（`[1, 65] -> [1, 15]`）

```bash
cd ~/PanYiWei/IsaacLab_2x && CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/export_onnx.py --task Microduck-Snowboard-Slope-v0 --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt --output ~/PanYiWei/Ducklab/policy.onnx
```
