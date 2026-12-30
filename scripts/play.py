"""Replay a trained Microduck RSL-RL checkpoint in Isaac Sim.

Usage:
    /path/to/IsaacLab/isaaclab.sh -p scripts/play.py \
        --task Microduck-Snowboard-Slope-v0 --num_envs 16 \
        --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play trained Microduck policy.")
    parser.add_argument("--task", type=str, required=True, help="Gym task id.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--num_envs", type=int, default=16, help="Number of playback envs.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import gymnasium as gym
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry
        from rsl_rl.runners import OnPolicyRunner

        import microduck_isaaclab.tasks  # noqa: F401

        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        env_cfg.scene.num_envs = args.num_envs

        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        obs, _ = env.get_observations()
        while simulation_app.is_running():
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
        env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
