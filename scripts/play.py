"""Replay a trained Microduck checkpoint with RTX WebRTC livestream or --video mp4 recording."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play trained Microduck policy on Isaac Lab 2.1.0.")
    parser.add_argument("--task", type=str, required=True, help="Gym task id.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--num_envs", type=int, default=16, help="Number of playback envs.")
    parser.add_argument("--video", action="store_true", help="Record an mp4 video via RTX camera.")
    parser.add_argument("--video_length", type=int, default=300, help="Video length in control steps (50 Hz).")
    parser.add_argument("--video_dir", type=str, default="videos/play", help="Output directory for mp4 videos.")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step cap.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.video:
        args.enable_cameras = True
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

        render_mode = "rgb_array" if args.video else None
        env = gym.make(args.task, cfg=env_cfg, render_mode=render_mode)

        if args.video:
            video_dir = Path(args.video_dir).resolve()
            video_dir.mkdir(parents=True, exist_ok=True)
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=str(video_dir),
                step_trigger=lambda step: step == 0,
                video_length=args.video_length,
                disable_logger=True,
            )
            print(f"[play] Recording {args.video_length} steps -> {video_dir}")

        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        obs, _ = env.get_observations()
        step = 0
        max_steps = args.video_length if (args.video and args.max_steps is None) else args.max_steps
        while simulation_app.is_running():
            if max_steps is not None and step >= max_steps:
                break
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
            step += 1
        env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
