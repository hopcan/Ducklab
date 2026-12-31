"""Replay a trained Microduck RSL-RL checkpoint on Isaac Lab 3.1.0 (uv).

Supports multi-backend switching (``newton_mjwarp``, ``ovphysx``, ``isaacsim_physx``),
optional single-duck follow camera (``--watch_env <idx>``), and ``--video`` mp4 recording.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    from isaaclab.app.sim_launcher import add_launcher_args

    parser = argparse.ArgumentParser(description="Play trained Microduck policy on Isaac Lab 3.1.0.")
    parser.add_argument("--task", type=str, required=True, help="Gym task id.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--num_envs", type=int, default=16, help="Number of playback envs.")
    parser.add_argument(
        "--physics",
        type=str,
        default="newton_mjwarp",
        choices=("newton_mjwarp", "ovphysx", "isaacsim_physx"),
        help="Isaac Lab 3.1.0 physics backend.",
    )
    parser.add_argument(
        "--watch_env",
        type=int,
        default=None,
        help="Optional env index to follow with a side-rear oblique camera (default: global view).",
    )
    parser.add_argument("--video", action="store_true", help="Record an mp4 video via gymnasium RecordVideo.")
    parser.add_argument("--video_length", type=int, default=300, help="Video length in control steps (50 Hz).")
    parser.add_argument("--video_dir", type=str, default="videos/play", help="Output directory for mp4 videos.")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step cap.")
    add_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.video and hasattr(args, "enable_cameras"):
        args.enable_cameras = True

    import gymnasium as gym
    import torch
    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    import microduck_isaaclab.tasks  # noqa: F401
    from microduck_isaaclab.tasks.physics_preset import make_physics_cfg
    from microduck_isaaclab.tasks.viewer_utils import apply_watch_env

    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.physics = make_physics_cfg(args.physics)
    env_cfg.sim.use_newton_actuators = False
    if apply_watch_env(env_cfg.viewer, args.watch_env, args.num_envs):
        print(f"[play] Camera locked onto env_index={args.watch_env} (side-rear oblique follow)")

    with launch_simulation(env_cfg.sim, args):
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

        res = env.get_observations()
        obs = res[0] if isinstance(res, tuple) else res
        step = 0
        max_steps = args.video_length if (args.video and args.max_steps is None) else args.max_steps
        while True:
            if max_steps is not None and step >= max_steps:
                break
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
            step += 1
        env.close()


if __name__ == "__main__":
    main()
