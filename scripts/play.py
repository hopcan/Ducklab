"""Replay a trained Microduck RSL-RL checkpoint on Isaac Lab 3.1.0 (uv).

Usage:
    uv run python scripts/play.py \
        --task Microduck-Snowboard-Slope-v0 --num_envs 16 --physics newton_mjwarp \
        --checkpoint logs/rsl_rl/microduck_snowboard_slope/<run>/model_<iter>.pt
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--headless", action="store_true", help="Run without a GUI window.")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional step cap for headless smoke runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from contextlib import nullcontext

    if args.physics == "isaacsim_physx":
        from isaaclab.app import launch_simulation
        from isaaclab.sim import SimulationCfg
        from microduck_isaaclab.tasks.physics_preset import make_physics_cfg

        sim_ctx = launch_simulation(SimulationCfg(physics=make_physics_cfg(args.physics)), args)
    else:
        sim_ctx = nullcontext()

    with sim_ctx:
        import gymnasium as gym
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry
        from rsl_rl.runners import OnPolicyRunner

        import microduck_isaaclab.tasks  # noqa: F401
        from microduck_isaaclab.tasks.physics_preset import make_physics_cfg

        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.sim.physics = make_physics_cfg(args.physics)

        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        obs, _ = env.get_observations()
        step = 0
        while True:
            if args.max_steps is not None and step >= args.max_steps:
                break
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
            step += 1
        env.close()


if __name__ == "__main__":
    main()
