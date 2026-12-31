"""RSL-RL training entry point for Microduck on Isaac Lab 3.1.0 (uv).

Supports multi-backend switching (``newton_mjwarp``, ``ovphysx``, ``isaacsim_physx``)
and optional single-duck follow camera (``--watch_env <idx>``).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    from isaaclab.app.sim_launcher import add_launcher_args

    parser = argparse.ArgumentParser(description="Train Microduck policy with RSL-RL on Isaac Lab 3.1.0.")
    parser.add_argument("--task", type=str, required=True, help="Gym task id.")
    parser.add_argument("--num_envs", type=int, default=2048, help="Parallel environments.")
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
    parser.add_argument("--max_iterations", type=int, default=None, help="Override PPO iterations.")
    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default=None,
        help="Optional .pt checkpoint path to warm-start / fine-tune (e.g. Slope-v0 -> Carve-v0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    add_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import gymnasium as gym
    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    import microduck_isaaclab.tasks  # noqa: F401  (registers Gymnasium tasks)
    from microduck_isaaclab.tasks.physics_preset import make_physics_cfg
    from microduck_isaaclab.tasks.viewer_utils import apply_watch_env

    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.physics = make_physics_cfg(args.physics)
    env_cfg.sim.use_newton_actuators = False
    if apply_watch_env(env_cfg.viewer, args.watch_env, args.num_envs):
        print(f"[train] Camera locked onto env_index={args.watch_env} (side-rear oblique follow)")

    agent_cfg.seed = args.seed
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations

    run_dir = Path("logs") / "rsl_rl" / agent_cfg.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    with launch_simulation(env_cfg.sim, args):
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(run_dir), device=agent_cfg.device)
        if args.resume_checkpoint:
            print(f"[train] Warm-starting policy from checkpoint: {args.resume_checkpoint}")
            runner.load(args.resume_checkpoint)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
