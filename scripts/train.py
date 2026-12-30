"""RSL-RL training entry point for Microduck on Isaac Lab 3.1.0 (uv).

Supports Kit-less Newton (default) as well as OvPhysX and Isaac Sim PhysX backends:
    uv run python scripts/train.py \
        --task Microduck-Snowboard-Slope-v0 --num_envs 2048 --physics newton_mjwarp --headless
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--max_iterations", type=int, default=None, help="Override PPO iterations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--headless", action="store_true", help="Run without a GUI window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Use Isaac Lab 3.1.0 unified launch_simulation context manager when Kit is needed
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
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry
        from rsl_rl.runners import OnPolicyRunner

        import microduck_isaaclab.tasks  # noqa: F401  (registers Gymnasium tasks)
        from microduck_isaaclab.tasks.physics_preset import make_physics_cfg

        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")

        env_cfg.scene.num_envs = args.num_envs
        env_cfg.seed = args.seed
        env_cfg.sim.physics = make_physics_cfg(args.physics)
        agent_cfg.seed = args.seed
        if args.max_iterations is not None:
            agent_cfg.max_iterations = args.max_iterations

        run_dir = Path("logs") / "rsl_rl" / agent_cfg.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir.mkdir(parents=True, exist_ok=True)

        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(run_dir), device=agent_cfg.device)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
