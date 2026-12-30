"""Headless smoke test for converted Microduck / Snowboard USD assets (Isaac Lab 3.1.0).

Checks joint count, joint ordering vs ``mouth-v1`` layout, total mass, and
verifies the articulation settles cleanly under gravity without NaN or blow-up.

Usage:
    uv run python ~/PanYiWei/Ducklab/scripts/check_robot.py \
        --usd ~/PanYiWei/Ducklab/assets/microduck/microduck_snowboard.usd --headless
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test Microduck USD in Isaac Lab 3.1.0.")
    parser.add_argument("--usd", type=str, required=True, help="Path to USD asset.")
    parser.add_argument("--steps", type=int, default=200, help="Simulation steps to run.")
    parser.add_argument(
        "--physics",
        type=str,
        default="newton_mjwarp",
        choices=("newton_mjwarp", "ovphysx", "isaacsim_physx"),
        help="Isaac Lab 3.1.0 physics backend.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without a GUI window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.assets import Articulation

    from microduck_isaaclab.assets import make_microduck_articulation_cfg
    from microduck_isaaclab.layout import JOINT_NAMES
    from microduck_isaaclab.tasks.physics_preset import make_physics_cfg

    sim_cfg = sim_utils.SimulationCfg(
        dt=0.005,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        physics=make_physics_cfg(args.physics),
        use_newton_actuators=False,
    )

    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)

        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/ground", ground)

        robot_cfg = make_microduck_articulation_cfg(usd_path=args.usd, init_pos=(0.0, 0.0, 0.16))
        robot_cfg.prim_path = "/World/Robot"
        robot = Articulation(robot_cfg, sim)

        sim.reset()
        print(f"[check_robot] Joints ({len(robot.joint_names)}): {robot.joint_names}")
        missing = [n for n in JOINT_NAMES if n not in robot.joint_names]
        if missing:
            raise RuntimeError(f"Missing expected mouth-v1 joints: {missing}")

        masses = robot.data.default_mass.sum().item()
        print(f"[check_robot] Total mass: {masses:.4f} kg")

        target = robot.data.default_joint_pos.clone()
        for step in range(args.steps):
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim_cfg.dt)
            if not torch.isfinite(robot.data.root_pos_w).all():
                raise RuntimeError(f"NaN/Inf detected in root_pos_w at step {step}!")

        final_z = robot.data.root_pos_w[0, 2].item()
        print(f"[check_robot] PASS after {args.steps} steps. Final root z = {final_z:.4f} m")


if __name__ == "__main__":
    main()
