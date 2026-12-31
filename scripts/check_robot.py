"""Headless / WebRTC smoke test for Microduck USD on Isaac Sim 4.5 + Isaac Lab 2.1.0."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test Microduck USD in Isaac Lab 2.1.0.")
    parser.add_argument("--usd", type=str, required=True, help="Path to USD asset.")
    parser.add_argument("--steps", type=int, default=200, help="Simulation steps to run.")
    parser.add_argument("--num_envs", type=int, default=2, help="Number of test environments.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass

        from microduck_isaaclab.assets import make_microduck_articulation_cfg
        from microduck_isaaclab.layout import JOINT_NAMES

        sim_cfg = sim_utils.SimulationCfg(
            dt=0.005,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        )
        sim = sim_utils.SimulationContext(sim_cfg)

        @configclass
        class SmokeSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
            sky_light = AssetBaseCfg(
                prim_path="/World/skyLight",
                spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.95, 1.0)),
            )
            robot = make_microduck_articulation_cfg(usd_path=args.usd, init_pos=(0.0, 0.0, 0.16))

        scene = InteractiveScene(SmokeSceneCfg(num_envs=args.num_envs, env_spacing=1.5))
        sim.reset()

        robot = scene["robot"]
        print(f"[check_robot] Joints ({len(robot.joint_names)}): {robot.joint_names}")
        missing = [n for n in JOINT_NAMES if n not in robot.joint_names]
        if missing:
            raise RuntimeError(f"Missing expected mouth-v1 joints: {missing}")

        masses = robot.data.default_mass[0].sum().item()
        print(f"[check_robot] Total mass (env 0): {masses:.4f} kg")

        target = robot.data.default_joint_pos.clone()
        for step in range(args.steps):
            robot.set_joint_position_target(target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_cfg.dt)
            if not torch.isfinite(robot.data.root_pos_w).all():
                raise RuntimeError(f"NaN/Inf detected in root_pos_w at step {step}!")

        final_z = robot.data.root_pos_w[0, 2].item()
        print(f"[check_robot] PASS after {args.steps} steps. Final root z = {final_z:.4f} m")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
