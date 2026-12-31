"""Evaluate a trained Microduck snowboard policy on a steep, long downhill slope (Isaac Lab 3.1.0).

Supports both single-duck live visualization (``--num_envs 1 --viz viser``) and
batch headless stress testing (``--num_envs 32 --headless``) with live & summary metrics.

Examples:
    # Single duck on 15 deg, 40 m slope with viser 3D visualization
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_steep_slope.py \
        --checkpoint <path/to/model_499.pt> --slope_deg 15 --ramp_length 40 --num_envs 1 --viz viser

    # 32-env headless stress test on 18 deg, 40 m slope
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_steep_slope.py \
        --checkpoint <path/to/model_499.pt> --slope_deg 18 --ramp_length 40 --num_envs 32 --headless
"""

from __future__ import annotations

import argparse
import math


def parse_args() -> argparse.Namespace:
    from isaaclab.app.sim_launcher import add_launcher_args

    parser = argparse.ArgumentParser(description="Evaluate Microduck snowboard policy on a steep long slope.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained RSL-RL .pt checkpoint.")
    parser.add_argument("--task", type=str, default="Microduck-Snowboard-Slope-v0", help="Gym task id.")
    parser.add_argument("--slope_deg", type=float, default=15.0, help="Slope angle in degrees (default: 15.0).")
    parser.add_argument("--ramp_length", type=float, default=40.0, help="Downhill ramp length [m] (default: 40.0).")
    parser.add_argument(
        "--runout_length",
        type=float,
        default=0.0,
        help="Optional flat runout [m] (keep 0.0 for pure convex zero-gap collision in MJWarp).",
    )
    parser.add_argument("--track_width", type=float, default=12.0, help="Track width [m] (default: 12.0).")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel evaluation envs.")
    parser.add_argument("--duration_s", type=float, default=30.0, help="Maximum evaluation duration [s].")
    parser.add_argument(
        "--init_vel",
        type=float,
        default=0.0,
        help="Optional initial downhill tangential speed [m/s] (0.0 = pure gravity start).",
    )
    parser.add_argument(
        "--friction_scale",
        type=float,
        default=1.0,
        help="Multiplier for terrain friction and anisotropic snow drag (stress testing).",
    )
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
        help="Optional env index for side-rear oblique follow camera.",
    )
    add_launcher_args(parser)
    return parser.parse_args()


def _configure_steep_slope_env(env_cfg, args) -> float:
    """Override slope cuboid, events, and friction on ``env_cfg`` for steep long evaluation.

    Uses the exact same static cuboid lane builder as training (single lane at ``--slope_deg``)
    so MJWarp box contact matches training physics to 0.000 mm.
    Returns the target completion distance ``goal_distance_m``.
    """
    import copy

    from microduck_isaaclab.assets import DEFAULT_SNOWBOARD_CFG
    from microduck_isaaclab.physics import SnowboardForceCfg
    from microduck_isaaclab.tasks.physics_preset import make_physics_cfg
    from microduck_isaaclab.tasks.snowboard.slope_terrain import (
        compute_slope_lane_specs,
        make_slope_cuboid_asset_cfg,
    )
    from microduck_isaaclab.tasks.viewer_utils import apply_watch_env

    spawn_offset_x = 1.0
    if float(args.runout_length) > 1e-6:
        print(
            f"[eval_steep_slope] Note: ignoring --runout_length={args.runout_length:.1f} m "
            "to keep pure static cuboid zero-gap collision in MJWarp."
        )

    f_scale = max(0.05, float(args.friction_scale))
    eval_spec = compute_slope_lane_specs(
        slope_degs=(float(args.slope_deg),),
        ramp_length=float(args.ramp_length),
        lane_width=float(args.track_width),
        lane_gap=0.0,
        spawn_offset_x=spawn_offset_x,
    )[0]

    # Single pure static cuboid lane matching training geometry & contact physics
    base_phys_mat = getattr(getattr(getattr(env_cfg.scene, "slope_0", None), "spawn", None), "physics_material", None)
    base_static_f = float(getattr(base_phys_mat, "static_friction", 0.04))
    base_dynamic_f = float(getattr(base_phys_mat, "dynamic_friction", 0.03))
    env_cfg.scene.slope_0 = make_slope_cuboid_asset_cfg(
        eval_spec,
        prim_path="/World/slope_0",
        static_friction=base_static_f * f_scale,
        dynamic_friction=base_dynamic_f * f_scale,
        restitution=0.0,
    )
    for idx in range(1, 6):
        if hasattr(env_cfg.scene, f"slope_{idx}"):
            setattr(env_cfg.scene, f"slope_{idx}", None)

    if hasattr(env_cfg.events, "snowboard_friction"):
        env_cfg.events.snowboard_friction.params["static_friction_range"] = (0.03 * f_scale, 0.03 * f_scale)
        env_cfg.events.snowboard_friction.params["dynamic_friction_range"] = (0.025 * f_scale, 0.025 * f_scale)

    base_force_cfg = env_cfg.events.apply_snow_forces.params.get("force_cfg")
    if base_force_cfg is None:
        force_cfg = SnowboardForceCfg(board_yaw_offset_deg=DEFAULT_SNOWBOARD_CFG.yaw_deg)
    else:
        force_cfg = copy.deepcopy(base_force_cfg)
    force_cfg.forward_drag_lin *= f_scale
    force_cfg.forward_drag_quad *= f_scale
    force_cfg.lateral_drag_lin *= f_scale
    force_cfg.lateral_drag_quad *= f_scale

    # Align spawn lane & slope normal with the exact target slope angle
    env_cfg.events.reset_base.params["slope_degs"] = (float(args.slope_deg),)
    env_cfg.events.reset_base.params["ramp_length"] = float(args.ramp_length)
    env_cfg.events.reset_base.params["lane_width"] = float(args.track_width)
    env_cfg.events.reset_base.params["lane_gap"] = 0.0
    env_cfg.events.reset_base.params["spawn_offset_x"] = spawn_offset_x
    env_cfg.events.apply_snow_forces.params["slope_degs"] = (float(args.slope_deg),)
    env_cfg.events.apply_snow_forces.params["force_cfg"] = force_cfg
    if hasattr(env_cfg.rewards, "edge_align"):
        env_cfg.rewards.edge_align.params["slope_degs"] = (float(args.slope_deg),)

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = max(float(args.duration_s) + 5.0, 20.0)
    env_cfg.sim.physics = make_physics_cfg(args.physics)
    env_cfg.sim.use_newton_actuators = False
    if not apply_watch_env(env_cfg.viewer, args.watch_env, args.num_envs):
        sx, sy, sz = eval_spec.spawn_origin
        env_cfg.viewer.eye = (sx - 1.2, sy + 2.2, sz + 1.0)
        env_cfg.viewer.lookat = (sx + 1.5, sy, sz - 0.3)

    return max(1.0, float(args.ramp_length) - spawn_offset_x - 0.5)


def main() -> None:
    args = parse_args()

    import gymnasium as gym
    import torch
    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    import microduck_isaaclab.tasks  # noqa: F401
    from microduck_isaaclab.tasks.snowboard.eval_metrics import SteepSlopeMetrics

    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    goal_dist_m = _configure_steep_slope_env(env_cfg, args)

    print(
        f"[eval_steep_slope] slope={args.slope_deg:.1f} deg | ramp={args.ramp_length:.1f} m "
        f"(+ {args.runout_length:.1f} m runout) | num_envs={args.num_envs} | "
        f"init_vel={args.init_vel:.2f} m/s | friction_scale={args.friction_scale:.2f}"
    )

    with launch_simulation(env_cfg.sim, args):
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        robot = u.scene["robot"]
        dt_ctrl = float(u.step_dt)
        max_steps = int(round(args.duration_s / dt_ctrl))

        res = env.get_observations()
        obs = res[0] if isinstance(res, tuple) else res

        # Optional initial tangential push along the downhill slope
        if abs(args.init_vel) > 1e-6:
            theta = math.radians(args.slope_deg)
            vel = torch.zeros((args.num_envs, 6), device=u.device, dtype=torch.float32)
            vel[:, 0] = args.init_vel * math.cos(theta)
            vel[:, 2] = -args.init_vel * math.sin(theta)
            robot.write_root_velocity_to_sim(vel)

        metrics = SteepSlopeMetrics(
            num_envs=args.num_envs,
            goal_distance_m=goal_dist_m,
            dt_ctrl=dt_ctrl,
            device=u.device,
        )
        metrics.reset(robot.data.root_pos_w[:, :2])

        print_every = max(1, int(round(1.0 / dt_ctrl)))  # Every 1.0 s
        for step in range(1, max_steps + 1):
            with torch.inference_mode():
                actions = policy(obs)
                step_out = env.step(actions)
                obs = step_out[0]
                dones = step_out[2]

            # Extract true failure terminations (exclude pure time-outs)
            if hasattr(u, "termination_manager"):
                terminated = u.termination_manager.terminated
            else:
                terminated = dones.bool()

            metrics.update(robot.data.root_pos_w[:, :2], robot.data.root_lin_vel_w, terminated)

            if args.num_envs == 1 and (step % print_every == 0 or metrics.all_done()):
                t_s = step * dt_ctrl
                dist0 = metrics.distance_m[0].item()
                spd0 = float(torch.linalg.norm(robot.data.root_lin_vel_w[0, :3]).item())
                lat0 = metrics.max_lateral_m[0].item()
                status = "DONE" if metrics.reached_bottom[0] else ("FELL" if metrics.fell[0] else "GLIDING")
                print(
                    f"[eval t={t_s:5.1f}s] status={status:7s} | dist={dist0:5.2f}/{goal_dist_m:.1f} m | "
                    f"speed={spd0:4.2f} m/s | max_lat={lat0:4.2f} m"
                )

            if metrics.all_done():
                break

        s = metrics.summary()
        print("\n========== Steep Slope Evaluation Summary ==========")
        print(f"Slope / Ramp      : {args.slope_deg:.1f} deg / {args.ramp_length:.1f} m (goal {goal_dist_m:.1f} m)")
        print(f"Environments      : {int(s['num_envs'])}")
        print(f"Success Rate      : {s['success_rate'] * 100.0:5.1f}%  (Fall Rate: {s['fall_rate'] * 100.0:5.1f}%)")
        print(f"Mean / Max Dist   : {s['mean_distance_m']:.2f} m / {s['max_distance_m']:.2f} m")
        print(f"Mean / Peak Speed : {s['mean_speed_mps']:.2f} m/s / {s['max_speed_mps']:.2f} m/s")
        print(f"Mean Survival     : {s['mean_survival_s']:.2f} s")
        print(f"Mean Max Lateral  : {s['mean_max_lateral_m']:.2f} m")
        print("====================================================\n")
        env.close()


if __name__ == "__main__":
    main()
