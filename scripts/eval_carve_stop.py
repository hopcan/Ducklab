"""Scripted S-turn carving + edge-brake stop verification for ``Microduck-Snowboard-Carve-v0``.

Runs a 4-phase maneuver sequence on a wide pure-convex downhill slope:
    0.0 -  3.0 s : Straight glide    (v_cmd=1.6 m/s, yaw_rate= 0.0 rad/s)
    3.0 -  6.0 s : Carve Left        (v_cmd=1.5 m/s, yaw_rate=+0.7 rad/s)
    6.0 -  9.0 s : Carve Right       (v_cmd=1.5 m/s, yaw_rate=-0.7 rad/s)
    9.0 - 14.0 s : Edge-Brake Stop   (v_cmd=0.0 m/s, yaw_rate= 0.0 rad/s)

Examples:
    # Single duck live 3D visualization in viser
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_carve_stop.py \
        --checkpoint <model.pt> --num_envs 1 --viz viser

    # 32-env headless summary metrics
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python ~/PanYiWei/Ducklab/scripts/eval_carve_stop.py \
        --checkpoint <model.pt> --num_envs 32
"""

from __future__ import annotations

import argparse


PHASES: tuple[tuple[str, float, float, float, float], ...] = (
    # (label, t_start_s, t_end_s, v_cmd_mps, yaw_rate_cmd_rps)
    ("Straight", 0.0, 3.0, 1.6, 0.0),
    ("Carve-L", 3.0, 6.0, 1.5, 0.7),
    ("Carve-R", 6.0, 9.0, 1.5, -0.7),
    ("EdgeStop", 9.0, 14.0, 0.0, 0.0),
)


def parse_args() -> argparse.Namespace:
    from isaaclab.app.sim_launcher import add_launcher_args

    parser = argparse.ArgumentParser(description="Evaluate Microduck carving + edge-brake stop sequence.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--task", type=str, default="Microduck-Snowboard-Carve-v0", help="Gym task id.")
    parser.add_argument("--slope_deg", type=float, default=16.0, help="Slope angle [deg] (default: 16.0).")
    parser.add_argument("--ramp_length", type=float, default=50.0, help="Ramp length [m] (default: 50.0).")
    parser.add_argument("--track_width", type=float, default=24.0, help="Track width [m] (default: 24.0).")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel evaluation envs.")
    parser.add_argument(
        "--physics",
        type=str,
        default="newton_mjwarp",
        choices=("newton_mjwarp", "ovphysx", "isaacsim_physx"),
        help="Isaac Lab 3.1.0 physics backend.",
    )
    parser.add_argument("--watch_env", type=int, default=None, help="Optional env index for follow camera.")
    add_launcher_args(parser)
    return parser.parse_args()


def _phase_for_time(t_s: float) -> tuple[str, float, float]:
    for label, t0, t1, v_cmd, yaw_cmd in PHASES:
        if t0 <= t_s < t1:
            return label, v_cmd, yaw_cmd
    last = PHASES[-1]
    return last[0], last[3], last[4]


def main() -> None:
    args = parse_args()

    import gymnasium as gym
    import torch
    from isaaclab.app.sim_launcher import launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    import microduck_isaaclab.tasks  # noqa: F401
    from microduck_isaaclab.tasks.physics_preset import make_physics_cfg
    from microduck_isaaclab.tasks.snowboard.slope_terrain import (
        compute_slope_lane_specs,
        make_slope_cuboid_asset_cfg,
    )
    from microduck_isaaclab.tasks.viewer_utils import apply_watch_env

    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")

    # Configure wide pure static cuboid slope (identical physics & friction to multi-lane training)
    spawn_offset_x = 1.0
    base_phys_mat = getattr(getattr(getattr(env_cfg.scene, "slope_0", None), "spawn", None), "physics_material", None)
    static_f = float(getattr(base_phys_mat, "static_friction", 0.015))
    dynamic_f = float(getattr(base_phys_mat, "dynamic_friction", 0.01))

    eval_spec = compute_slope_lane_specs(
        slope_degs=(float(args.slope_deg),),
        ramp_length=float(args.ramp_length),
        lane_width=float(args.track_width),
        lane_gap=0.0,
        spawn_offset_x=spawn_offset_x,
    )[0]
    env_cfg.scene.slope_0 = make_slope_cuboid_asset_cfg(
        eval_spec,
        prim_path="/World/slope_0",
        static_friction=static_f,
        dynamic_friction=dynamic_f,
        restitution=0.0,
    )
    for idx in range(1, 6):
        if hasattr(env_cfg.scene, f"slope_{idx}"):
            setattr(env_cfg.scene, f"slope_{idx}", None)

    env_cfg.events.reset_base.params["slope_degs"] = (float(args.slope_deg),)
    env_cfg.events.reset_base.params["ramp_length"] = float(args.ramp_length)
    env_cfg.events.reset_base.params["lane_width"] = float(args.track_width)
    env_cfg.events.reset_base.params["lane_gap"] = 0.0
    env_cfg.events.reset_base.params["spawn_offset_x"] = spawn_offset_x
    env_cfg.events.apply_snow_forces.params["slope_degs"] = (float(args.slope_deg),)
    if hasattr(env_cfg.rewards, "edge_align"):
        env_cfg.rewards.edge_align.params["slope_degs"] = (float(args.slope_deg),)
    env_cfg.commands.snowboard_cmd.resampling_time_range = (999.0, 999.0)  # Script overrides command every step

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = 20.0
    env_cfg.sim.physics = make_physics_cfg(args.physics)
    env_cfg.sim.use_newton_actuators = False
    if not apply_watch_env(env_cfg.viewer, args.watch_env, args.num_envs):
        sx, sy, sz = eval_spec.spawn_origin
        env_cfg.viewer.eye = (sx - 1.2, sy + 2.2, sz + 1.0)
        env_cfg.viewer.lookat = (sx + 1.5, sy, sz - 0.3)

    with launch_simulation(env_cfg.sim, args):
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        robot = u.scene["robot"]
        cmd_term = u.command_manager.get_term("snowboard_cmd")
        dt_ctrl = float(u.step_dt)
        total_duration = PHASES[-1][2]
        max_steps = int(round(total_duration / dt_ctrl))

        res = env.get_observations()
        obs = res[0] if isinstance(res, tuple) else res

        alive_mask = torch.ones((args.num_envs,), dtype=torch.bool, device=u.device)
        phase_stats: dict[str, dict[str, list[float]]] = {
            p[0]: {"speed": [], "yaw": [], "speed_err": [], "yaw_err": []} for p in PHASES
        }

        print_every = max(1, int(round(0.5 / dt_ctrl)))
        for step in range(max_steps):
            t_s = step * dt_ctrl
            label, v_cmd, yaw_cmd = _phase_for_time(t_s)

            # Inject scripted command into command manager buffer
            cmd_buf = cmd_term.command
            cmd_buf[:, 0] = v_cmd
            cmd_buf[:, 1] = 0.0
            cmd_buf[:, 2] = yaw_cmd

            with torch.inference_mode():
                actions = policy(obs)
                step_out = env.step(actions)
                obs = step_out[0]
                dones = step_out[2]

            terminated = u.termination_manager.terminated if hasattr(u, "termination_manager") else dones.bool()
            alive_mask = alive_mask & (~terminated)

            if alive_mask.any():
                spd = torch.linalg.norm(robot.data.root_lin_vel_w[alive_mask, :2], dim=-1)
                yaw_v = robot.data.root_ang_vel_b[alive_mask, 2]
                phase_stats[label]["speed"].append(float(spd.mean().item()))
                phase_stats[label]["yaw"].append(float(yaw_v.mean().item()))
                phase_stats[label]["speed_err"].append(float(torch.abs(spd - v_cmd).mean().item()))
                phase_stats[label]["yaw_err"].append(float(torch.abs(yaw_v - yaw_cmd).mean().item()))

            if args.num_envs == 1 and step % print_every == 0:
                spd0 = float(torch.linalg.norm(robot.data.root_lin_vel_w[0, :2]).item())
                yaw0 = float(robot.data.root_ang_vel_b[0, 2].item())
                status = "OK" if alive_mask[0] else "FELL"
                print(
                    f"[carve t={t_s:4.1f}s | {label:8s}] {status:4s} | "
                    f"v={spd0:4.2f}/{v_cmd:.1f} m/s | yaw={yaw0:+5.2f}/{yaw_cmd:+.1f} rad/s"
                )

            if not alive_mask.any():
                break

        surv_rate = float(alive_mask.float().mean().item()) * 100.0
        print("\n=========== Carve + Edge-Stop Evaluation Summary ===========")
        print(f"Slope: {args.slope_deg:.1f} deg | Envs: {args.num_envs} | Full-Sequence Survival: {surv_rate:5.1f}%")
        for label, _, _, v_cmd, yaw_cmd in PHASES:
            st = phase_stats[label]
            if st["speed"]:
                avg_v = sum(st["speed"]) / len(st["speed"])
                avg_y = sum(st["yaw"]) / len(st["yaw"])
                end_v = st["speed"][-1]
                print(
                    f"  {label:8s} (cmd v={v_cmd:.1f}, yaw={yaw_cmd:+.1f}) -> "
                    f"avg_v={avg_v:4.2f} (end={end_v:4.2f}) m/s, avg_yaw={avg_y:+5.2f} rad/s"
                )
            else:
                print(f"  {label:8s} -> (no surviving envs reached this phase)")
        print("============================================================\n")
        env.close()


if __name__ == "__main__":
    main()
