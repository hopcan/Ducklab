"""Shared MDP terms for Microduck Velocity and Snowboard tasks."""

from __future__ import annotations

import math
from typing import Sequence

import torch

from microduck_isaaclab.layout import HOME_JOINT_POS, JOINT_NAMES, SNOWBOARD_HOME_JOINT_POS
from microduck_isaaclab.physics.snowboard_forces import (
    SnowboardForceCfg,
    compute_edge_angle,
    compute_snowboard_edge_forces,
    quat_rotate,
    quat_rotate_inverse,
)
from microduck_isaaclab.tasks.snowboard.slope_terrain import (
    DEFAULT_BOARD_BOTTOM_OFFSET,
    DEFAULT_SPAWN_CLEARANCE,
)


def _joint_ids_by_order(asset, joint_names=JOINT_NAMES) -> list[int]:
    name_to_idx = {n: i for i, n in enumerate(asset.joint_names)}
    return [name_to_idx[n] for n in joint_names]


def _safe(t: torch.Tensor, clip: float = 1e4) -> torch.Tensor:
    """Replace NaN/Inf with 0 and clamp extreme spikes so one bad physics env never crashes PPO."""
    return torch.clamp(torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0), min=-clip, max=clip)


def joint_pos_rel_home(env, asset_name: str = "robot", use_snowboard_crouch: bool = False) -> torch.Tensor:
    """15-D joint positions relative to ``mouth-v1`` HOME pose in canonical order."""
    asset = env.scene[asset_name]
    ids = _joint_ids_by_order(asset)
    table = SNOWBOARD_HOME_JOINT_POS if use_snowboard_crouch else HOME_JOINT_POS
    home = torch.tensor([table[n] for n in JOINT_NAMES], device=env.device, dtype=torch.float32)
    return _safe(asset.data.joint_pos[:, ids] - home, clip=20.0)


def joint_vel_ordered(env, asset_name: str = "robot") -> torch.Tensor:
    """15-D joint velocities in canonical ``mouth-v1`` order."""
    asset = env.scene[asset_name]
    ids = _joint_ids_by_order(asset)
    return _safe(asset.data.joint_vel[:, ids], clip=100.0)


def zero_cmd(env, dim: int) -> torch.Tensor:
    """Zero-padded command slot for ``mouth-v1`` hot-swap compatibility."""
    return torch.zeros((env.num_envs, dim), device=env.device, dtype=torch.float32)


def upright_reward(env, asset_name: str = "robot") -> torch.Tensor:
    """Reward keeping the trunk upright (``projected_gravity_b[:, 2] -> -1``)."""
    asset = env.scene[asset_name]
    proj_g = _safe(asset.data.projected_gravity_b, clip=10.0)
    return _safe(torch.exp(-8.0 * torch.sum(torch.square(proj_g[:, :2]), dim=-1)))


def height_above_board(
    env,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Slope-invariant height of ``trunk_base`` above the snowboard along board ``+z``."""
    asset = env.scene[asset_name]
    body_ids, _ = asset.find_bodies(board_body_name)
    if len(body_ids) == 0:
        return torch.full((env.num_envs,), 0.12, device=env.device, dtype=torch.float32)
    bid = body_ids[0]
    rel = _safe(asset.data.root_pos_w - asset.data.body_pos_w[:, bid, :], clip=10.0)
    z_local = torch.zeros_like(rel)
    z_local[:, 2] = 1.0
    board_up_w = _safe(quat_rotate(asset.data.body_quat_w[:, bid, :], z_local), clip=2.0)
    return _safe(torch.sum(rel * board_up_w, dim=-1), clip=10.0)


def stance_height_above_board_reward(
    env,
    target_height: float = 0.120,
    std: float = 0.025,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Reward holding an athletic standing/crouch height above the snowboard (slope-invariant)."""
    h = height_above_board(env, asset_name=asset_name, board_body_name=board_body_name)
    return _safe(torch.exp(-torch.square((h - target_height) / std)))


def collapsed_stance_termination(
    env,
    min_height: float = 0.085,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Terminate immediately if the duck collapses or belly-flops onto the board/slope."""
    h = height_above_board(env, asset_name=asset_name, board_body_name=board_body_name)
    return h < min_height


def snowboard_forward_glide_reward(
    env,
    target_speed_min: float = 0.4,
    target_speed_max: float = 2.5,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Reward forward ``+x`` downhill gliding: strictly 0 when stopped (prevents park-and-stand)."""
    asset = env.scene[asset_name]
    vx = asset.data.root_lin_vel_w[:, 0]
    # Smoothly ramps 0 -> 1 over [0, target_speed_max], decays only above target_speed_max
    ramp = torch.clamp(vx / max(0.5, target_speed_max * 0.7), min=0.0, max=1.0)
    overspeed = torch.clamp(vx - target_speed_max, min=0.0)
    return ramp * torch.exp(-1.5 * overspeed)


def snowboard_stall_penalty(
    env,
    min_speed: float = 0.30,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Penalize parking/braking to a stop on the slope."""
    asset = env.scene[asset_name]
    vx = asset.data.root_lin_vel_w[:, 0]
    return torch.clamp(min_speed - vx, min=0.0) / max(1e-3, min_speed)


def _board_local_vel(
    env,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Linear velocity of the snowboard expressed in the board's own frame (+X = long glide axis)."""
    asset = env.scene[asset_name]
    body_ids, _ = asset.find_bodies(board_body_name)
    if len(body_ids) == 0:
        return asset.data.root_lin_vel_b
    bid = body_ids[0]
    return quat_rotate_inverse(asset.data.body_quat_w[:, bid, :], asset.data.body_lin_vel_w[:, bid, :])


def foot_binding_penalty(
    env,
    asset_name: str = "robot",
    right_foot_body: str = "ankle_right",
    left_foot_body: str = "ankle_left",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Penalize right foot lifting off the snowboard relative to the welded left foot."""
    asset = env.scene[asset_name]
    r_ids, _ = asset.find_bodies(right_foot_body)
    l_ids, _ = asset.find_bodies(left_foot_body)
    b_ids, _ = asset.find_bodies(board_body_name)
    if not r_ids or not l_ids or not b_ids:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    rid, lid, bid = r_ids[0], l_ids[0], b_ids[0]
    board_pos = asset.data.body_pos_w[:, bid, :]
    board_quat = asset.data.body_quat_w[:, bid, :]
    z_local = torch.zeros_like(board_pos)
    z_local[:, 2] = 1.0
    board_up = quat_rotate(board_quat, z_local)

    h_left = torch.sum((_safe(asset.data.body_pos_w[:, lid, :] - board_pos, clip=5.0)) * board_up, dim=-1)
    h_right = torch.sum((_safe(asset.data.body_pos_w[:, rid, :] - board_pos, clip=5.0)) * board_up, dim=-1)
    # Both ankles should stay at the exact same height above the board surface
    return _safe(torch.square((h_right - h_left) * 20.0), clip=25.0)


def carve_speed_tracking_reward(
    env,
    command_name: str = "snowboard_cmd",
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Track commanded glide speed along the board's long +X axis (sideways Regular stance),
    or edge-brake to a full stop with the duck's face turning downhill when ``v_cmd <= 0.1``."""
    asset = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    v_cmd = cmd[:, 0]

    v_board = _safe(_board_local_vel(env, asset_name=asset_name, board_body_name=board_body_name), clip=20.0)
    vx_glide = torch.clamp(v_board[:, 0], min=0.0)
    speed = torch.linalg.norm(_safe(asset.data.root_lin_vel_w[:, :2], clip=20.0), dim=-1)

    # Duck's face (+X_duck) projected onto downhill (+X_world): >0 when facing downhill for heel-side stop
    x_local = torch.zeros_like(asset.data.root_pos_w)
    x_local[:, 0] = 1.0
    duck_face_w = _safe(quat_rotate(asset.data.root_quat_w, x_local), clip=2.0)
    face_downhill_bonus = 0.25 * torch.clamp(duck_face_w[:, 0], min=0.0)

    is_stop = v_cmd <= 0.1
    stop_rew = torch.exp(-5.0 * torch.square(speed)) * (0.75 + face_downhill_bonus)
    gauss = torch.exp(-0.8 * torch.square(vx_glide - v_cmd))
    progress = torch.clamp(vx_glide / torch.clamp(v_cmd, min=0.5), min=0.0, max=1.0)
    glide_rew = 0.6 * gauss + 0.4 * progress
    return _safe(torch.where(is_stop, stop_rew, glide_rew))


def carve_yaw_rate_tracking_reward(
    env,
    command_name: str = "snowboard_cmd",
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Track commanded carving yaw rate (gated by board glide speed)."""
    asset = env.scene[asset_name]
    cmd = env.command_manager.get_command(command_name)
    v_cmd = cmd[:, 0]
    yaw_cmd = cmd[:, 2]
    yaw_vel = _safe(asset.data.root_ang_vel_b[:, 2], clip=20.0)
    v_board = _safe(_board_local_vel(env, asset_name=asset_name, board_body_name=board_body_name), clip=20.0)
    vx_glide = torch.clamp(v_board[:, 0], min=0.0)

    is_stop = v_cmd <= 0.1
    stop_rew = torch.exp(-3.0 * torch.square(yaw_vel))
    speed_gate = torch.clamp(vx_glide / 0.5, min=0.1, max=1.0)
    carve_rew = speed_gate * torch.exp(-2.0 * torch.square(yaw_vel - yaw_cmd))
    return _safe(torch.where(is_stop, stop_rew, carve_rew))


def carve_edge_alignment_reward(
    env,
    command_name: str = "snowboard_cmd",
    deg_slope: float = 12.0,
    slope_degs: Sequence[float] | None = None,
    board_yaw_offset_deg: float = 0.0,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Gentle shaping encouraging left edge tilt on left turns and right edge tilt on right turns."""
    asset = env.scene[asset_name]
    body_ids, _ = asset.find_bodies(board_body_name)
    if len(body_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    bid = body_ids[0]

    cmd = env.command_manager.get_command(command_name)
    v_cmd = cmd[:, 0]
    yaw_cmd = cmd[:, 2]

    all_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    theta = _resolve_env_slope_angles(env, all_ids, slope_degs=slope_degs, deg_min=deg_slope, deg_max=deg_slope)
    slope_normal = torch.stack([torch.sin(theta), torch.zeros_like(theta), torch.cos(theta)], dim=-1)

    edge_angle = compute_edge_angle(
        asset.data.body_quat_w[:, bid, :],
        slope_normal_w=slope_normal,
        board_yaw_offset_deg=board_yaw_offset_deg,
    )
    # Target lean ~0.25 rad * yaw_cmd when carving; neutral when going straight/stopping
    target_edge = torch.clamp(0.25 * yaw_cmd, min=-0.35, max=0.35)
    is_carving = (v_cmd > 0.1) & (torch.abs(yaw_cmd) > 0.15)
    return _safe(torch.where(is_carving, torch.exp(-6.0 * torch.square(edge_angle - target_edge)), torch.zeros_like(edge_angle)))


def snowboard_lateral_slip_penalty(
    env,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Penalize uncontrolled sideways skidding perpendicular to the board's long axis."""
    v_board = _safe(_board_local_vel(env, asset_name=asset_name, board_body_name=board_body_name), clip=20.0)
    return _safe(torch.square(v_board[:, 1]), clip=50.0)


def snowboard_heading_alignment_reward(
    env,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
) -> torch.Tensor:
    """Reward aligning the snowboard's long +X axis with the downhill +X world direction."""
    asset = env.scene[asset_name]
    b_ids, _ = asset.find_bodies(board_body_name)
    if not b_ids:
        return _safe(torch.exp(-2.5 * torch.square(_safe(asset.data.heading_w, clip=10.0))))
    bid = b_ids[0]
    x_local = torch.zeros_like(asset.data.root_pos_w)
    x_local[:, 0] = 1.0
    board_fwd_w = _safe(quat_rotate(asset.data.body_quat_w[:, bid, :], x_local), clip=2.0)
    # Alignment with +X downhill (1.0 when board nose points straight downhill)
    align = torch.clamp(board_fwd_w[:, 0], min=0.0)
    return _safe(torch.square(align))


def height_band_reward(
    env,
    target_height: float = 0.125,
    std: float = 0.035,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Reward holding a low, balanced crouch height relative to terrain."""
    asset = env.scene[asset_name]
    z = asset.data.root_pos_w[:, 2]
    return torch.exp(-torch.square((z - target_height) / std))


def alive_reward(env) -> torch.Tensor:
    """Constant survival bonus per step (zero on terminated envs)."""
    if hasattr(env, "termination_manager"):
        return (~env.termination_manager.terminated).float()
    return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)


def joint_deviation_l2(env, asset_name: str = "robot", use_snowboard_crouch: bool = True) -> torch.Tensor:
    """L2 penalty on joint deviation from the balanced crouch/stand pose."""
    diff = joint_pos_rel_home(env, asset_name=asset_name, use_snowboard_crouch=use_snowboard_crouch)
    return _safe(torch.sum(torch.square(diff), dim=-1), clip=100.0)


def action_rate_l2(env) -> torch.Tensor:
    """Penalize rapid action changes for smoother real-robot servo commands."""
    return _safe(torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=-1), clip=100.0)


def _env_slope_angles(env, env_ids: torch.Tensor, deg_min: float, deg_max: float) -> torch.Tensor:
    """Estimate each environment's slope angle [rad] from its terrain curriculum level."""
    terrain = getattr(env.scene, "terrain", None)
    levels = getattr(terrain, "terrain_levels", None) if terrain is not None else None
    if levels is not None and terrain.cfg.terrain_generator is not None:
        num_rows = max(1, int(terrain.cfg.terrain_generator.num_rows))
        denom = max(1, num_rows - 1)
        diff = levels[env_ids].float() / float(denom)
    else:
        diff = torch.full((env_ids.numel(),), 0.5, device=env.device, dtype=torch.float32)
    deg = deg_min + diff * (deg_max - deg_min)
    return deg * (math.pi / 180.0)


def _resolve_env_slope_angles(
    env,
    env_ids: torch.Tensor,
    slope_degs: Sequence[float] | None,
    deg_min: float,
    deg_max: float,
) -> torch.Tensor:
    """Return exact per-env slope angle [rad] from static cuboid lanes (or legacy terrain fallback)."""
    if slope_degs is not None and len(slope_degs) > 0:
        degs_t = torch.tensor(list(slope_degs), device=env.device, dtype=torch.float32)
        lane_idx = env_ids % degs_t.numel()
        return degs_t[lane_idx] * (math.pi / 180.0)
    return _env_slope_angles(env, env_ids, deg_min=deg_min, deg_max=deg_max)


def _env_lane_angles_and_origins(
    env,
    env_ids: torch.Tensor,
    slope_degs: Sequence[float],
    ramp_length: float,
    lane_width: float,
    lane_gap: float,
    spawn_offset_x: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-env slope angle [rad] and lane spawn surface origin ``(N, 3)``."""
    degs_t = torch.tensor(list(slope_degs), device=env.device, dtype=torch.float32)
    n_lanes = degs_t.numel()
    lane_idx = env_ids % n_lanes
    theta = degs_t[lane_idx] * (math.pi / 180.0)

    pitch_y = float(lane_width) + float(lane_gap)
    origin_x = torch.full_like(theta, float(spawn_offset_x))
    origin_y = (lane_idx.float() - 0.5 * (n_lanes - 1)) * pitch_y
    origin_z = (float(ramp_length) - float(spawn_offset_x)) * torch.tan(theta)
    origins = torch.stack([origin_x, origin_y, origin_z], dim=-1)
    return theta, origins


def apply_snowboard_anisotropic_forces(
    env,
    env_ids: torch.Tensor | None,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
    force_cfg: SnowboardForceCfg | None = None,
    deg_min: float = 3.0,
    deg_max: float = 18.0,
    slope_degs: Sequence[float] | None = None,
) -> None:
    """Inject anisotropic glide drag and edge carving forces onto the snowboard body."""
    asset = env.scene[asset_name]
    body_ids, _ = asset.find_bodies(board_body_name)
    if len(body_ids) == 0:
        return
    bid = body_ids[0]

    lin_vel_w = asset.data.body_lin_vel_w[:, bid, :]
    ang_vel_w = asset.data.body_ang_vel_w[:, bid, :]
    quat_w = asset.data.body_quat_w[:, bid, :]

    all_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    theta = _resolve_env_slope_angles(env, all_ids, slope_degs=slope_degs, deg_min=deg_min, deg_max=deg_max)
    # Ramp descends along +x -> outward surface normal tilts forward (+sin(theta), 0, cos(theta))
    slope_normal_w = torch.stack([torch.sin(theta), torch.zeros_like(theta), torch.cos(theta)], dim=-1)

    force_w, torque_w, _ = compute_snowboard_edge_forces(
        lin_vel_w=lin_vel_w,
        ang_vel_w=ang_vel_w,
        board_quat_w=quat_w,
        cfg=force_cfg,
        slope_normal_w=slope_normal_w,
    )
    force_w = torch.nan_to_num(force_w, nan=0.0, posinf=0.0, neginf=0.0)
    torque_w = torch.nan_to_num(torque_w, nan=0.0, posinf=0.0, neginf=0.0)

    # Isaac Lab's set_external_force_and_torque interprets wrenches in the target body's LOCAL
    # frame by default (is_global=False). Rotate world-frame (force_w, torque_w) into the
    # snowboard body frame so the applied world wrench matches (force_w, torque_w) across all backends.
    force_b = quat_rotate_inverse(quat_w, force_w)
    torque_b = quat_rotate_inverse(quat_w, torque_w)
    forces = force_b.unsqueeze(1)
    torques = torque_b.unsqueeze(1)
    asset.set_external_force_and_torque(forces, torques, body_ids=[bid])


def runaway_or_nonfinite_termination(
    env,
    max_speed: float = 8.0,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Terminate and reset any env with excessive speed or non-finite state before QACC blows up."""
    asset = env.scene[asset_name]
    pos = asset.data.root_pos_w
    vel = asset.data.root_lin_vel_w
    ang = asset.data.root_ang_vel_w
    nonfinite = (~torch.isfinite(pos).all(dim=-1)) | (~torch.isfinite(vel).all(dim=-1)) | (~torch.isfinite(ang).all(dim=-1))
    speed = torch.linalg.norm(torch.nan_to_num(vel, nan=0.0), dim=-1)
    return nonfinite | (speed > max_speed)


def reset_on_slope_pose(
    env,
    env_ids: torch.Tensor | slice | None,
    deg_min: float = 3.0,
    deg_max: float = 18.0,
    stance_yaw_rad: float = -math.pi / 2.0,
    yaw_range: tuple[float, float] = (-0.06, 0.06),
    xy_jitter: float = 0.05,
    spawn_height_above_slope: float | None = None,
    board_bottom_offset: float = DEFAULT_BOARD_BOTTOM_OFFSET,
    spawn_clearance: float = DEFAULT_SPAWN_CLEARANCE,
    slope_degs: Sequence[float] | None = None,
    ramp_length: float = 40.0,
    lane_width: float = 12.0,
    lane_gap: float = 4.0,
    spawn_offset_x: float = 1.0,
    asset_name: str = "robot",
) -> None:
    """Spawn robots pitched parallel to their assigned slope with gentle flush clearance.

    When ``slope_degs`` is provided, environments are assigned round-robin across the
    independent static cuboid slope lanes (``lane_idx = env_id % len(slope_degs)``).
    When ``spawn_height_above_slope`` is ``None`` (default), the world-Z offset adapts to
    each lane's slope angle as ``(board_bottom_offset + spawn_clearance) / cos(theta)``
    (~0.139 m at 6 deg up to ~0.147 m at 20 deg, keeping ~5 mm normal clearance).
    """
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    asset = env.scene[asset_name]
    n = env_ids.numel()
    root_state = asset.data.default_root_state[env_ids].clone()

    if slope_degs is not None and len(slope_degs) > 0:
        theta, origins = _env_lane_angles_and_origins(
            env,
            env_ids,
            slope_degs=slope_degs,
            ramp_length=ramp_length,
            lane_width=lane_width,
            lane_gap=lane_gap,
            spawn_offset_x=spawn_offset_x,
        )
    else:
        origins = env.scene.env_origins[env_ids]
        theta = _env_slope_angles(env, env_ids, deg_min=deg_min, deg_max=deg_max)

    # Small jitter along the slope surface
    dx = torch.empty(n, device=env.device).uniform_(-xy_jitter, xy_jitter)
    dy = torch.empty(n, device=env.device).uniform_(-xy_jitter, xy_jitter)
    dz = -dx * torch.tan(theta)

    if spawn_height_above_slope is None:
        spawn_z = (float(board_bottom_offset) + float(spawn_clearance)) / torch.cos(theta)
    else:
        spawn_z = torch.full_like(theta, float(spawn_height_above_slope))

    root_state[:, 0] = origins[:, 0] + dx
    root_state[:, 1] = origins[:, 1] + dy
    root_state[:, 2] = origins[:, 2] + spawn_z + dz

    # Compose q = q_y(+theta) * q_z(stance_yaw + yaw_jitter) so the duck stands in Regular
    # sideways stance (left foot forward along +x downhill when stance_yaw_rad = -pi/2) AND
    # the entire sideways duck + snowboard pitches flush onto the +x downhill ramp!
    # Isaac Lab 3.1 / Newton uses (x, y, z, w) scalar-last quaternion order.
    psi = stance_yaw_rad + torch.empty(n, device=env.device).uniform_(yaw_range[0], yaw_range[1])
    cy, sy = torch.cos(0.5 * psi), torch.sin(0.5 * psi)
    cp, sp = torch.cos(0.5 * theta), torch.sin(0.5 * theta)
    # q_y(theta) * q_z(psi) in (x, y, z, w) = (sp*sy, sp*cy, cp*sy, cp*cy)
    root_state[:, 3] = sp * sy
    root_state[:, 4] = sp * cy
    root_state[:, 5] = cp * sy
    root_state[:, 6] = cp * cy

    # Zero initial linear & angular velocity: gravity starts the glide smoothly
    root_state[:, 7:13] = 0.0

    asset.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=env_ids)
