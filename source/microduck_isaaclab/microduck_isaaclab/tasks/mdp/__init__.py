"""Shared MDP terms for Microduck Velocity and Snowboard tasks."""

from __future__ import annotations

import torch

from microduck_isaaclab.layout import HOME_JOINT_POS, JOINT_NAMES, SNOWBOARD_HOME_JOINT_POS
from microduck_isaaclab.physics.snowboard_forces import (
    SnowboardForceCfg,
    compute_snowboard_edge_forces,
)


def _joint_ids_by_order(asset, joint_names=JOINT_NAMES) -> list[int]:
    name_to_idx = {n: i for i, n in enumerate(asset.joint_names)}
    return [name_to_idx[n] for n in joint_names]


def joint_pos_rel_home(env, asset_name: str = "robot", use_snowboard_crouch: bool = False) -> torch.Tensor:
    """15-D joint positions relative to ``mouth-v1`` HOME pose in canonical order."""
    asset = env.scene[asset_name]
    ids = _joint_ids_by_order(asset)
    table = SNOWBOARD_HOME_JOINT_POS if use_snowboard_crouch else HOME_JOINT_POS
    home = torch.tensor([table[n] for n in JOINT_NAMES], device=env.device, dtype=torch.float32)
    return asset.data.joint_pos[:, ids] - home


def joint_vel_ordered(env, asset_name: str = "robot") -> torch.Tensor:
    """15-D joint velocities in canonical ``mouth-v1`` order."""
    asset = env.scene[asset_name]
    ids = _joint_ids_by_order(asset)
    return asset.data.joint_vel[:, ids]


def zero_cmd(env, dim: int) -> torch.Tensor:
    """Zero-padded command slot for ``mouth-v1`` hot-swap compatibility."""
    return torch.zeros((env.num_envs, dim), device=env.device, dtype=torch.float32)


def upright_reward(env, asset_name: str = "robot") -> torch.Tensor:
    """Reward keeping the trunk upright (``projected_gravity_b[:, 2] -> -1``)."""
    asset = env.scene[asset_name]
    proj_g = asset.data.projected_gravity_b
    return torch.exp(-4.0 * torch.sum(torch.square(proj_g[:, :2]), dim=-1))


def snowboard_forward_glide_reward(
    env,
    target_speed_min: float = 0.25,
    target_speed_max: float = 1.8,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Reward smooth forward ``+x`` downhill gliding in a safe speed band."""
    asset = env.scene[asset_name]
    vx = asset.data.root_lin_vel_b[:, 0]
    in_band = (vx >= target_speed_min) & (vx <= target_speed_max)
    too_slow = torch.clamp(target_speed_min - vx, min=0.0)
    too_fast = torch.clamp(vx - target_speed_max, min=0.0)
    return torch.where(in_band, torch.ones_like(vx), torch.exp(-3.0 * (too_slow + too_fast)))


def snowboard_lateral_slip_penalty(env, asset_name: str = "robot") -> torch.Tensor:
    """Penalize uncontrolled sideways skidding (``v_y`` in body frame)."""
    asset = env.scene[asset_name]
    return torch.square(asset.data.root_lin_vel_b[:, 1])


def snowboard_heading_alignment_reward(env, asset_name: str = "robot") -> torch.Tensor:
    """Reward facing downhill (``+x`` world direction) during straight-glide training."""
    asset = env.scene[asset_name]
    heading_vec = asset.data.heading_w
    return torch.exp(-2.5 * torch.square(heading_vec))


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


def action_rate_l2(env) -> torch.Tensor:
    """Penalize rapid action changes for smoother real-robot servo commands."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=-1)


def apply_snowboard_anisotropic_forces(
    env,
    env_ids: torch.Tensor | None,
    asset_name: str = "robot",
    board_body_name: str = "snowboard",
    force_cfg: SnowboardForceCfg | None = None,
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

    force_w, torque_w, _ = compute_snowboard_edge_forces(
        lin_vel_w=lin_vel_w,
        ang_vel_w=ang_vel_w,
        board_quat_w=quat_w,
        cfg=force_cfg,
    )
    forces = force_w.unsqueeze(1)
    torques = torque_w.unsqueeze(1)
    asset.set_external_force_and_torque(forces, torques, body_ids=[bid])


def reset_downhill_entry_velocity(
    env,
    env_ids: torch.Tensor | slice | None,
    vel_x_range: tuple[float, float] = (0.25, 0.45),
    asset_name: str = "robot",
) -> None:
    """Give the robot a clean initial forward velocity aligned with the slope."""
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    asset = env.scene[asset_name]
    n = env_ids.numel()
    vel = torch.zeros((n, 6), device=env.device, dtype=torch.float32)
    vel[:, 0] = torch.empty(n, device=env.device).uniform_(vel_x_range[0], vel_x_range[1])
    asset.write_root_velocity_to_sim(vel, env_ids=env_ids)
