"""Anisotropic snowboard drag and edge-carving force model (pure PyTorch).

Because PhysX's default Coulomb friction is isotropic, a snowboard with low
friction alone behaves like a soapbox. This module transforms the board's linear
velocity into the board's local frame (``+x`` nose, ``+y`` lateral, ``+z`` up)
and injects:
1. Very low longitudinal glide drag along ``x``.
2. Strong lateral resistance along ``y`` that increases nonlinearly with the
   board's edge/roll angle relative to the slope normal.
3. Optional per-env scaling for snow-condition domain randomization.

Quaternion convention matches Isaac Lab 3.1.0 / Newton / Warp: ``(x, y, z, w)`` (scalar-last).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SnowboardForceCfg:
    """Parameters governing anisotropic glide drag, lateral edge grip, and carving torque."""

    forward_drag_lin: float = 0.08     # Linear drag along board +x [N / (m/s)]
    forward_drag_quad: float = 0.05    # Quadratic aero/snow drag along +x [N / (m/s)^2]
    lateral_drag_lin: float = 2.5      # Base lateral resistance along +y [N / (m/s)]
    lateral_drag_quad: float = 0.4     # High-speed lateral resistance [N / (m/s)^2]
    edge_angle_gain: float = 4.0       # Extra lateral grip per rad^2 of roll edge angle
    carving_yaw_gain: float = 0.0      # Carving yaw torque from vx * sin(edge_angle) [N*m / (m/s)]
    max_force_n: float = 8.0           # Safety clamp (~0.9x duck weight) to prevent QACC blow-ups [N]
    max_torque_nm: float = 0.45        # Safety clamp on yaw carving + damping torque [N*m]
    yaw_damping: float = 0.04          # Subtle yaw damping around board +z [N*m / (rad/s)]


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Conjugate of unit quaternion ``(x, y, z, w)``."""
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector ``v`` by quaternion ``q`` (convention ``x, y, z, w``)."""
    q_vec = q[..., :3]
    q_w = q[..., 3:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * (2.0 * q_w)
    c = q_vec * (2.0 * torch.sum(q_vec * v, dim=-1, keepdim=True))
    return a + b + c


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vector ``v`` into local frame of ``q``."""
    return quat_rotate(quat_conjugate(q), v)


def compute_edge_angle(
    board_quat_w: torch.Tensor,
    slope_normal_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute signed-magnitude edge (roll) angle [rad] between board ``+z`` and slope normal."""
    z_local = torch.zeros((*board_quat_w.shape[:-1], 3), device=board_quat_w.device, dtype=board_quat_w.dtype)
    z_local[..., 2] = 1.0
    board_up_w = quat_rotate(board_quat_w, z_local)

    if slope_normal_w is None:
        slope_normal_w = z_local
    else:
        slope_normal_w = slope_normal_w / torch.linalg.norm(slope_normal_w, dim=-1, keepdim=True).clamp(min=1e-6)

    # Project slope normal into board local frame; lateral tilt appears in y component
    n_local = quat_rotate_inverse(board_quat_w, slope_normal_w)
    edge_angle = torch.atan2(n_local[..., 1], n_local[..., 2].clamp(min=1e-6))
    return edge_angle


def compute_snowboard_edge_forces(
    lin_vel_w: torch.Tensor,
    ang_vel_w: torch.Tensor,
    board_quat_w: torch.Tensor,
    cfg: SnowboardForceCfg | None = None,
    slope_normal_w: torch.Tensor | None = None,
    drag_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute world-frame force ``(N, 3)``, torque ``(N, 3)``, and local vel ``(N, 3)``.

    Args:
        lin_vel_w: Board linear velocity in world frame ``(N, 3)``.
        ang_vel_w: Board angular velocity in world frame ``(N, 3)``.
        board_quat_w: Board orientation quaternion ``(N, 4)`` in ``(w, x, y, z)``.
        cfg: Force model parameters.
        slope_normal_w: Optional slope unit normal in world frame ``(N, 3)`` or ``(3,)``.
        drag_scale: Optional per-env multiplier ``(N, 1)`` for friction DR.
    """
    if cfg is None:
        cfg = SnowboardForceCfg()

    v_local = quat_rotate_inverse(board_quat_w, lin_vel_w)
    w_local = quat_rotate_inverse(board_quat_w, ang_vel_w)

    vx = v_local[..., 0]
    vy = v_local[..., 1]

    # Forward glide resistance (kept very small so gravity carries the duck downhill)
    fx = -(cfg.forward_drag_lin * vx + cfg.forward_drag_quad * vx * torch.abs(vx))

    # Lateral carving/edging resistance (amplified when edging)
    edge_angle = compute_edge_angle(board_quat_w, slope_normal_w=slope_normal_w)
    edge_boost = 1.0 + cfg.edge_angle_gain * (edge_angle * edge_angle)
    fy = -edge_boost * (cfg.lateral_drag_lin * vy + cfg.lateral_drag_quad * vy * torch.abs(vy))

    fz = torch.zeros_like(fx)
    force_local = torch.stack([fx, fy, fz], dim=-1)

    if drag_scale is not None:
        force_local = force_local * drag_scale

    # Safety clamp to protect PhysX stability
    force_norm = torch.linalg.norm(force_local, dim=-1, keepdim=True)
    scale = torch.clamp(cfg.max_force_n / force_norm.clamp(min=1e-6), max=1.0)
    force_local = force_local * scale

    torque_local = torch.zeros_like(force_local)
    # Carving yaw torque: tilting onto an edge while moving forward bends the trajectory
    carve_tau_z = cfg.carving_yaw_gain * vx * torch.sin(edge_angle)
    tau_z = carve_tau_z - cfg.yaw_damping * w_local[..., 2]
    if drag_scale is not None:
        tau_z = tau_z * drag_scale.squeeze(-1)
    torque_local[..., 2] = torch.clamp(tau_z, min=-cfg.max_torque_nm, max=cfg.max_torque_nm)

    force_w = quat_rotate(board_quat_w, force_local)
    torque_w = quat_rotate(board_quat_w, torque_local)
    return force_w, torque_w, v_local
