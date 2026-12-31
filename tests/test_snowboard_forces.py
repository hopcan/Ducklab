"""Unit tests for anisotropic snowboard glide drag and edge carving forces."""

import math
import torch

from microduck_isaaclab.physics import (
    SnowboardForceCfg,
    compute_edge_angle,
    compute_snowboard_edge_forces,
)


def _identity_quat(n: int) -> torch.Tensor:
    q = torch.zeros((n, 4))
    q[:, 3] = 1.0  # Isaac Lab 3.1 / Warp (x, y, z, w)
    return q


def _roll_quat(angle_rad: float) -> torch.Tensor:
    half = 0.5 * angle_rad
    return torch.tensor([[math.sin(half), 0.0, 0.0, math.cos(half)]])


def test_forward_drag_much_smaller_than_lateral_drag():
    cfg = SnowboardForceCfg()
    q = _identity_quat(2)
    v = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    w = torch.zeros((2, 3))

    f, _, _ = compute_snowboard_edge_forces(v, w, q, cfg=cfg)
    assert torch.isfinite(f).all()
    assert f[0, 0] < 0.0
    assert f[1, 1] < 0.0
    assert abs(f[1, 1].item()) > 10.0 * abs(f[0, 0].item())


def test_edging_increases_lateral_grip():
    cfg = SnowboardForceCfg()
    v = torch.tensor([[0.0, 0.5, 0.0]])
    w = torch.zeros((1, 3))

    f_flat, _, _ = compute_snowboard_edge_forces(v, w, _identity_quat(1), cfg=cfg)
    f_edged, _, _ = compute_snowboard_edge_forces(v, w, _roll_quat(0.35), cfg=cfg)

    assert abs(compute_edge_angle(_roll_quat(0.35)).item()) > 0.3
    assert torch.linalg.norm(f_edged) > torch.linalg.norm(f_flat)


def test_zero_velocity_is_zero_and_finite():
    v = torch.zeros((4, 3))
    w = torch.zeros((4, 3))
    q = _identity_quat(4)
    f, t, _ = compute_snowboard_edge_forces(v, w, q)
    assert torch.allclose(f, torch.zeros_like(f))
    assert torch.allclose(t, torch.zeros_like(t))


def test_carving_yaw_torque_is_symmetric_and_bounded():
    cfg = SnowboardForceCfg(carving_yaw_gain=0.3, max_torque_nm=0.45)
    v = torch.tensor([[2.0, 0.0, 0.0]])
    w = torch.zeros((1, 3))

    _, t_left, _ = compute_snowboard_edge_forces(v, w, _roll_quat(0.30), cfg=cfg)
    _, t_right, _ = compute_snowboard_edge_forces(v, w, _roll_quat(-0.30), cfg=cfg)
    _, t_flat, _ = compute_snowboard_edge_forces(v, w, _identity_quat(1), cfg=cfg)

    assert abs(t_flat[0, 2].item()) < 1e-6
    assert abs(t_left[0, 2].item()) > 0.05
    # Left and right edge tilts produce equal and opposite carving yaw torques
    assert math.isclose(t_left[0, 2].item(), -t_right[0, 2].item(), abs_tol=1e-5)

    # Very high speed still respects max_torque_nm safety clamp
    v_fast = torch.tensor([[50.0, 0.0, 0.0]])
    _, t_fast, _ = compute_snowboard_edge_forces(v_fast, w, _roll_quat(0.5), cfg=cfg)
    assert torch.linalg.norm(t_fast).item() <= cfg.max_torque_nm + 1e-5
