"""Unit tests for anisotropic snowboard glide drag and edge carving forces."""

import math
import torch

from microduck_isaaclab.physics import (
    SnowboardForceCfg,
    align_board_quat,
    compute_edge_angle,
    compute_snowboard_edge_forces,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
)


def _identity_quat(n: int) -> torch.Tensor:
    q = torch.zeros((n, 4))
    q[:, 3] = 1.0  # Isaac Lab 3.1 / Warp (x, y, z, w)
    return q


def _roll_quat(angle_rad: float) -> torch.Tensor:
    half = 0.5 * angle_rad
    return torch.tensor([[math.sin(half), 0.0, 0.0, math.cos(half)]])


def _pitch_quat(angle_rad: float) -> torch.Tensor:
    half = 0.5 * angle_rad
    return torch.tensor([[0.0, math.sin(half), 0.0, math.cos(half)]])


def _yaw_quat(angle_rad: float) -> torch.Tensor:
    half = 0.5 * angle_rad
    return torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]])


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


def test_yaw_90_offset_aligns_downhill_drag_and_lateral_grip():
    """USD snowboard body rotated +90 deg around +Z must still glide along duck +X."""
    cfg = SnowboardForceCfg(board_yaw_offset_deg=90.0, carving_yaw_gain=0.35)
    q_board = _yaw_quat(math.radians(90.0))
    w = torch.zeros((1, 3))

    # Downhill velocity along world +X -> low drag purely along -X
    v_fwd = torch.tensor([[1.5, 0.0, 0.0]])
    f_fwd, _, v_loc_fwd = compute_snowboard_edge_forces(v_fwd, w, q_board, cfg=cfg)
    assert math.isclose(v_loc_fwd[0, 0].item(), 1.5, abs_tol=1e-5)
    assert abs(v_loc_fwd[0, 1].item()) < 1e-5
    assert f_fwd[0, 0].item() < 0.0
    assert abs(f_fwd[0, 1].item()) < 1e-5

    # Sideways velocity along world +Y -> strong lateral grip purely along -Y
    v_lat = torch.tensor([[0.0, 1.5, 0.0]])
    f_lat, _, _ = compute_snowboard_edge_forces(v_lat, w, q_board, cfg=cfg)
    assert f_lat[0, 1].item() < 0.0
    assert abs(f_lat[0, 0].item()) < 1e-5
    assert abs(f_lat[0, 1].item()) > 10.0 * abs(f_fwd[0, 0].item())

    # Round-trip body-local wrench conversion matches world wrench exactly
    f_b = quat_rotate_inverse(q_board, f_fwd)
    assert torch.allclose(quat_rotate(q_board, f_b), f_fwd, atol=1e-6)


def test_yaw_90_edge_angle_measures_roll_not_pitch_and_matches_left_turn_sign():
    """Leaning left (negative roll around +X) yields positive edge_angle and +yaw left torque."""
    cfg = SnowboardForceCfg(board_yaw_offset_deg=90.0, carving_yaw_gain=0.35)
    q_z90 = _yaw_quat(math.radians(90.0))
    w = torch.zeros((1, 3))
    v_fwd = torch.tensor([[2.0, 0.0, 0.0]])

    # Pure forward pitch on +90 deg board must NOT trigger roll edge_angle
    q_pitched_board = quat_mul(_pitch_quat(0.25), q_z90)
    assert abs(compute_edge_angle(q_pitched_board, board_yaw_offset_deg=90.0).item()) < 1e-5

    # Lean left (roll = -0.25 rad -> board +Z tilts toward +Y left) -> +edge_angle -> +tau_z (left turn)
    q_lean_left = quat_mul(_roll_quat(-0.25), q_z90)
    edge_left = compute_edge_angle(q_lean_left, board_yaw_offset_deg=90.0).item()
    assert edge_left > 0.2
    _, tau_left, _ = compute_snowboard_edge_forces(v_fwd, w, q_lean_left, cfg=cfg)
    assert tau_left[0, 2].item() > 0.05

    # Lean right (roll = +0.25 rad) -> -edge_angle -> -tau_z (right turn)
    q_lean_right = quat_mul(_roll_quat(0.25), q_z90)
    edge_right = compute_edge_angle(q_lean_right, board_yaw_offset_deg=90.0).item()
    assert math.isclose(edge_right, -edge_left, abs_tol=1e-5)
    _, tau_right, _ = compute_snowboard_edge_forces(v_fwd, w, q_lean_right, cfg=cfg)
    assert math.isclose(tau_right[0, 2].item(), -tau_left[0, 2].item(), abs_tol=1e-5)

    # Sanity check align_board_quat recovers identity for pure +90 deg yaw
    q_aligned = align_board_quat(q_z90, yaw_offset_deg=90.0)
    assert abs(q_aligned[0, 3].item()) > 0.999999
