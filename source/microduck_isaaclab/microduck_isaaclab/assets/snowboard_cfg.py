"""Parametric snowboard geometry, mass, material, and closed-loop D6 constraint config."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SnowboardCfg:
    """Configuration for the forward-facing snowboard attached to both feet."""

    # Geometry [m] (parametric box; replace with mesh path later if desired)
    length: float = 0.28
    width: float = 0.11
    thickness: float = 0.008
    # Yaw rotation around world +Z [deg] (0.0 = length along +X, 90.0 = length along +Y)
    yaw_deg: float = 90.0
    # Extra mass [kg]
    mass: float = 0.12

    # Attachment rigid-body prim names in USD articulation (from robot_groundcontact.xml)
    parent_body_name: str = "ankle_left"
    closed_loop_body_name: str = "ankle_right"
    board_prim_name: str = "snowboard"

    # Low isotropic contact friction on the base (anisotropic drag/edging is injected in PyTorch)
    static_friction: float = 0.04
    dynamic_friction: float = 0.03
    restitution: float = 0.0

    # Extra offset from the bottom-center of both feet (top surface of board sits flush at feet min_z) [m]
    offset_xyz: tuple[float, float, float] = (0.01, 0.0, 0.0)

    # Loop-closing D6 joint compliance tuned for 29 g ankle + 120 g board at dt=0.005 s (200 Hz):
    # critically damped (~57 rad/s) so the closed loop holds both feet firmly without exploding.
    d6_linear_stiffness: float = 400.0
    d6_linear_damping: float = 12.0
    d6_angular_stiffness: float = 15.0
    d6_angular_damping: float = 0.8
    d6_break_force: float = 1.0e6
    d6_break_torque: float = 1.0e6

    # PhysX solver tuning recommended for closed-loop articulations
    solver_position_iteration_count: int = 16
    solver_velocity_iteration_count: int = 4

    # Default nominal stance spacing if foot positions cannot be queried automatically [m]
    fallback_stance_half_width_y: float = 0.035


DEFAULT_SNOWBOARD_CFG = SnowboardCfg()
