"""Custom downhill slope + flat runout terrain for Microduck snowboarding (Isaac Lab 3.1.0).

All geometry sits strictly at ``z >= 0.0`` (top of ramp at ``z = +drop``, descending along
``+x`` to a flat runout at ``z = 0.0`` flush with the terrain border). Keeping the entire
track above ``z = 0`` prevents any collision with Newton/TerrainImporter's ``z = 0`` plane.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

RAMP_DEG_MIN: float = 5.0
RAMP_DEG_MAX: float = 20.0

# Multi-slope independent static cuboid lane defaults (zero-gap native box primitives in MJWarp)
DEFAULT_TRAIN_SLOPE_DEGS: tuple[float, ...] = (6.0, 9.0, 12.0, 15.0, 18.0, 20.0)
DEFAULT_SLOPE_THICKNESS: float = 0.5
# Measured trunk_base height above board bottom in SNOWBOARD_HOME_JOINT_POS (0.1295 + 0.004 m)
DEFAULT_BOARD_BOTTOM_OFFSET: float = 0.1335
# Gentle normal clearance above true slope surface at t=0 (~5 mm -> eliminates ~4 cm drop shock)
DEFAULT_SPAWN_CLEARANCE: float = 0.005


@dataclass(frozen=True)
class SlopeLaneSpec:
    """Exact geometry and spawn pose for a single independent static cuboid downhill lane."""

    index: int
    deg: float
    angle_rad: float
    ramp_length: float
    lane_width: float
    thickness: float
    size: tuple[float, float, float]
    center_pos: tuple[float, float, float]
    rot_xyzw: tuple[float, float, float, float]
    rot_wxyz: tuple[float, float, float, float]
    spawn_origin: tuple[float, float, float]


def compute_flush_spawn_z_offset(
    angle_rad: float,
    board_bottom_offset: float = DEFAULT_BOARD_BOTTOM_OFFSET,
    clearance: float = DEFAULT_SPAWN_CLEARANCE,
) -> float:
    """World-Z offset of ``trunk_base`` above the slope surface for a gentle flush spawn."""
    return (float(board_bottom_offset) + float(clearance)) / math.cos(float(angle_rad))


def compute_slope_lane_specs(
    slope_degs: Sequence[float] = DEFAULT_TRAIN_SLOPE_DEGS,
    ramp_length: float = 40.0,
    lane_width: float = 12.0,
    lane_gap: float = 4.0,
    spawn_offset_x: float = 1.0,
    thickness: float = DEFAULT_SLOPE_THICKNESS,
) -> tuple[SlopeLaneSpec, ...]:
    """Compute exact pose and geometry for ``N`` independent parallel static cuboid slopes.

    Each lane is an independent box primitive whose top surface starts at ``(x=0, z=+drop)``
    and descends strictly above ``z >= 0`` along ``+x`` to ``(x=ramp_length, z=0)``.
    Because each lane is spawned as its own primitive cuboid prim (never merged into a single
    concave terrain mesh), MJWarp collides against exact box geometry with 0.000 mm hull gap.
    """
    n = len(slope_degs)
    if n == 0:
        raise ValueError("slope_degs must contain at least one slope angle.")

    ramp_len = float(ramp_length)
    width = float(lane_width)
    gap = float(lane_gap)
    thick = float(thickness)
    sx = float(spawn_offset_x)
    pitch_y = width + gap

    specs: list[SlopeLaneSpec] = []
    for i, deg_val in enumerate(slope_degs):
        deg = float(deg_val)
        angle = math.radians(deg)
        surf_len = ramp_len / math.cos(angle)
        drop = ramp_len * math.tan(angle)

        cy = (i - 0.5 * (n - 1)) * pitch_y
        cx = 0.5 * ramp_len - 0.5 * thick * math.sin(angle)
        cz = 0.5 * drop - 0.5 * thick * math.cos(angle)

        half = 0.5 * angle
        sp, cp = math.sin(half), math.cos(half)
        rot_xyzw = (0.0, sp, 0.0, cp)
        rot_wxyz = (cp, 0.0, sp, 0.0)

        spawn_z = (ramp_len - sx) * math.tan(angle)
        specs.append(
            SlopeLaneSpec(
                index=i,
                deg=deg,
                angle_rad=angle,
                ramp_length=ramp_len,
                lane_width=width,
                thickness=thick,
                size=(surf_len, width, thick),
                center_pos=(cx, cy, cz),
                rot_xyzw=rot_xyzw,
                rot_wxyz=rot_wxyz,
                spawn_origin=(sx, cy, spawn_z),
            )
        )
    return tuple(specs)


def make_slope_cuboid_asset_cfg(
    spec: SlopeLaneSpec,
    prim_path: str | None = None,
    static_friction: float = 0.04,
    dynamic_friction: float = 0.03,
    restitution: float = 0.0,
    diffuse_color: tuple[float, float, float] = (0.92, 0.96, 1.0),
):
    """Build an Isaac Lab ``AssetBaseCfg`` static cuboid collider for one slope lane."""
    from isaaclab.assets import AssetBaseCfg
    import isaaclab.sim as sim_utils

    # Auto-detect Isaac Lab 3.x (xyzw) vs 2.x (wxyz) quaternion convention on InitialStateCfg
    default_rot = AssetBaseCfg.InitialStateCfg().rot
    rot = spec.rot_xyzw if abs(float(default_rot[3])) > 0.5 else spec.rot_wxyz

    collision_cfg_cls = getattr(sim_utils, "CollisionPropertiesCfg", None)
    if collision_cfg_cls is None:
        from isaaclab.sim.schemas import UsdPhysicsCollisionCfg as collision_cfg_cls

    return AssetBaseCfg(
        prim_path=prim_path if prim_path is not None else f"/World/slope_{spec.index}",
        spawn=sim_utils.CuboidCfg(
            size=spec.size,
            rigid_props=None,
            collision_props=collision_cfg_cls(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=float(static_friction),
                dynamic_friction=float(dynamic_friction),
                restitution=float(restitution),
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=diffuse_color,
                roughness=0.55,
                metallic=0.0,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=spec.center_pos,
            rot=rot,
        ),
    )


def slope_angle_rad(
    difficulty: float,
    deg_min: float = RAMP_DEG_MIN,
    deg_max: float = RAMP_DEG_MAX,
) -> float:
    """Linearly interpolate slope angle [rad] from ``difficulty`` in ``[0, 1]``."""
    d = max(0.0, min(1.0, float(difficulty)))
    return math.radians(deg_min + d * (deg_max - deg_min))


def compute_downhill_origin(
    spawn_offset_x: float,
    width: float,
    angle_rad: float,
    ramp_length: float = 10.0,
) -> np.ndarray:
    """Compute local sub-terrain spawn point ``[x, y, z]`` lying flush on the ramp surface.

    Because the bottom of the ramp sits at ``z = 0.0``, the top of the ramp at ``x = 0``
    is at ``z = ramp_length * tan(angle)`` and the surface at ``x`` is at
    ``z = (ramp_length - x) * tan(angle) >= 0``.
    """
    x = float(spawn_offset_x)
    y = 0.5 * float(width)
    z = (float(ramp_length) - x) * math.tan(float(angle_rad))
    return np.array([x, y, z], dtype=np.float64)


def downhill_slope_terrain(difficulty: float, cfg):
    """Generate a seamless ``+x`` downhill ramp (``z = +drop -> 0``) + flat runout (``z = 0``)."""
    import trimesh

    angle = slope_angle_rad(difficulty, cfg.deg_min, cfg.deg_max)
    ramp_len = float(cfg.ramp_length)
    runout_len = float(cfg.runout_length)
    width = float(cfg.size[1])
    thickness = float(cfg.thickness)

    if ramp_len + runout_len > float(cfg.size[0]) + 1e-6:
        raise ValueError(
            f"ramp_length ({ramp_len}) + runout_length ({runout_len}) must fit inside size[0] ({cfg.size[0]})"
        )

    drop = ramp_len * math.tan(angle)

    # 1) Downhill ramp slab: top surface starts at (x=0, z=+drop) and descends along +x to (x=ramp_len, z=0)
    surf_len = ramp_len / math.cos(angle)
    ramp = trimesh.creation.box(extents=[surf_len, width, thickness])
    rot_y = trimesh.transformations.rotation_matrix(angle, [0.0, 1.0, 0.0])
    ramp.apply_transform(rot_y)
    ramp_cx = 0.5 * ramp_len - 0.5 * thickness * math.sin(angle)
    ramp_cz = 0.5 * drop - 0.5 * thickness * math.cos(angle)
    ramp.apply_translation([ramp_cx, 0.5 * width, ramp_cz])

    # 2) Optional flat runout slab (disabled by default: concatenating a flat runout onto
    # an inclined ramp creates a concave L-valley whose convex hull floats above the ramp in MJWarp!)
    meshes = [ramp]
    if runout_len > 1e-6:
        runout = trimesh.creation.box(extents=[runout_len, width, thickness])
        runout.apply_translation([ramp_len + 0.5 * runout_len, 0.5 * width, -0.5 * thickness])
        meshes.append(runout)

    origin = compute_downhill_origin(cfg.spawn_offset_x, width, angle, ramp_length=ramp_len)
    return meshes, origin


def make_downhill_slope_terrain_cfg(**kwargs):
    """Build an Isaac Lab ``SubTerrainBaseCfg`` for ``downhill_slope_terrain`` (lazy import)."""
    from isaaclab.terrains import SubTerrainBaseCfg
    from isaaclab.utils import configclass

    @configclass
    class DownhillSlopeTerrainCfg(SubTerrainBaseCfg):
        function = downhill_slope_terrain
        deg_min: float = RAMP_DEG_MIN
        deg_max: float = RAMP_DEG_MAX
        ramp_length: float = 35.0
        runout_length: float = 0.0
        spawn_offset_x: float = 1.0
        thickness: float = 0.5

    return DownhillSlopeTerrainCfg(**kwargs)
