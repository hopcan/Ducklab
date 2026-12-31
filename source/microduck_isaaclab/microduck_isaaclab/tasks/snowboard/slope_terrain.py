"""Custom downhill slope + flat runout terrain for Microduck snowboarding (Isaac Lab 3.1.0).

All geometry sits strictly at ``z >= 0.0`` (top of ramp at ``z = +drop``, descending along
``+x`` to a flat runout at ``z = 0.0`` flush with the terrain border). Keeping the entire
track above ``z = 0`` prevents any collision with Newton/TerrainImporter's ``z = 0`` plane.
"""

from __future__ import annotations

import math

import numpy as np

RAMP_DEG_MIN: float = 5.0
RAMP_DEG_MAX: float = 20.0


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
