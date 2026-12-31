"""Custom downhill slope + flat runout terrain for Microduck snowboarding (Isaac Lab 3.1.0).

Inspired by ``microduck_rl/src/mjlab_microduck/tasks/slope_terrain.py``:
- No flat center pyramid platform — robots spawn directly on the upper section of a
  continuous ``+x`` downward ramp so gravity initiates smooth gliding with zero push.
- A flat runout slab joins seamlessly at the bottom of the ramp so robots never fall
  into the void.
- Slope angle interpolates linearly with curriculum ``difficulty`` in ``[deg_min, deg_max]``.
"""

from __future__ import annotations

import math

import numpy as np

RAMP_DEG_MIN: float = 3.0
RAMP_DEG_MAX: float = 18.0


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
) -> np.ndarray:
    """Compute local sub-terrain spawn point ``[x, y, z]`` lying flush on the ramp surface."""
    x = float(spawn_offset_x)
    y = 0.5 * float(width)
    z = -x * math.tan(float(angle_rad))
    return np.array([x, y, z], dtype=np.float64)


def downhill_slope_terrain(difficulty: float, cfg):
    """Generate a seamless ``+x`` downhill ramp + flat runout ``trimesh`` sub-terrain."""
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

    # 1) Downhill ramp slab: top surface starts at (x=0, z=0) and descends along +x to (x=ramp_len, z=-drop)
    surf_len = ramp_len / math.cos(angle)
    ramp = trimesh.creation.box(extents=[surf_len, width, thickness])
    # Rotate by +angle around +Y so +x edge descends (-z)
    rot_y = trimesh.transformations.rotation_matrix(angle, [0.0, 1.0, 0.0])
    ramp.apply_transform(rot_y)
    # Shift so the top surface passes cleanly through (0, width/2, 0) and (ramp_len, width/2, -drop)
    ramp_cx = 0.5 * ramp_len - 0.5 * thickness * math.sin(angle)
    ramp_cz = -0.5 * drop - 0.5 * thickness * math.cos(angle)
    ramp.apply_translation([ramp_cx, 0.5 * width, ramp_cz])

    # 2) Flat runout slab at the bottom (z = -drop), x in [ramp_len, ramp_len + runout_len]
    runout = trimesh.creation.box(extents=[runout_len, width, thickness])
    runout.apply_translation([ramp_len + 0.5 * runout_len, 0.5 * width, -drop - 0.5 * thickness])

    origin = compute_downhill_origin(cfg.spawn_offset_x, width, angle)
    return [ramp, runout], origin


def make_downhill_slope_terrain_cfg(**kwargs):
    """Build an Isaac Lab ``SubTerrainBaseCfg`` for ``downhill_slope_terrain`` (lazy import)."""
    from isaaclab.terrains import SubTerrainBaseCfg
    from isaaclab.utils import configclass

    @configclass
    class DownhillSlopeTerrainCfg(SubTerrainBaseCfg):
        function = downhill_slope_terrain
        deg_min: float = RAMP_DEG_MIN
        deg_max: float = RAMP_DEG_MAX
        ramp_length: float = 10.0
        runout_length: float = 4.0
        spawn_offset_x: float = 1.0
        thickness: float = 0.5

    return DownhillSlopeTerrainCfg(**kwargs)
