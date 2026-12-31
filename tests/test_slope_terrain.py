"""Unit tests for custom downhill slope terrain math."""

import math

from microduck_isaaclab.tasks.snowboard.slope_terrain import (
    DEFAULT_TRAIN_SLOPE_DEGS,
    RAMP_DEG_MAX,
    RAMP_DEG_MIN,
    compute_downhill_origin,
    compute_flush_spawn_z_offset,
    compute_slope_lane_specs,
    slope_angle_rad,
)


def _rot_y_xyzw(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z, w = q
    cx = y * v[2] - z * v[1]
    cy = z * v[0] - x * v[2]
    cz = x * v[1] - y * v[0]
    d = x * v[0] + y * v[1] + z * v[2]
    s = 2.0 * w * w - 1.0
    return (
        v[0] * s + 2.0 * w * cx + 2.0 * d * x,
        v[1] * s + 2.0 * w * cy + 2.0 * d * y,
        v[2] * s + 2.0 * w * cz + 2.0 * d * z,
    )


def test_slope_angle_interpolation_bounds():
    assert math.isclose(math.degrees(slope_angle_rad(0.0)), RAMP_DEG_MIN, abs_tol=1e-6)
    assert math.isclose(math.degrees(slope_angle_rad(1.0)), RAMP_DEG_MAX, abs_tol=1e-6)
    assert math.isclose(math.degrees(slope_angle_rad(-0.5)), RAMP_DEG_MIN, abs_tol=1e-6)
    assert math.isclose(math.degrees(slope_angle_rad(2.0)), RAMP_DEG_MAX, abs_tol=1e-6)
    mid = 0.5 * (RAMP_DEG_MIN + RAMP_DEG_MAX)
    assert math.isclose(math.degrees(slope_angle_rad(0.5)), mid, abs_tol=1e-6)


def test_downhill_origin_lies_on_ramp_surface_above_zero():
    angle = slope_angle_rad(0.5)
    origin = compute_downhill_origin(spawn_offset_x=1.0, width=4.0, angle_rad=angle, ramp_length=10.0)
    assert origin.shape == (3,)
    assert math.isclose(origin[0], 1.0, abs_tol=1e-6)
    assert math.isclose(origin[1], 2.0, abs_tol=1e-6)
    # Ramp starts at z=+drop and descends to z=0 at x=ramp_length -> always >= 0
    expected_z = (10.0 - 1.0) * math.tan(angle)
    assert math.isclose(origin[2], expected_z, abs_tol=1e-6)
    assert origin[2] > 0.0


def test_six_static_cuboid_slope_lanes_geometry():
    specs = compute_slope_lane_specs(
        slope_degs=DEFAULT_TRAIN_SLOPE_DEGS,
        ramp_length=40.0,
        lane_width=12.0,
        lane_gap=4.0,
        spawn_offset_x=1.0,
        thickness=0.5,
    )
    assert len(specs) == 6
    # Lanes are symmetrically placed around y = 0 with pitch = lane_width + lane_gap = 16 m
    ys = [s.center_pos[1] for s in specs]
    assert math.isclose(sum(ys), 0.0, abs_tol=1e-6)
    for a, b in zip(ys, ys[1:]):
        assert math.isclose(b - a, 16.0, abs_tol=1e-6)

    for spec in specs:
        surf_len, width, thick = spec.size
        cx, cy, cz = spec.center_pos
        drop = spec.ramp_length * math.tan(spec.angle_rad)

        # Top surface start (local x=-surf_len/2, z=+thick/2) -> world (0, cy, drop)
        p0 = _rot_y_xyzw(spec.rot_xyzw, (-0.5 * surf_len, 0.0, 0.5 * thick))
        assert math.isclose(cx + p0[0], 0.0, abs_tol=1e-5)
        assert math.isclose(cz + p0[2], drop, abs_tol=1e-5)

        # Top surface end (local x=+surf_len/2, z=+thick/2) -> world (ramp_length, cy, 0)
        p1 = _rot_y_xyzw(spec.rot_xyzw, (0.5 * surf_len, 0.0, 0.5 * thick))
        assert math.isclose(cx + p1[0], spec.ramp_length, abs_tol=1e-5)
        assert math.isclose(cz + p1[2], 0.0, abs_tol=1e-5)

        # Spawn origin sits flush on the ramp surface at x = spawn_offset_x
        sx, sy, sz = spec.spawn_origin
        assert math.isclose(sx, 1.0, abs_tol=1e-6)
        assert math.isclose(sy, cy, abs_tol=1e-6)
        assert math.isclose(sz, (spec.ramp_length - 1.0) * math.tan(spec.angle_rad), abs_tol=1e-5)


def test_flush_spawn_z_offset_scales_monotonically_with_slope():
    z6 = compute_flush_spawn_z_offset(math.radians(6.0))
    z12 = compute_flush_spawn_z_offset(math.radians(12.0))
    z20 = compute_flush_spawn_z_offset(math.radians(20.0))
    assert 0.135 < z6 < z12 < z20 < 0.152
    assert math.isclose(z12, (0.1335 + 0.005) / math.cos(math.radians(12.0)), abs_tol=1e-6)
