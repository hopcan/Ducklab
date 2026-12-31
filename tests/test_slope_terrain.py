"""Unit tests for custom downhill slope terrain math."""

import math

from microduck_isaaclab.tasks.snowboard.slope_terrain import (
    RAMP_DEG_MAX,
    RAMP_DEG_MIN,
    compute_downhill_origin,
    slope_angle_rad,
)


def test_slope_angle_interpolation_bounds():
    assert math.isclose(math.degrees(slope_angle_rad(0.0)), RAMP_DEG_MIN, abs_tol=1e-6)
    assert math.isclose(math.degrees(slope_angle_rad(1.0)), RAMP_DEG_MAX, abs_tol=1e-6)
    assert math.isclose(math.degrees(slope_angle_rad(-0.5)), RAMP_DEG_MIN, abs_tol=1e-6)
    assert math.isclose(math.degrees(slope_angle_rad(2.0)), RAMP_DEG_MAX, abs_tol=1e-6)
    mid = 0.5 * (RAMP_DEG_MIN + RAMP_DEG_MAX)
    assert math.isclose(math.degrees(slope_angle_rad(0.5)), mid, abs_tol=1e-6)


def test_downhill_origin_lies_on_ramp_surface():
    angle = slope_angle_rad(0.5)
    origin = compute_downhill_origin(spawn_offset_x=1.0, width=4.0, angle_rad=angle)
    assert origin.shape == (3,)
    assert math.isclose(origin[0], 1.0, abs_tol=1e-6)
    assert math.isclose(origin[1], 2.0, abs_tol=1e-6)
    # Ramp descends along +x -> z = -x * tan(angle) < 0
    assert math.isclose(origin[2], -math.tan(angle), abs_tol=1e-6)
    assert origin[2] < 0.0
