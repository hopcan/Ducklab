"""Unit tests for single-duck follow camera helper (``viewer_utils``)."""

from types import SimpleNamespace

import pytest

from microduck_isaaclab.tasks.viewer_utils import (
    FOLLOW_EYE_OFFSET,
    FOLLOW_LOOKAT_OFFSET,
    apply_watch_env,
)


def _dummy_viewer():
    return SimpleNamespace(
        origin_type="world",
        asset_name=None,
        env_index=0,
        eye=(1.5, 2.2, 1.1),
        lookat=(2.5, 0.0, -0.2),
    )


def test_watch_env_none_keeps_global_view():
    viewer = _dummy_viewer()
    changed = apply_watch_env(viewer, watch_env=None, num_envs=64)
    assert changed is False
    assert viewer.origin_type == "world"
    assert viewer.eye == (1.5, 2.2, 1.1)


def test_watch_env_sets_side_rear_follow_camera():
    viewer = _dummy_viewer()
    changed = apply_watch_env(viewer, watch_env=3, num_envs=64)
    assert changed is True
    assert viewer.origin_type == "asset_root"
    assert viewer.asset_name == "robot"
    assert viewer.env_index == 3
    assert viewer.eye == FOLLOW_EYE_OFFSET
    assert viewer.lookat == FOLLOW_LOOKAT_OFFSET


def test_watch_env_out_of_range_raises():
    viewer = _dummy_viewer()
    with pytest.raises(ValueError):
        apply_watch_env(viewer, watch_env=-1, num_envs=16)
    with pytest.raises(ValueError):
        apply_watch_env(viewer, watch_env=16, num_envs=16)
