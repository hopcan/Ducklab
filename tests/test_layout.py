"""Unit tests verifying ``mouth-v1`` layout matches ``microduck_rl``."""

from microduck_isaaclab.layout import (
    ACTION_LEN,
    HOME_JOINT_POS,
    JOINT_LIMITS,
    JOINT_NAMES,
    METAL_GEAR_JOINTS,
    MOUTH_ID,
    N_JOINTS,
    OBS_LEN,
    OBS_SLICES,
    SNOWBOARD_HOME_JOINT_POS,
    home_pos_list,
)


def test_joint_layout_dimensions_and_order():
    assert N_JOINTS == 15
    assert ACTION_LEN == 15
    assert OBS_LEN == 65
    assert JOINT_NAMES[0] == "left_hip_yaw"
    assert JOINT_NAMES[MOUTH_ID] == "mouth"
    assert MOUTH_ID == 9
    assert JOINT_NAMES[10] == "right_hip_yaw"
    assert JOINT_NAMES[14] == "right_ankle"


def test_obs_slices_are_contiguous():
    cursor = 0
    for key in (
        "ang_vel",
        "gravity",
        "joint_pos",
        "joint_vel",
        "last_action",
        "twist",
        "head_pose",
        "body_pose",
        "mouth",
    ):
        lo, hi = OBS_SLICES[key]
        assert lo == cursor, f"{key} starts at {lo}, expected {cursor}"
        assert hi > lo
        cursor = hi
    assert cursor == OBS_LEN


def test_home_poses_and_limits_cover_all_joints():
    for name in JOINT_NAMES:
        assert name in HOME_JOINT_POS
        assert name in SNOWBOARD_HOME_JOINT_POS
        lo, hi = JOINT_LIMITS[name]
        assert lo <= HOME_JOINT_POS[name] <= hi
        assert lo <= SNOWBOARD_HOME_JOINT_POS[name] <= hi
    assert len(home_pos_list(False)) == N_JOINTS
    assert len(home_pos_list(True)) == N_JOINTS


def test_metal_gear_joints_are_valid():
    assert len(METAL_GEAR_JOINTS) == 5
    for name in METAL_GEAR_JOINTS:
        assert name in JOINT_NAMES


def test_snowboard_crouch_is_level_and_symmetric():
    left_sum = (
        SNOWBOARD_HOME_JOINT_POS["left_hip_pitch"]
        + SNOWBOARD_HOME_JOINT_POS["left_knee"]
        + SNOWBOARD_HOME_JOINT_POS["left_ankle"]
    )
    right_sum = (
        SNOWBOARD_HOME_JOINT_POS["right_hip_pitch"]
        + SNOWBOARD_HOME_JOINT_POS["right_knee"]
        + SNOWBOARD_HOME_JOINT_POS["right_ankle"]
    )
    assert abs(left_sum) < 0.02
    assert abs(right_sum) < 0.02
    assert abs(SNOWBOARD_HOME_JOINT_POS["left_hip_pitch"] + SNOWBOARD_HOME_JOINT_POS["right_hip_pitch"]) < 1e-6
    assert abs(SNOWBOARD_HOME_JOINT_POS["left_knee"] + SNOWBOARD_HOME_JOINT_POS["right_knee"]) < 1e-6
    assert abs(SNOWBOARD_HOME_JOINT_POS["left_ankle"] + SNOWBOARD_HOME_JOINT_POS["right_ankle"]) < 1e-6
