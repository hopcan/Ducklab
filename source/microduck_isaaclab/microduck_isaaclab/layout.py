"""Joint and observation layout for Microduck ``mouth-v1`` (65-D obs -> 15 actions).

Mirrors ``microduck_rl/src/mjlab_microduck/layout.py`` so policies trained in
Isaac Lab remain compatible with the real robot runtime hot-swap contract.
Never hard-code raw joint or observation indices anywhere else: import from here.
"""

from __future__ import annotations

LEFT_LEG_NAMES: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
)
NECK_NAMES: tuple[str, ...] = (
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
)
MOUTH_NAME: str = "mouth"
RIGHT_LEG_NAMES: tuple[str, ...] = (
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

# 15 actuated joints in policy action order
JOINT_NAMES: tuple[str, ...] = LEFT_LEG_NAMES + NECK_NAMES + (MOUTH_NAME,) + RIGHT_LEG_NAMES
N_JOINTS: int = len(JOINT_NAMES)  # 15
JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}

LEFT_LEG_IDS: tuple[int, ...] = tuple(JOINT_INDEX[n] for n in LEFT_LEG_NAMES)
NECK_IDS: tuple[int, ...] = tuple(JOINT_INDEX[n] for n in NECK_NAMES)
MOUTH_ID: int = JOINT_INDEX[MOUTH_NAME]
RIGHT_LEG_IDS: tuple[int, ...] = tuple(JOINT_INDEX[n] for n in RIGHT_LEG_NAMES)
LEG_IDS: tuple[int, ...] = LEFT_LEG_IDS + RIGHT_LEG_IDS
NON_MOUTH_IDS: tuple[int, ...] = tuple(i for i in range(N_JOINTS) if i != MOUTH_ID)

# Joints equipped with XL330-M288-T metal gears (1 A supply current limit in V4 firmware)
METAL_GEAR_JOINTS: tuple[str, ...] = (
    "left_hip_pitch",
    "right_hip_pitch",
    "left_knee",
    "right_knee",
    "neck_pitch",
)
METAL_GEAR_JOINTS_EXPR: str = r"^(left_hip_pitch|right_hip_pitch|left_knee|right_knee|neck_pitch)$"

# Mouth travel [rad]
MOUTH_CLOSED: float = -0.0872664626
MOUTH_OPEN: float = 0.5235987756
MOUTH_HOME: float = 0.0

# Contract metadata written into exported ONNX
LAYOUT_NAME: str = "mouth-v1"
MOUTH_OWNER_KEY: str = "mouth"
DEFAULT_MOUTH_OWNER: str = "robot"

# Command block dimensions in observation order
COMMAND_DIMS: tuple[tuple[str, int], ...] = (
    ("twist", 3),
    ("head_pose", 4),
    ("body_pose", 6),
    ("mouth", 1),
)


def _build_obs_slices(
    n_joints: int,
    commands: tuple[tuple[str, int], ...],
) -> dict[str, tuple[int, int]]:
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    blocks = (
        ("ang_vel", 3),
        ("gravity", 3),
        ("joint_pos", n_joints),
        ("joint_vel", n_joints),
        ("last_action", n_joints),
    ) + commands
    for name, dim in blocks:
        slices[name] = (offset, offset + dim)
        offset += dim
    slices["_len"] = (0, offset)
    return slices


OBS_SLICES: dict[str, tuple[int, int]] = _build_obs_slices(N_JOINTS, COMMAND_DIMS)
OBS_LEN: int = OBS_SLICES["_len"][1]  # 65
ACTION_LEN: int = N_JOINTS  # 15

# Default standing pose (STAND2 from microduck_constants.py)
HOME_JOINT_POS: dict[str, float] = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.4530,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "mouth": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.4530,
}

# Balanced athletic crouch pose for snowboarding:
# Based on STAND2 (CoM centered over ankles) with a slight forward-knee flex so the
# CoM stays forward of the heels (prevents backward tip-over) while keeping
# hip_pitch + knee + ankle == 0.0 so both foot soles sit strictly level on the board.
SNOWBOARD_HOME_JOINT_POS: dict[str, float] = {
    **HOME_JOINT_POS,
    "left_hip_pitch": -0.52,
    "left_knee": 0.08,
    "left_ankle": 0.44,
    "right_hip_pitch": 0.52,
    "right_knee": -0.08,
    "right_ankle": -0.44,
}

# Joint position limits [rad] from robot_groundcontact.xml
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "left_hip_yaw": (-0.4363, 0.5236),
    "left_hip_roll": (-0.3840, 0.3840),
    "left_hip_pitch": (-1.5708, 1.5708),
    "left_knee": (-1.5708, 1.5708),
    "left_ankle": (-1.5708, 1.5708),
    "neck_pitch": (-1.5708, 1.0472),
    "head_pitch": (-1.5708, 1.5708),
    "head_yaw": (-2.9671, 2.9671),
    "head_roll": (-0.4363, 0.4363),
    "mouth": (-0.0873, 0.5236),
    "right_hip_yaw": (-0.5236, 0.4363),
    "right_hip_roll": (-0.3840, 0.3840),
    "right_hip_pitch": (-1.5708, 1.5708),
    "right_knee": (-1.5708, 1.5708),
    "right_ankle": (-1.5708, 1.5708),
}


def home_pos_list(use_snowboard_crouch: bool = False) -> list[float]:
    """Return HOME joint positions ordered according to ``JOINT_NAMES``."""
    table = SNOWBOARD_HOME_JOINT_POS if use_snowboard_crouch else HOME_JOINT_POS
    return [table[name] for name in JOINT_NAMES]
