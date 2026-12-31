"""Closed-loop ``Microduck-Snowboard-Slope-v0`` environment config (65D mouth-v1, 50 Hz)."""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils

from microduck_isaaclab.assets import DEFAULT_SNOWBOARD_CFG, make_microduck_snowboard_articulation_cfg
from microduck_isaaclab.layout import JOINT_NAMES
from microduck_isaaclab.physics import SnowboardForceCfg
from microduck_isaaclab.tasks import mdp as microduck_mdp
from microduck_isaaclab.tasks.physics_preset import make_physics_preset_cfg
from microduck_isaaclab.tasks.snowboard.slope_terrain import (
    DEFAULT_TRAIN_SLOPE_DEGS,
    compute_slope_lane_specs,
    make_slope_cuboid_asset_cfg,
)

# 6 independent static cuboid downhill lanes (6..20 deg): each lane is a native box primitive
# in MJWarp so contact matches the visual slope to 0.000 mm (gap = +0.004 m = half board thickness)
# while restoring full multi-slope generalization.
TRAIN_SLOPE_DEGS: tuple[float, ...] = DEFAULT_TRAIN_SLOPE_DEGS
TRAIN_RAMP_LENGTH: float = 40.0
TRAIN_LANE_WIDTH: float = 12.0
TRAIN_LANE_GAP: float = 4.0
TRAIN_SPAWN_OFFSET_X: float = 1.0

_TRAIN_LANE_SPECS = compute_slope_lane_specs(
    slope_degs=TRAIN_SLOPE_DEGS,
    ramp_length=TRAIN_RAMP_LENGTH,
    lane_width=TRAIN_LANE_WIDTH,
    lane_gap=TRAIN_LANE_GAP,
    spawn_offset_x=TRAIN_SPAWN_OFFSET_X,
)


@configclass
class SnowboardSceneCfg(InteractiveSceneCfg):
    slope_0 = make_slope_cuboid_asset_cfg(_TRAIN_LANE_SPECS[0])
    slope_1 = make_slope_cuboid_asset_cfg(_TRAIN_LANE_SPECS[1])
    slope_2 = make_slope_cuboid_asset_cfg(_TRAIN_LANE_SPECS[2])
    slope_3 = make_slope_cuboid_asset_cfg(_TRAIN_LANE_SPECS[3])
    slope_4 = make_slope_cuboid_asset_cfg(_TRAIN_LANE_SPECS[4])
    slope_5 = make_slope_cuboid_asset_cfg(_TRAIN_LANE_SPECS[5])
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1600.0, color=(0.88, 0.94, 1.0)),
    )
    robot = make_microduck_snowboard_articulation_cfg()


@configclass
class SnowboardActionsCfg:
    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINT_NAMES),
        scale=0.35,
        use_default_offset=True,
    )


@configclass
class SnowboardObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Canonical mouth-v1 65-D actor observation (commands zero-padded for pure glide balance)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=microduck_mdp.joint_pos_rel_home, params={"use_snowboard_crouch": True})
        joint_vel = ObsTerm(func=microduck_mdp.joint_vel_ordered)
        last_action = ObsTerm(func=base_mdp.last_action)
        twist_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 3})
        head_pose_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 4})
        body_pose_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 6})
        mouth_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 1})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SnowboardEventsCfg:
    snowboard_friction = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="snowboard"),
            "static_friction_range": (0.02, 0.05),
            "dynamic_friction_range": (0.02, 0.04),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )
    reset_base = EventTerm(
        func=microduck_mdp.reset_on_slope_pose,
        mode="reset",
        params={
            "slope_degs": TRAIN_SLOPE_DEGS,
            "ramp_length": TRAIN_RAMP_LENGTH,
            "lane_width": TRAIN_LANE_WIDTH,
            "lane_gap": TRAIN_LANE_GAP,
            "spawn_offset_x": TRAIN_SPAWN_OFFSET_X,
            "yaw_range": (-0.06, 0.06),
            "xy_jitter": 0.05,
        },
    )
    reset_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        # Keep exact symmetric crouch at t=0 so left & right ankles do not fight the closed-loop board
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    apply_snow_forces = EventTerm(
        func=microduck_mdp.apply_snowboard_anisotropic_forces,
        mode="interval",
        interval_range_s=(0.005, 0.005),
        params={
            "board_body_name": "snowboard",
            "force_cfg": SnowboardForceCfg(
                # Regular sideways stance: board's own 0.28 m +X axis points downhill (left foot forward)
                board_yaw_offset_deg=0.0,
            ),
            "slope_degs": TRAIN_SLOPE_DEGS,
        },
    )


@configclass
class SnowboardRewardsCfg:
    forward_glide = RewTerm(
        func=microduck_mdp.snowboard_forward_glide_reward,
        weight=4.0,
        params={"target_speed_min": 0.4, "target_speed_max": 2.5},
    )
    stance_height = RewTerm(
        func=microduck_mdp.stance_height_above_board_reward,
        weight=1.5,
        params={"target_height": 0.120, "std": 0.025},
    )
    upright = RewTerm(func=microduck_mdp.upright_reward, weight=1.5)
    heading_align = RewTerm(func=microduck_mdp.snowboard_heading_alignment_reward, weight=0.8)
    alive = RewTerm(func=microduck_mdp.alive_reward, weight=0.2)
    foot_binding = RewTerm(func=microduck_mdp.foot_binding_penalty, weight=-3.0)
    stall_penalty = RewTerm(
        func=microduck_mdp.snowboard_stall_penalty,
        weight=-1.0,
        params={"min_speed": 0.30},
    )
    lateral_slip = RewTerm(func=microduck_mdp.snowboard_lateral_slip_penalty, weight=-0.8)
    joint_deviation = RewTerm(
        func=microduck_mdp.joint_deviation_l2,
        weight=-0.1,
        params={"use_snowboard_crouch": True},
    )
    action_rate = RewTerm(func=microduck_mdp.action_rate_l2, weight=-0.02)
    termination_penalty = RewTerm(func=base_mdp.is_terminated, weight=-5.0)


@configclass
class SnowboardTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=base_mdp.bad_orientation,
        params={"limit_angle": 0.75, "asset_cfg": SceneEntityCfg("robot")},
    )
    collapsed_stance = DoneTerm(
        func=microduck_mdp.collapsed_stance_termination,
        params={"min_height": 0.085},
    )
    runaway_or_nan = DoneTerm(
        func=microduck_mdp.runaway_or_nonfinite_termination,
        params={"max_speed": 8.0},
    )


@configclass
class MicroduckSnowboardEnvCfg(ManagerBasedRLEnvCfg):
    scene: SnowboardSceneCfg = SnowboardSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: SnowboardObservationsCfg = SnowboardObservationsCfg()
    actions: SnowboardActionsCfg = SnowboardActionsCfg()
    rewards: SnowboardRewardsCfg = SnowboardRewardsCfg()
    terminations: SnowboardTerminationsCfg = SnowboardTerminationsCfg()
    events: SnowboardEventsCfg = SnowboardEventsCfg()

    def __post_init__(self):
        # 400 Hz physics / decimation 8 -> 50 Hz control frequency (4x more stable for welded closed loop)
        self.sim.dt = 0.0025
        self.decimation = 8
        self.episode_length_s = 15.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False
        # Default global multi-env framing (overridden when --watch_env <idx> is passed)
        self.viewer.eye = (1.5, 2.2, 1.1)
        self.viewer.lookat = (2.5, 0.0, -0.2)
        preset = make_physics_preset_cfg(default_backend="newton_mjwarp")
        if preset is not None:
            self.sim.physics = preset
