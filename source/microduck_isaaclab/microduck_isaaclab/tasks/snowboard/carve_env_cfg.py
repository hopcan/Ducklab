"""Unified ``Microduck-Snowboard-Carve-v0`` env config: glide + carve left/right + edge-brake stop.

Reuses the canonical ``mouth-v1`` 65-D observation layout by wiring ``twist_cmd`` (indices 51:54)
to ``[v_cmd, 0.0, yaw_rate_cmd]``:
- ``v_cmd = 0.0, yaw_rate_cmd = 0.0`` (25% of commands) -> standing edge-brake stop (hockey stop)
- ``v_cmd in [0.6, 2.2], yaw_rate_cmd in [-1.0, 1.0]`` -> downhill glide + left/right carving
"""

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

# 6 independent wide static cuboid downhill lanes (6..20 deg, 50 m x 24 m each)
# -> 0.000 mm hull gap in MJWarp + plenty of carving width + full multi-slope training
CARVE_SLOPE_DEGS: tuple[float, ...] = DEFAULT_TRAIN_SLOPE_DEGS
CARVE_RAMP_LENGTH: float = 50.0
CARVE_LANE_WIDTH: float = 24.0
CARVE_LANE_GAP: float = 4.0
CARVE_SPAWN_OFFSET_X: float = 1.0

_CARVE_LANE_SPECS = compute_slope_lane_specs(
    slope_degs=CARVE_SLOPE_DEGS,
    ramp_length=CARVE_RAMP_LENGTH,
    lane_width=CARVE_LANE_WIDTH,
    lane_gap=CARVE_LANE_GAP,
    spawn_offset_x=CARVE_SPAWN_OFFSET_X,
)


@configclass
class SnowboardCarveSceneCfg(InteractiveSceneCfg):
    slope_0 = make_slope_cuboid_asset_cfg(_CARVE_LANE_SPECS[0], static_friction=0.015, dynamic_friction=0.01)
    slope_1 = make_slope_cuboid_asset_cfg(_CARVE_LANE_SPECS[1], static_friction=0.015, dynamic_friction=0.01)
    slope_2 = make_slope_cuboid_asset_cfg(_CARVE_LANE_SPECS[2], static_friction=0.015, dynamic_friction=0.01)
    slope_3 = make_slope_cuboid_asset_cfg(_CARVE_LANE_SPECS[3], static_friction=0.015, dynamic_friction=0.01)
    slope_4 = make_slope_cuboid_asset_cfg(_CARVE_LANE_SPECS[4], static_friction=0.015, dynamic_friction=0.01)
    slope_5 = make_slope_cuboid_asset_cfg(_CARVE_LANE_SPECS[5], static_friction=0.015, dynamic_friction=0.01)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1600.0, color=(0.88, 0.94, 1.0)),
    )
    robot = make_microduck_snowboard_articulation_cfg()


@configclass
class SnowboardCarveCommandsCfg:
    snowboard_cmd = base_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 5.0),
        rel_standing_envs=0.25,  # 25% edge-brake stop commands (v_cmd=0, yaw_rate=0)
        heading_command=False,
        debug_vis=False,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.6, 2.2),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


@configclass
class SnowboardCarveActionsCfg:
    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINT_NAMES),
        scale=0.35,
        use_default_offset=True,
    )


@configclass
class SnowboardCarveObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Canonical mouth-v1 65-D actor observation with live twist_cmd [v_cmd, 0, yaw_rate_cmd]
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=microduck_mdp.joint_pos_rel_home, params={"use_snowboard_crouch": True})
        joint_vel = ObsTerm(func=microduck_mdp.joint_vel_ordered)
        last_action = ObsTerm(func=base_mdp.last_action)
        twist_cmd = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "snowboard_cmd"})
        head_pose_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 4})
        body_pose_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 6})
        mouth_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 1})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SnowboardCarveEventsCfg:
    snowboard_friction = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="snowboard"),
            "static_friction_range": (0.01, 0.025),
            "dynamic_friction_range": (0.01, 0.02),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )
    reset_base = EventTerm(
        func=microduck_mdp.reset_on_slope_pose,
        mode="reset",
        params={
            "slope_degs": CARVE_SLOPE_DEGS,
            "ramp_length": CARVE_RAMP_LENGTH,
            "lane_width": CARVE_LANE_WIDTH,
            "lane_gap": CARVE_LANE_GAP,
            "spawn_offset_x": CARVE_SPAWN_OFFSET_X,
            "yaw_range": (-0.10, 0.10),
            "xy_jitter": 0.10,
        },
    )
    reset_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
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
                forward_drag_lin=0.03,
                forward_drag_quad=0.02,
                carving_yaw_gain=0.45,
                edge_angle_gain=5.0,
                max_force_n=8.0,
                max_torque_nm=0.45,
            ),
            "slope_degs": CARVE_SLOPE_DEGS,
        },
    )


@configclass
class SnowboardCarveRewardsCfg:
    track_speed = RewTerm(
        func=microduck_mdp.carve_speed_tracking_reward,
        weight=5.0,
        params={"command_name": "snowboard_cmd"},
    )
    track_yaw_rate = RewTerm(
        func=microduck_mdp.carve_yaw_rate_tracking_reward,
        weight=2.5,
        params={"command_name": "snowboard_cmd"},
    )
    edge_align = RewTerm(
        func=microduck_mdp.carve_edge_alignment_reward,
        weight=0.8,
        params={
            "command_name": "snowboard_cmd",
            "slope_degs": CARVE_SLOPE_DEGS,
            "board_yaw_offset_deg": 0.0,
        },
    )
    stance_height = RewTerm(
        func=microduck_mdp.stance_height_above_board_reward,
        weight=1.0,
        params={"target_height": 0.120, "std": 0.025},
    )
    upright = RewTerm(func=microduck_mdp.upright_reward, weight=1.0)
    alive = RewTerm(func=microduck_mdp.alive_reward, weight=0.1)
    foot_binding = RewTerm(func=microduck_mdp.foot_binding_penalty, weight=-3.0)
    joint_deviation = RewTerm(
        func=microduck_mdp.joint_deviation_l2,
        weight=-0.08,
        params={"use_snowboard_crouch": True},
    )
    action_rate = RewTerm(func=microduck_mdp.action_rate_l2, weight=-0.02)
    termination_penalty = RewTerm(func=base_mdp.is_terminated, weight=-5.0)


@configclass
class SnowboardCarveTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=base_mdp.bad_orientation,
        params={"limit_angle": 0.80, "asset_cfg": SceneEntityCfg("robot")},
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
class MicroduckSnowboardCarveEnvCfg(ManagerBasedRLEnvCfg):
    scene: SnowboardCarveSceneCfg = SnowboardCarveSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: SnowboardCarveObservationsCfg = SnowboardCarveObservationsCfg()
    actions: SnowboardCarveActionsCfg = SnowboardCarveActionsCfg()
    commands: SnowboardCarveCommandsCfg = SnowboardCarveCommandsCfg()
    rewards: SnowboardCarveRewardsCfg = SnowboardCarveRewardsCfg()
    terminations: SnowboardCarveTerminationsCfg = SnowboardCarveTerminationsCfg()
    events: SnowboardCarveEventsCfg = SnowboardCarveEventsCfg()

    def __post_init__(self):
        # 400 Hz physics / decimation 8 -> 50 Hz control frequency (4x more stable for welded closed loop)
        self.sim.dt = 0.0025
        self.decimation = 8
        self.episode_length_s = 18.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False
        self.viewer.eye = (1.5, 2.2, 1.1)
        self.viewer.lookat = (2.5, 0.0, -0.2)
        preset = make_physics_preset_cfg(default_backend="newton_mjwarp")
        if preset is not None:
            self.sim.physics = preset
