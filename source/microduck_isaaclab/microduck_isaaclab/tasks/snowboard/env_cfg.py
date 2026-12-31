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
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils

from microduck_isaaclab.assets import make_microduck_snowboard_articulation_cfg
from microduck_isaaclab.layout import JOINT_NAMES
from microduck_isaaclab.physics import SnowboardForceCfg
from microduck_isaaclab.tasks import mdp as microduck_mdp
from microduck_isaaclab.tasks.physics_preset import make_physics_preset_cfg
from microduck_isaaclab.tasks.snowboard.slope_terrain import make_downhill_slope_terrain_cfg

# Single pure-convex downhill ramp for training so MJWarp collision matches the visual slope
# to 0.000 mm (concatenating multiple slopes or a flat border creates a floating convex hull).
TRAIN_SLOPE_DEG: float = 12.0


@configclass
class SnowboardSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(36.0, 12.0),
            border_width=0.0,
            num_rows=1,
            num_cols=1,
            curriculum=False,
            sub_terrains={
                "downhill_slope": make_downhill_slope_terrain_cfg(
                    proportion=1.0,
                    deg_min=TRAIN_SLOPE_DEG,
                    deg_max=TRAIN_SLOPE_DEG,
                    ramp_length=35.0,
                    runout_length=0.0,
                    spawn_offset_x=1.0,
                ),
            },
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.92, 0.96, 1.0),  # Snow-white with subtle icy-blue tint (RTX)
            roughness=0.55,
            metallic=0.0,
        ),
        max_init_terrain_level=0,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.04,
            dynamic_friction=0.03,
            restitution=0.0,
        ),
    )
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
            "deg_min": TRAIN_SLOPE_DEG,
            "deg_max": TRAIN_SLOPE_DEG,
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
            "force_cfg": SnowboardForceCfg(),
            "deg_min": TRAIN_SLOPE_DEG,
            "deg_max": TRAIN_SLOPE_DEG,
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
        # 200 Hz physics / decimation 4 -> 50 Hz control frequency
        self.sim.dt = 0.005
        self.decimation = 4
        self.episode_length_s = 15.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False
        # Default global multi-env framing (overridden when --watch_env <idx> is passed)
        self.viewer.eye = (1.5, 2.2, 1.1)
        self.viewer.lookat = (2.5, 0.0, -0.2)
        preset = make_physics_preset_cfg(default_backend="newton_mjwarp")
        if preset is not None:
            self.sim.physics = preset
