"""Baseline ``Microduck-Velocity-Flat-v0`` environment config (65D mouth-v1, 50 Hz)."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils

from microduck_isaaclab.assets import make_microduck_articulation_cfg
from microduck_isaaclab.layout import JOINT_NAMES
from microduck_isaaclab.tasks import mdp as microduck_mdp
from microduck_isaaclab.tasks.physics_preset import make_physics_preset_cfg


@configclass
class VelocitySceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=0.9,
            restitution=0.0,
        ),
    )
    robot = make_microduck_articulation_cfg()


@configclass
class VelocityCommandsCfg:
    base_velocity = base_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.1,
        heading_command=False,
        debug_vis=False,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.15, 0.35),
            lin_vel_y=(-0.12, 0.12),
            ang_vel_z=(-0.8, 0.8),
        ),
    )


@configclass
class VelocityActionsCfg:
    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINT_NAMES),
        scale=0.5,
        use_default_offset=True,
    )


@configclass
class VelocityObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Canonical mouth-v1 65-D actor observation order
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=microduck_mdp.joint_pos_rel_home, params={"use_snowboard_crouch": False})
        joint_vel = ObsTerm(func=microduck_mdp.joint_vel_ordered)
        last_action = ObsTerm(func=base_mdp.last_action)
        twist_cmd = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "base_velocity"})
        head_pose_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 4})
        body_pose_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 6})
        mouth_cmd = ObsTerm(func=microduck_mdp.zero_cmd, params={"dim": 1})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class VelocityEventsCfg:
    reset_base = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )
    reset_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.95, 1.05), "velocity_range": (0.0, 0.0)},
    )


@configclass
class VelocityRewardsCfg:
    track_lin_vel = RewTerm(
        func=base_mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    track_ang_vel = RewTerm(
        func=base_mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.4},
    )
    upright = RewTerm(func=microduck_mdp.upright_reward, weight=1.0)
    action_rate = RewTerm(func=microduck_mdp.action_rate_l2, weight=-0.02)
    termination_penalty = RewTerm(func=base_mdp.is_terminated, weight=-5.0)


@configclass
class VelocityTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=base_mdp.bad_orientation,
        params={"limit_angle": 1.0, "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class MicroduckVelocityEnvCfg(ManagerBasedRLEnvCfg):
    scene: VelocitySceneCfg = VelocitySceneCfg(num_envs=2048, env_spacing=1.5)
    observations: VelocityObservationsCfg = VelocityObservationsCfg()
    actions: VelocityActionsCfg = VelocityActionsCfg()
    commands: VelocityCommandsCfg = VelocityCommandsCfg()
    rewards: VelocityRewardsCfg = VelocityRewardsCfg()
    terminations: VelocityTerminationsCfg = VelocityTerminationsCfg()
    events: VelocityEventsCfg = VelocityEventsCfg()

    def __post_init__(self):
        # 200 Hz physics / decimation 4 -> 50 Hz control frequency
        self.sim.dt = 0.005
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False
        preset = make_physics_preset_cfg(default_backend="newton_mjwarp")
        if preset is not None:
            self.sim.physics = preset
