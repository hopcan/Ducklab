"""Isaac Lab ``ArticulationCfg`` builders for Microduck and Microduck-with-Snowboard."""

from __future__ import annotations

from pathlib import Path

from microduck_isaaclab.actuators import make_isaaclab_bam_actuator_cfg
from microduck_isaaclab.assets.snowboard_cfg import DEFAULT_SNOWBOARD_CFG, SnowboardCfg
from microduck_isaaclab.layout import HOME_JOINT_POS, JOINT_NAMES, SNOWBOARD_HOME_JOINT_POS

# Default relative USD paths (generated on the server by scripts/convert_mjcf.py & build_snowboard_usd.py)
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_MICRODUCK_DIR = _PROJECT_ROOT / "assets" / "microduck"


def _resolve_microduck_usd() -> str:
    direct = _MICRODUCK_DIR / "microduck.usd"
    if direct.exists():
        return str(direct)
    candidates = sorted(_MICRODUCK_DIR.glob("robot_groundcontact*/robot_groundcontact.usd*"))
    if candidates:
        return str(candidates[-1])
    return str(direct)


MICRODUCK_USD_PATH = _resolve_microduck_usd()
MICRODUCK_SNOWBOARD_USD_PATH = str(_MICRODUCK_DIR / "microduck_snowboard.usd")


def make_microduck_articulation_cfg(
    usd_path: str = MICRODUCK_USD_PATH,
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.135),
    use_snowboard_crouch: bool = False,
    use_metal_gears: bool = True,
    snowboard_cfg: SnowboardCfg | None = None,
):
    """Create an Isaac Lab ``ArticulationCfg`` for Microduck with BAM M6 actuators."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg

    sb_cfg = snowboard_cfg if snowboard_cfg is not None else DEFAULT_SNOWBOARD_CFG
    joint_pos = SNOWBOARD_HOME_JOINT_POS if use_snowboard_crouch else HOME_JOINT_POS

    bam_actuator = make_isaaclab_bam_actuator_cfg(
        joint_names_expr=list(JOINT_NAMES),
        effort_limit_sim=1.2,
        velocity_limit_sim=12.0,
        use_metal_gears=use_metal_gears,
        kp_fw=200.0,
        vin_range=(6.5, 8.2),
        vin_drop_gain_range=(0.0, 0.2),
        vin_min=6.0,
        friction_scale_range=(0.8, 1.2),
        delay_min_lag=3,
        delay_max_lag=6,
    )

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=20.0,
                max_angular_velocity=40.0,
                max_depenetration_velocity=2.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=sb_cfg.solver_position_iteration_count,
                solver_velocity_iteration_count=sb_cfg.solver_velocity_iteration_count,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=init_pos,
            joint_pos=dict(joint_pos),
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={"bam_m6": bam_actuator},
    )


def make_microduck_snowboard_articulation_cfg(
    usd_path: str = MICRODUCK_SNOWBOARD_USD_PATH,
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.145),
    use_metal_gears: bool = True,
    snowboard_cfg: SnowboardCfg | None = None,
):
    """Create an ``ArticulationCfg`` for Microduck with the closed-loop snowboard."""
    return make_microduck_articulation_cfg(
        usd_path=usd_path,
        init_pos=init_pos,
        use_snowboard_crouch=True,
        use_metal_gears=use_metal_gears,
        snowboard_cfg=snowboard_cfg,
    )
