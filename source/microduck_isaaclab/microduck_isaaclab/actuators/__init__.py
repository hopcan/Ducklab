"""Actuator modules for Microduck (BAM M6)."""

from microduck_isaaclab.actuators.bam_m6 import (
    BamM6Core,
    BamM6CoreCfg,
    make_isaaclab_bam_actuator_cfg,
)
from microduck_isaaclab.actuators.bam_params import (
    BamM6ServoParams,
    XL330_METAL_M6,
    XL330_PLASTIC_M6,
    resolve_per_joint_params,
)

__all__ = [
    "BamM6Core",
    "BamM6CoreCfg",
    "BamM6ServoParams",
    "XL330_METAL_M6",
    "XL330_PLASTIC_M6",
    "make_isaaclab_bam_actuator_cfg",
    "resolve_per_joint_params",
]
