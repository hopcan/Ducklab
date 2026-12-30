"""BAM M6 servo parameter presets for Dynamixel XL330 plastic & metal-gear variants.

These defaults capture the voltage-controlled servo law, back-EMF, Coulomb/Stribeck/
load-dependent friction, and the ROBOTIS V4 1 A supply current limit on metal-gear
joints used in ``microduck_rl``. When running on the server with ``better-actuator-models``
(BAM) installed, you can optionally overwrite these from ``bam.model.load_model(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from microduck_isaaclab.layout import METAL_GEAR_JOINTS


@dataclass(frozen=True)
class BamM6ServoParams:
    """Electrical & friction parameters for a single XL330 servo variant."""

    name: str
    kt: float                  # Torque constant [N*m / A]
    R: float                   # Terminal resistance [Ohm]
    ke: float                  # Back-EMF constant [V / (rad/s)]
    armature: float            # Rotor reflected inertia [kg*m^2]
    viscous_damping: float     # Velocity-proportional friction [N*m / (rad/s)]
    friction_base: float       # Constant Coulomb friction [N*m]
    friction_stribeck: float   # Additional stiction peak [N*m]
    stribeck_vel: float        # Stribeck characteristic velocity [rad/s]
    friction_load_coeff: float # Load-dependent friction coefficient [dimensionless]
    current_limit: float       # Firmware supply current limit [A] (large = unlimited)
    max_voltage: float = 8.4   # Absolute PWM voltage cap [V]


# Plastic-gear XL330-M288-T (no firmware 1 A current limit)
XL330_PLASTIC_M6 = BamM6ServoParams(
    name="xl330",
    kt=0.62,
    R=6.2,
    ke=0.62,
    armature=0.0018,
    viscous_damping=0.015,
    friction_base=0.010,
    friction_stribeck=0.008,
    stribeck_vel=0.35,
    friction_load_coeff=0.08,
    current_limit=1.0e6,
)

# Metal-gear XL330-M288-T-MG (ROBOTIS V4 firmware enforces 1 A supply current limit)
XL330_METAL_M6 = BamM6ServoParams(
    name="xl330m288t-MG",
    kt=0.64,
    R=6.0,
    ke=0.64,
    armature=0.0022,
    viscous_damping=0.018,
    friction_base=0.014,
    friction_stribeck=0.010,
    stribeck_vel=0.30,
    friction_load_coeff=0.10,
    current_limit=1.0,
)


def resolve_per_joint_params(
    joint_names: Sequence[str],
    use_metal_gears: bool = True,
    metal_gear_joints: Sequence[str] = METAL_GEAR_JOINTS,
) -> list[BamM6ServoParams]:
    """Return a list of ``BamM6ServoParams`` aligned with ``joint_names``."""
    metal_set = set(metal_gear_joints) if use_metal_gears else set()
    return [XL330_METAL_M6 if name in metal_set else XL330_PLASTIC_M6 for name in joint_names]
