"""Microduck Isaac Lab external project.

Note:
    Isaac Lab / Isaac Sim imports are kept lazy inside task and actuator wrapper
    classes so pure-PyTorch modules (``layout``, ``actuators.bam_params``,
    ``actuators.bam_m6.BamM6Core``, ``physics.snowboard_forces``) can be imported
    and unit-tested on any machine without Isaac Sim installed.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
