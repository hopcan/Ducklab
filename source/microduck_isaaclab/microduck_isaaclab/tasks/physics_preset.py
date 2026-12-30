"""Isaac Lab 3.1.0 multi-backend physics preset helper.

Supports switching cleanly between:
- ``newton_mjwarp`` (default, Kit-less Warp-native MJWarp solver — no Isaac Sim required)
- ``ovphysx`` (standalone PhysX without Omniverse Kit)
- ``isaacsim_physx`` (Isaac Sim 6.3 PhysX backend; renamed from ``isaaclab_physx`` in 3.1)

Imports are guarded so environments that only install the Newton backend do not fail
when optional ``ov`` / ``isaacsim`` extras are absent.
"""

from __future__ import annotations


def make_physics_cfg(backend: str = "newton_mjwarp"):
    """Instantiate a single backend physics cfg for Isaac Lab 3.1.0 ``SimulationCfg.physics``."""
    backend = backend.strip().lower()
    if backend in ("newton", "newton_mjwarp"):
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        return NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=256))
    if backend == "ovphysx":
        from isaaclab_ov.physics import OvPhysxCfg

        return OvPhysxCfg()
    if backend in ("isaacsim_physx", "physx"):
        from isaaclab_isaacsim.physics import PhysxCfg

        return PhysxCfg()
    raise ValueError(
        f"Unsupported physics backend '{backend}'. "
        "Choose one of: 'newton_mjwarp', 'ovphysx', 'isaacsim_physx'."
    )


def make_physics_preset_cfg(default_backend: str = "newton_mjwarp"):
    """Build an Isaac Lab 3.1.0 ``PresetCfg`` exposing all installed backends."""
    from isaaclab.utils import configclass
    from isaaclab_tasks.utils import PresetCfg

    fields: dict[str, object] = {}
    try:
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        fields["newton_mjwarp"] = NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=256))
    except ImportError:
        pass
    try:
        from isaaclab_ov.physics import OvPhysxCfg

        fields["ovphysx"] = OvPhysxCfg()
    except ImportError:
        pass
    try:
        from isaaclab_isaacsim.physics import PhysxCfg

        fields["isaacsim_physx"] = PhysxCfg()
    except ImportError:
        pass

    if not fields:
        # Fallback: let Isaac Lab use its built-in default SimulationCfg.physics
        return None

    default_key = default_backend if default_backend in fields else next(iter(fields))

    @configclass
    class DuckLabPhysicsPresetCfg(PresetCfg):
        pass

    for name, cfg_obj in fields.items():
        setattr(DuckLabPhysicsPresetCfg, name, cfg_obj)
    DuckLabPhysicsPresetCfg.default = fields[default_key]
    return DuckLabPhysicsPresetCfg()
