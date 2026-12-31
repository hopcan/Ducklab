"""Camera / viewer follow-target helpers for Isaac Lab 3.1.0 (Newton viser & Isaac Sim)."""

from __future__ import annotations

# Side-rear oblique overhead follow offset relative to the watched duck's root
FOLLOW_EYE_OFFSET: tuple[float, float, float] = (-0.85, 0.95, 0.45)
FOLLOW_LOOKAT_OFFSET: tuple[float, float, float] = (0.15, 0.0, 0.0)


def apply_watch_env(
    viewer_cfg,
    watch_env: int | None,
    num_envs: int,
    asset_name: str = "robot",
    eye: tuple[float, float, float] = FOLLOW_EYE_OFFSET,
    lookat: tuple[float, float, float] = FOLLOW_LOOKAT_OFFSET,
) -> bool:
    """Optionally lock ``viewer_cfg`` onto a single environment's robot.

    Args:
        viewer_cfg: Isaac Lab ``ViewerCfg`` instance on ``env_cfg.viewer``.
        watch_env: Environment index to follow, or ``None`` to keep the global multi-env view.
        num_envs: Total number of parallel environments (for bounds checking).
        asset_name: Scene entity name to follow (default ``"robot"``).
        eye: Camera offset relative to the robot root (default: side-rear oblique overhead).
        lookat: Look-at offset relative to the robot root.

    Returns:
        ``True`` if single-robot follow mode was activated, ``False`` otherwise.
    """
    if watch_env is None:
        return False

    idx = int(watch_env)
    if idx < 0 or idx >= int(num_envs):
        raise ValueError(f"--watch_env must be in [0, {num_envs - 1}], got {idx}")

    viewer_cfg.origin_type = "asset_root"
    viewer_cfg.asset_name = asset_name
    viewer_cfg.env_index = idx
    viewer_cfg.eye = eye
    viewer_cfg.lookat = lookat
    return True
