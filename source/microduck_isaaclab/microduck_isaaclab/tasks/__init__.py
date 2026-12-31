"""Gymnasium registration for Microduck Isaac Lab tasks."""

from __future__ import annotations

try:
    import gymnasium as gym
except ImportError:
    gym = None

if gym is not None:
    gym.register(
        id="Microduck-Velocity-Flat-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "microduck_isaaclab.tasks.velocity.env_cfg:MicroduckVelocityEnvCfg",
            "rsl_rl_cfg_entry_point": "microduck_isaaclab.tasks.velocity.rsl_rl_ppo_cfg:MicroduckVelocityPPORunnerCfg",
        },
    )

    gym.register(
        id="Microduck-Snowboard-Slope-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "microduck_isaaclab.tasks.snowboard.env_cfg:MicroduckSnowboardEnvCfg",
            "rsl_rl_cfg_entry_point": "microduck_isaaclab.tasks.snowboard.rsl_rl_ppo_cfg:MicroduckSnowboardPPORunnerCfg",
        },
    )

    gym.register(
        id="Microduck-Snowboard-Carve-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "microduck_isaaclab.tasks.snowboard.carve_env_cfg:MicroduckSnowboardCarveEnvCfg",
            "rsl_rl_cfg_entry_point": "microduck_isaaclab.tasks.snowboard.rsl_rl_ppo_cfg:MicroduckSnowboardCarvePPORunnerCfg",
        },
    )
