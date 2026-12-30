"""Robot and snowboard asset configurations."""

from microduck_isaaclab.assets.microduck_cfg import (
    MICRODUCK_SNOWBOARD_USD_PATH,
    MICRODUCK_USD_PATH,
    make_microduck_articulation_cfg,
    make_microduck_snowboard_articulation_cfg,
)
from microduck_isaaclab.assets.snowboard_cfg import DEFAULT_SNOWBOARD_CFG, SnowboardCfg

__all__ = [
    "DEFAULT_SNOWBOARD_CFG",
    "MICRODUCK_SNOWBOARD_USD_PATH",
    "MICRODUCK_USD_PATH",
    "SnowboardCfg",
    "make_microduck_articulation_cfg",
    "make_microduck_snowboard_articulation_cfg",
]
