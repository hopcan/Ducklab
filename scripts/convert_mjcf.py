"""Convert Microduck MJCF (``robot_groundcontact.xml``) into USD using Isaac Lab 3.1.0.

Usage:
    uv run python ~/PanYiWei/Ducklab/scripts/convert_mjcf.py \
        --input ~/PanYiWei/Ducklab/assets/microduck/robot_groundcontact.xml \
        --output ~/PanYiWei/Ducklab/assets/microduck/microduck.usd
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Microduck MJCF to USD (Isaac Lab 3.1.0).")
    parser.add_argument("--input", type=str, required=True, help="Input MJCF XML path.")
    parser.add_argument("--output", type=str, required=True, help="Output USD path.")
    parser.add_argument("--headless", action="store_true", help="Accepted for CLI consistency (always headless).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = MjcfConverterCfg(
        asset_path=str(input_path),
        usd_dir=str(output_path.parent),
        usd_file_name=output_path.name,
        force_usd_conversion=True,
        fix_base=False,
        import_sites=True,
        make_instanceable=False,
        self_collision=False,
    )
    converter = MjcfConverter(cfg)
    print(f"[convert_mjcf] Successfully exported USD -> {converter.usd_path}")


if __name__ == "__main__":
    main()
