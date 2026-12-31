"""Convert Microduck MJCF (``robot_groundcontact.xml``) into USD using Isaac Sim 4.5 / Isaac Lab 2.1.0."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Microduck MJCF to USD (Isaac Lab 2.1.0).")
    parser.add_argument("--input", type=str, required=True, help="Input MJCF XML path.")
    parser.add_argument("--output", type=str, required=True, help="Output USD path.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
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
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
