"""Export a trained RSL-RL policy to ONNX with baked observation normalizer and ``mouth-v1`` metadata.

Output graph contract:
    input:  "obs"     float32 [1, 65]
    output: "actions" float32 [1, 15]
    metadata: layout="mouth-v1", mouth="robot"
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Microduck policy to ONNX (Isaac Lab 3.1.0).")
    parser.add_argument("--task", type=str, required=True, help="Gym task id.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to RSL-RL .pt checkpoint.")
    parser.add_argument("--output", type=str, default="policy.onnx", help="Output ONNX file path.")
    parser.add_argument(
        "--physics",
        type=str,
        default="newton_mjwarp",
        choices=("newton_mjwarp", "ovphysx", "isaacsim_physx"),
        help="Isaac Lab 3.1.0 physics backend.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from contextlib import nullcontext

    if args.physics == "isaacsim_physx":
        from isaaclab.app import launch_simulation
        from isaaclab.sim import SimulationCfg
        from microduck_isaaclab.tasks.physics_preset import make_physics_cfg

        args.headless = True
        sim_ctx = launch_simulation(SimulationCfg(physics=make_physics_cfg(args.physics)), args)
    else:
        sim_ctx = nullcontext()

    with sim_ctx:
        import gymnasium as gym
        import torch
        import torch.nn as nn
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry
        from rsl_rl.runners import OnPolicyRunner

        import microduck_isaaclab.tasks  # noqa: F401
        from microduck_isaaclab.layout import (
            ACTION_LEN,
            DEFAULT_MOUTH_OWNER,
            LAYOUT_NAME,
            MOUTH_OWNER_KEY,
            OBS_LEN,
        )
        from microduck_isaaclab.tasks.physics_preset import make_physics_cfg

        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        env_cfg.scene.num_envs = 1
        env_cfg.sim.physics = make_physics_cfg(args.physics)

        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cpu")
        runner.load(args.checkpoint)

        actor = runner.alg.policy.actor.eval().cpu()
        obs_norm = getattr(runner, "obs_normalizer", None)

        class _ExportWrapper(nn.Module):
            def __init__(self, actor_net: nn.Module, normalizer: nn.Module | None):
                super().__init__()
                self.actor_net = actor_net
                self.normalizer = normalizer.eval().cpu() if normalizer is not None else nn.Identity()

            def forward(self, obs: torch.Tensor) -> torch.Tensor:
                return self.actor_net(self.normalizer(obs))

        wrapped = _ExportWrapper(actor, obs_norm).eval()
        dummy_obs = torch.zeros((1, OBS_LEN), dtype=torch.float32)

        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        torch.onnx.export(
            wrapped,
            dummy_obs,
            str(output_path),
            input_names=["obs"],
            output_names=["actions"],
            opset_version=17,
            do_constant_folding=True,
        )

        # Attach mouth-v1 metadata if onnx is installed
        try:
            import onnx

            model = onnx.load(str(output_path))
            meta = {
                "layout": LAYOUT_NAME,
                MOUTH_OWNER_KEY: DEFAULT_MOUTH_OWNER,
                "obs_dim": str(OBS_LEN),
                "action_dim": str(ACTION_LEN),
            }
            for k, v in meta.items():
                entry = model.metadata_props.add()
                entry.key = k
                entry.value = v
            onnx.save(model, str(output_path))
        except ImportError:
            print("[export_onnx] Note: 'onnx' package not installed; skipped metadata embedding.")

        print(f"[export_onnx] Exported [1,{OBS_LEN}] -> [1,{ACTION_LEN}] ONNX to {output_path}")
        env.close()


if __name__ == "__main__":
    main()
