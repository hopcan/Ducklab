"""Attach a parametric forward-facing snowboard + loop-closing D6 joint to Microduck USD.

Run on the Isaac Sim server AFTER ``scripts/convert_mjcf.py``.

Strategy:
1. Open the converted ``microduck.usd``.
2. Create a rigid body ``snowboard`` under ``left_ankle`` with box collision geometry,
   low isotropic friction physics material, and configured mass.
3. Add a slightly compliant loop-closing ``UsdPhysics.Joint`` (D6) between ``right_ankle``
   and ``snowboard`` with ``excludeFromArticulation=True`` so PhysX treats it as a stable
   closed-loop constraint rather than breaking the articulation tree.
4. Disable collision on ``left_foot_collision`` / ``right_foot_collision`` so only the
   snowboard base contacts the slope (prevents foot-vs-board fighting).

Usage:
    /path/to/IsaacLab/isaaclab.sh -p scripts/build_snowboard_usd.py \
        --input assets/microduck/microduck.usd \
        --output assets/microduck/microduck_snowboard.usd
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assemble snowboard + loop-closing D6 joint onto Microduck USD.")
    parser.add_argument("--input", type=str, required=True, help="Input microduck.usd path.")
    parser.add_argument("--output", type=str, required=True, help="Output microduck_snowboard.usd path.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def _find_prim_by_name(stage, target_name: str):
    for prim in stage.Traverse():
        if prim.GetName() == target_name:
            return prim
    return None


def main() -> None:
    args = parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

        from microduck_isaaclab.assets.snowboard_cfg import DEFAULT_SNOWBOARD_CFG

        cfg = DEFAULT_SNOWBOARD_CFG
        input_path = Path(args.input).resolve()
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        stage = Usd.Stage.Open(str(input_path))
        if stage is None:
            raise RuntimeError(f"Failed to open USD stage: {input_path}")

        left_prim = _find_prim_by_name(stage, cfg.parent_body_name)
        right_prim = _find_prim_by_name(stage, cfg.closed_loop_body_name)
        if left_prim is None or right_prim is None:
            raise RuntimeError(
                f"Could not locate both '{cfg.parent_body_name}' and '{cfg.closed_loop_body_name}' in {input_path}"
            )

        # Compute board placement relative to left_ankle (centered between both ankles)
        cache = UsdGeom.XformCache()
        left_tf = cache.GetLocalToWorldTransform(left_prim)
        right_tf = cache.GetLocalToWorldTransform(right_prim)
        midpoint_w = 0.5 * (left_tf.ExtractTranslation() + right_tf.ExtractTranslation())
        board_w = Gf.Vec3d(
            midpoint_w[0] + cfg.offset_xyz[0],
            midpoint_w[1] + cfg.offset_xyz[1],
            midpoint_w[2] + cfg.offset_xyz[2],
        )
        left_inv = left_tf.GetInverse()
        board_local_in_left = left_inv.Transform(board_w)

        # Create low-friction physics material for snowboard base
        mat_path = "/World/SnowboardMaterial" if stage.GetPrimAtPath("/World") else "/SnowboardMaterial"
        mat = UsdShade.Material.Define(stage, mat_path)
        phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        phys_mat.CreateStaticFrictionAttr(cfg.static_friction)
        phys_mat.CreateDynamicFrictionAttr(cfg.dynamic_friction)
        phys_mat.CreateRestitutionAttr(cfg.restitution)

        # Create snowboard rigid body prim under left_ankle
        board_path = f"{left_prim.GetPath()}/{cfg.board_prim_name}"
        board_xform = UsdGeom.Xform.Define(stage, board_path)
        board_xform.AddTranslateOp().Set(board_local_in_left)
        UsdPhysics.RigidBodyAPI.Apply(board_xform.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(board_xform.GetPrim())
        mass_api.CreateMassAttr(cfg.mass)

        # Box collision + visual geometry
        box = UsdGeom.Cube.Define(stage, f"{board_path}/board_geom")
        box.CreateSizeAttr(1.0)
        box.AddScaleOp().Set(Gf.Vec3f(cfg.length, cfg.width, cfg.thickness))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

        # Rigidly attach snowboard to left_ankle (tree link)
        left_joint = UsdPhysics.FixedJoint.Define(stage, f"{left_prim.GetPath()}/left_ankle_to_snowboard")
        left_joint.CreateBody0Rel().SetTargets([left_prim.GetPath()])
        left_joint.CreateBody1Rel().SetTargets([board_xform.GetPrim().GetPath()])
        left_joint.CreateLocalPos0Attr(Gf.Vec3f(*board_local_in_left))
        left_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))

        # Loop-closing compliant D6 constraint between right_ankle and snowboard
        board_world_tf = cache.GetLocalToWorldTransform(board_xform.GetPrim())
        right_pos_in_board = board_world_tf.GetInverse().Transform(right_tf.ExtractTranslation())

        d6_path = f"{right_prim.GetPath()}/right_ankle_to_snowboard_loop"
        d6 = UsdPhysics.Joint.Define(stage, d6_path)
        d6.CreateBody0Rel().SetTargets([right_prim.GetPath()])
        d6.CreateBody1Rel().SetTargets([board_xform.GetPrim().GetPath()])
        d6.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        d6.CreateLocalPos1Attr(Gf.Vec3f(*right_pos_in_board))
        d6.CreateExcludeFromArticulationAttr(True)
        d6.CreateBreakForceAttr(cfg.d6_break_force)
        d6.CreateBreakTorqueAttr(cfg.d6_break_torque)

        for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
            drive = UsdPhysics.DriveAPI.Apply(d6.GetPrim(), axis)
            drive.CreateTypeAttr("force")
            if axis.startswith("trans"):
                drive.CreateStiffnessAttr(cfg.d6_linear_stiffness)
                drive.CreateDampingAttr(cfg.d6_linear_damping)
            else:
                drive.CreateStiffnessAttr(cfg.d6_angular_stiffness)
                drive.CreateDampingAttr(cfg.d6_angular_damping)

        # Disable foot sole collisions so only the snowboard base contacts the ground
        for prim in stage.Traverse():
            if prim.GetName() in ("left_foot_collision", "right_foot_collision"):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

        # Increase PhysX solver iterations on the articulation root for loop stability
        for prim in stage.Traverse():
            if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                art_api = PhysxSchema.PhysxArticulationAPI(prim)
                art_api.CreateSolverPositionIterationCountAttr(cfg.solver_position_iteration_count)
                art_api.CreateSolverVelocityIterationCountAttr(cfg.solver_velocity_iteration_count)

        stage.GetRootLayer().Export(str(output_path))
        print(f"[build_snowboard_usd] Saved closed-loop snowboard USD -> {output_path}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
