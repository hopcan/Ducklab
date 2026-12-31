"""Attach a parametric snowboard + loop-closing D6 joint to Microduck USD (Isaac Sim 4.5 / Isaac Lab 2.1.0)."""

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


def _find_rigid_body_prim(stage, target_name: str):
    from pxr import UsdPhysics

    fallback = None
    for prim in stage.Traverse():
        if prim.GetName() == target_name:
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return prim
            if fallback is None:
                fallback = prim
    return fallback


def _gf_quatf(rot):
    from pxr import Gf

    q = rot.GetQuat()
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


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

        left_prim = _find_rigid_body_prim(stage, cfg.parent_body_name)
        right_prim = _find_rigid_body_prim(stage, cfg.closed_loop_body_name)
        if left_prim is None or right_prim is None:
            raise RuntimeError(
                f"Could not locate both rigid bodies '{cfg.parent_body_name}' and '{cfg.closed_loop_body_name}' in {input_path}"
            )

        xform_cache = UsdGeom.XformCache()
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
        )
        left_tf = xform_cache.GetLocalToWorldTransform(left_prim)
        right_tf = xform_cache.GetLocalToWorldTransform(right_prim)

        left_box = bbox_cache.ComputeWorldBound(left_prim).ComputeAlignedBox()
        right_box = bbox_cache.ComputeWorldBound(right_prim).ComputeAlignedBox()

        if not left_box.IsEmpty() and not right_box.IsEmpty():
            combined = Gf.Range3d(left_box)
            combined.UnionWith(right_box)
            center_xy = combined.GetMidpoint()
            min_z = combined.GetMin()[2]
            board_w = Gf.Vec3d(
                center_xy[0] + cfg.offset_xyz[0],
                center_xy[1] + cfg.offset_xyz[1],
                min_z - 0.5 * cfg.thickness + cfg.offset_xyz[2],
            )
        else:
            midpoint_w = 0.5 * (left_tf.ExtractTranslation() + right_tf.ExtractTranslation())
            board_w = Gf.Vec3d(
                midpoint_w[0] + cfg.offset_xyz[0],
                midpoint_w[1] + cfg.offset_xyz[1],
                midpoint_w[2] - 0.025 - 0.5 * cfg.thickness + cfg.offset_xyz[2],
            )

        board_world_tf = Gf.Matrix4d(1.0)
        board_world_tf.SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), cfg.yaw_deg))
        board_world_tf.SetTranslateOnly(board_w)

        board_in_left_tf = board_world_tf * left_tf.GetInverse()
        board_pos_in_left = board_in_left_tf.ExtractTranslation()
        board_rot_in_left = board_in_left_tf.ExtractRotation()

        right_in_board_tf = right_tf * board_world_tf.GetInverse()
        right_pos_in_board = right_in_board_tf.ExtractTranslation()
        right_rot_in_board = right_in_board_tf.ExtractRotation()

        print(f"[build_snowboard_usd] Attached parent={left_prim.GetPath()}, loop={right_prim.GetPath()}")
        print(
            f"[build_snowboard_usd] Board world center = ({board_w[0]:.4f}, {board_w[1]:.4f}, {board_w[2]:.4f}) m, "
            f"yaw = {cfg.yaw_deg:.1f} deg"
        )

        # Low-friction physics + crisp blue PBR visual material for RTX rendering
        mat_path = "/World/SnowboardMaterial" if stage.GetPrimAtPath("/World") else "/SnowboardMaterial"
        mat = UsdShade.Material.Define(stage, mat_path)
        phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        phys_mat.CreateStaticFrictionAttr(cfg.static_friction)
        phys_mat.CreateDynamicFrictionAttr(cfg.dynamic_friction)
        phys_mat.CreateRestitutionAttr(cfg.restitution)

        from pxr import Sdf

        shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 0.45, 0.88))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        board_path = f"{left_prim.GetPath()}/{cfg.board_prim_name}"
        board_xform = UsdGeom.Xform.Define(stage, board_path)
        board_xform.AddTranslateOp().Set(board_pos_in_left)
        board_xform.AddOrientOp().Set(_gf_quatf(board_rot_in_left))
        UsdPhysics.RigidBodyAPI.Apply(board_xform.GetPrim())
        UsdPhysics.MassAPI.Apply(board_xform.GetPrim()).CreateMassAttr(cfg.mass)

        box = UsdGeom.Cube.Define(stage, f"{board_path}/board_geom")
        box.CreateSizeAttr(1.0)
        box.AddScaleOp().Set(Gf.Vec3f(cfg.length, cfg.width, cfg.thickness))
        box.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.45, 0.88)])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        binding = UsdShade.MaterialBindingAPI.Apply(box.GetPrim())
        binding.Bind(mat)
        binding.Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

        left_joint = UsdPhysics.FixedJoint.Define(stage, f"{left_prim.GetPath()}/left_ankle_to_snowboard")
        left_joint.CreateBody0Rel().SetTargets([left_prim.GetPath()])
        left_joint.CreateBody1Rel().SetTargets([board_xform.GetPrim().GetPath()])
        left_joint.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in board_pos_in_left]))
        left_joint.CreateLocalRot0Attr(_gf_quatf(board_rot_in_left))
        left_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        left_joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        d6_path = f"{right_prim.GetPath()}/right_ankle_to_snowboard_loop"
        d6 = UsdPhysics.Joint.Define(stage, d6_path)
        d6.CreateBody0Rel().SetTargets([right_prim.GetPath()])
        d6.CreateBody1Rel().SetTargets([board_xform.GetPrim().GetPath()])
        d6.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        d6.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        d6.CreateLocalPos1Attr(Gf.Vec3f(*[float(v) for v in right_pos_in_board]))
        d6.CreateLocalRot1Attr(_gf_quatf(right_rot_in_board))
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

        for prim in stage.Traverse():
            if prim.GetName() in ("left_foot_collision", "right_foot_collision"):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

        for prim in stage.Traverse():
            if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                art_api = PhysxSchema.PhysxArticulationAPI(prim)
                art_api.CreateSolverPositionIterationCountAttr(cfg.solver_position_iteration_count)
                art_api.CreateSolverVelocityIterationCountAttr(cfg.solver_velocity_iteration_count)

        stage.Export(str(output_path))
        print(f"[build_snowboard_usd] Saved self-contained closed-loop snowboard USD -> {output_path}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
