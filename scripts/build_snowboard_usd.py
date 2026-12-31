"""Attach a parametric forward-facing snowboard + loop-closing D6 joint to Microduck USD.

Run on the server AFTER ``scripts/convert_mjcf.py`` (no AppLauncher / Kit needed in Isaac Lab 3.1.0).

Key details:
- Attaches to the actual foot rigid bodies ``ankle_left`` and ``ankle_right`` (NOT the joint prims).
- Uses ``UsdGeom.BBoxCache`` on both foot bodies so the board's top surface sits flush directly
  underneath both soles with horizontal world alignment (``+x`` forward, ``+y`` left, ``+z`` up).
- Properly sets both ``LocalPos`` and ``LocalRot`` on the tree ``FixedJoint`` and loop-closing D6 joint.
- Flattens all relative payloads into a single self-contained USD file via ``stage.Export(...)``.

Usage:
    .venv/bin/python ~/PanYiWei/Ducklab/scripts/build_snowboard_usd.py \
        --input ~/PanYiWei/Ducklab/assets/microduck/robot_groundcontact_2/robot_groundcontact.usda \
        --output ~/PanYiWei/Ducklab/assets/microduck/microduck_snowboard.usd
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assemble snowboard + loop-closing D6 joint onto Microduck USD.")
    parser.add_argument("--input", type=str, required=True, help="Input robot_groundcontact.usda path.")
    parser.add_argument("--output", type=str, required=True, help="Output microduck_snowboard.usd path.")
    parser.add_argument("--headless", action="store_true", help="Accepted for CLI consistency (always headless).")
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


def _gf_quatf(rot) -> "Gf.Quatf":
    from pxr import Gf

    q = rot.GetQuat()
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


def main() -> None:
    args = parse_args()

    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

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

    # Compute world transforms and combined foot bounding box so the board sits flush under both soles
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
        # Fallback if meshes have empty bounds: ~2.5 cm below midpoint of ankle pivots
        midpoint_w = 0.5 * (left_tf.ExtractTranslation() + right_tf.ExtractTranslation())
        board_w = Gf.Vec3d(
            midpoint_w[0] + cfg.offset_xyz[0],
            midpoint_w[1] + cfg.offset_xyz[1],
            midpoint_w[2] - 0.025 - 0.5 * cfg.thickness + cfg.offset_xyz[2],
        )

    # Desired board world transform: horizontal at board_w, rotated by cfg.yaw_deg around world +Z
    board_world_tf = Gf.Matrix4d(1.0)
    board_world_tf.SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), cfg.yaw_deg))
    board_world_tf.SetTranslateOnly(board_w)

    # Express board in ankle_left local frame (both translation and rotation!)
    board_in_left_tf = board_world_tf * left_tf.GetInverse()
    board_pos_in_left = board_in_left_tf.ExtractTranslation()
    board_rot_in_left = board_in_left_tf.ExtractRotation()

    # Express ankle_right in board local frame for loop-closing D6 joint
    right_in_board_tf = right_tf * board_world_tf.GetInverse()
    right_pos_in_board = right_in_board_tf.ExtractTranslation()
    right_rot_in_board = right_in_board_tf.ExtractRotation()

    print(f"[build_snowboard_usd] Attached parent={left_prim.GetPath()}, loop={right_prim.GetPath()}")
    print(
        f"[build_snowboard_usd] Board world center = ({board_w[0]:.4f}, {board_w[1]:.4f}, {board_w[2]:.4f}) m, "
        f"size = ({cfg.length:.3f} x {cfg.width:.3f} x {cfg.thickness:.3f}) m"
    )

    # Create low-friction physics + crisp blue PBR visual material for snowboard base
    from pxr import Sdf

    mat_path = "/World/SnowboardMaterial" if stage.GetPrimAtPath("/World") else "/SnowboardMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr(cfg.static_friction)
    phys_mat.CreateDynamicFrictionAttr(cfg.dynamic_friction)
    phys_mat.CreateRestitutionAttr(cfg.restitution)

    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 0.45, 0.88))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    # Create snowboard rigid body prim under ankle_left, oriented horizontally in world frame
    board_path = f"{left_prim.GetPath()}/{cfg.board_prim_name}"
    board_xform = UsdGeom.Xform.Define(stage, board_path)
    board_xform.AddTranslateOp().Set(board_pos_in_left)
    board_xform.AddOrientOp().Set(_gf_quatf(board_rot_in_left))
    UsdPhysics.RigidBodyAPI.Apply(board_xform.GetPrim())
    UsdPhysics.MassAPI.Apply(board_xform.GetPrim()).CreateMassAttr(cfg.mass)

    # Box collision + visual geometry
    box = UsdGeom.Cube.Define(stage, f"{board_path}/board_geom")
    box.CreateSizeAttr(1.0)
    box.AddScaleOp().Set(Gf.Vec3f(cfg.length, cfg.width, cfg.thickness))
    box.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.45, 0.88)])
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    binding = UsdShade.MaterialBindingAPI.Apply(box.GetPrim())
    binding.Bind(mat)
    binding.Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    # Rigidly attach snowboard to ankle_left (tree link) with exact pos + rot
    left_joint = UsdPhysics.FixedJoint.Define(stage, f"{left_prim.GetPath()}/left_ankle_to_snowboard")
    left_joint.CreateBody0Rel().SetTargets([left_prim.GetPath()])
    left_joint.CreateBody1Rel().SetTargets([board_xform.GetPrim().GetPath()])
    left_joint.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in board_pos_in_left]))
    left_joint.CreateLocalRot0Attr(_gf_quatf(board_rot_in_left))
    left_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    left_joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    # Loop-closing compliant D6 constraint between ankle_right and snowboard with exact pos + rot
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

    # Disable foot sole collisions so only the snowboard base contacts the ground
    for prim in stage.Traverse():
        if prim.GetName() in ("left_foot_collision", "right_foot_collision"):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    # Increase PhysX solver iterations on the articulation root for loop stability (if PhysxSchema is available)
    if PhysxSchema is not None:
        for prim in stage.Traverse():
            if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                art_api = PhysxSchema.PhysxArticulationAPI(prim)
                art_api.CreateSolverPositionIterationCountAttr(cfg.solver_position_iteration_count)
                art_api.CreateSolverVelocityIterationCountAttr(cfg.solver_velocity_iteration_count)
    else:
        print("[build_snowboard_usd] Note: PhysxSchema not installed; skipped solver iteration USD attrs (applied at runtime).")

    # Flatten all relative payloads (Geometry/Physics) into one self-contained USD file
    stage.Export(str(output_path))
    print(f"[build_snowboard_usd] Saved self-contained closed-loop snowboard USD -> {output_path}")


if __name__ == "__main__":
    main()
