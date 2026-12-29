"""Synthetic Isaac-Lab-like USD stages for tests (no Isaac Sim needed)."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade


def _omnipbr(stage, path, color, roughness=0.5, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.GetPrim().CreateAttribute("info:mdl:sourceAsset:subIdentifier", Sdf.ValueTypeNames.Token).Set("OmniPBR")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def _preview(stage, path, color):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def make_stage(num_envs=4, spacing=5.0, nested_links=False):
    """/World/envs/env_i/{Table (static), Cube (rigid body), Robot (2-link articulation + wrist cam)}."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    red = _omnipbr(stage, "/World/Looks/Red", (0.8, 0.1, 0.1), 0.4)
    blue = _preview(stage, "/World/Looks/Blue", (0.1, 0.1, 0.8))
    grey = _omnipbr(stage, "/World/Looks/Grey", (0.5, 0.5, 0.5), 0.9)
    unsupported = UsdShade.Material.Define(stage, "/World/Looks/Fancy")
    fsh = UsdShade.Shader.Define(stage, "/World/Looks/Fancy/Shader")
    fsh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    unsupported.CreateSurfaceOutput("mdl").ConnectToSource(fsh.ConnectableAPI(), "out")

    ground = UsdGeom.Mesh.Define(stage, "/World/ground/plane")
    ground.CreatePointsAttr([(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(grey)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(3000.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(30, 20, 0))
    dome = UsdLux.DomeLight.Define(stage, "/World/dome")
    dome.CreateIntensityAttr(500.0)

    for i in range(num_envs):
        env = f"/World/envs/env_{i}"
        x = UsdGeom.Xform.Define(stage, env)
        x.AddTranslateOp().Set(Gf.Vec3d(spacing * (i % 2), spacing * (i // 2), 0))
        # Static table: top + leg, top uses GeomSubsets with two materials.
        table = UsdGeom.Xform.Define(stage, env + "/Table")
        table.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.5))
        top = UsdGeom.Mesh.Define(stage, env + "/Table/top")
        top.CreatePointsAttr([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0), (0, 0, 0)])
        top.CreateFaceVertexCountsAttr([3, 3, 3, 3])
        top.CreateFaceVertexIndicesAttr([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4])
        binding = UsdShade.MaterialBindingAPI.Apply(top.GetPrim())
        binding.Bind(grey)
        sub = binding.CreateMaterialBindSubset("half", [0, 1])
        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(blue)
        leg = UsdGeom.Cylinder.Define(stage, env + "/Table/leg")
        leg.CreateHeightAttr(0.5)
        leg.CreateRadiusAttr(0.05)
        leg.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.25))
        coll = UsdGeom.Cube.Define(stage, env + "/Table/collisions/box")  # must be skipped
        coll.CreateSizeAttr(5.0)
        # Rigid cube with a scaled visual child.
        cube = UsdGeom.Xform.Define(stage, env + "/Cube")
        cube.AddTranslateOp().Set(Gf.Vec3d(0.2, 0.1, 0.6))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        vis = UsdGeom.Cube.Define(stage, env + "/Cube/visual")
        vis.CreateSizeAttr(1.0)
        vis.AddScaleOp().Set(Gf.Vec3f(0.1, 0.1, 0.1))
        UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(red)
        # Two-link "robot" with a wrist camera on link1.
        robot = UsdGeom.Xform.Define(stage, env + "/Robot")
        robot.AddTranslateOp().Set(Gf.Vec3d(-0.3, 0, 0.5))
        UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())
        # Links are siblings, or (nested_links) link1 is a child of link0 as in Isaac Lab 3.x's
        # flat robot assets. World poses are the same either way.
        link_paths = [env + "/Robot/link0", env + ("/Robot/link0/link1" if nested_links else "/Robot/link1")]
        for j, (lp, z) in enumerate(zip(link_paths, (0.1, 0.4))):
            link = UsdGeom.Xform.Define(stage, lp)
            link.AddTranslateOp().Set(Gf.Vec3d(0, 0, z - (0.1 if nested_links and j == 1 else 0.0)))
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            geo = UsdGeom.Capsule.Define(stage, lp + "/visuals/geom")
            geo.CreateRadiusAttr(0.04)
            geo.CreateHeightAttr(0.2)
            UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(unsupported if j == 1 else blue)
        cam = UsdGeom.Camera.Define(stage, link_paths[1] + "/wrist_cam")
        cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0, 0.6))
        cam.CreateFocalLengthAttr(18.0)
        cam.CreateHorizontalApertureAttr(20.955)
    return stage
