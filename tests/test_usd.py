import numpy as np
import pytest

pytest.importorskip("pxr")

from cycles_batch.usd import UsdAssetLoader, camera_intrinsics_from_usd  # noqa: E402

from usd_fixtures import make_stage  # noqa: E402


def test_load_static_table_with_subsets_and_skip_collisions():
    stage = make_stage(2)
    loader = UsdAssetLoader(stage)
    table = loader.load_body("/World/envs/env_0/Table")
    names = sorted(len(p.mesh.triangles) for p in table.parts)
    assert len(table.parts) == 2, "collision cube must be skipped"
    top = next(p for p in table.parts if len(p.mesh.triangles) == 4)
    assert len(top.mesh.materials) == 2
    assert list(top.mesh.material_slots) == [1, 1, 0, 0]
    assert top.mesh.materials[1].base_color == pytest.approx((0.1, 0.1, 0.8))
    assert top.mesh.materials[0].roughness == pytest.approx(0.9)
    assert names


def test_rigid_body_part_transform_keeps_scale():
    stage = make_stage(1)
    loader = UsdAssetLoader(stage)
    cube = loader.load_body("/World/envs/env_0/Cube")
    (part,) = cube.parts
    np.testing.assert_allclose(np.diag(part.local_transform)[:3], [0.1, 0.1, 0.1], atol=1e-6)
    np.testing.assert_allclose(part.local_transform[:3, 3], 0, atol=1e-6)
    assert part.mesh.materials[0].base_color == pytest.approx((0.8, 0.1, 0.1))
    np.testing.assert_allclose(loader.body_pose("/World/envs/env_0/Cube")[:3, 3], [0.2, 0.1, 0.6])


def test_unsupported_mdl_is_reported():
    stage = make_stage(1)
    loader = UsdAssetLoader(stage)
    loader.load_body("/World/envs/env_0/Robot/link1")
    rep = loader.materials.report
    assert rep.fallback["mdl:OmniGlass.mdl"] == 1
    assert rep.fallback_rate > 0


def test_clones_share_meshes():
    stage = make_stage(3)
    loader = UsdAssetLoader(stage)
    a = loader.load_body("/World/envs/env_0/Cube")
    b = loader.load_body("/World/envs/env_2/Cube")
    # Separate in-memory specs per env: geometry equal even if not the same object.
    np.testing.assert_allclose(a.parts[0].mesh.positions, b.parts[0].mesh.positions)


def test_camera_intrinsics():
    stage = make_stage(1)
    K = camera_intrinsics_from_usd(stage.GetPrimAtPath("/World/envs/env_0/Robot/link1/wrist_cam"), 128, 96)
    assert K[0, 0] == pytest.approx(128 * 18.0 / 20.955)
    assert K[0, 2] == pytest.approx(64) and K[1, 2] == pytest.approx(48)


def test_preview_surface_through_material_interface_inputs():
    """Isaac Lab 3.x robot assets connect UsdPreviewSurface inputs to Material interface inputs."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()
    mat = UsdShade.Material.Define(stage, "/Looks/off_white")
    sh = UsdShade.Shader.Define(stage, "/Looks/off_white/PreviewSurface")
    sh.CreateIdAttr("UsdPreviewSurface")
    for name, tp, val in (("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.79, 0.83, 0.85)),
                          ("roughness", Sdf.ValueTypeNames.Float, 0.75), ("metallic", Sdf.ValueTypeNames.Float, 0.1)):
        iface = mat.CreateInput(name, tp)
        iface.Set(val)
        sh.CreateInput(name, tp).ConnectToSource(iface)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    cube = UsdGeom.Cube.Define(stage, "/Body/cube")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    asset = UsdAssetLoader(stage).load_body("/Body")
    m = asset.parts[0].mesh.materials[0]
    assert m.base_color == pytest.approx((0.79, 0.83, 0.85), abs=1e-6)
    assert m.roughness == pytest.approx(0.75) and m.metallic == pytest.approx(0.1)
    assert m.base_color_texture == ""


def test_missing_texture_keeps_constant_color():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateInMemory()
    mat = UsdShade.Material.Define(stage, "/Looks/m")
    sh = UsdShade.Shader.Define(stage, "/Looks/m/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    tex = UsdShade.Shader.Define(stage, "/Looks/m/Tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("/nonexistent/albedo.png"))
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    cube = UsdGeom.Cube.Define(stage, "/Body/cube")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    m = UsdAssetLoader(stage).load_body("/Body").parts[0].mesh.materials[0]
    assert m.base_color_texture == "" and m.base_color == pytest.approx((0.18, 0.18, 0.18))
