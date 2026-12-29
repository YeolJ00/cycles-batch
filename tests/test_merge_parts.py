"""Per-body mesh merge: the parts of an asset baked into one mesh render like the separate parts."""

import os

import numpy as np
import torch

import cycles_batch as cb
from cycles_batch import primitives as P
from cycles_batch.renderer import Asset, AssetPart, merge_asset_parts

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda")
RES = 96


def _tf(translate=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), rot_z=0.0):
    c, s = np.cos(rot_z), np.sin(rot_z)
    m = np.eye(4)
    m[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag(scale)
    m[:3, 3] = translate
    return m


def _asset():
    red = cb.Material(base_color=(0.8, 0.1, 0.1), roughness=0.5)
    blue = cb.Material(base_color=(0.1, 0.1, 0.8), roughness=0.3)
    green = cb.Material(base_color=(0.1, 0.7, 0.1), roughness=0.6)
    ball = P.uv_sphere(0.25, material=blue)
    return Asset("thing", [
        AssetPart(P.box((0.5, 0.3, 0.2), red), _tf((0.0, 0.0, 0.1), rot_z=0.4)),
        AssetPart(P.box((0.2, 0.2, 0.6), green), _tf((0.3, 0.1, 0.3), scale=(1.0, 2.0, 0.5))),  # non-uniform scale
        AssetPart(P.box((0.3, 0.2, 0.2), red), _tf((-0.3, 0.2, 0.3), scale=(-1.0, 1.0, 1.0), rot_z=0.2)),  # mirrored
        AssetPart(ball, _tf((0.0, -0.3, 0.45))),
        AssetPart(ball, _tf((0.25, -0.35, 0.2), scale=(0.5, 0.5, 0.5))),  # the same mesh twice
    ])


def _render(merge, spp=64):
    r = cb.BatchRenderer(2, [cb.CameraSpec("cam", RES, RES, fov_deg=45)], spp=spp, device=DEVICE,
                         outputs=("rgb_linear", "depth", "instance_id", "normals"), seed=3, animate_seed=False,
                         merge_parts=merge)
    r.add_static(P.asset("ground", P.plane((6, 6), cb.Material(base_color=(0.5, 0.5, 0.5)))))
    body = r.spawn(_asset(), pass_id=7)
    poses = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    poses[1] = _tf((0.1, 0.0, 0.2), rot_z=1.0)
    r.set_body_poses("thing", poses)
    r.add_distant_light(direction=(-0.4, 0.3, -1.0), intensity=3.0)
    r.set_background((0.6, 0.7, 0.9), 0.5)
    eye = np.array((1.6, -1.4, 1.3))
    r.set_camera_poses("cam", np.tile(cb.look_at(eye, np.array((0.0, 0.0, 0.25)))[None], (2, 1, 1)), convention="opencv")
    return r.render(), body


def test_merged_mesh_geometry():
    asset = _asset()
    merged = merge_asset_parts(asset)
    # Boxes are flat shaded without normals, the spheres smooth with normals: two groups.
    assert len(merged.parts) == 2
    assert merge_asset_parts(asset) is merged  # cached
    for part in merged.parts:
        assert np.allclose(part.local_transform, np.eye(4))
    tris = sum(len(p.mesh.triangles) for p in asset.parts)
    assert sum(len(p.mesh.triangles) for p in merged.parts) == tris
    boxes = next(p.mesh for p in merged.parts if not p.mesh.smooth)
    assert len(boxes.materials) == 2  # red is shared by two boxes
    # Outward normals survive the mirrored part: every face normal points away from its part's centre.
    v = boxes.positions[boxes.triangles]
    face_n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    start = 0
    for part in asset.parts[:3]:
        n_tri = len(part.mesh.triangles)
        centre = np.asarray(part.local_transform)[:3, 3]
        out = v[start:start + n_tri].mean(1) - centre
        assert (np.einsum("ij,ij->i", face_n[start:start + n_tri], out) > 0).all()
        start += n_tri
    balls = next(p.mesh for p in merged.parts if p.mesh.smooth)
    assert np.allclose(np.linalg.norm(balls.normals, axis=1), 1.0, atol=1e-5)


def test_single_part_assets_are_untouched():
    asset = P.asset("ball", P.uv_sphere(0.2))
    assert merge_asset_parts(asset) is asset


def test_merged_render_matches_parts():
    merged, body_m = _render(True)
    parts, body_p = _render(False)
    assert body_m.object_ids.shape == (2, 2) and body_p.object_ids.shape == (2, 5)
    same_id = merged["instance_id"] == parts["instance_id"]
    assert same_id.float().mean().item() > 0.999
    assert (merged["instance_id"] == 7).any()
    depth_m = torch.nan_to_num(merged["depth"], posinf=1e6)
    depth_p = torch.nan_to_num(parts["depth"], posinf=1e6)
    close = (depth_m - depth_p).abs() < 1e-3
    assert close.float().mean().item() > 0.999
    # Same sample sequence, same geometry: colours agree except at a few silhouette pixels.
    diff = (merged["rgb_linear"] - parts["rgb_linear"]).abs().amax(-1)
    assert (diff > 0.02).float().mean().item() < 0.01, f"{(diff > 0.02).float().mean().item():.4f} of pixels differ"
    assert (merged["rgb_linear"].mean() - parts["rgb_linear"].mean()).abs().item() < 2e-3
    n_diff = (merged["normals"] - parts["normals"]).abs().amax(-1)
    assert (n_diff > 1e-3).float().mean().item() < 0.005


def test_assets_do_not_keep_a_renderer():
    """A dropped renderer frees its Cycles session, and on a GPU its memory, at once while its
    assets live on: no asset or mesh refers to the renderer's core (the mesh table is the
    renderer's), and an asset whose parts stay as they are does not refer to itself (only the cycle
    collector would free it, and all it holds)."""
    import gc
    import sys
    import weakref

    gc.collect()
    gc.disable()
    try:
        thing = _asset()
        ground = P.asset("ground", P.plane((6, 6), cb.Material(base_color=(0.5, 0.5, 0.5))))  # one part: not merged
        r = cb.BatchRenderer(2, [cb.CameraSpec("cam", 32, 32, fov_deg=45)], spp=1, device=DEVICE,
                             outputs=("rgb_linear",), seed=3)
        r.add_static(ground)
        r.spawn(thing, pass_id=7)
        r.set_background((0.6, 0.7, 0.9), 0.5)
        r.set_camera_poses("cam", np.tile(cb.look_at(np.array((1.6, -1.4, 1.3)), np.array((0.0, 0.0, 0.25)))[None],
                                          (2, 1, 1)), convention="opencv")
        r.render()
        # The same assets in a second renderer get meshes of their own there.
        r2 = cb.BatchRenderer(1, [cb.CameraSpec("cam", 32, 32, fov_deg=45)], spp=1, device=DEVICE,
                              outputs=("rgb_linear",), seed=3)
        r2.spawn(thing, pass_id=7)
        core, core2 = r.core, r2.core
        del r, r2
        assert sys.getrefcount(core) == 2 and sys.getrefcount(core2) == 2  # this name and the call's argument
        alive = weakref.ref(ground)
        del ground
        assert alive() is None
    finally:
        gc.enable()
