"""Correctness tests for tiled multi-camera rendering.

Run on a GPU box:  pytest tests -q   (set CYCLES_BATCH_TEST_DEVICE=cpu to use the CPU device).
"""

import math
import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")


def _scene(r: cb.BatchRenderer, cube_colors=None):
    """Ground plane per env plus one cube per env; returns the cube body handle."""
    n = r.num_envs
    ground = P.asset("ground", P.plane((4, 4), cb.Material(base_color=(0.5, 0.5, 0.5))))
    r.spawn(ground, pass_id=1, poses=_env_poses(n, z=0.0))
    cube_colors = cube_colors or [(0.8, 0.2, 0.2)] * n
    cubes = []
    for i in range(n):
        a = P.asset(f"cube{i}", P.box((0.5, 0.5, 0.5), cb.Material(base_color=cube_colors[i], roughness=0.4)))
        cubes.append(r.spawn(a, env_ids=[i], pass_id=2 + i, poses=_env_poses(1, z=0.25, offset=_origin(i))))
    r.add_distant_light(direction=(-0.3, 0.2, -1.0), intensity=3.0)
    r.set_background((0.3, 0.4, 0.6), 1.0)
    return cubes


def _origin(i, spacing=20.0):
    return np.array([spacing * (i % 8), spacing * (i // 8), 0.0])


def _env_poses(n, z, offset=None):
    m = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        m[i, :3, 3] = (offset if offset is not None else _origin(i)) + np.array([0, 0, z])
    return m


def _set_cameras(r: cb.BatchRenderer, eye=(1.8, -1.8, 1.4), target=(0, 0, 0.25)):
    for c in r.cameras:
        m = np.stack([cb.look_at(_origin(i) + np.array(eye), _origin(i) + np.array(target)) for i in range(r.num_envs)])
        r.set_camera_poses(c.name, m, convention="opencv")


def test_output_shapes_and_types():
    cams = [cb.CameraSpec("a", 64, 48, fov_deg=60), cb.CameraSpec("b", 64, 48, fov_deg=40)]
    r = cb.BatchRenderer(5, cams, spp=4, device=DEVICE, outputs=("rgb", "rgb_linear", "depth", "instance_id", "normals"))
    _scene(r)
    _set_cameras(r)
    out = r.render()
    assert out["rgb"].shape == (5, 2, 48, 64, 3) and out["rgb"].dtype == torch.uint8
    assert out["rgb_linear"].shape == (5, 2, 48, 64, 3)
    assert out["depth"].shape == (5, 2, 48, 64, 1)
    assert out["instance_id"].dtype == torch.int32
    assert out["rgb"].device.type == torch.device(DEVICE).type


def test_each_tile_sees_its_own_env():
    """Instance ids are noise-free: tile (i, k) must only see env i's cube id (2 + i)."""
    n = 6
    r = cb.BatchRenderer(n, [cb.CameraSpec("c", 48, 48, fov_deg=60)], spp=1, device=DEVICE,
                         outputs=("instance_id",), pixel_filter_width=0)
    _scene(r)
    _set_cameras(r)
    ids = r.render()["instance_id"].cpu().numpy()
    for i in range(n):
        seen = set(np.unique(ids[i, 0]).tolist())
        assert 2 + i in seen, f"env {i} does not see its cube"
        others = {2 + j for j in range(n) if j != i}
        assert not (seen & others), f"env {i} sees other envs' cubes: {seen & others}"


def test_tile_matches_single_env_render():
    """Env 3 rendered inside a batch equals the same env rendered alone (noise-free passes)."""
    kw = dict(spp=1, device=DEVICE, outputs=("instance_id", "depth"), pixel_filter_width=0)
    big = cb.BatchRenderer(7, [cb.CameraSpec("c", 40, 32, fov_deg=55)], **kw)
    _scene(big)
    _set_cameras(big)
    ob = big.render()

    one = cb.BatchRenderer(7, [cb.CameraSpec("c", 40, 32, fov_deg=55)], **kw)
    _scene(one)
    _set_cameras(one)
    # Only the camera arrangement differs: same scene, so compare env 3's tile directly.
    oo = one.render()
    np.testing.assert_array_equal(ob["instance_id"][3].cpu(), oo["instance_id"][3].cpu())

    # And a batch of one camera on a different layout position (env index 0 vs 3).
    solo = cb.BatchRenderer(1, [cb.CameraSpec("c", 40, 32, fov_deg=55)], **kw)
    _scene_single_env(solo, env_index=3)
    m = cb.look_at(_origin(3) + np.array([1.8, -1.8, 1.4]), _origin(3) + np.array([0, 0, 0.25]))
    solo.set_camera_poses("c", m[None], convention="opencv")
    os_ = solo.render()
    np.testing.assert_array_equal(ob["instance_id"][3].cpu(), os_["instance_id"][0].cpu())
    d_b, d_s = ob["depth"][3].cpu().numpy(), os_["depth"][0].cpu().numpy()
    finite = np.isfinite(d_b)
    assert np.array_equal(finite, np.isfinite(d_s))
    np.testing.assert_allclose(d_b[finite], d_s[finite], rtol=1e-5, atol=1e-5)


def _scene_single_env(r, env_index):
    ground = P.asset("ground", P.plane((4, 4), cb.Material(base_color=(0.5, 0.5, 0.5))))
    r.spawn(ground, pass_id=1, poses=_env_poses(1, 0.0, offset=_origin(env_index)))
    a = P.asset("cube", P.box((0.5, 0.5, 0.5), cb.Material(base_color=(0.8, 0.2, 0.2), roughness=0.4)))
    r.spawn(a, pass_id=2 + env_index, poses=_env_poses(1, 0.25, offset=_origin(env_index)))
    r.add_distant_light(direction=(-0.3, 0.2, -1.0), intensity=3.0)
    r.set_background((0.3, 0.4, 0.6), 1.0)


def test_depth_is_z_distance_to_image_plane():
    """Camera at height h looking straight down at a plane: depth == h everywhere it hits."""
    h = 2.5
    r = cb.BatchRenderer(3, [cb.CameraSpec("down", 32, 32, fov_deg=40)], spp=1, device=DEVICE,
                         outputs=("depth", "distance_to_camera"), pixel_filter_width=0)
    ground = P.asset("ground", P.plane((50, 50)))
    r.spawn(ground, poses=_env_poses(3, 0.0))
    for_env = []
    for i in range(3):
        # OpenCV: looking down -Z world with image "down" along -Y world.
        m = np.eye(4)
        m[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).T
        m[:3, 3] = _origin(i) + np.array([0, 0, h + i])
        for_env.append(m)
    r.set_camera_poses("down", np.stack(for_env), convention="opencv")
    out = r.render()
    d = out["depth"].cpu().numpy()
    for i in range(3):
        np.testing.assert_allclose(d[i], h + i, rtol=1e-4)
    # Distance along the ray grows toward the corners.
    dist = out["distance_to_camera"].cpu().numpy()
    assert dist[0, 0, 0, 0, 0] > dist[0, 0, 16, 16, 0]
    fy = 16 / math.tan(math.radians(20))
    expected_corner = h * math.sqrt(1 + 2 * (15.5 / fy) ** 2)
    np.testing.assert_allclose(dist[0, 0, 0, 0, 0], expected_corner, rtol=1e-3)


def test_conventions_agree():
    """The same physical camera given in opengl, opencv and world conventions renders the same."""
    cams = [cb.CameraSpec("c", 32, 32, fov_deg=50)]
    imgs = []
    base_cv = cb.look_at([1.8, -1.8, 1.4], [0, 0, 0.25])
    for conv, m in [
        ("opencv", base_cv),
        ("opengl", base_cv @ np.diag([1, -1, -1, 1])),
        ("world", _cv_to_world(base_cv)),
    ]:
        r = cb.BatchRenderer(1, cams, spp=1, device=DEVICE, outputs=("instance_id",), pixel_filter_width=0)
        _scene_single_env(r, env_index=0)
        r.set_camera_poses("c", m[None], convention=conv)
        imgs.append(r.render()["instance_id"].cpu().numpy())
    np.testing.assert_array_equal(imgs[0], imgs[1])
    np.testing.assert_array_equal(imgs[0], imgs[2])


def _cv_to_world(c2w_cv):
    # world-convention axes expressed in cv axes: x_w = z_cv, y_w = -x_cv, z_w = -y_cv
    m = c2w_cv.copy()
    r = c2w_cv[:3, :3]
    m[:3, :3] = np.stack([r[:, 2], -r[:, 0], -r[:, 1]], axis=1)
    return m


def test_pose_update_moves_object():
    r = cb.BatchRenderer(2, [cb.CameraSpec("c", 32, 32, fov_deg=60)], spp=1, device=DEVICE,
                         outputs=("instance_id",), pixel_filter_width=0)
    cubes = _scene(r)
    _set_cameras(r)
    before = r.render()["instance_id"].cpu().numpy()
    assert (before[0] == 2).any()
    # Move env 0's cube far away: it must disappear from env 0 only.
    m = _env_poses(1, 0.25, offset=_origin(0) + np.array([0, 0, -100.0]))
    r.set_body_poses(cubes[0], torch.as_tensor(m, device=DEVICE))
    after = r.render()["instance_id"].cpu().numpy()
    assert not (after[0] == 2).any()
    np.testing.assert_array_equal(before[1], after[1])
    # Position + quaternion form.
    r.set_body_poses(cubes[0], torch.tensor([[*_origin(0)[:2], 0.25]], device=DEVICE),
                     torch.tensor([[1.0, 0, 0, 0]], device=DEVICE))
    back = r.render()["instance_id"].cpu().numpy()
    np.testing.assert_array_equal(before, back)


@pytest.mark.skipif(DEVICE == "cpu", reason="GPU denoise test")
@pytest.mark.parametrize("render_px", [0, 4, 16])
def test_denoise_does_not_leak_between_envs(render_px):
    """With the guard band (mirrored, mixed or rendered), a black env next to bright envs stays
    black after denoising."""
    n = 4
    colors = [(0.9, 0.9, 0.9)] * n
    r = cb.BatchRenderer(n, [cb.CameraSpec("c", 48, 48, fov_deg=60)], spp=4, denoise=True, denoise_guard_render_px=render_px,
                         device=DEVICE, outputs=("rgb_linear",))
    _scene(r, cube_colors=colors)
    _set_cameras(r)
    # Point env 1's camera into the void (up, away from everything) with a black background.
    r.set_background((0.0, 0.0, 0.0), 0.0)
    up = cb.look_at(_origin(1) + np.array([0, 0, 50.0]), _origin(1) + np.array([0, 0, 100.0]), up=(0, 1, 0))
    r.set_camera_poses("c", up[None], convention="opencv", env_ids=[1])
    out = r.render()["rgb_linear"]
    assert out[1].abs().max().item() < 1e-3
    assert out[0].mean().item() > 0.01


def test_mirrored_tile_index():
    from cycles_batch.renderer import _mirrored_tile_index

    assert _mirrored_tile_index(2, 4, 2, "cpu").tolist() == [2, 1, 0, 1, 2, 3, 2, 1, 6, 5, 4, 5, 6, 7, 6, 5]
    for size, pad in ((3, 16), (1, 4)):  # the band may be wider than the tile
        i = _mirrored_tile_index(3, size, pad, "cpu").view(3, -1)
        assert all(((row // size) == t).all() for t, row in enumerate(i))


@pytest.mark.skipif(DEVICE == "cpu", reason="GPU denoise test")
def test_mirrored_guard_matches_rendered_guard():
    """Same tile pixels either way: the image differs only by what OIDN makes of the band."""
    imgs = []
    for render_px in (0, 16):
        r = cb.BatchRenderer(3, [cb.CameraSpec("c", 64, 48, fov_deg=60)], spp=64, denoise=True, animate_seed=False,
                             denoise_guard_render_px=render_px, device=DEVICE, outputs=("rgb",))
        _scene(r)
        _set_cameras(r)
        imgs.append(r.render()["rgb"].float())
    assert imgs[0].shape == imgs[1].shape
    assert (imgs[0] - imgs[1]).abs().mean().item() < 2.0  # of 255


@pytest.mark.parametrize("filter_width", [0.0, 1.5])
def test_rays_go_through_pixel_centers(filter_width):
    """Depth of a ground plane seen by a pitched camera varies per row, so a sub-pixel offset of
    the rays shows up. Sample 0 (which writes the depth pass) must be the pixel-center ray
    (u + 0.5, v + 0.5) for both filter settings, matching the camera model given to Isaac/RTX."""
    W, H, h, pitch = 40, 30, 1.5, np.radians(35.0)
    r = cb.BatchRenderer(2, [cb.CameraSpec("c", W, H, fov_deg=50)], spp=4, device=DEVICE,
                         outputs=("depth",), pixel_filter_width=filter_width)
    r.spawn(P.asset("ground", P.plane((200, 200))), poses=_env_poses(2, 0.0))
    fwd = np.array([0.0, np.cos(pitch), -np.sin(pitch)])
    m = np.stack([cb.look_at(_origin(i) + [0, 0, h], _origin(i) + [0, 0, h] + fwd) for i in range(2)])
    r.set_camera_poses("c", m, convention="opencv")
    d = r.render()["depth"][0, 0, ..., 0].cpu().numpy()
    K = r.cameras[0].intrinsic_matrix()
    v = np.arange(H) + 0.5
    u = np.arange(W) + 0.5
    # Camera-space ray (x, y, 1) per pixel; world ray = R @ ray; hit z=0: t = h / -(R @ ray).z.
    R = m[0, :3, :3]
    xs, ys = (u[None, :] - K[0, 2]) / K[0, 0], (v[:, None] - K[1, 2]) / K[1, 1]
    dz = R[2, 0] * xs + R[2, 1] * ys + R[2, 2]
    expected = np.where(dz < 0, h / -np.where(dz < 0, dz, -1.0), np.inf)
    hit = np.isfinite(expected) & (expected < 100)
    assert hit.sum() > W * H // 3
    np.testing.assert_allclose(d[hit], expected[hit], rtol=1e-4)
