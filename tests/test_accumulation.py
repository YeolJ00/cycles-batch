"""Temporal accumulation (cycles_batch.accumulation): static pixels converge across frames, and
pixels a moving object touches (its old and new footprint, its shadow) drop their history.

Scene: two isolated envs, each with a ground, a cube and a sphere lit by a low sun (long shadows)
and seen by one fixed camera. Env 0's sphere moves in some tests; env 1 stays static.
"""

import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
RES = 64
ENV_X = 20.0  # env 1 sits 20 m along +x


def _translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _scene(acc=None, spp=4, outputs=("rgb_linear",), num_envs=2, denoise=False):
    cams = [cb.CameraSpec("cam", RES, RES, fov_deg=60)]
    r = cb.BatchRenderer(num_envs, cams, spp=spp, device=DEVICE, outputs=outputs, seed=11, animate_seed=True,
                         accumulation=acc, denoise=denoise, max_bounces=3)
    r.add_static(P.asset("ground", P.plane((200, 200), cb.Material(base_color=(0.7, 0.7, 0.7)))), pass_id=1)
    envs = np.arange(num_envs)
    cube = P.asset("cube", P.box((0.6, 0.6, 0.6), cb.Material(base_color=(0.8, 0.3, 0.2), roughness=0.4)))
    r.spawn(cube, env_ids=envs, pass_id=2, poses=np.stack([_translate(ENV_X * e - 0.8, 0.6, 0.3) for e in envs]))
    ball = P.asset("ball", P.uv_sphere(0.35, material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3)))
    r.spawn(ball, name="ball", env_ids=envs, pass_id=3,
            poses=np.stack([_translate(ENV_X * e + 0.3, -0.5, 0.35) for e in envs]))
    r.add_distant_light(direction=(-1.0, 0.6, -0.5), intensity=4.0)  # low sun: long shadows
    r.set_background((0.4, 0.5, 0.7), 0.6)
    eyes = [cb.look_at(np.array([ENV_X * e + 2.5, -2.5, 2.2]), np.array([ENV_X * e, 0.0, 0.3])) for e in envs]
    r.set_camera_poses("cam", np.stack(eyes), convention="opencv")
    return r


def _ball_poses(r, x0):
    """Env 0's ball at x0 (env 1's stays put)."""
    return np.stack([_translate(x0, -0.5, 0.35), _translate(ENV_X + 0.3, -0.5, 0.35)])


def _reference(r, spp=1024, out="rgb_linear"):
    acc, n = r.accumulation, r.spp
    r.accumulation, r.spp = None, spp
    try:
        return r.render((out,))[out][:, 0].clone()
    finally:
        r.accumulation, r.spp = acc, n


def _mse(a, b, mask=None):
    d = (a - b).pow(2).mean(-1)
    return float(d[mask].mean() if mask is not None else d.mean())


def test_static_scene_converges():
    acc = cb.TemporalAccumulation(static_spp=1, max_samples=256)
    r = _scene(acc, spp=2)
    ref = _reference(r)
    first = r.render()["rgb_linear"][:, 0].clone()
    for _ in range(63):
        img = r.render()["rgb_linear"][:, 0]
    st = r.accumulation_stats
    # 2 + 63 samples per pixel against 2: the error should drop ~30x (allow 8x).
    assert _mse(img, ref) < _mse(first, ref) / 8, (_mse(img, ref), _mse(first, ref), st)
    assert st["tiles_reset"] == 0 and st["reset_frac"] == 0.0
    assert st["avg_spp"] < 1.05  # static pixels take 1 sample
    assert st["mean_history"] > 60


def test_static_samples_continue_one_sequence():
    """Static pixels walk one stratified sequence across frames (a fixed seed and an advancing
    offset), so 64 frames of 1 sample converge like one 64-spp render. With a fresh seed per
    frame they were independent samples: 2.3x the error of a 64-spp render here."""
    acc = cb.TemporalAccumulation(static_spp=1, max_samples=1024)
    r = _scene(acc, spp=1)
    ref = _reference(r, spp=4096)
    for _ in range(64):
        img = r.render()["rgb_linear"][:, 0]
    assert r.accumulation_stats["mean_history"] == pytest.approx(64.0)
    plain = _reference(r, spp=64)
    assert _mse(img, ref) < 1.3 * _mse(plain, ref), (_mse(img, ref), _mse(plain, ref))


def test_history_cap_bounds_samples():
    acc = cb.TemporalAccumulation(static_spp=1, max_samples=16)
    r = _scene(acc, spp=2)
    for _ in range(40):
        r.render()
    assert abs(r.accumulation_stats["mean_history"] - 16) < 0.5


@pytest.mark.parametrize("denoise", [False, True])
def test_moving_object_leaves_no_ghost(denoise):
    acc = cb.TemporalAccumulation(static_spp=1, max_samples=256)
    r = _scene(acc, spp=8, denoise=denoise)
    ball = r.body("ball")
    for _ in range(24):  # long history everywhere
        r.render()
    ref_a = _reference(r)

    xs = [0.3, 0.55, 0.8, 1.05, 1.3, 1.3, 1.3]  # starts moving (onset), moves, stops
    for i, x in enumerate(xs[1:], 1):
        r.set_body_poses(ball, _ball_poses(r, x))
        img = r.render()["rgb_linear"][:, 0].clone()
        st = r.accumulation_stats
        ref = _reference(r)
        if i == 1:
            assert st["tiles_reset"] == 1, st  # motion onset: env 0's tile only
        elif x != xs[i - 1]:
            assert st["tiles_reset"] == 0 and st["reset_frac"] > 0, st  # continuing motion: per pixel
        changed = (ref[0] - ref_a[0]).abs().amax(-1) > 0.02  # ball and shadow, old and new
        assert changed.float().mean() > 0.02
        err = (img[0] - ref[0]).abs().amax(-1)[changed].mean()
        ghost = (ref_a[0] - ref[0]).abs().amax(-1)[changed].mean()
        # A ghost would leave the image near the old pose; noise alone stays well below that.
        assert err < 0.35 * ghost, (i, float(err), float(ghost), st)
    # env 1 never moved: its history kept growing.
    assert _mse(img[1], ref[1]) < _mse(ref_a[1], ref[1]) + 1e-3


def test_pause_and_restart_drops_only_the_footprint():
    """An object that pauses for a few frames stays tracked: when it moves again only its last
    footprint (and the new one) drops history, not the env's whole tile, and nothing ghosts. The
    ball moves towards -x, away from where the sun casts its shadow, so the pixels it uncovers
    are lit and only the restart handling can clear them."""
    acc = cb.TemporalAccumulation(static_spp=1, max_samples=256)
    r = _scene(acc, spp=8, outputs=("rgb_linear", "instance_id"))
    ball = r.body("ball")
    for _ in range(16):
        r.render()
    prev_ref, prev_id = _reference(r), None
    xs = [-0.1, -0.5, -0.5, -0.5, -0.5, -0.9, -1.3]  # onset, pause for 3 frames, restart
    for i, x in enumerate(xs):
        r.set_body_poses(ball, _ball_poses(r, x))
        out = r.render()
        img, ids = out["rgb_linear"][:, 0].clone(), out["instance_id"][0, 0, ..., 0].clone()
        st = r.accumulation_stats
        ref = _reference(r)
        if i == 0:
            assert st["tiles_reset"] == 1 and st["onsets"] == 1, st  # never moved before
        if i == 4:
            assert st["reset_frac"] == 0.0, st  # paused: the footprint accumulates
        if i == 5:
            assert st["tiles_reset"] == 0 and st["restart_envs"] == 1 and st["reset_frac"] > 0, st
        if prev_id is not None and x != xs[i - 1]:
            e = (img[0] - ref[0]).abs().amax(-1)
            g = (prev_ref[0] - ref[0]).abs().amax(-1)
            changed = g > 0.02
            assert e[changed].mean() < 0.35 * g[changed].mean(), (i, st)
            uncovered = (prev_id == 3) & (ids != 3)  # the ball's old camera footprint, now ground
            assert uncovered.sum() > 20
            # A ghost would leave ~ the old value there (err ~ ghost); measured 0.09 x ghost, and
            # 0.29 x when the restart handling is switched off.
            assert e[uncovered].mean() < 0.2 * g[uncovered].mean(), (i, float(e[uncovered].mean()), float(g[uncovered].mean()), st)
        prev_ref, prev_id = ref, ids


def test_static_pixels_keep_exact_data_passes():
    acc = cb.TemporalAccumulation(static_spp=1)
    r = _scene(acc, spp=4, outputs=("rgb_linear", "depth", "instance_id"))
    out = r.render()
    d0, i0 = out["depth"].clone(), out["instance_id"].clone()
    for _ in range(5):
        out = r.render()
    # Static pixels took jittered samples only; their depth and ids stay the pixel-center values.
    assert torch.equal(torch.nan_to_num(out["depth"], posinf=-1), torch.nan_to_num(d0, posinf=-1))
    assert torch.equal(out["instance_id"], i0)
    r.accumulation = None
    plain = r.render()
    assert torch.equal(torch.nan_to_num(plain["depth"], posinf=-1), torch.nan_to_num(d0, posinf=-1))
    assert torch.equal(plain["instance_id"], i0)


def test_moving_object_updates_data_passes():
    acc = cb.TemporalAccumulation(static_spp=1)
    r = _scene(acc, spp=4, outputs=("rgb_linear", "depth", "instance_id"))
    for _ in range(4):
        r.render()
    r.set_body_poses(r.body("ball"), _ball_poses(r, 1.0))
    out = r.render()
    r.accumulation = None
    plain = r.render()
    assert torch.equal(out["instance_id"], plain["instance_id"])
    fin = torch.isfinite(plain["depth"])
    assert torch.equal(torch.isfinite(out["depth"]), fin)
    assert torch.allclose(out["depth"][fin], plain["depth"][fin])


def test_camera_move_and_reset_history():
    acc = cb.TemporalAccumulation()
    r = _scene(acc, spp=2)
    for _ in range(3):
        r.render()
    eye = cb.look_at(np.array([ENV_X + 2.6, -2.5, 2.2]), np.array([ENV_X, 0.0, 0.3]))
    r.set_camera_poses("cam", eye[None], convention="opencv", env_ids=[1])
    r.render()
    assert r.accumulation_stats["tiles_reset"] == 1
    r.render()
    assert r.accumulation_stats["tiles_reset"] == 0
    r.reset_history([0])
    r.render()
    assert r.accumulation_stats["tiles_reset"] == 1
    r.set_background((0.4, 0.5, 0.7), 0.7)  # scene change: every tile
    r.render()
    assert r.accumulation_stats["tiles_reset"] == 2


def test_unused_tiles_render_nothing_and_match():
    """3 tiles in a 2x2 grid: the empty tile has no camera and must not be sampled."""
    r = _scene(None, spp=64, num_envs=3)
    a = r.render()["rgb_linear"].clone()
    assert torch.isfinite(a).all()
    r.accumulation = cb.TemporalAccumulation()
    for _ in range(8):
        b = r.render()["rgb_linear"]
    assert torch.isfinite(b).all()
    assert _mse(b, a) < 2e-3


def test_accumulation_requires_animated_seed():
    with pytest.raises(ValueError):
        cb.BatchRenderer(1, [cb.CameraSpec("cam", 8, 8)], device=DEVICE, animate_seed=False,
                         accumulation=cb.TemporalAccumulation())


def _cams(num_envs=2):
    c2w = np.stack([cb.look_at(np.array([ENV_X * e + 2.5, -2.5, 2.2]), np.array([ENV_X * e, 0.0, 0.3]))
                    for e in range(num_envs)])
    f = (RES / 2) / np.tan(np.radians(30.0))
    K = np.tile(np.array([[f, 0, RES / 2], [0, f, RES / 2], [0, 0, 1.0]]), (num_envs, 1, 1))
    return c2w, K, np.tile([[0.01, 100.0]], (num_envs, 1))


@pytest.mark.parametrize("acc", [None, cb.TemporalAccumulation()])
def test_per_camera_spp(acc):
    """Tile 0 at 2 spp and tile 1 at 16 in one launch: each as noisy as a uniform render at its spp
    and unbiased (Cycles normalizes by the scheduled count; the renderer rescales per pixel)."""
    r = _scene(acc, spp=16)
    c2w, K, nf = _cams()
    env = np.arange(2)

    def render(spp):
        r.begin_frame()
        if acc is not None:
            r.reset_history()  # first frame after a reset: every pixel fresh, at its tile's spp
        return r.render_cameras(c2w, K, nf, RES, RES, ["rgb_linear"], env_ids=env, spp=spp)["rgb_linear"].clone()

    r.accumulation = None
    ref = render(2048)
    r.accumulation = acc
    errs = {}
    for spp in ([2, 16], 2, 16):
        out = [render(spp) for _ in range(3)]
        errs[str(spp)] = [float(np.mean([_mse(o[i], ref[i]) for o in out])) for i in range(2)]
        bias = [float((torch.stack(out)[:, i].mean(0) - ref[i]).mean()) for i in range(2)]
        assert max(abs(b) for b in bias) < 0.01, (spp, bias)
    if acc is not None:
        assert abs(r.accumulation_stats["avg_spp"] - 16) < 1e-3  # last: uniform 16, all fresh
    assert errs["[2, 16]"][0] == pytest.approx(errs["2"][0], rel=0.35), errs
    assert errs["[2, 16]"][1] == pytest.approx(errs["16"][1], rel=0.35), errs
    assert errs["[2, 16]"][0] > 4 * errs["[2, 16]"][1], errs


def _write_hdr(path, rgb, w=64, h=32):
    """Constant-color equirect HDRI (Radiance RGBE, flat scanlines)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    mant, ex = np.frexp(rgb.max())
    px = np.append(np.floor(rgb * mant * 256.0 / rgb.max()), ex + 128).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode())
        f.write(np.tile(px, (h, w, 1)).tobytes())


def _touch_scene(ground: cb.Material, sun: bool, dome: str | None):
    """One env: a ground and a ball that moves between two renders; returns this render's
    touch fractions of the tile per kind. dome: an HDRI path (light-sampled background)."""
    r = cb.BatchRenderer(1, [cb.CameraSpec("cam", RES, RES, fov_deg=60)], spp=4, device=DEVICE, outputs=("rgb_linear",),
                         seed=5, animate_seed=True, max_bounces=3, accumulation=cb.TemporalAccumulation())
    r.add_static(P.asset("ground", P.plane((200, 200), ground)), pass_id=1)
    ball = P.asset("ball", P.uv_sphere(0.35, material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3)))
    r.spawn(ball, name="ball", env_ids=[0], pass_id=3, poses=_translate(0.0, 0.0, 0.6)[None])
    if sun:
        r.add_distant_light(direction=(-1.0, 0.6, -0.5), intensity=4.0)
    if dome:
        r.set_background((1.0, 1.0, 1.0), 1.0, hdri_path=dome)
    else:
        r.set_background((0.4, 0.5, 0.7), 0.0)
    r.set_camera_poses("cam", cb.look_at(np.array([2.5, -2.5, 2.2]), np.array([0.0, 0.0, 0.3]))[None], convention="opencv")
    for x in (0.0, 0.0, 0.1):
        r.set_body_poses(r.body("ball"), _translate(x, 0.0, 0.6)[None])
        r.render()
    return {k[11:]: float(v[0]) for k, v in r.accumulation_stats.items() if k.startswith("tile_touch_")}


def test_touch_kinds(tmp_path):
    """Hits on a moving ball are classified by what saw them: camera rays; a mirror reflects it
    (specular) but a rough floor's reflection is soft; a sun shadow is a shadow but occlusion of
    a light-sampled (HDRI) dome is soft; light bounced off a diffuse floor is indirect."""
    hdri = str(tmp_path / "dome.hdr")
    _write_hdr(hdri, (0.4, 0.5, 0.7))
    diffuse = cb.Material(base_color=(0.7, 0.7, 0.7), roughness=1.0, ior=1.0)  # IOR 1: no specular layer
    mirror = cb.Material(base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.02)
    rough = cb.Material(base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.6)
    t = _touch_scene(diffuse, sun=True, dome=None)
    assert t["camera"] > 0.01 and t["shadow"] > 0.005 and t["soft"] == 0 and t["specular"] == 0, t
    t = _touch_scene(diffuse, sun=False, dome=hdri)
    assert t["camera"] > 0.01 and t["soft"] > 0.005 and t["shadow"] == 0, t
    t = _touch_scene(mirror, sun=True, dome=None)
    assert t["specular"] > 0.005, t
    t = _touch_scene(rough, sun=True, dome=None)
    assert t["soft"] > 0.005 and t["specular"] < 0.2 * t["soft"], t
