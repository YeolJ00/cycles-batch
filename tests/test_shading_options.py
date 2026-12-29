"""Engine options of the shading path: shadow_alloc (the threads of a warp take their shadow path
states with one counter update), compact_states (path states are compacted before a sparse
shading launch) and light_tree_auto (no light tree for a single light). Each must reproduce
Cycles' own way, also in a scene whose lights go through different kernels: a warp then holds
threads that queue shadow paths for the shadow intersection kernel (constant light shaders: sun,
point, rect) next to threads that queue them for the light shader kernel (HDRI dome, emissive
mesh), and one counter update for all of them would count the wrong kernel."""

import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
RES = 64
NUM_ENVS = 4
SPACING = 6.0
OUTPUTS = ("rgb_linear", "depth", "instance_id")
OFF = dict(compact_states=False, light_tree_auto=False, shadow_alloc=False)


def _tf(x, y, z, yaw=0.0):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = (x, y, z)
    return m


def _write_hdr(path):
    """A small Radiance file with a bright patch: the dome is a light with a textured shader."""
    rng = np.random.default_rng(3)
    rgb = 0.3 + 2.0 * np.kron(rng.random((4, 8, 3)), np.ones((8, 8, 1)))
    rgb[4:8, 20:24] = 40.0
    mant, ex = np.frexp(rgb.max(-1))
    px = np.concatenate([np.clip(np.floor(rgb * (mant * 256.0 / rgb.max(-1))[..., None]), 3, 255),
                         (ex + 128)[..., None]], -1).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {rgb.shape[0]} +X {rgb.shape[1]}\n".encode())
        f.write(px.tobytes())
    return str(path)


def _renderer(lights, hdri=None, **options):
    """lights: "sun" (one light), "two" (sun and a point light) or "many" (sun, point, rect, a
    light of env 1, an HDRI dome and an emissive ball)."""
    r = cb.BatchRenderer(NUM_ENVS, [cb.CameraSpec("cam", RES, RES, fov_deg=55)], spp=6, device=DEVICE,
                         outputs=OUTPUTS, seed=11, animate_seed=False, max_bounces=4, **{**OFF, **options})
    r.add_static(P.asset("ground", P.plane((100, 100), cb.Material(base_color=(0.6, 0.6, 0.6)))), pass_id=1)
    mats = [cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3),
            cb.Material(base_color=(0.9, 0.7, 0.2), metallic=1.0, roughness=0.2),
            cb.Material(base_color=(0.9, 0.2, 0.2), opacity=0.4, roughness=0.6)]
    if lights == "many":
        mats.append(cb.Material(base_color=(0.1, 0.1, 0.1), emission_color=(1.0, 0.6, 0.2), emission_strength=4.0))
    for i, m in enumerate(mats):
        mesh = P.uv_sphere(0.3, segments=32, rings=16, material=m) if i % 2 == 0 else P.box((0.45, 0.45, 0.45), m)
        r.spawn(P.asset(f"o{i}", mesh), name=f"o{i}", pass_id=2 + i)
    r.add_distant_light(direction=(-0.5, 0.4, -0.7), intensity=3.0)
    if lights in ("two", "many"):
        r.add_light("point", (1.0, 1.0, 1.5), power_w=150.0)
    if lights == "many":
        r.add_light("rect", (0.0, 1.5, 1.2), direction=(0.0, -1.0, -0.5), power_w=200.0, size=(0.5, 0.3))
        r.add_light("sphere", (SPACING + 0.5, 0.5, 1.0), power_w=80.0, size=(0.15, 0.15), env_id=1)
        r.set_background((1.0, 1.0, 1.0), 0.8, hdri_path=hdri)
    else:
        r.set_background((0.4, 0.5, 0.7), 0.6)
    eyes = [cb.look_at(np.array([SPACING * e + 2.2, -2.2, 1.7]), np.array([SPACING * e, 0.0, 0.3]))
            for e in range(NUM_ENVS)]
    r.set_camera_poses("cam", np.stack(eyes), convention="opencv")
    r.num_objects = len(mats)
    return r


def _frames(r, num=3, spp=None):
    out = []
    for frame in range(num):
        for i in range(r.num_objects):
            a = 2 * np.pi * i / r.num_objects
            r.set_body_poses(f"o{i}", np.stack([_tf(SPACING * e + 0.9 * np.cos(a), 0.9 * np.sin(a), 0.32 + 0.04 * frame,
                                                    yaw=0.3 * frame + i) for e in range(NUM_ENVS)]).astype(np.float32))
        if spp is None:
            res = r.render()
        else:  # per-camera sample counts: the path states are given out by dense_paths
            r.begin_frame()
            res = r.render_cameras(torch.as_tensor(r._c2w[:, 0]), torch.as_tensor(r._K[:, 0]),
                                   np.tile([[0.01, 100.0]], (NUM_ENVS, 1)), RES, RES, OUTPUTS,
                                   env_ids=np.arange(NUM_ENVS), spp=spp)
        out.append({k: v.clone() for k, v in res.items()})
    return out


def _assert_same(frames, ref):
    assert len(frames) == len(ref)
    for a, b in zip(frames, ref):
        assert torch.equal(a["instance_id"], b["instance_id"])
        depth_a, depth_b = (torch.nan_to_num(x["depth"], posinf=1e6) for x in (a, b))
        assert (depth_a - depth_b).abs().max().item() < 1e-4
        # Float rounding order (film sums): relative to the brightest values of the frame.
        tol = 2e-5 * max(1.0, b["rgb_linear"].max().item())
        diff = (a["rgb_linear"] - b["rgb_linear"]).abs().max().item()
        assert diff < tol, f"max color difference {diff:.2e}"


@pytest.fixture(scope="module")
def hdri(tmp_path_factory):
    return _write_hdr(tmp_path_factory.mktemp("dome") / "dome.hdr")


@pytest.fixture(scope="module")
def stock_many(hdri):
    return _frames(_renderer("many", hdri))


@pytest.fixture(scope="module")
def stock_sun():
    return _frames(_renderer("sun"))


@pytest.mark.parametrize("option", ["shadow_alloc", "compact_states", "light_tree_auto"])
def test_option_keeps_the_frames_with_many_lights(stock_many, hdri, option):
    r = _renderer("many", hdri, **{option: True})
    _assert_same(_frames(r), stock_many)
    assert r.core.light_tree
    if DEVICE != "cpu":
        assert (r.core.shading_compactions > 0) == (option == "compact_states")


def test_all_options_keep_the_frames_with_many_lights(stock_many, hdri):
    r = _renderer("many", hdri, compact_states=True, light_tree_auto=True, shadow_alloc=True)
    _assert_same(_frames(r), stock_many)


@pytest.mark.parametrize("option", ["shadow_alloc", "compact_states", "light_tree_auto"])
def test_option_keeps_the_frames_with_one_light(stock_sun, option):
    r = _renderer("sun", **{option: True})
    _assert_same(_frames(r), stock_sun)
    assert r.core.light_tree == (option != "light_tree_auto")


def test_defaults_are_on_and_keep_the_frames(stock_sun):
    names = ("compact_states", "light_tree_auto", "shadow_alloc")
    r = cb.BatchRenderer(1, [], device=DEVICE)
    assert all(getattr(r, n) for n in names) or any(
        os.environ.get(f"CYCLES_BATCH_{n.upper()}") for n in names)
    _assert_same(_frames(_renderer("sun", compact_states=True, light_tree_auto=True, shadow_alloc=True)), stock_sun)


@pytest.mark.parametrize("dense", [False, True])
def test_compact_states_with_per_camera_samples(dense):
    """Compaction before shading under both ways of giving out path states, and with a wavefront
    that takes the work in several steps (camera paths are added between sparse launches)."""
    spp = [2, 12, 5, 1]
    kw = dict(dense_paths=dense, wavefront_scale=0.001)
    ref = _frames(_renderer("two", **kw), spp=spp)
    r = _renderer("two", compact_states=True, shadow_alloc=True, **kw)
    _assert_same(_frames(r, spp=spp), ref)
    if DEVICE != "cpu":
        assert r.core.shading_compactions > 0


def test_light_tree_follows_the_lights():
    """One light: no tree. A second light, or an emissive material, brings it back, and the frames
    are those of a renderer that always uses the tree."""
    r = _renderer("sun", light_tree_auto=True)
    always = _renderer("sun")
    _assert_same(_frames(r, 1), _frames(always, 1))
    assert not r.core.light_tree and always.core.light_tree

    for x in (r, always):
        x.add_light("point", (1.0, 1.0, 1.5), power_w=150.0)
    _assert_same(_frames(r, 1), _frames(always, 1))
    assert r.core.light_tree

    r = _renderer("sun", light_tree_auto=True)
    glow = cb.Material(base_color=(0.1, 0.1, 0.1), emission_color=(1.0, 0.6, 0.2), emission_strength=4.0)
    r.spawn(P.asset("glow", P.uv_sphere(0.2, material=glow)), name="glow",
            poses=np.stack([_tf(SPACING * e, 0.0, 1.0) for e in range(NUM_ENVS)]))
    _frames(r, 1)
    assert r.core.light_tree


def test_lean_shaders_render_every_material_input(tmp_path):
    """The lean kernels (scripts/build.sh) have every shader node that Material compiles to: a
    render of a material with all inputs set raises no 'built without' error."""
    PIL = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(5)
    tex = {}
    for name in ("albedo", "orm", "normal", "opacity"):
        tex[name] = str(tmp_path / f"{name}.png")
        PIL.fromarray((255 * rng.random((16, 16, 3))).astype(np.uint8)).save(tex[name])
    full = cb.Material(base_color=(0.8, 0.7, 0.6), base_color_texture=tex["albedo"], roughness_texture=tex["orm"],
                       metallic_texture=tex["orm"], roughness_channel=1, metallic_channel=2,
                       roughness_texture_influence=0.7, metallic_texture_influence=0.5, normal_texture=tex["normal"],
                       normal_flip_v=True, normal_strength=0.8, opacity_texture=tex["opacity"], uv_scale=(2.0, 3.0),
                       uv_offset=(0.1, 0.2), emission_color=(0.2, 0.1, 0.0), emission_strength=1.0, ior=1.4)
    r = cb.BatchRenderer(1, [cb.CameraSpec("cam", 32, 32, fov_deg=40)], spp=4, device=DEVICE, outputs=("rgb_linear",))
    r.add_static(P.asset("plane", P.plane((4, 4), full)))
    r.add_distant_light(direction=(-1.0, 0.0, -1.0), intensity=3.0)
    r.set_ambient((0.05, 0.05, 0.05))
    r.set_camera_poses("cam", cb.look_at(np.array((0.0, 0.0, 3.0)), np.array((0.0, 0.01, 0.0)))[None], convention="opencv")
    assert torch.isfinite(r.render()["rgb_linear"]).all()
    assert isinstance(type(r.core).lean_shaders, bool)
