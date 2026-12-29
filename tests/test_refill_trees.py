"""The trees that the ray refill kernels trace in (engine options env_roots and wide_bvh).

env_roots gives the scene BVH2's top level a subtree per env, and a ray starts at its env's.
wide_bvh builds a compressed 8-wide tree next to the BVH2 (mesh trees made from the BVH2's, a top
level per env) and traces the shadow rays (1), the closest-hit rays (2) or both (3) in it. Both
change the order in which a ray meets the triangles, not what it hits: the frames must be those
of the plain BVH2, through refits, builds, objects that come, go and change env. (Two surfaces in
the same place are the exception: which one a ray hits depends on the order, so the scene here
has none.)"""

import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
RES = 64
NUM_ENVS = 5  # a 3 x 2 grid of tiles: the last one has no camera
ENV_X = 20.0
OUTPUTS = ("rgb_linear", "depth", "instance_id")
SMALL = 0.001  # wavefront scale: the smallest wavefront, 65536 states
PLAIN = dict(env_roots=False, wide_bvh=0)
TREES = {
    "env_roots": dict(env_roots=True, wide_bvh=0),
    "wide_shadow": dict(env_roots=False, wide_bvh=1),
    "wide_all": dict(env_roots=False, wide_bvh=3),
    "wide_shadow+env_roots": dict(env_roots=True, wide_bvh=1),
}
BALL, GHOST = 3, 7  # pass ids


def _translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _ball_poses(frame=0):
    """Env 0's ball moves, the others rest."""
    return np.stack([_translate(ENV_X * e + 0.3 + (0.08 * frame if e == 0 else 0.0), -0.5, 0.35)
                     for e in range(NUM_ENVS)]).astype(np.float32)


def _scene(trees, wavefront_scale=None, acc=None, lamp=False, isolate=True, **options):
    r = cb.BatchRenderer(NUM_ENVS, [cb.CameraSpec("cam", RES, RES, fov_deg=60)], spp=6, device=DEVICE,
                         outputs=OUTPUTS, seed=11, animate_seed=acc is not None, accumulation=acc, max_bounces=4,
                         wavefront_scale=wavefront_scale, isolate_envs=isolate, **{**trees, **options})
    envs = np.arange(NUM_ENVS)
    # Objects of no env: the ground, and a post that stands in every env's view.
    r.add_static(P.asset("ground", P.plane((400, 400), cb.Material(base_color=(0.7, 0.7, 0.7)))), pass_id=1)
    post = P.asset("post", P.box((0.15, 0.15, 1.2), cb.Material(base_color=(0.8, 0.7, 0.2), roughness=0.6)))
    for e in envs:
        r.add_static(post, _translate(ENV_X * e - 0.2, 1.0, 0.6), pass_id=6)
    cube = P.asset("cube", P.box((0.6, 0.6, 0.6), cb.Material(base_color=(0.8, 0.3, 0.2), roughness=0.4)))
    r.spawn(cube, name="cube", env_ids=envs, pass_id=2,
            poses=np.stack([_translate(ENV_X * e - 0.8, 0.6, 0.3) for e in envs]))
    # A dense mesh and a mirror: rays of very different lengths share a warp.
    ball = P.asset("ball", P.uv_sphere(0.35, segments=96, rings=48,
                                       material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3)))
    r.spawn(ball, name="ball", env_ids=envs, pass_id=BALL, poses=_ball_poses())
    mirror = P.asset("mirror", P.box((0.1, 1.6, 1.0), cb.Material(base_color=(0.9, 0.9, 0.9), metallic=1.0,
                                                                  roughness=0.02)))
    r.spawn(mirror, env_ids=envs, pass_id=4, poses=np.stack([_translate(ENV_X * e - 1.6, 0.0, 0.5) for e in envs]))
    # Transparent shadows (whole paths go to Cycles' own shadow kernel). Off the ground: see above.
    pane = P.asset("pane", P.box((1.2, 0.05, 0.9), cb.Material(base_color=(0.3, 0.9, 0.4), opacity=0.4)))
    r.spawn(pane, env_ids=envs, pass_id=5, poses=np.stack([_translate(ENV_X * e + 0.2, -1.1, 0.48) for e in envs]))
    # An object of env 1 in the middle of env 0's view: only env 1 sees it, and its camera looks elsewhere.
    ghost = P.asset("ghost", P.uv_sphere(0.5, segments=24, rings=12, material=cb.Material(base_color=(1.0, 0.0, 1.0))))
    r.spawn(ghost, name="ghost", env_ids=[1], pass_id=GHOST, poses=_translate(0.9, -0.9, 0.9)[None])
    if lamp:  # a light that rays can hit: found after the traversal
        r.add_light("sphere", position=(1.0, 0.5, 1.6), power_w=300.0, size=(0.15, 0.15))
    r.add_distant_light(direction=(-1.0, 0.6, -0.5), intensity=4.0)
    r.set_background((0.4, 0.5, 0.7), 0.6)
    return r


def _cams():
    c2w = np.stack([cb.look_at(np.array([ENV_X * e + 2.5, -2.5, 2.2]), np.array([ENV_X * e, 0.0, 0.3]))
                    for e in range(NUM_ENVS)])
    f = (RES / 2) / np.tan(np.radians(30.0))
    K = np.tile(np.array([[f, 0, RES / 2], [0, f, RES / 2], [0, 0, 1.0]]), (NUM_ENVS, 1, 1))
    return c2w, K, np.tile([[0.01, 100.0]], (NUM_ENVS, 1))


def _render(r, spp=6, frames=1, move=False, first_frame=0):
    c2w, K, nf = _cams()
    out = []
    for frame in range(first_frame, first_frame + frames):
        if move:
            r.set_body_poses("ball", _ball_poses(frame))
        r.begin_frame()
        res = r.render_cameras(c2w, K, nf, RES, RES, OUTPUTS, env_ids=np.arange(NUM_ENVS), spp=spp)
        out.append({k: v.clone() for k, v in res.items()})
        for hist in r._histories.values():
            hist.static_seed = 1234  # random per history; unused in the first frame (all fresh)
    return out


def _assert_same(frames, ref, tol=2e-5):
    assert len(frames) == len(ref)
    for a, b in zip(frames, ref):
        assert torch.equal(a["instance_id"], b["instance_id"])
        depth_a, depth_b = (torch.nan_to_num(x["depth"], posinf=1e6) for x in (a, b))
        assert (depth_a - depth_b).abs().max().item() < 1e-4
        diff = (a["rgb_linear"] - b["rgb_linear"]).abs().max().item()
        assert diff < tol, f"max color difference {diff:.2e}"


def _in_use(r, trees):
    """Skips where the kernels do not exist (CPU, a build with every kernel feature)."""
    if not r.core.ray_refill:
        pytest.skip("no ray refill on this device or in these kernels")
    assert r.core.env_roots == trees["env_roots"] and r.core.wide_bvh == trees["wide_bvh"]


VARIANTS = {
    "plain": dict(),
    "small_wavefront": dict(wavefront_scale=SMALL),  # many launches, most smaller than a launch's threads
    "shared_scene": dict(isolate=False),  # cameras of no env: their rays start above the envs' subtrees
    "lamp": dict(lamp=True),
}
_plain_frames = {}


def _plain(name):
    if name not in _plain_frames:
        _plain_frames[name] = _render(_scene(PLAIN, **VARIANTS[name]))
    return _plain_frames[name]


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
@pytest.mark.parametrize("name", VARIANTS.keys())
def test_frames_match(name, trees):
    r = _scene(trees, **VARIANTS[name])
    out = _render(r)
    _in_use(r, trees)
    _assert_same(out, _plain(name))
    # The object of env 1 that stands in env 0's view: seen only by a camera of no env.
    assert (out[0]["instance_id"][0] == GHOST).any().item() == (name == "shared_scene")


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
def test_scene_without_envs(trees):
    """Only objects of no env: the BVH2 has no subtree to start a ray at, and the 8-wide top
    level is the one tree of those objects."""

    def scene(options):
        r = cb.BatchRenderer(NUM_ENVS, [cb.CameraSpec("cam", RES, RES, fov_deg=60)], spp=6, device=DEVICE,
                             outputs=OUTPUTS, seed=11, max_bounces=4, **options)
        r.add_static(P.asset("ground", P.plane((400, 400), cb.Material(base_color=(0.7, 0.7, 0.7)))), pass_id=1)
        cube = P.asset("cube", P.box((0.6, 0.6, 0.6), cb.Material(base_color=(0.8, 0.3, 0.2), roughness=0.4)))
        ball = P.asset("ball", P.uv_sphere(0.35, segments=48, rings=24,
                                           material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3)))
        for e in range(NUM_ENVS):
            r.add_static(cube, _translate(ENV_X * e - 0.8, 0.6, 0.3), pass_id=2)
            r.add_static(ball, _translate(ENV_X * e + 0.3, -0.5, 0.35), pass_id=BALL)
        r.add_distant_light(direction=(-1.0, 0.6, -0.5), intensity=4.0)
        r.set_background((0.4, 0.5, 0.7), 0.6)
        return r

    r = scene(trees)
    out = _render(r)
    if not r.core.ray_refill:
        pytest.skip("no ray refill on this device or in these kernels")
    assert not r.core.env_roots and r.core.env_groupings == 0
    assert r.core.wide_bvh == trees["wide_bvh"]
    _assert_same(out, _render(scene(PLAIN)))
    assert (out[0]["instance_id"][0] == BALL).any()


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
def test_frames_match_across_refits_and_builds(trees):
    """A body moves: frames 1, 4 and 7 build the scene BVH, the others refit its top level, and
    the trees follow: the env subtrees are made again with every build and refitted with the
    BVH2; the 8-wide top level is built and refitted at the same times, its mesh trees stay."""
    r = _scene(trees, bvh_refit=2)
    out = _render(r, frames=7, move=True)
    _in_use(r, trees)
    core = r.core
    assert core.bvh_refits == 0  # the last frame built
    assert core.env_groupings == (3 if trees["env_roots"] else 0)
    if trees["wide_bvh"]:
        assert (core.wide_bvh_builds, core.wide_bvh_top_builds, core.wide_bvh_top_refits) == (1, 3, 4)
    # The BVH2 kernels' triangles in leaf order are only made for the rays that stay on the BVH2.
    assert core.leaf_tris_builds == (0 if trees["wide_bvh"] == 3 else 1)
    _assert_same(out, _render(_scene(PLAIN, bvh_refit=2), frames=7, move=True))
    assert not torch.equal(out[0]["rgb_linear"], out[-1]["rgb_linear"])


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
def test_long_refit_run_matches(trees):
    """Many refits in a row (the default limit), with the body far from where the trees were built."""
    r = _scene(trees)
    out = _render(r, frames=12, move=True)
    _in_use(r, trees)
    assert r.core.bvh_refits == 11
    _assert_same(out[-2:], _render(_scene(PLAIN), frames=12, move=True)[-2:])


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
def test_objects_that_come_go_and_change_env(trees):
    """An object that gets its first real pose and one that is given to another env take a build
    of the scene BVH; one that is hidden stays in the trees, which are refitted."""
    def run(trees):
        r = _scene(trees)
        flat = np.zeros((NUM_ENVS, 4, 4), np.float32)
        flat[:, 3, 3] = 1.0
        r.set_body_poses("ball", flat)  # empty bounds: Cycles leaves it out of the scene BVH
        frames = _render(r)
        r.set_body_poses("ball", _ball_poses())
        frames += _render(r)
        r.core.set_object_visibility(int(r.body("cube").object_ids[2, 0]), False)
        frames += _render(r)
        # Env 1's object goes to env 0, which now sees it; env 3's cube goes to no env, seen by all.
        r.core.set_object_env(int(r.body("ghost").object_ids[0, 0]), 0)
        r.core.set_object_env(int(r.body("cube").object_ids[3, 0]), -1)
        frames += _render(r)
        return frames, r

    out, r = run(trees)
    _in_use(r, trees)
    ref, _ = run(PLAIN)
    _assert_same(out, ref)
    assert not (out[0]["instance_id"] == BALL).any() and (out[1]["instance_id"] == BALL).sum().item() > 50
    assert (out[1]["instance_id"][2] == 2).any() and not (out[2]["instance_id"][2] == 2).any()
    assert not (out[2]["instance_id"][0] == GHOST).any() and (out[3]["instance_id"][0] == GHOST).sum().item() > 50
    core = r.core
    assert core.bvh_refits == 0  # the last frame built
    if trees["env_roots"]:
        assert core.env_groupings == 3  # every frame but the third, a refit
    if trees["wide_bvh"]:
        # The ball's triangles got their slots in the second frame; later builds keep the mesh trees.
        assert (core.wide_bvh_builds, core.wide_bvh_top_builds, core.wide_bvh_top_refits) == (2, 3, 1)


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
def test_accumulation_follows_the_same_pixels(trees):
    """Temporal accumulation gives new samples to the pixels whose rays met an object that moved.
    A shadow ray stops at its first blocker, which is not the same one in every tree, so the
    8-wide traversal goes on past a blocker that moved to find one that did not, as the BVH2
    mostly does by its order: the pixels that get new samples, and so the frames, stay the same
    up to a few pixels."""
    def run(trees):
        r = _scene(trees, acc=cb.TemporalAccumulation(static_spp=1, max_samples=64))
        return _render(r, 12, frames=6, move=True), r

    out, r = run(trees)
    _in_use(r, trees)
    ref, _ = run(PLAIN)
    for a, b in zip(out, ref):
        assert torch.equal(a["instance_id"], b["instance_id"])
        diff = (a["rgb_linear"] - b["rgb_linear"]).abs().amax(-1)
        assert (diff > 1e-4).float().mean().item() < 0.005, f"{(diff > 1e-4).sum().item()} pixels differ"


@pytest.mark.parametrize("trees", TREES.values(), ids=TREES.keys())
def test_every_path_is_taken_once(trees, monkeypatch):
    """With the check on, a launch whose threads did not take every path exactly once fails the render."""
    monkeypatch.setenv("CYCLES_BATCH_REFILL_CHECK", "1")
    r = _scene(trees, wavefront_scale=SMALL)
    out = _render(r, [2, 16, 5, 1, 9], frames=2, move=True)
    _in_use(r, trees)
    assert r.core.ray_refill_checks >= 4  # both kernels, in both frames
    assert torch.isfinite(out[-1]["rgb_linear"]).all()


def test_trees_switch_between_renders():
    """The options can change on a renderer that has rendered: the next render builds the scene BVH
    again, with or without the trees."""
    r = _scene(PLAIN)
    ref = _render(r)
    if not r.core.ray_refill:
        pytest.skip("no ray refill on this device or in these kernels")
    for trees in (*TREES.values(), PLAIN, TREES["wide_all"]):
        r.core.set_env_roots(trees["env_roots"])
        r.core.set_wide_bvh(trees["wide_bvh"])
        out = _render(r)
        assert r.core.env_roots == trees["env_roots"] and r.core.wide_bvh == trees["wide_bvh"]
        _assert_same(out, ref)
    # The 8-wide tree stays while some kind of ray uses it, and is made again after it was freed.
    assert r.core.bvh_refits == 0 and r.core.env_groupings == 2 and r.core.wide_bvh_builds == 2


def test_split_bodies_match():
    """One mesh per part (more instances, other mesh trees) instead of one per body."""
    trees = dict(env_roots=True, wide_bvh=3)
    out = _render(_scene(trees, merge_parts=False, tuned_bvh=False))
    _assert_same(out, _render(_scene(PLAIN, merge_parts=False, tuned_bvh=False)))


def test_off_without_the_refill():
    """Both are for the refill kernels: without those, the scene BVH is left as Cycles builds it."""
    r = _scene(dict(env_roots=True, wide_bvh=3), ray_refill=False)
    _render(r)
    assert not r.core.env_roots and r.core.wide_bvh == 0
    assert (r.core.env_groupings, r.core.wide_bvh_builds) == (0, 0)


def test_off_on_cpu():
    r = cb.BatchRenderer(1, [], device="cpu", env_roots=True, wide_bvh=3)
    assert not r.core.env_roots and r.core.wide_bvh == 0
