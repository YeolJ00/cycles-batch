"""Ray refill (engine option ray_refill). The closest and shadow intersection kernels then run with
persistent threads: a launch has only the blocks that run at once, their warps take paths from a
shared counter until none is left, and lanes whose ray has finished take the next one while the
rest of the warp is still traversing. The traversal visits the same nodes in the same order as
Cycles' loop, so the frames must be the same; and every launch must hand out every path exactly
once, which the renderer checks itself with CYCLES_BATCH_REFILL_CHECK set. These kernels read the
triangles from a copy in leaf order, which the scene BVH build fills: the old launch does not, so
the comparison also covers that copy."""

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


def _translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _scene(refill, wavefront_scale=None, acc=None, glass=False, lamp=False, isolate=True, **options):
    r = cb.BatchRenderer(NUM_ENVS, [cb.CameraSpec("cam", RES, RES, fov_deg=60)], spp=6, device=DEVICE,
                         outputs=OUTPUTS, seed=11, animate_seed=acc is not None, accumulation=acc, max_bounces=4,
                         ray_refill=refill, wavefront_scale=wavefront_scale, isolate_envs=isolate, **options)
    r.add_static(P.asset("ground", P.plane((400, 400), cb.Material(base_color=(0.7, 0.7, 0.7)))), pass_id=1)
    envs = np.arange(NUM_ENVS)
    cube = P.asset("cube", P.box((0.6, 0.6, 0.6), cb.Material(base_color=(0.8, 0.3, 0.2), roughness=0.4)))
    r.spawn(cube, env_ids=envs, pass_id=2, poses=np.stack([_translate(ENV_X * e - 0.8, 0.6, 0.3) for e in envs]))
    # A dense mesh and a mirror: rays of very different lengths share a warp.
    ball = P.asset("ball", P.uv_sphere(0.35, segments=96, rings=48,
                                       material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3)))
    r.spawn(ball, name="ball", env_ids=envs, pass_id=3,
            poses=np.stack([_translate(ENV_X * e + 0.3, -0.5, 0.35) for e in envs]))
    mirror = P.asset("mirror", P.box((0.1, 1.6, 1.0), cb.Material(base_color=(0.9, 0.9, 0.9), metallic=1.0,
                                                                  roughness=0.02)))
    r.spawn(mirror, env_ids=envs, pass_id=4, poses=np.stack([_translate(ENV_X * e - 1.6, 0.0, 0.5) for e in envs]))
    if glass:  # transparent shadows: the shadow kernel records hits along the ray instead
        pane = P.asset("pane", P.box((1.2, 0.05, 0.9), cb.Material(base_color=(0.3, 0.9, 0.4), opacity=0.4)))
        r.spawn(pane, env_ids=envs, pass_id=5,
                poses=np.stack([_translate(ENV_X * e + 0.2, -1.1, 0.45) for e in envs]))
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


def _render(r, spp=6, frames=1, move=False):
    c2w, K, nf = _cams()
    out = []
    for frame in range(frames):
        if move:  # env 0's ball moves, the others rest
            poses = np.stack([_translate(ENV_X * e + 0.3 + (0.08 * frame if e == 0 else 0.0), -0.5, 0.35)
                              for e in range(NUM_ENVS)])
            r.set_body_poses("ball", poses.astype(np.float32))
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


def _with_refill(**kw):
    r = _scene(True, **kw)
    if not r.core.ray_refill:
        pytest.skip("no ray refill on this device or in these kernels")
    return r


VARIANTS = {
    "plain": dict(),
    "small_wavefront": dict(wavefront_scale=SMALL),  # many launches, most smaller than a launch's threads
    "shared_scene": dict(isolate=False),  # every ray sees every env: long traversals
    "transparent_shadows": dict(glass=True),
    "lamp": dict(lamp=True),
}


@pytest.mark.parametrize("kw", VARIANTS.values(), ids=VARIANTS.keys())
def test_frames_match(kw):
    out = _render(_with_refill(**kw))
    _assert_same(out, _render(_scene(False, **kw)))


def test_per_camera_spp_frames_match():
    """Dense path states: the paths of a launch come from an index array."""
    spp = [2, 16, 5, 1, 9]
    out = _render(_with_refill(wavefront_scale=SMALL), spp)
    _assert_same(out, _render(_scene(False, wavefront_scale=SMALL), spp))


def test_accumulation_frames_match():
    """The kernels mark pixels whose rays hit a moved object: after the traversal, by the lanes
    that take new rays."""
    out = _render(_with_refill(acc=cb.TemporalAccumulation(static_spp=1, max_samples=64)), 12, frames=6, move=True)
    ref = _render(_scene(False, acc=cb.TemporalAccumulation(static_spp=1, max_samples=64)), 12, frames=6, move=True)
    _assert_same(out, ref, tol=1e-4)


@pytest.mark.parametrize("bvh_refit", [0, 2], ids=["build_every_frame", "build_every_third"])
def test_frames_match_across_bvh_builds(bvh_refit):
    """A body moves: the scene BVH is refitted or built again, and with it the triangles in leaf order."""
    r = _with_refill(bvh_refit=bvh_refit)
    out = _render(r, frames=7, move=True)
    if bvh_refit:
        assert r.core.bvh_refits == 0  # frames 1, 4 and 7 build
    # Builds that move no primitive slot keep the copy that is on the device.
    assert r.core.leaf_tris_builds == 1
    off = _scene(False, bvh_refit=bvh_refit)
    _assert_same(out, _render(off, frames=7, move=True))
    assert off.core.leaf_tris_builds == 0
    assert not torch.equal(out[0]["rgb_linear"], out[-1]["rgb_linear"])


def test_object_entering_the_tree_matches():
    """An object with a degenerate transform is not in the scene BVH (Cycles leaves out objects with
    empty bounds). When it gets a pose, the primitive slots behind the top level's move: the
    triangles in leaf order must be made again."""
    def run(refill):
        r = _with_refill() if refill else _scene(False)
        flat = np.zeros((NUM_ENVS, 4, 4), np.float32)
        flat[:, 3, 3] = 1.0
        r.set_body_poses("ball", flat)
        frames = _render(r)
        r.set_body_poses("ball", np.stack([_translate(ENV_X * e + 0.3, -0.5, 0.35)
                                           for e in range(NUM_ENVS)]).astype(np.float32))
        return frames + _render(r), r.core.leaf_tris_builds

    out, builds = run(True)
    ref, _ = run(False)
    assert builds == 2
    _assert_same(out, ref)
    ball = 3  # pass_id of the ball
    assert not (out[0]["instance_id"] == ball).any() and (out[1]["instance_id"] == ball).sum().item() > 50


def test_unused_mesh_keeps_the_refill(monkeypatch):
    """A mesh that no object uses has primitive slots in the scene BVH which no node points to."""
    monkeypatch.setenv("CYCLES_BATCH_REFILL_CHECK", "1")
    unused = P.uv_sphere(0.2, segments=24, rings=12, material=cb.Material(base_color=(0.9, 0.8, 0.1)))

    def run(refill):
        r = _with_refill() if refill else _scene(False)
        r._mesh_id(unused)
        return _render(r), r.core

    out, core = run(True)
    assert core.leaf_tris_builds == 1 and core.ray_refill_checks >= 2  # the refill kernels ran
    _assert_same(out, run(False)[0])


def test_merged_and_split_bodies_match():
    """One mesh per part (more instances, other mesh trees) instead of one per body."""
    out = _render(_with_refill(merge_parts=False, tuned_bvh=False))
    _assert_same(out, _render(_scene(False, merge_parts=False, tuned_bvh=False)))


@pytest.mark.parametrize("kw", [dict(), dict(wavefront_scale=SMALL), dict(glass=True)],
                         ids=["plain", "small_wavefront", "transparent_shadows"])
def test_every_path_is_taken_once(kw, monkeypatch):
    """With the check on, a launch whose threads did not take every path exactly once fails the render."""
    monkeypatch.setenv("CYCLES_BATCH_REFILL_CHECK", "1")
    r = _with_refill(**kw)
    out = _render(r, [2, 16, 5, 1, 9], frames=2)
    assert r.core.ray_refill_checks >= 4  # both kernels, in both frames
    assert torch.isfinite(out[-1]["rgb_linear"]).all()


def test_off_on_cpu():
    r = cb.BatchRenderer(1, [], device="cpu", ray_refill=True)
    assert not r.core.ray_refill
