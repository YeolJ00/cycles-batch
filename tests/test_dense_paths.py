"""Dense path states (engine option dense_paths). With per-camera spp or accumulation, pixels skip
scheduled samples; a kernel then lists the samples that pixels take and paths start from that list,
so only they get a path state. The frames must equal those of Cycles' layout (one state per
scheduled sample), also when the wavefront is much smaller than the work and the list is used up
in several steps, and when no pixel of a stretch of work takes a sample."""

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


def _scene(dense, wavefront_scale=None, acc=None, single_pass=True):
    r = cb.BatchRenderer(NUM_ENVS, [cb.CameraSpec("cam", RES, RES, fov_deg=60)], spp=4, device=DEVICE,
                         outputs=OUTPUTS, seed=7, animate_seed=acc is not None, accumulation=acc, max_bounces=3,
                         dense_paths=dense, wavefront_scale=wavefront_scale, single_pass=single_pass)
    r.add_static(P.asset("ground", P.plane((400, 400), cb.Material(base_color=(0.7, 0.7, 0.7)))), pass_id=1)
    envs = np.arange(NUM_ENVS)
    cube = P.asset("cube", P.box((0.6, 0.6, 0.6), cb.Material(base_color=(0.8, 0.3, 0.2), roughness=0.4)))
    r.spawn(cube, env_ids=envs, pass_id=2, poses=np.stack([_translate(ENV_X * e - 0.8, 0.6, 0.3) for e in envs]))
    ball = P.asset("ball", P.uv_sphere(0.35, material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3)))
    r.spawn(ball, name="ball", env_ids=envs, pass_id=3,
            poses=np.stack([_translate(ENV_X * e + 0.3, -0.5, 0.35) for e in envs]))
    r.add_distant_light(direction=(-1.0, 0.6, -0.5), intensity=4.0)
    r.set_background((0.4, 0.5, 0.7), 0.6)
    return r


def _cams():
    c2w = np.stack([cb.look_at(np.array([ENV_X * e + 2.5, -2.5, 2.2]), np.array([ENV_X * e, 0.0, 0.3]))
                    for e in range(NUM_ENVS)])
    f = (RES / 2) / np.tan(np.radians(30.0))
    K = np.tile(np.array([[f, 0, RES / 2], [0, f, RES / 2], [0, 0, 1.0]]), (NUM_ENVS, 1, 1))
    return c2w, K, np.tile([[0.01, 100.0]], (NUM_ENVS, 1))


def _render(r, spp, frames=1, move=False):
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


SPP = {
    "mixed": [2, 16, 5, 1, 9],
    "one_tile": [16, 1, 1, 1, 1],  # most stretches of the work hold no sample
    "uniform": 6,  # the unused tile still skips every sample
}


@pytest.mark.parametrize("spp", SPP.values(), ids=SPP.keys())
@pytest.mark.parametrize("scale", [None, SMALL], ids=["default_wavefront", "small_wavefront"])
def test_per_camera_spp_frames_match(spp, scale):
    ref = _render(_scene(False, scale), spp)
    _assert_same(_render(_scene(True, scale), spp), ref)


def test_two_pass_schedule_frames_match():
    """Cycles' own schedule traces sample 0, then the rest: two lists per render."""
    ref = _render(_scene(False, SMALL, single_pass=False), SPP["mixed"])
    _assert_same(_render(_scene(True, SMALL, single_pass=False), SPP["mixed"]), ref)


@pytest.mark.parametrize("scale", [None, SMALL], ids=["default_wavefront", "small_wavefront"])
def test_accumulation_frames_match(scale):
    """Static pixels take 1 of 12 scheduled samples; history sums differ in rounding order only."""
    acc = cb.TemporalAccumulation(static_spp=1, max_samples=64)
    ref = _render(_scene(False, scale, acc), 12, frames=6, move=True)
    out = _render(_scene(True, scale, cb.TemporalAccumulation(static_spp=1, max_samples=64)), 12, frames=6, move=True)
    _assert_same(out, ref, tol=1e-4)


def test_small_wavefront_matches_default():
    """The small wavefront itself (many lists, each used up in several steps) changes nothing."""
    _assert_same(_render(_scene(True, SMALL), SPP["mixed"]), _render(_scene(True, None), SPP["mixed"]))
