"""Engine options of BatchRenderer (single_pass, tuned_bvh, wavefront_scale, bvh_refit, merge_parts,
dense_paths, ray_refill with its trees env_roots and wide_bvh, and the shading options of
tests/test_shading_options.py) change how a frame is traced, not the frame: every option on its
own, and all together, must reproduce the stock Cycles configuration."""

import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P
from cycles_batch.renderer import Asset, AssetPart

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
RES = 64
NUM_ENVS = 4
STOCK = dict(bvh_refit=0, compact_states=False, dense_paths=False, env_roots=False, light_tree_auto=False,
             merge_parts=False, ray_refill=False, shadow_alloc=False, single_pass=False, tuned_bvh=False,
             wavefront_scale=1.0, wide_bvh=0)


def _tf(x, y, z, yaw=0.0):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = (x, y, z)
    return m


def _frames(**options):
    r = cb.BatchRenderer(NUM_ENVS, [cb.CameraSpec("cam", RES, RES, fov_deg=55)], spp=6, device=DEVICE,
                         outputs=("rgb_linear", "depth", "instance_id"), seed=5, animate_seed=False,
                         max_bounces=3, **{**STOCK, **options})
    r.add_static(P.asset("ground", P.plane((100, 100), cb.Material(base_color=(0.6, 0.6, 0.6)))), pass_id=1)
    # A dense mesh (leaf size and spatial splits matter) and a two-part body (merge_parts).
    ball = P.uv_sphere(0.35, segments=96, rings=48, material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3))
    red = cb.Material(base_color=(0.8, 0.2, 0.2), roughness=0.5)
    gold = cb.Material(base_color=(0.9, 0.7, 0.2), metallic=1.0, roughness=0.25)
    tool = Asset("tool", [AssetPart(P.box((0.6, 0.15, 0.15), red), _tf(0.0, 0.0, 0.0)),
                          AssetPart(P.box((0.15, 0.15, 0.5), gold), _tf(0.3, 0.0, 0.25, yaw=0.3))])
    r.spawn(P.asset("ball", ball), name="ball", pass_id=2)
    r.spawn(tool, name="tool", pass_id=3)
    r.add_distant_light(direction=(-0.5, 0.4, -0.7), intensity=4.0)
    r.set_background((0.4, 0.5, 0.7), 0.6)
    spacing = 6.0
    eyes = [cb.look_at(np.array([spacing * e + 2.4, -2.4, 1.8]), np.array([spacing * e, 0.0, 0.35]))
            for e in range(NUM_ENVS)]
    r.set_camera_poses("cam", np.stack(eyes), convention="opencv")
    out = []
    for frame in range(4):  # transform-only updates after the first frame
        r.set_body_poses("ball", np.stack([_tf(spacing * e - 0.4, 0.2 + 0.05 * frame, 0.35)
                                           for e in range(NUM_ENVS)]).astype(np.float32))
        r.set_body_poses("tool", np.stack([_tf(spacing * e + 0.5, -0.3, 0.2 + 0.03 * frame, yaw=0.2 * frame + e)
                                           for e in range(NUM_ENVS)]).astype(np.float32))
        out.append({k: v.clone() for k, v in r.render().items()})
    return out, r


@pytest.fixture(scope="module")
def stock():
    return _frames()[0]


def _assert_same(frames, ref, exact_geometry=True):
    for a, b in zip(frames, ref):
        same_id = (a["instance_id"] == b["instance_id"]).float().mean().item()
        depth_a, depth_b = (torch.nan_to_num(x["depth"], posinf=1e6) for x in (a, b))
        diff = (a["rgb_linear"] - b["rgb_linear"]).abs()
        if exact_geometry:
            assert same_id == 1.0
            assert (depth_a - depth_b).abs().max().item() < 1e-4
            assert diff.max().item() < 2e-5, f"max color difference {diff.max().item():.2e}"
        else:  # vertices baked into another frame: a few silhouette pixels may flip
            assert same_id > 0.999
            assert ((depth_a - depth_b).abs() < 1e-3).float().mean().item() > 0.999
            assert (diff.amax(-1) > 0.02).float().mean().item() < 0.01


@pytest.mark.parametrize("options", [
    dict(single_pass=True),
    dict(tuned_bvh=True),
    dict(wavefront_scale=3.0),
    dict(bvh_refit=32),
    dict(dense_paths=True),
    dict(ray_refill=True),
    dict(ray_refill=True, env_roots=True),  # the trees of the refill kernels: nothing without them
    dict(ray_refill=True, wide_bvh=1),
    dict(ray_refill=True, wide_bvh=3, bvh_refit=32),
    dict(compact_states=True),
    dict(light_tree_auto=True),
    dict(shadow_alloc=True),
], ids=lambda o: "+".join(o))
def test_option_keeps_the_frames(stock, options):
    frames, r = _frames(**options)
    _assert_same(frames, stock)
    if "bvh_refit" in options and DEVICE != "cpu":
        assert r.core.bvh_refits == 3
    if r.core.ray_refill:
        assert r.core.env_roots == options.get("env_roots", False)
        assert r.core.wide_bvh == options.get("wide_bvh", 0)


def test_merge_parts_keeps_the_frames(stock):
    frames, r = _frames(merge_parts=True)
    assert r._bodies["tool"].object_ids.shape == (NUM_ENVS, 1)
    _assert_same(frames, stock, exact_geometry=False)


def test_defaults_keep_the_frames(stock):
    r = cb.BatchRenderer(1, [], device=DEVICE)
    # wide_bvh is the one option that is off unless asked for (0): see README "Engine work".
    assert (r.bvh_refit, r.dense_paths, r.env_roots, r.merge_parts, r.ray_refill, r.single_pass, r.tuned_bvh,
            r.wide_bvh) == (32, True, True, True, True, True, True, 0) or any(
        os.environ.get(k) for k in ("CYCLES_BATCH_BVH_REFIT", "CYCLES_BATCH_DENSE_PATHS", "CYCLES_BATCH_ENV_ROOTS",
                                    "CYCLES_BATCH_MERGE_PARTS", "CYCLES_BATCH_RAY_REFILL", "CYCLES_BATCH_SINGLE_PASS",
                                    "CYCLES_BATCH_TUNED_BVH", "CYCLES_BATCH_WIDE_BVH"))
    frames, _ = _frames(bvh_refit=32, compact_states=True, dense_paths=True, env_roots=True, light_tree_auto=True,
                        merge_parts=True, ray_refill=True, shadow_alloc=True, single_pass=True, tuned_bvh=True,
                        wavefront_scale=4.0)
    _assert_same(frames, stock, exact_geometry=False)
