"""Scene BVH refit (`BatchRenderer(bvh_refit=N)`): frames rendered with the top level refitted in
place must match frames rendered with the top level built again, while objects move, hide and
teleport, and a full build must come back every N updates."""

import os

import numpy as np
import pytest
import torch

from PIL import Image

import cycles_batch as cb
from cycles_batch import primitives as P

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
RES = 64
NUM_ENVS = 6
SPACING = 8.0


def _pose(x, y, z, yaw=0.0):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = (x, y, z)
    return m


def _checker(path):
    y, x = np.mgrid[0:64, 0:64]
    img = np.where(((x // 8 + y // 8) % 2)[..., None] == 0, (230, 40, 40), (40, 40, 230)).astype(np.uint8)
    Image.fromarray(img).save(path)
    return str(path)


def _scene(bvh_refit, texture=""):
    cams = [cb.CameraSpec("cam", RES, RES, fov_deg=60)]
    r = cb.BatchRenderer(NUM_ENVS, cams, spp=8, device=DEVICE, outputs=("rgb_linear", "depth", "instance_id"),
                         seed=3, animate_seed=False, max_bounces=3, bvh_refit=bvh_refit)
    r.add_static(P.asset("ground", P.plane((200, 200), cb.Material(base_color=(0.7, 0.7, 0.7)))), pass_id=1)
    envs = np.arange(NUM_ENVS)
    kinds = [
        ("cube", P.box((0.5, 0.5, 0.5), cb.Material(base_color=(0.8, 0.3, 0.2), roughness=0.4,
                                                    base_color_texture=texture))),
        ("ball", P.uv_sphere(0.3, material=cb.Material(base_color=(0.2, 0.4, 0.9), roughness=0.3))),
        ("slab", P.box((0.9, 0.2, 0.3), cb.Material(base_color=(0.3, 0.8, 0.3), metallic=1.0, roughness=0.2))),
        ("post", P.box((0.15, 0.15, 1.0), cb.Material(base_color=(0.9, 0.8, 0.2), roughness=0.6))),
    ]
    for k, (name, mesh) in enumerate(kinds):
        r.spawn(P.asset(name, mesh), name=name, env_ids=envs, pass_id=2 + k,
                poses=np.stack([_pose(SPACING * e + 0.6 * k - 0.9, 0.4 * k - 0.6, 0.5) for e in envs]))
    r.add_distant_light(direction=(-0.6, 0.5, -0.6), intensity=4.0)
    r.set_background((0.4, 0.5, 0.7), 0.6)
    eyes = [cb.look_at(np.array([SPACING * e + 3.0, -3.0, 2.4]), np.array([SPACING * e, 0.0, 0.4])) for e in envs]
    r.set_camera_poses("cam", np.stack(eyes), convention="opencv")
    return r, [n for n, _ in kinds]


def _frame_poses(rng, frame, names):
    """Small motion every frame, a teleport across the env for one body kind now and then."""
    out = {}
    for k, name in enumerate(names):
        poses = []
        for e in range(NUM_ENVS):
            x, y = 0.6 * k - 0.9 + 0.03 * frame, 0.4 * k - 0.6 + 0.02 * frame * (1 if e % 2 else -1)
            if frame % 5 == 4 and k == frame % len(names):
                x, y = rng.uniform(-1.5, 1.5, 2)
            poses.append(_pose(SPACING * e + x, y, 0.5 + 0.02 * frame, yaw=0.1 * frame * (k + 1)))
        out[name] = np.stack(poses)
    return out


def _run(bvh_refit, frames=14, texture=""):
    r, names = _scene(bvh_refit, texture)
    rng = np.random.default_rng(5)
    imgs, refits = [], []
    for f in range(frames):
        for name, poses in _frame_poses(rng, f, names).items():
            r.set_body_poses(name, poses.astype(np.float32))
        if f == 6:  # hide env 2's ball, show it again two frames later
            r.core.set_object_visibility(int(r.body("ball").object_ids[2, 0]), False)
        if f == 8:
            r.core.set_object_visibility(int(r.body("ball").object_ids[2, 0]), True)
        out = r.render()
        imgs.append({k: v.clone() for k, v in out.items()})
        refits.append(r.core.bvh_refits)
    return imgs, refits


def test_refit_matches_rebuild():
    built, n_built = _run(0)
    refit, n_refit = _run(1000)
    assert n_built == [0] * len(n_built)
    assert n_refit == list(range(len(n_refit)))  # frame 0 builds, every later frame refits
    for f, (a, b) in enumerate(zip(built, refit)):
        # The same closest hits whatever the tree: ids and depth agree but for ties.
        same = (a["instance_id"] == b["instance_id"]).float().mean().item()
        assert same > 0.9995, f"frame {f}: {100 * (1 - same):.3f}% of the ids differ"
        da, db = (torch.nan_to_num(x["depth"], posinf=1e6) for x in (a, b))  # sky: inf
        assert ((da - db).abs() > 1e-3).float().mean().item() < 5e-4, f"frame {f}: depth differs"
        diff = (a["rgb_linear"] - b["rgb_linear"]).abs()
        assert (diff > 1e-3).float().mean().item() < 2e-3, f"frame {f}: {diff.max().item():.3f} max color difference"


def test_hidden_object_stays_hidden_under_refit():
    refit, _ = _run(1000, frames=9)
    built, _ = _run(0, frames=7)
    shown, gone = refit[5]["instance_id"][2, 0], built[6]["instance_id"][2, 0]
    ball_id = [int(i) for i in shown.unique().tolist() if i not in set(gone.unique().tolist())]
    assert len(ball_id) == 1
    # Frame 5 shows env 2's ball, frames 6 and 7 do not, frame 8 shows it again.
    counts = [int((refit[f]["instance_id"][2, 0] == ball_id[0]).sum()) for f in (5, 6, 7, 8)]
    assert counts[0] > 20 and counts[1] == 0 and counts[2] == 0 and counts[3] > 20, counts


def test_rebuild_every_limit():
    _, n = _run(4, frames=11)
    assert n == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0]


def test_static_scene_does_not_update():
    r, _ = _scene(1000)
    r.render()
    r.render()
    assert r.core.bvh_refits == 0  # nothing moved: no BVH update at all


def test_moved_scene_equals_scene_built_in_place(tmp_path):
    """Transform-only updates leave the attribute tables (the textured cube's UVs) and the mesh
    BVHs alone: after some of them the frame must equal the first frame of a renderer whose
    bodies start at the same poses."""
    tex = _checker(tmp_path / "checker.png")
    names = ["cube", "ball", "slab", "post"]
    final = None
    for frame in range(6):
        final = _frame_poses(np.random.default_rng(5), frame, names)
    moved = _run(1000, frames=6, texture=tex)[0][-1]
    r, _ = _scene(1000, tex)
    for name, poses in final.items():
        r.set_body_poses(name, poses.astype(np.float32))
    fresh = r.render()
    assert (moved["instance_id"] == fresh["instance_id"]).float().mean().item() > 0.9995
    diff = (moved["rgb_linear"] - fresh["rgb_linear"]).abs()
    assert (diff > 1e-3).float().mean().item() < 2e-3, f"{diff.max().item():.3f} max color difference"
    # The checker is there: red and blue cells on the cube.
    cube = moved["rgb_linear"][0, 0][moved["instance_id"][0, 0, ..., 0] == fresh["instance_id"][0, 0, ..., 0]]
    img = moved["rgb_linear"][0, 0]
    assert ((img[..., 0] > 2 * img[..., 2]) & (img[..., 0] > 0.15)).sum() > 30
    assert ((img[..., 2] > 2 * img[..., 0]) & (img[..., 2] > 0.15)).sum() > 30


def test_object_entering_the_tree_forces_a_build():
    """An object with a degenerate transform is not in the top level (Cycles leaves out objects
    with empty bounds). When it gets a real pose, a refit could not show it: the update must fall
    back to a build."""
    def run(bvh_refit):
        r, names = _scene(bvh_refit)
        flat = np.zeros((NUM_ENVS, 4, 4), np.float32)
        flat[:, 3, 3] = 1.0
        r.set_body_poses("post", flat)
        first = r.render()["instance_id"].clone()
        r.set_body_poses("cube", np.stack([_pose(SPACING * e - 0.8, -0.5, 0.5, yaw=0.3) for e in range(NUM_ENVS)]).astype(np.float32))
        moved, n_moved = r.render()["instance_id"].clone(), r.core.bvh_refits
        r.set_body_poses("post", np.stack([_pose(SPACING * e + 0.9, 0.6, 0.5) for e in range(NUM_ENVS)]).astype(np.float32))
        shown, n_shown = r.render()["instance_id"].clone(), r.core.bvh_refits
        return first, moved, shown, n_moved, n_shown

    post_id = 2 + 3
    built = run(0)
    refit = run(1000)
    assert not (built[0] == post_id).any() and not (refit[1] == post_id).any()
    assert refit[3] == 1  # moving the cube alone refits
    assert refit[4] == 0  # the post entering the tree builds
    assert (built[2] == post_id).sum().item() > 50
    assert (refit[2] == built[2]).float().mean().item() > 0.9995
