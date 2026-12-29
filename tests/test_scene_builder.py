"""Clone-plan scene construction of the Isaac Lab renderer backend, without Isaac Lab."""

import os

import numpy as np
import pytest
import torch

pytest.importorskip("pxr")

import cycles_batch as cb  # noqa: E402
from cycles_batch.isaaclab_renderer.scene_builder import IsaacLabSceneBuilder, Route  # noqa: E402
from cycles_batch.usd import UsdAssetLoader  # noqa: E402

from usd_fixtures import make_stage  # noqa: E402

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
N = 4
SPACING = 5.0


def _build(nested_links=False):
    stage = make_stage(N, spacing=SPACING, nested_links=nested_links)
    link1 = "link0/link1" if nested_links else "link1"
    worlds = np.arange(N)
    routes = [Route(f"/World/envs/env_0/{name}", f"/World/envs/env_{{}}/{name}", worlds)
              for name in ("Table", "Cube", "Robot")]
    # Physics publishes bodies of all envs (here: grouped by asset, as PhysX views do).
    bodies = [f"/World/envs/env_{i}/Cube" for i in range(N)]
    bodies += [f"/World/envs/env_{i}/Robot/{lk}" for lk in ("link0", link1) for i in range(N)]
    positions = np.array([[SPACING * (i % 2), SPACING * (i // 2), 0.0] for i in range(N)])
    r = cb.BatchRenderer(N, [], spp=1, device=DEVICE, outputs=("instance_id", "depth"), pixel_filter_width=0)
    builder = IsaacLabSceneBuilder(r, stage, None, bodies, positions, routes=routes,
                                   env_template="/World/envs/env_{}")
    return stage, r, bodies, builder.build()


@pytest.mark.parametrize("nested_links", [False, True])
def test_body_parts_follow_physics_poses(nested_links):
    stage, r, bodies, b = _build(nested_links)
    assert b.stats["body_assets"] == 3  # cube, link0, link1: converted once, instanced N times
    assert len(b.object_ids) == 3 * N
    loader = UsdAssetLoader(stage)
    # Feed the true (USD) body poses as the physics state; every part must land exactly on the
    # world transform of the corresponding visual prim of *that* env.
    poses = torch.as_tensor(np.stack([loader.body_pose(p) for p in bodies]), dtype=torch.float32, device=r.device)
    world = (poses[b.body_index] @ b.part_transforms).cpu().numpy()
    visual = {"Cube": "visual", "link0": "visuals/geom", "link1": "visuals/geom"}
    for row, bi in enumerate(b.body_index.cpu().numpy()):
        body = bodies[bi]
        prim = f"{body}/{visual[body.rsplit('/', 1)[-1]]}"
        np.testing.assert_allclose(world[row], loader.world(stage.GetPrimAtPath(prim)), atol=1e-5)


def test_static_global_lights_and_labels():
    stage, r, bodies, b = _build()
    assert b.stats["static_assets"] == 1  # the table (Robot/Cube routes have no static geometry)
    assert b.stats["global_static"] == 1  # the ground, once
    assert b.stats["lights"] == 2  # sun + dome
    labels = set(b.instance_paths.values())
    assert {f"/World/envs/env_{i}/Table" for i in range(N)} <= labels
    assert set(bodies) <= labels
    # Render each env from above its table: the table instance of that env is what it sees.
    loader = UsdAssetLoader(stage)
    c2w = []
    for i in range(N):
        top = loader.world(stage.GetPrimAtPath(f"/World/envs/env_{i}/Table/top"))[:3, 3]
        c2w.append(cb.look_at(top + [0.01, 0, 1.0], top, up=(0, 1, 0)))
    K = np.tile(cb.CameraSpec("c", 32, 32, fov_deg=30).intrinsic_matrix(), (N, 1, 1))
    r.begin_frame()
    out = r.render_cameras(np.stack(c2w), K, np.tile([[0.01, 100.0]], (N, 1)), 32, 32, ["instance_id"])
    ids = out["instance_id"][..., 0].cpu().numpy()
    for i in range(N):
        center = int(ids[i, 16, 16])
        assert b.instance_paths.get(center) == f"/World/envs/env_{i}/Table", (i, b.instance_paths.get(center))


def test_instances_record_their_env():
    """Every instance carries its env: a camera of env i hovering over env j's table sees the
    shared ground through it, and the table only when it renders env j."""
    stage, r, bodies, b = _build()
    loader = UsdAssetLoader(stage)
    # Put the physics bodies where USD has them (they start at identity until the first update).
    poses = torch.as_tensor(np.stack([loader.body_pose(p) for p in bodies]), dtype=torch.float32, device=r.device)
    world = (poses[b.body_index] @ b.part_transforms)[:, :3].contiguous().cpu().numpy()
    r.core.set_object_transforms(b.object_ids, world)
    c2w, own, other = [], [], []
    for i in range(N):
        j = (i + 1) % N
        top = loader.world(stage.GetPrimAtPath(f"/World/envs/env_{j}/Table/top"))[:3, 3]
        c2w.append(cb.look_at(top + [0.01, 0, 1.0], top, up=(0, 1, 0)))
        own.append(i)
        other.append(j)
    K = np.tile(cb.CameraSpec("c", 32, 32, fov_deg=30).intrinsic_matrix(), (N, 1, 1))
    near_far = np.tile([[0.01, 100.0]], (N, 1))
    r.begin_frame()
    seen_from_own = r.render_cameras(np.stack(c2w), K, near_far, 32, 32, ["instance_id"], env_ids=own)
    seen_from_other = r.render_cameras(np.stack(c2w), K, near_far, 32, 32, ["instance_id"], env_ids=other)
    for i in range(N):
        j = (i + 1) % N
        a = b.instance_paths.get(int(seen_from_own["instance_id"][i, 16, 16, 0]))
        c = b.instance_paths.get(int(seen_from_other["instance_id"][i, 16, 16, 0]))
        assert a == "/World/ground", (i, a)
        assert c == f"/World/envs/env_{j}/Table", (i, c)
