"""IsaacLabBridge against a duck-typed InteractiveScene on a synthetic USD stage."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("pxr")

import cycles_batch as cb  # noqa: E402
from cycles_batch.isaac import CyclesTiledCamera, IsaacLabBridge, advance  # noqa: E402
from cycles_batch.usd import UsdAssetLoader  # noqa: E402

from usd_fixtures import make_stage  # noqa: E402

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")


def _quat_from_matrix(r):
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return np.array([w, x, y, z])


def make_scene(n=4, nested_links=False):
    stage = make_stage(n, nested_links=nested_links)
    link1 = "link0/link1" if nested_links else "link1"
    loader = UsdAssetLoader(stage)

    def poses(path_fmt):
        ms = [loader.body_pose(path_fmt.format(i)) for i in range(n)]
        pos = torch.tensor(np.stack([m[:3, 3] for m in ms]), dtype=torch.float32)
        quat = torch.tensor(np.stack([_quat_from_matrix(m[:3, :3]) for m in ms]), dtype=torch.float32)
        return pos, quat

    cpos, cquat = poses("/World/envs/env_{}/Cube")
    cube = SimpleNamespace(cfg=SimpleNamespace(prim_path="{ENV_REGEX_NS}/Cube"),
                           data=SimpleNamespace(root_pos_w=cpos, root_quat_w=cquat))
    l0 = poses("/World/envs/env_{}/Robot/link0")
    l1 = poses("/World/envs/env_{}/Robot/" + link1)
    robot = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"), body_names=["link0", "link1"],
                            data=SimpleNamespace(body_pos_w=torch.stack([l0[0], l1[0]], 1),
                                                 body_quat_w=torch.stack([l0[1], l1[1]], 1)))
    origins = torch.tensor([[5.0 * (i % 2), 5.0 * (i // 2), 0] for i in range(n)])
    return SimpleNamespace(stage=stage, num_envs=n, env_origins=origins,
                           rigid_objects={"cube": cube}, articulations={"robot": robot})


def test_bridge_builds_and_renders():
    scene = make_scene(4)
    cams = [
        cb.CameraSpec("wrist", 48, 48, fov_deg=None, prim_path="{ENV_REGEX_NS}/Robot/link1/wrist_cam", convention="usd"),
        cb.CameraSpec("over", 48, 48, fov_deg=60),
    ]
    bridge = IsaacLabBridge(scene, cams, spp=2, device=DEVICE, outputs=("rgb", "instance_id", "depth"))
    names = sorted(bridge.renderer._bodies)
    assert {"cube", "robot/link0", "robot/link1", "static:Table"} <= set(names)
    # Wrist camera intrinsics come from the USD camera.
    k = bridge.renderer._camera_index("wrist")
    assert bridge.renderer._K[0, k, 0, 0] == pytest.approx(48 * 18.0 / 20.955)
    # Over-the-table camera, set directly.
    over = np.stack([cb.look_at(o.numpy() + [1.0, -1.0, 1.6], o.numpy() + [0, 0, 0.5]) for o in scene.env_origins])
    bridge.renderer.set_camera_poses("over", over, convention="opencv")
    out = bridge.render()
    ids = out["instance_id"][:, 1].cpu().numpy()
    for i in range(4):
        assert 1 in np.unique(ids[i]), f"env {i}: cube (pass id 1) not visible"
    # Wrist cam is 0.6 above link1 looking down -Z (USD camera): it sees something below.
    assert np.isfinite(out["depth"][:, 0].cpu().numpy()).any()


def test_wrist_camera_follows_link():
    scene = make_scene(2)
    cams = [cb.CameraSpec("wrist", 32, 32, fov_deg=70, prim_path="{ENV_REGEX_NS}/Robot/link1/wrist_cam", convention="usd")]
    bridge = IsaacLabBridge(scene, cams, spp=1, device=DEVICE, outputs=("depth",), pixel_filter_width=0)
    d0 = bridge.render()["depth"].cpu().numpy()
    # Raise link1 of env 1 by 0.5 m: its wrist camera is 0.5 m further from what it sees.
    scene.articulations["robot"].data.body_pos_w[1, 1, 2] += 0.5
    d1 = bridge.render()["depth"].cpu().numpy()
    np.testing.assert_allclose(d1[0], d0[0])
    # The camera looks straight down and moves back along its view axis: pixels on static
    # surfaces get exactly 0.5 deeper; pixels on link1 itself (moving with the camera) do not.
    on_link1 = np.isclose(d0[1], d1[1], atol=1e-4)
    static = ~on_link1 & np.isfinite(d0[1])
    assert on_link1.any() and static.sum() > 50
    # (Pixels near depth discontinuities may switch surfaces, so test the bulk.)
    delta = d1[1][static] - d0[1][static]
    assert np.median(delta) == pytest.approx(0.5, abs=1e-3)
    assert np.mean(np.abs(delta - 0.5) < 1e-3) > 0.6


def test_tiled_camera_sensor_shapes():
    scene = make_scene(3)
    cams = [cb.CameraSpec("wrist", 40, 30, fov_deg=60, prim_path="{ENV_REGEX_NS}/Robot/link1/wrist_cam", convention="usd")]
    bridge = IsaacLabBridge(scene, cams, spp=1, device=DEVICE, outputs=("rgb", "depth"))
    sensor = CyclesTiledCamera(bridge, "wrist", data_types=("rgb", "distance_to_image_plane"))
    advance(bridge)
    sensor.update(0.01)
    assert sensor.data.output["rgb"].shape == (3, 30, 40, 3)
    assert sensor.data.output["distance_to_image_plane"].shape == (3, 30, 40, 1)
    assert sensor.data.intrinsic_matrices.shape == (3, 3, 3)


class _Proxy:
    """Mimics Isaac Lab 3.x ProxyArray: data behind a zero-copy `.torch` view."""

    def __init__(self, t):
        self.torch = t


def _as_isaaclab3(scene):
    """Same scene, Isaac Lab 3.x conventions: ProxyArray data, quaternions (x, y, z, w)."""
    cube, robot = scene.rigid_objects["cube"], scene.articulations["robot"]
    cube.data = SimpleNamespace(root_pos_w=_Proxy(cube.data.root_pos_w),
                                root_quat_w=_Proxy(cube.data.root_quat_w[:, [1, 2, 3, 0]]))
    robot.data = SimpleNamespace(body_pos_w=_Proxy(robot.data.body_pos_w),
                                 body_quat_w=_Proxy(robot.data.body_quat_w[..., [1, 2, 3, 0]]))
    return scene


def test_isaaclab3_proxyarray_xyzw_matches_2x():
    cams = [cb.CameraSpec("wrist", 32, 32, fov_deg=70, prim_path="{ENV_REGEX_NS}/Robot/link1/wrist_cam", convention="usd")]
    kw = dict(spp=1, device=DEVICE, outputs=("depth", "instance_id"), pixel_filter_width=0)

    def rotated(scene):
        # Tilt link1 of env 1 by 30 degrees about x so a wrong quaternion order would show.
        c, s = np.cos(np.pi / 12), np.sin(np.pi / 12)
        scene.articulations["robot"].data.body_quat_w[1, 1] = torch.tensor([c, s, 0.0, 0.0])
        return scene

    old = IsaacLabBridge(rotated(make_scene(2)), cams, **kw).render()
    new_bridge = IsaacLabBridge(_as_isaaclab3(rotated(make_scene(2))), cams, **kw)
    assert new_bridge._tracked and all(tb.source is not None for tb in new_bridge._tracked)
    new = new_bridge.render()
    np.testing.assert_array_equal(old["instance_id"].cpu(), new["instance_id"].cpu())
    np.testing.assert_allclose(old["depth"].cpu(), new["depth"].cpu(), rtol=1e-5)


def test_nested_links_each_get_their_own_geometry():
    """Isaac Lab 3.x flat assets nest link prims; every link must keep its own visuals."""
    flat = IsaacLabBridge(make_scene(2), [cb.CameraSpec("over", 32, 32, fov_deg=60)], spp=1, device=DEVICE,
                          outputs=("instance_id",), include_static=False)
    nested = IsaacLabBridge(make_scene(2, nested_links=True), [cb.CameraSpec("over", 32, 32, fov_deg=60)], spp=1,
                            device=DEVICE, outputs=("instance_id",), include_static=False)
    for b in (flat, nested):
        parts = {name: len(h.part_transforms) for name, h in b.renderer._bodies.items()}
        assert parts == {"cube": 1, "robot/link0": 1, "robot/link1": 1}, parts
    for name in ("robot/link0", "robot/link1"):
        np.testing.assert_allclose(flat.renderer._bodies[name].part_transforms.cpu(),
                                   nested.renderer._bodies[name].part_transforms.cpu(), atol=1e-6)
