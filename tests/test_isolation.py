"""Per-env isolation in the Cycles kernel: a camera of env i sees env i plus shared objects only.

The envs here are deliberately overlapping (env 1's wall stands right behind env 0's cube), so
anything leaking across envs shows up in env 0's camera as geometry, shadow or light.
"""

import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")

GROUND, CUBE0, WALL1 = 1, 2, 3
CAM0 = ((-2.5, 0.0, 1.5), (0.0, 0.0, 0.25))  # env 0: looks at its cube, env 1's wall behind it
CAM1 = ((4.0, 0.0, 1.5), (1.0, 0.0, 1.0))  # env 1: looks at its wall


def _translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _renderer(num_envs=2, isolate=True, outputs=("rgb_linear", "instance_id", "depth"), spp=16):
    return cb.BatchRenderer(num_envs, [cb.CameraSpec("cam", 64, 64, fov_deg=60)], spp=spp, device=DEVICE,
                            outputs=outputs, isolate_envs=isolate, seed=3, animate_seed=False)


def _add_ground(r):
    r.add_static(P.asset("ground", P.plane((20, 20), cb.Material(base_color=(0.6, 0.6, 0.6)))), pass_id=GROUND)


def _add_cube(r, env):
    a = P.asset("cube", P.box((0.5, 0.5, 0.5), cb.Material(base_color=(0.8, 0.2, 0.2))))
    r.spawn(a, env_ids=[env], pass_id=CUBE0, poses=_translate(0, 0, 0.25)[None])


def _add_wall(r, env):
    a = P.asset("wall", P.box((0.2, 3.0, 3.0), cb.Material(base_color=(0.2, 0.3, 0.8))))
    r.spawn(a, env_ids=[env], pass_id=WALL1, poses=_translate(1.0, 0, 1.5)[None])


def _set_cams(r, cams):
    m = np.stack([cb.look_at(np.array(eye), np.array(target)) for eye, target in cams])
    r.set_camera_poses("cam", m, convention="opencv")


def _overlap_scene(isolate=True, **kw):
    r = _renderer(isolate=isolate, **kw)
    _add_ground(r)
    _add_cube(r, 0)
    _add_wall(r, 1)
    # The sun shines along -x: without isolation the wall shadows env 0's cube and ground.
    r.add_distant_light(direction=(-1.0, 0.0, -0.8), intensity=3.0)
    r.set_background((0.3, 0.4, 0.6), 0.5)
    _set_cams(r, [CAM0, CAM1])
    return r


def _ids(t):
    return set(torch.unique(t).tolist())


def test_cameras_see_only_their_env():
    r = _overlap_scene()
    out = r.render()
    ids0, ids1 = _ids(out["instance_id"][0, 0]), _ids(out["instance_id"][1, 0])
    assert CUBE0 in ids0 and GROUND in ids0 and WALL1 not in ids0, ids0
    assert WALL1 in ids1 and GROUND in ids1 and CUBE0 not in ids1, ids1

    # The same scene with isolation off: env 0's camera sees env 1's wall.
    r.isolate_envs = False
    out = r.render()
    assert WALL1 in _ids(out["instance_id"][0, 0])

    # Toggling back restores isolation (objects keep their env).
    r.isolate_envs = True
    assert WALL1 not in _ids(r.render()["instance_id"][0, 0])


def test_depth_ignores_other_envs():
    out = _overlap_scene().render()
    d0 = out["depth"][0, 0, ..., 0]
    seen_cube = out["instance_id"][0, 0, ..., 0] == CUBE0
    # Behind the cube the camera sees the far ground or sky, never the wall at x = 1.
    above = torch.zeros_like(seen_cube)
    above[:20] = True
    assert torch.all(~torch.isfinite(d0[above]) | (d0[above] > 4.0)), d0[above].min()
    assert seen_cube.any()


def test_shadows_and_bounces_ignore_other_envs():
    """Env 0's image equals a render of env 0 alone: other envs cast no shadow, no reflection."""
    iso = _overlap_scene(isolate=True).render()["rgb_linear"][0, 0]
    leak = _overlap_scene(isolate=False).render()["rgb_linear"][0, 0]

    ref = _renderer(num_envs=1)
    _add_ground(ref)
    _add_cube(ref, 0)
    ref.add_distant_light(direction=(-1.0, 0.0, -0.8), intensity=3.0)
    ref.set_background((0.3, 0.4, 0.6), 0.5)
    _set_cams(ref, [CAM0])
    alone = ref.render()["rgb_linear"][0, 0]

    err_iso = float((iso - alone).abs().mean())
    err_leak = float((leak - alone).abs().mean())
    assert err_iso < 0.01 * float(alone.mean()) + 1e-4, (err_iso, err_leak)
    assert err_leak > 20 * max(err_iso, 1e-4), (err_iso, err_leak)


def test_env_lights_light_only_their_env():
    """Point and sun lights tied to env 1 do not light env 0 (NEE and light hits are filtered)."""
    def render(isolate):
        r = _renderer(isolate=isolate)
        _add_ground(r)
        _add_cube(r, 0)
        _add_wall(r, 1)
        r.add_light("sphere", (0.0, 0.0, 2.0), (0, 0, -1), power_w=500.0, size=(0.2, 0.2), env_id=1)
        r.add_distant_light(direction=(-1.0, 0.0, -0.8), intensity=3.0, env_id=1)
        r.set_background((0.0, 0.0, 0.0), 0.0)
        _set_cams(r, [CAM0, CAM1])
        return r.render()["rgb_linear"]

    iso, leak = render(True), render(False)
    assert float(iso[0, 0].max()) == 0.0, "env 0 is lit by env 1's lights"
    assert float(leak[0, 0].mean()) > 0.01
    assert float(iso[1, 0].mean()) > 0.01, "env 1 must still be lit by its own lights"


def test_shared_objects_and_lights_reach_every_env():
    r = _renderer(num_envs=3)
    _add_ground(r)  # shared
    r.add_distant_light(direction=(0.2, 0.1, -1.0), intensity=3.0)  # shared
    r.set_background((0.0, 0.0, 0.0), 0.0)
    _set_cams(r, [CAM0, CAM0, CAM1])
    out = r.render()
    for i in range(3):
        assert GROUND in _ids(out["instance_id"][i, 0])
        assert float(out["rgb_linear"][i, 0].mean()) > 0.01


def test_render_cameras_env_ids():
    """render_cameras: env_ids per camera, -1 (or None) sees every env."""
    r = _overlap_scene()
    K = np.tile(r.cameras[0].intrinsic_matrix(), (3, 1, 1))
    c2w = np.stack([cb.look_at(np.array(e), np.array(t)) for e, t in (CAM0, CAM0, CAM0)])
    near_far = np.tile([[0.01, 100.0]], (3, 1))
    r.begin_frame()
    out = r.render_cameras(c2w, K, near_far, 64, 64, ["instance_id"], env_ids=[0, 1, -1])["instance_id"]
    a, b, c = (_ids(out[i]) for i in range(3))
    assert CUBE0 in a and WALL1 not in a
    assert WALL1 in b and CUBE0 not in b
    assert CUBE0 in c and WALL1 in c
    with pytest.raises(ValueError):
        r.render_cameras(c2w, K, near_far, 64, 64, ["instance_id"], env_ids=[0, 1])
