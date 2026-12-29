"""Render a grid of environments (table + random objects) with two cameras each and save a
contact sheet. No Isaac Lab needed.

    python examples/demo_grid.py --num-envs 16 --res 128 --spp 16 --denoise --out grid.png
"""

import argparse
import time

import numpy as np
import torch
from PIL import Image

import cycles_batch as cb
from cycles_batch import primitives as P


def build(num_envs, res, spp, denoise, device, spacing=6.0, seed=0):
    rng = np.random.default_rng(seed)
    cams = [
        cb.CameraSpec("front", res, res, fov_deg=55),
        cb.CameraSpec("top", res, res, fov_deg=70),
    ]
    r = cb.BatchRenderer(num_envs, cams, spp=spp, denoise=denoise, device=device,
                         outputs=("rgb", "depth", "instance_id"))
    side = int(np.ceil(np.sqrt(num_envs)))
    origins = np.array([[spacing * (i % side), spacing * (i // side), 0.0] for i in range(num_envs)])

    def at(p):
        m = np.tile(np.eye(4), (num_envs, 1, 1))
        m[:, :3, 3] = origins + np.asarray(p)
        return m

    floor = P.asset("floor", P.plane((side * spacing + 20, side * spacing + 20), cb.Material(base_color=(0.35, 0.33, 0.3), roughness=0.9)))
    r.add_static(floor, transform=np.eye(4) @ _translate(origins.mean(0) * [1, 1, 0]))
    table = P.asset("table", P.box((1.2, 0.8, 0.05), cb.Material(base_color=(0.55, 0.38, 0.22), roughness=0.6)))
    r.spawn(table, pass_id=1, poses=at([0, 0, 0.7]))
    legs = []
    for sx in (-0.55, 0.55):
        for sy in (-0.35, 0.35):
            legs.append(P.box((0.05, 0.05, 0.7), cb.Material(base_color=(0.3, 0.3, 0.3))))
    leg_asset = cb.Asset("legs", [cb.AssetPart(m, _translate([sx, sy, 0.35])) for m, (sx, sy) in
                                  zip(legs, [(-0.55, -0.35), (-0.55, 0.35), (0.55, -0.35), (0.55, 0.35)])])
    r.spawn(leg_asset, pass_id=1, poses=at([0, 0, 0]))

    objects = []
    shapes = [P.box((0.12, 0.12, 0.12)), P.uv_sphere(0.07), P.box((0.06, 0.2, 0.1))]
    for j in range(5):
        mats = cb.Material(base_color=tuple(rng.uniform(0.1, 0.9, 3)), roughness=float(rng.uniform(0.1, 0.8)),
                           metallic=float(rng.random() < 0.3))
        mesh = shapes[j % 3]
        mesh = cb.MeshData(mesh.positions, mesh.triangles, mesh.normals, mesh.corner_uvs, None, [mats], mesh.smooth)
        objects.append(r.spawn(P.asset(f"obj{j}", mesh), pass_id=10 + j, poses=at([0, 0, 0.8])))

    r.add_distant_light(direction=(-0.4, 0.3, -1.0), intensity=2.5, angle_deg=3)
    r.set_background((0.6, 0.7, 0.9), 0.6)

    front = np.stack([cb.look_at(o + [1.4, -1.2, 1.5], o + [0, 0, 0.75]) for o in origins])
    top = np.stack([cb.look_at(o + [0.01, 0, 2.4], o + [0, 0, 0.7], up=(0, 1, 0)) for o in origins])
    r.set_camera_poses("front", front, convention="opencv")
    r.set_camera_poses("top", top, convention="opencv")
    return r, objects, origins


def randomize(r, objects, origins, rng, device):
    n = len(origins)
    for h in objects:
        pos = origins + np.stack([rng.uniform(-0.45, 0.45, n), rng.uniform(-0.3, 0.3, n), np.full(n, 0.8)], 1)
        q = rng.normal(size=(n, 4))
        r.set_body_poses(h, torch.as_tensor(pos, device=device), torch.as_tensor(q, device=device))


def _translate(p):
    m = np.eye(4)
    m[:3, 3] = p
    return m


def contact_sheet(rgb: torch.Tensor, max_envs=16) -> Image.Image:
    rgb = rgb[:max_envs].cpu().numpy()  # (N, K, H, W, 3)
    n, k, h, w, _ = rgb.shape
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    sheet = np.zeros((rows * h, cols * k * w, 3), np.uint8)
    for i in range(n):
        y, x = (i // cols) * h, (i % cols) * k * w
        for j in range(k):
            sheet[y:y + h, x + j * w:x + (j + 1) * w] = rgb[i, j]
    return Image.fromarray(sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--out", default="grid.png")
    a = ap.parse_args()

    t = time.perf_counter()
    r, objects, origins = build(a.num_envs, a.res, a.spp, a.denoise, a.device)
    print(f"scene build {time.perf_counter() - t:.2f}s")
    rng = np.random.default_rng(1)
    for f in range(a.frames):
        randomize(r, objects, origins, rng, a.device)
        t = time.perf_counter()
        out = r.render()
        torch.cuda.synchronize() if a.device.startswith("cuda") else None
        print(f"frame {f}: {1e3 * (time.perf_counter() - t):.1f} ms  {r.timings}")
    contact_sheet(out["rgb"]).save(a.out)
    print("saved", a.out, tuple(out["rgb"].shape))


if __name__ == "__main__":
    main()
