"""Speed of Cycles vs Isaac RTX on a realistic SimReady scene cloned into N envs (benchmark).

Per env: the kitchen island and 10 SimReady props of examples/simready_rtx_compare.py (OmniPBR
materials with albedo / normal / ORM textures). Shared lights: dome + sun (the compare script's
sphere lamp sits at env 0 only, so it is left out). The props carry rigid bodies, so they are
dynamic and settle on the island in the first steps (PhysX warns that their triangle-mesh
colliders fall back to convex hulls). Two cameras per env (wide, close) at --res,
rgb only. Each step times sim.step() and scene.update(); scene.update renders every camera
(lazy_sensor_update=False). Prints a [timing] line like examples/isaaclab_native_renderer.py and
saves a contact sheet of envs 0-7 (rows: wide, close).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python CUDA_VISIBLE_DEVICES=<gpu> python benchmarks/bench_simready.py \
        --simready <dir> --num_envs 64 --renderer {cycles,rtx} [--spp 4 --denoise] --out <dir>
"""

import argparse
import glob
import math
import os
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--simready", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--env_spacing", type=float, default=5.0)
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--renderer", choices=("cycles", "rtx"), default="cycles")
parser.add_argument("--spp", type=int, default=16)
parser.add_argument("--denoise", action="store_true")
parser.add_argument("--max_bounces", type=int, default=4)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--warmup", type=int, default=10)
parser.add_argument("--out", default="simready_bench_out")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.renderer == "rtx"

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import instantiate  # noqa: E402

from cycles_batch.isaaclab_renderer import CyclesRendererCfg  # noqa: E402

TOP = 0.9
PROPS = [  # same layout as examples/simready_rtx_compare.py
    ("appliance_toaster_a01", 0.06, -0.40, 0.0, None),
    ("dishware_plate_a01", -0.10, -0.02, 0.0, None),
    ("food_prepared_croissant_a01", -0.10, -0.02, 30.0, ("dishware_plate_a01", -0.014)),
    ("dishware_mug_coffee_a01", 0.17, 0.10, 200.0, None),
    ("dishware_utah_teapot_a01", 0.10, 0.36, 150.0, None),
    ("cookware_pan_copper_b02", -0.17, 0.38, 20.0, None),
    ("dishware_bowl_a01", -0.15, -0.30, 0.0, None),
    ("food_produce_apple_b01", -0.15, -0.30, 0.0, ("dishware_bowl_a01", -0.046)),
    ("food_banana_a01", 0.19, -0.13, 70.0, None),
    ("food_beverage_can_b01", 0.22, 0.52, 0.0, None),
]
CAMERAS = {"wide": ((1.45, -1.25, 1.65), (0.0, 0.0, 0.93)), "close": ((0.62, -0.30, 1.12), (0.0, -0.02, 0.93))}


def look_at_xyzw(eye, target):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(fwd, right), fwd], axis=1)
    w = math.sqrt(max(0.0, 1 + np.trace(r))) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return (x, y, z, w)


def asset_usd(name):
    paths = sorted(glob.glob(os.path.join(args.simready, name, "simready_usd", "sm_*.usd*")))
    if not paths:
        raise FileNotFoundError(f"SimReady asset {name} not found under {args.simready}")
    return paths[0]


def asset_bounds(path):
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(path)
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        st.GetDefaultPrim()).ComputeAlignedRange()
    return np.array(rng.GetMin()), np.array(rng.GetMax())


def yaw_quat_xyzw(deg):
    a = math.radians(deg) / 2
    return (0.0, 0.0, math.sin(a), math.cos(a))


def contact_sheet(rows, n=8):
    imgs = [r[:n, ..., :3].cpu().numpy() for r in rows]
    _, h, w, _ = imgs[0].shape
    sheet = np.zeros((len(imgs) * h, min(n, len(imgs[0])) * w, 3), np.uint8)
    for j, a in enumerate(imgs):
        for i in range(min(n, len(a))):
            sheet[j * h:(j + 1) * h, i * w:(i + 1) * w] = a[i]
    return sheet


def main():
    os.makedirs(args.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(device=args.device)
    with launch_simulation(sim_cfg, args):
        from PIL import Image

        if args.renderer == "rtx":
            from isaaclab_physx.renderers import IsaacRtxRendererCfg

            renderer_cfg, quality = IsaacRtxRendererCfg(), "Isaac RTX defaults"
        else:
            renderer_cfg = CyclesRendererCfg(spp=args.spp, denoise=args.denoise, max_bounces=args.max_bounces)
            quality = f"{args.spp} spp" + (" + OIDN" if args.denoise else "") + f", {args.max_bounces} bounces"
        sim = SimulationContext(sim_cfg)
        cfg = InteractiveSceneCfg(num_envs=args.num_envs, env_spacing=args.env_spacing, lazy_sensor_update=False)
        cfg.ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
        cfg.dome = AssetBaseCfg(prim_path="/World/DomeLight",
                                spawn=sim_utils.DomeLightCfg(intensity=400.0, color=(0.9, 0.95, 1.0)))
        cfg.sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=1600.0, angle=1.0),
                               init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3160, 0.1309, 0.3596, 0.8682)))
        cfg.island = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Island",
                                  spawn=sim_utils.UsdFileCfg(usd_path=asset_usd("fixture_island_a01")))
        tops = {}
        for i, (name, x, y, yaw, on) in enumerate(PROPS):
            path = asset_usd(name)
            lo, hi = asset_bounds(path)
            base = TOP if on is None else tops[on[0]] + on[1]
            pos = (x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, base - lo[2])
            tops[name] = base + (hi[2] - lo[2])
            setattr(cfg, f"prop{i}", AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/Prop{i}", spawn=sim_utils.UsdFileCfg(usd_path=path),
                                                  init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=yaw_quat_xyzw(yaw))))
        h_ap = 2 * 18.0 * math.tan(math.radians(60.0) / 2)
        for name, (eye, target) in CAMERAS.items():
            spawn = sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0))
            off = CameraCfg.OffsetCfg(pos=eye, rot=look_at_xyzw(eye, target), convention="ros")
            setattr(cfg, name, CameraCfg(prim_path=f"{{ENV_REGEX_NS}}/Cam_{name}", spawn=spawn, offset=off,
                                         width=args.res, height=args.res, data_types=["rgb"], renderer_cfg=renderer_cfg))
        t0 = time.perf_counter()
        scene = instantiate(cfg)
        sim.reset()
        print(f"[bench] scene built in {time.perf_counter() - t0:.1f} s", flush=True)
        dt = sim.get_physics_dt()
        t_phys, t_cam = [], []
        for _ in range(args.steps):
            torch.cuda.synchronize(); t = time.perf_counter()
            sim.step()
            torch.cuda.synchronize(); t_phys.append(time.perf_counter() - t)
            t = time.perf_counter()
            scene.update(dt)
            torch.cuda.synchronize(); t_cam.append(time.perf_counter() - t)
        rows = [scene[name].data.output["rgb"].torch for name in CAMERAS]
        Image.fromarray(contact_sheet(rows)).save(os.path.join(args.out, f"{args.renderer}_sheet.png"))
        np.savez_compressed(os.path.join(args.out, "frames.npz"), **{n: r[:8, ..., :3].cpu().numpy() for n, r in zip(CAMERAS, rows)})
        w = min(args.warmup, args.steps - 1)
        phys, cam = 1e3 * np.median(t_phys[w:]), 1e3 * np.median(t_cam[w:])
        total = 1e3 * np.median(np.add(t_phys, t_cam)[w:])
        free, cap = torch.cuda.mem_get_info()
        ncam = len(CAMERAS) * args.num_envs
        print(f"[timing] renderer={args.renderer} scene=simready envs={args.num_envs} res={args.res} outputs=rgb "
              f"quality={quality} | step total {total:.1f} ms (physics {phys:.1f}, scene.update {cam:.1f}) | "
              f"{ncam / total * 1e3:.0f} camera images/s | GPU memory used {(cap - free) / 2**30:.1f} GiB "
              f"| median over steps {w}..{args.steps - 1}", flush=True)
        if args.renderer == "cycles":
            r = scene["wide"]._renderer
            print(f"[bench] Cycles scene {r._binding.stats}; last frame {r.timings}", flush=True)
        print(f"[bench] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
