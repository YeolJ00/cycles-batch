"""High-resolution Cycles vs Isaac RTX comparison on NVIDIA SimReady assets.

A static kitchen-island scene of SimReady props (OmniPBR materials with albedo / normal / ORM
textures) under a dome, a sun and a sphere light, seen by a few cameras. Each camera prim is
rendered by Isaac RTX (its Isaac Lab defaults; RTX gets ``--frames`` frames to converge) and by
Cycles through the native renderer backend (``tonemap="auto"``: RTX's exposure, light units and
ACES + sRGB). Writes per camera ``<name>_cycles.png``, ``<name>_rtx.png``, a signed difference
image and ``compare.npz`` / ``metrics.json``.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python CUDA_VISIBLE_DEVICES=$(scripts/free_gpu.sh) \\
        python examples/simready_rtx_compare.py --simready <dir with nvidia__simready-assets/<asset>/simready_usd>
"""

import argparse
import glob
import json
import math
import os

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--simready", required=True, help="directory holding SimReady asset folders (<asset>/simready_usd)")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=800)
parser.add_argument("--spp", type=int, default=512)
parser.add_argument("--frames", type=int, default=60, help="frames RTX accumulates before the images are taken")
parser.add_argument("--out", default="simready_compare_out")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import instantiate  # noqa: E402

from cycles_batch.isaaclab_renderer import CyclesRendererCfg  # noqa: E402

TOP = 0.9  # kitchen island top [m]
# (asset, x, y, yaw deg, what it rests on: None = island top, or (asset name, extra z))
PROPS = [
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
CAMERAS = {  # name: (eye, target)
    "wide": ((1.45, -1.25, 1.65), (0.0, 0.0, 0.93)),
    "close": ((0.62, -0.30, 1.12), (0.0, -0.02, 0.93)),
    "top": ((0.45, 0.05, 1.95), (0.0, 0.0, TOP)),
}


def look_at_xyzw(eye, target):
    """ROS-convention (x right, y down, z forward) camera orientation, quaternion (x, y, z, w)."""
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
    """Rotation about +Z, (x, y, z, w) as Isaac Lab 3.x configs take it."""
    a = math.radians(deg) / 2
    return (0.0, 0.0, math.sin(a), math.cos(a))


def signed_diff(c, r):
    d = c.astype(np.float64).mean(-1) - r.astype(np.float64).mean(-1)  # + = Cycles brighter
    k = 255.0 / 40.0
    out = np.zeros(d.shape + (3,))
    out[..., 0] = np.clip(d, 0, None) * k
    out[..., 1] = np.clip(d, 0, None) * k * 0.45 + np.clip(-d, 0, None) * k * 0.55
    out[..., 2] = np.clip(-d, 0, None) * k
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    os.makedirs(args.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(device=args.device)
    with launch_simulation(sim_cfg, args):
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        from PIL import Image

        sim = SimulationContext(sim_cfg)
        cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.0)
        cfg.ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
        cfg.dome = AssetBaseCfg(prim_path="/World/DomeLight",
                                spawn=sim_utils.DomeLightCfg(intensity=400.0, color=(0.9, 0.95, 1.0)))
        cfg.sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=1600.0, angle=1.0),
                               init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3160, 0.1309, 0.3596, 0.8682)))  # 40 deg about X, then 45 about Z
        cfg.lamp = AssetBaseCfg(prim_path="/World/Lamp",
                                spawn=sim_utils.SphereLightCfg(intensity=2.0e4, radius=0.08, color=(1.0, 0.85, 0.7)),
                                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.7, 0.6, 1.7)))
        island = asset_usd("fixture_island_a01")
        cfg.island = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Island", spawn=sim_utils.UsdFileCfg(usd_path=island))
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
        cyc = CyclesRendererCfg(spp=args.spp, denoise=True, denoise_quality="high", max_bounces=8)
        for name, (eye, target) in CAMERAS.items():
            spawn = sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0))
            off = CameraCfg.OffsetCfg(pos=eye, rot=look_at_xyzw(eye, target), convention="ros")
            types = ["rgb", "distance_to_image_plane"]
            setattr(cfg, f"{name}_cycles", CameraCfg(prim_path=f"{{ENV_REGEX_NS}}/Cam_{name}", spawn=spawn, offset=off,
                                                     width=args.width, height=args.height, data_types=types,
                                                     renderer_cfg=cyc))
            setattr(cfg, f"{name}_rtx", CameraCfg(prim_path=f"{{ENV_REGEX_NS}}/Cam_{name}", spawn=None, width=args.width,
                                                  height=args.height, data_types=types, renderer_cfg=IsaacRtxRendererCfg()))
        scene = instantiate(cfg)
        sim.reset()
        dt = sim.get_physics_dt()
        for _ in range(args.frames):  # lazy sensors: RTX accumulates every frame, Cycles renders once at the end
            sim.step()
            scene.update(dt)
        metrics, arrays = {}, {}
        for name in CAMERAS:
            c = scene[f"{name}_cycles"].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
            r = scene[f"{name}_rtx"].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
            dc = scene[f"{name}_cycles"].data.output["distance_to_image_plane"].torch[0, ..., 0].cpu().numpy()
            dr = scene[f"{name}_rtx"].data.output["distance_to_image_plane"].torch[0, ..., 0].cpu().numpy()
            Image.fromarray(c).save(os.path.join(args.out, f"{name}_cycles.png"))
            Image.fromarray(r).save(os.path.join(args.out, f"{name}_rtx.png"))
            Image.fromarray(signed_diff(c, r)).save(os.path.join(args.out, f"{name}_diff.png"))
            arrays.update({f"{name}_cycles": c, f"{name}_rtx": r, f"{name}_depth_cycles": dc, f"{name}_depth_rtx": dr})
            d = c.astype(np.float64) - r.astype(np.float64)
            ok = np.isfinite(dc) & np.isfinite(dr) & (dr > 0)
            metrics[name] = {"psnr": float(10 * np.log10(255.0 ** 2 / (d ** 2).mean())), "mae": float(np.abs(d).mean()),
                             "mean_cycles": float(c.mean()), "mean_rtx": float(r.mean()),
                             "depth_median_abs_mm": float(1e3 * np.median(np.abs(dc - dr)[ok]))}
            print(f"[compare] {name}: PSNR {metrics[name]['psnr']:.2f} dB, mean abs error {metrics[name]['mae']:.2f}/255, "
                  f"mean cycles {metrics[name]['mean_cycles']:.1f} rtx {metrics[name]['mean_rtx']:.1f}, "
                  f"depth median |dz| {metrics[name]['depth_median_abs_mm']:.2f} mm", flush=True)
        renderer = scene["wide_cycles"]._renderer
        metrics["cycles_scene"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in renderer._binding.stats.items()}
        metrics["cycles_timings_ms"] = renderer.timings
        print(f"[compare] Cycles scene {metrics['cycles_scene']}; last frame {renderer.timings}", flush=True)
        np.savez_compressed(os.path.join(args.out, "compare.npz"), **arrays)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=1, default=str)
        print(f"[compare] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
