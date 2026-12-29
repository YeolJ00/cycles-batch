"""Quality-matched Cycles vs Isaac RTX on SimReady assets with a moving Franka (benchmark).

Isaac RTX (RealTimePathTracing, Isaac Lab's camera defaults) traces about one sample per pixel per
frame and reuses earlier frames (temporal accumulation, DLSS), so its error depends on motion.
Cycles renders every frame from scratch (spp samples, optional OIDN). Each renderer is scored
against its own converged image of the same pose:

- Cycles: the mean of two independent --ref_spp renders with otherwise identical settings.
- RTX: the pose held still for --hold frames; the mean of the last 8 held frames.

Scene per env: the kitchen island and 10 SimReady props of bench_simready.py, dome + sun, and a
Franka on a pedestal at the island's +x edge that sweeps its hand over the counter. Joint
positions are a pure function of time (per-env time offset). In quality mode every frame writes
them as the joint state and the PD target, with gravity off on the arm and kinematic props, then
steps physics (RTX reads poses from Fabric, which only a physics step updates), so the arm lands on
exactly the commanded pose and every run and every reference sees identical poses. Cameras: `front` (fixed, sees arm and counter) and `wrist` (on panda_hand, Isaac Lab's
Franka stack-task mount), rgb.

--mode quality: a moving run of --frames frames at --rate frames per second of motion. At each
  capture frame the outputs are saved. Cycles also renders every --sweep setting
  (spp with and without OIDN) and the references at those frames, and a motion mask (pixels whose
  depth changed in the last 8 frames); RTX holds each capture pose after the run. One npz per
  capture frame in --out; benchmarks/quality_matched_report.py scores them.
  Temporal accumulation settings (--acc) render every frame of the run, each with its own
  history and seeds, and are saved at the capture frames like the sweep settings.
--mode speed: an RL-style loop (PD targets follow the same trajectory, physics steps, props are
  dynamic) timed like bench_simready.py; Cycles times every --settings entry in one process.
--mode trees: Cycles only. The capture poses, each rendered with every tree of the ray refill
  kernels (engine options env_roots and wide_bvh) at the first --settings entry, with the same
  seed: trees.npz in --out has the images, which must be the same. The plain BVH2 is rendered
  twice, as the measure of what two renders of one configuration differ by.

Cycles settings: <spp>[d][a][m<max_samples>][f<fade_samples>][s<static_spp>][p<predict_dilate_px>]
[g<motion_window>][i<1|2>][w<wrist spp>][e<rendered guard px>], e.g. 8d (8 spp + OIDN), 8da (+ temporal accumulation,
cycles_batch.TemporalAccumulation defaults unless m/f/s/p/g/i are given; i1: indirect touches cap
history at fade_samples like soft ones, i2: they drop it), 8daw2 (+ the wrist camera at 2 spp; spp is per camera, one launch), 8de16 (OIDN guard band rendered, not mirrored: all runs before 2026-12-23 09:10 UTC).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python CUDA_VISIBLE_DEVICES=<gpu> python benchmarks/quality_matched.py \
        --simready <dir> --renderer {cycles,rtx} --mode quality --out <dir>
"""

import argparse
import glob
import json
import math
import os
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--simready", required=True)
parser.add_argument("--mode", choices=("quality", "speed", "trees"), default="quality")
parser.add_argument("--renderer", choices=("cycles", "rtx"), default="cycles")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--env_spacing", type=float, default=5.0)
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--rate", type=float, default=50.0, help="camera frames per second of robot motion")
parser.add_argument("--motion_scale", type=float, default=1.0, help="trajectory speed-up")
parser.add_argument("--frames", type=int, default=240, help="quality: frames of the moving run")
parser.add_argument("--capture_start", type=int, default=64)
parser.add_argument("--capture_every", type=int, default=16)
parser.add_argument("--hold", type=int, default=96, help="quality, rtx: frames each capture pose is held")
parser.add_argument("--ref_spp", type=int, default=4096, help="quality, cycles: spp of each reference render")
parser.add_argument("--sweep", default="1,2,4,8,16,32,64,128",
                    help="quality, cycles: spp values, each rendered with and without OIDN")
parser.add_argument("--settings", default="16,4d", help="speed, cycles: settings to time, e.g. 16,2d,8daw2 (see above)")
parser.add_argument("--debug_motion", action="store_true", help="cycles: print the bodies that count as moving")
parser.add_argument("--acc", default="", help="quality, cycles: accumulation settings rendered every frame, e.g. 8da,8daw2")
parser.add_argument("--max_bounces", type=int, default=4)
parser.add_argument("--rtx_aa", choices=("default", "DLSS", "DLAA", "TAA", "FXAA", "Off"), default="default",
                    help="rtx: antialiasing mode (default: Isaac Lab's, DLSS)")
parser.add_argument("--rtx_dlss_mode", type=int, choices=(0, 1, 2, 3), default=None,
                    help="rtx: DLSS mode (0 performance, 1 balanced, 2 quality = Isaac Lab default, 3 auto)")
parser.add_argument("--rtx_depth", action="store_true",
                    help="quality, rtx: also output and save depth (pose check against Cycles; not for the scored runs)")
parser.add_argument("--steps", type=int, default=40, help="speed: timed steps per setting")
parser.add_argument("--warmup", type=int, default=10, help="speed: untimed steps per setting")
parser.add_argument("--out", default="quality_matched_out")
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
from isaaclab.utils import instantiate, replace  # noqa: E402
from isaaclab_assets import FRANKA_PANDA_CFG  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg  # noqa: E402

from cycles_batch.isaaclab_renderer import CyclesRendererCfg  # noqa: E402

TOP = 0.9
PROPS = [  # same layout as examples/simready_rtx_compare.py and bench_simready.py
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
CAMS = ("front", "wrist")
FRONT_EYE, FRONT_TARGET = (-0.70, -0.95, 1.85), (0.15, 0.0, 1.12)
WRIST_PATH = ("{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/"
              "panda_link5/panda_link6/panda_link7/panda_hand/wrist_cam")
WRIST_OFFSET_POS, WRIST_OFFSET_ROT = (0.13, 0.0, -0.15), (0.03701, 0.03701, -0.70614, -0.70614)  # ROS axes, xyzw
PEDESTAL = 0.30  # m, square pedestal under the robot base
# joint: (center, [(amplitude, frequency in Hz, phase), ...]). The hand points down at the counter
# (pitch = -j2 + j4 + j6, so j6 carries -j2's and j4's terms) within 22 deg, its flange 0.26-0.53 m
# above the counter and over it; the fingers open and close. Hand speed 0.21 m/s median, 0.39 max.
TRAJ = {
    "panda_joint1": (0.0, [(0.60, 0.15, 0.0)]),
    "panda_joint2": (-0.15, [(0.15, 0.22, 1.1)]),
    "panda_joint3": (0.0, [(0.15, 0.18, 2.3)]),
    "panda_joint4": (-2.40, [(0.20, 0.26, 0.6)]),
    "panda_joint5": (0.0, [(0.20, 0.30, 3.0)]),
    "panda_joint6": (2.45, [(0.15, 0.22, 1.1), (-0.20, 0.26, 0.6), (0.15, 0.24, 1.7)]),
    "panda_joint7": (math.pi / 4, [(0.60, 0.35, 0.4)]),
    "panda_finger_joint1": (0.02, [(0.018, 0.40, 0.0)]),
    "panda_finger_joint2": (0.02, [(0.018, 0.40, 0.0)]),
}
ENV_DT = 0.83  # s: env e runs the trajectory shifted by e * ENV_DT
HOLD_LIST = (1, 2, 4, 8, 16, 32, 64)  # rtx: held frames saved besides the reference tail
TAIL = 8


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


def parse_setting(s):
    """'8daw2' -> dict(spp=8, dn=True, acc=TemporalAccumulation(...) or None, wrist=2 or None, key='s8daw2')."""
    import re

    from cycles_batch import TemporalAccumulation

    s = s.strip()
    m = re.fullmatch(r"(\d+)(d?)(a?)(?:m(\d+))?(?:f(\d+))?(?:s(\d+))?(?:p(\d+))?(?:g(\d+))?(?:i([12]))?(?:w(\d+))?(?:e(\d+))?", s)
    if m is None:
        raise ValueError(f"bad setting {s!r}")
    spp, dn, acc, mx, fd, st, pr, gw, ind, wr, eg = m.groups()
    kw = {k: int(v) for k, v in (("max_samples", mx), ("fade_samples", fd), ("static_spp", st),
                                  ("predict_dilate_px", pr), ("motion_window", gw)) if v}
    if ind == "1":
        kw["fade_on"] = ("soft", "indirect")
    elif ind == "2":
        kw["reset_on"] = ("camera", "specular", "shadow", "indirect")
    if kw and not acc:
        raise ValueError(f"{s!r}: m/f/s/p/g/i need accumulation (a)")
    return {"spp": int(spp), "dn": bool(dn), "acc": TemporalAccumulation(**kw) if acc else None,
            "wrist": int(wr) if wr else None, "edge": int(eg) if eg else None, "key": "s" + s}


def setting_key(spp, dn):
    return f"s{spp}" + ("d" if dn else "")


def build_scene_cfg(renderer_cfg, data_types, kinematic):
    cfg = InteractiveSceneCfg(num_envs=args.num_envs, env_spacing=args.env_spacing, lazy_sensor_update=False)
    cfg.ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    cfg.dome = AssetBaseCfg(prim_path="/World/DomeLight",
                            spawn=sim_utils.DomeLightCfg(intensity=400.0, color=(0.9, 0.95, 1.0)))
    cfg.sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=1600.0, angle=1.0),
                           init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3160, 0.1309, 0.3596, 0.8682)))
    island = asset_usd("fixture_island_a01")
    cfg.island = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Island", spawn=sim_utils.UsdFileCfg(usd_path=island))
    tops = {}
    for i, (name, x, y, yaw, on) in enumerate(PROPS):
        path = asset_usd(name)
        lo, hi = asset_bounds(path)
        base = TOP if on is None else tops[on[0]] + on[1]
        pos = (x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, base - lo[2])
        tops[name] = base + (hi[2] - lo[2])
        rigid = sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True) if kinematic else None
        setattr(cfg, f"prop{i}", AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/Prop{i}",
                                              spawn=sim_utils.UsdFileCfg(usd_path=path, rigid_props=rigid),
                                              init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=yaw_quat_xyzw(yaw))))
    ilo, ihi = asset_bounds(island)
    xr = float(ihi[0]) + PEDESTAL / 2 + 0.01
    cfg.pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Pedestal",
        spawn=sim_utils.CuboidCfg(size=(PEDESTAL, PEDESTAL, TOP), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.23, 0.25),
                                                                              roughness=0.5)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(xr, 0.0, TOP / 2)))
    home = {n: c for n, (c, _) in TRAJ.items()}
    cfg.robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    cfg.robot.init_state = replace(cfg.robot.init_state, pos=(xr, 0.0, TOP), rot=(0.0, 0.0, 1.0, 0.0), joint_pos=home)
    if kinematic:  # the arm stays exactly on the written joint state through the physics step
        cfg.robot.spawn = replace(cfg.robot.spawn, rigid_props=PhysxRigidBodyCfg(disable_gravity=True,
                                                                                 max_depenetration_velocity=5.0))
    h_ap = 2 * 18.0 * math.tan(math.radians(60.0) / 2)
    cfg.front = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Cam_front",
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0)),
        offset=CameraCfg.OffsetCfg(pos=FRONT_EYE, rot=look_at_xyzw(FRONT_EYE, FRONT_TARGET), convention="ros"),
        width=args.res, height=args.res, data_types=list(data_types), renderer_cfg=renderer_cfg)
    cfg.wrist = CameraCfg(
        prim_path=WRIST_PATH,
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 100.0)),
        offset=CameraCfg.OffsetCfg(pos=WRIST_OFFSET_POS, rot=WRIST_OFFSET_ROT, convention="ros"),
        width=args.res, height=args.res, data_types=list(data_types), renderer_cfg=renderer_cfg)
    info = {"island_bounds": [ilo.tolist(), ihi.tolist()], "robot_base": [xr, 0.0, TOP],
            "prop_top_max": max(tops.values())}
    return cfg, info


class Trajectory:
    """Joint positions as a pure function of the frame index (per-env time offset)."""

    def __init__(self, robot):
        names = robot.joint_names
        dev = robot.data.default_joint_pos.torch.device
        self.c = robot.data.default_joint_pos.torch[0].float().clone()
        k = max(len(terms) for _, terms in TRAJ.values())
        self.a, self.w, self.p = (torch.zeros(k, len(names), device=dev) for _ in range(3))
        for j, name in enumerate(names):
            if name in TRAJ:
                self.c[j] = TRAJ[name][0]
                for i, (a, f, p) in enumerate(TRAJ[name][1]):
                    self.a[i, j], self.w[i, j], self.p[i, j] = a, 2 * math.pi * f, p
        self.off = torch.arange(args.num_envs, device=dev, dtype=torch.float32)[:, None, None] * ENV_DT

    def __call__(self, frame):
        t = frame / args.rate * args.motion_scale + self.off  # (N, 1, 1)
        return (self.c + (self.a * torch.sin(self.w * t + self.p)).sum(1)).float().contiguous()


def rtx_settings():
    import carb

    s = carb.settings.get_settings()
    keys = ["/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/rtx/rtpt/maxBounces",
            "/rtx/directLighting/sampledLighting/samplesPerPixel", "/rtx/rtpt/adaptiveSampling/disocclusion/enabled",
            "/rtx/rtpt/adaptiveSampling/disocclusion/spp", "/rtx-transient/dldenoiser/enabled",
            "/rtx/rtpt/cached/enabled", "/rtx/sceneDb/ambientLightIntensity"]
    out = {k: s.get(k) for k in keys}
    for root in ("/rtx/rtpt", "/rtx/post/aa", "/rtx/post/dlss"):
        try:
            out[root + "/*"] = s.get_settings_dictionary(root).get_dict()
        except Exception as e:  # noqa: BLE001
            out[root + "/*"] = repr(e)
    return out


def main():
    os.makedirs(args.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(device=args.device)
    with launch_simulation(sim_cfg, args):
        from PIL import Image

        quality_mode = args.mode in ("quality", "trees")  # exact poses, fixed seeds
        if args.renderer == "rtx":
            from isaaclab_physx.renderers import IsaacRtxRendererCfg
            from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

            gs = IsaacRtxRendererGlobalSettingsCfg(
                antialiasing_mode=None if args.rtx_aa == "default" else args.rtx_aa, dlss_mode=args.rtx_dlss_mode)
            renderer_cfg = IsaacRtxRendererCfg(global_settings=gs)
            data_types = ["rgb", "distance_to_image_plane"] if args.rtx_depth else ["rgb"]
        else:
            # Quality mode: OIDN passes stay allocated, settings switch per render; fixed seed for the
            # per-frame (depth) render so static pixels keep identical depth between frames.
            first = parse_setting(args.settings.split(",")[0])
            renderer_cfg = CyclesRendererCfg(spp=1 if quality_mode else first["spp"], denoise=True,
                                             max_bounces=args.max_bounces, animate_seed=not quality_mode)
            data_types = ["rgb", "distance_to_image_plane"] if quality_mode else ["rgb"]
        sim = SimulationContext(sim_cfg)
        cfg, info = build_scene_cfg(renderer_cfg, data_types, kinematic=quality_mode)
        t0 = time.perf_counter()
        scene = instantiate(cfg)
        sim.reset()
        print(f"[qm] scene built in {time.perf_counter() - t0:.1f} s; {json.dumps(info)}", flush=True)
        robot = scene["robot"]
        traj = Trajectory(robot)
        dt = sim.get_physics_dt()
        meta = {"args": vars(args), "scene": info, "traj": TRAJ, "env_dt": ENV_DT, "joint_names": list(robot.joint_names),
                "cams": CAMS}
        if args.renderer == "rtx":
            meta["rtx_settings"] = rtx_settings()
            short = {k.split("/")[-1]: v for k, v in meta["rtx_settings"].items() if not k.endswith("*")}
            print(f"[qm] RTX settings {short}", flush=True)

        def grab(key="rgb"):
            return torch.stack([scene[c].data.output[key].torch for c in CAMS], 1)

        def show(q):
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q)
            scene.write_data_to_sim()
            sim.step()  # renders RTX cameras (Kit update); Cycles renders in scene.update
            scene.update(dt)

        cr = br = None
        if args.renderer == "cycles":
            cr = scene["front"]._renderer
            br = cr._renderer
            guard = cr.cfg.denoise_guard_px

            def set_setting(spp, dn, passes, acc=None, wrist=None, tag=None, edge=None):
                br.spp = spp
                br.core.set_samples(spp)
                br.denoise = dn
                br.guard = (cr.cfg.denoise_guard_render_px if edge is None else edge) if dn else 0
                br.mirror_guard = guard - br.guard if dn else 0
                br.accumulation = acc
                cr.history_tag = tag
                cr.cfg.camera_spp = {"wrist_cam$": wrist} if wrist else {}
                if passes:
                    br._update_passes()

            def apply(st, passes=False):
                set_setting(st["spp"], st["dn"], passes, st["acc"], st["wrist"], st["key"], st["edge"])

            cam_tiles = {}  # camera -> its tiles' slice in the film (one group: same resolution)
            start = 0
            for rd in cr._cameras:
                name = "wrist" if rd.spec.cfg.prim_path.endswith("wrist_cam") else "front"
                cam_tiles[name] = slice(start, start + rd.num_views)
                start += rd.num_views

            def acc_stats():
                st = dict(br.accumulation_stats)
                for k in [k for k in st if k.startswith("tile_")]:
                    v = st.pop(k)
                    for name, sl in cam_tiles.items():
                        st[f"{name}_{k[5:]}"] = float(np.mean(v[sl]))
                return st

            def render_now(seed):
                br.core.set_seed(seed)
                cr.render_batch(cr._cameras)
                torch.cuda.synchronize()
                return grab()[..., :3].cpu().numpy()

        hand = robot.find_bodies("panda_hand")[0][0]
        if args.mode == "trees":
            if cr is None:
                raise SystemExit("--mode trees is for --renderer cycles")
            st = parse_setting(args.settings.split(",")[0])
            if st["acc"] is not None:
                raise SystemExit("--mode trees renders single frames: a setting without accumulation")
            apply(st, passes=True)
            # (env_roots, wide_bvh): the second render of the plain BVH2 is the control.
            trees = {"bvh2": (False, 0), "bvh2_again": (False, 0), "env_roots": (True, 0),
                     "wide_shadow": (True, 1), "wide_all": (False, 3)}
            caps = list(range(args.capture_start, args.frames + 1, args.capture_every))[:4]
            # The film as the renderer returns it (linear color after exposure, depth), next to
            # the cameras' 8-bit images: differences below 1/255 show only there.
            last, inner = {}, br.render_cameras

            def keep(*a, **k):
                res = inner(*a, **k)
                last.update({key: res[key].float().clone() for key in ("rgb_hdr", "depth") if key in res})
                return res

            br.render_cameras = keep

            def by_cam(x):  # (views, ...) in the film's order -> (envs, cameras, ...)
                return torch.stack([x[cam_tiles[c]] for c in CAMS], 1)

            store, used = {}, {}
            counts = {name: {"pixels": 0, "ldr_differ": 0, "ldr_max": 0, "lin_gt_1e-5": 0, "lin_gt_1e-3": 0,
                             "lin_gt_1e-2": 0, "lin_max": 0.0, "depth_differ": 0} for name in list(trees)[1:]}
            for c in caps:
                show(traj(c))
                lin = {}
                for name, (env_roots, wide) in trees.items():
                    br.core.set_env_roots(env_roots)
                    br.core.set_wide_bvh(wide)
                    store[f"{name}_c{c:04d}"] = render_now(1000 + c)
                    lin[name] = dict(last)
                    used[name] = (bool(br.core.env_roots), int(br.core.wide_bvh))
                    if used[name] != (env_roots, wide):
                        raise SystemExit(f"{name}: the renderer uses {used[name]}, not {(env_roots, wide)}")
                for name, n in counts.items():
                    ldr = np.abs(store[f"{name}_c{c:04d}"].astype(np.int16) - store[f"bvh2_c{c:04d}"].astype(np.int16)).max(-1)
                    d = by_cam((lin[name]["rgb_hdr"][..., :3] - lin["bvh2"]["rgb_hdr"][..., :3]).abs().amax(-1))
                    za, zb = (torch.nan_to_num(lin[k]["depth"], nan=0.0, posinf=0.0).squeeze(-1) for k in (name, "bvh2"))
                    dz = by_cam((za - zb).abs() > 1e-5 * torch.maximum(za, zb))
                    store[f"lin_{name}_c{c:04d}"] = d.cpu().numpy().astype(np.float32)
                    n["pixels"] += ldr.size
                    n["ldr_differ"] += int((ldr > 0).sum())
                    n["ldr_max"] = max(n["ldr_max"], int(ldr.max()))
                    for key, lim in (("lin_gt_1e-5", 1e-5), ("lin_gt_1e-3", 1e-3), ("lin_gt_1e-2", 1e-2)):
                        n[key] += int((d > lim).sum().item())
                    n["lin_max"] = max(n["lin_max"], float(d.max().item()))
                    n["depth_differ"] += int(dz.sum().item())
            br.render_cameras = inner
            np.savez_compressed(os.path.join(args.out, "trees.npz"), **store)
            for name, n in counts.items():
                print(f"[trees] {name} {used[name]} against bvh2 at {st['key']}, {n['pixels']} pixels: 8-bit images differ in "
                      f"{n['ldr_differ']} (largest {n['ldr_max']}/255); linear color by more than 1e-5 / 1e-3 / 1e-2 in "
                      f"{n['lin_gt_1e-5']} / {n['lin_gt_1e-3']} / {n['lin_gt_1e-2']} (largest {n['lin_max']:.2e}); depth in "
                      f"{n['depth_differ']}", flush=True)
            meta["tree_differences"] = counts
            meta.update({"trees": {k: list(v) for k, v in trees.items()}, "captures": caps, "setting": st["key"]})
            with open(os.path.join(args.out, "meta_trees.json"), "w") as fh:
                json.dump(meta, fh, indent=1, default=str)
            print(f"[qm] saved {args.out}", flush=True)
            return
        if quality_mode:
            # Lag check: hold pose A, jump to pose B, compare the first B frame with converged A and B.
            q_a = traj(0)
            q_b = q_a.clone()
            q_b[:, :4] += torch.tensor([0.5, 0.15, 0.3, 0.25], device=q_b.device)
            if cr is not None:
                set_setting(16, True, False)
                br.animate_seed = True

            def converged(q, n):
                for _ in range(n):
                    show(q)
                return grab()[..., :3].float()

            img_a = converged(q_a, 40)
            show(q_b)
            first_b = grab()[..., :3].float()
            img_b = converged(q_b, 60)
            region = (img_a - img_b).abs().amax(-1) > 40
            to_b = (first_b - img_b).abs()[region].mean().item()
            to_a = (first_b - img_a).abs()[region].mean().item()
            meta["lag_check"] = {"mae_to_new_pose": to_b, "mae_to_old_pose": to_a, "changed_frac": region.float().mean().item()}
            print(f"[qm] lag check: first frame after a pose jump differs from the converged new pose by {to_b:.1f}/255 "
                  f"and from the old pose by {to_a:.1f}/255 on the {region.float().mean().item():.0%} of pixels that "
                  f"changed -> {'no lag' if to_b < to_a else 'LAG'}", flush=True)
            if cr is not None:
                br.animate_seed = False

            caps = list(range(args.capture_start, args.frames + 1, args.capture_every))
            sweep = [int(s) for s in args.sweep.split(",")]
            acc_settings = [parse_setting(s) for s in args.acc.split(",") if s.strip()]
            acc_log = {st["key"]: [] for st in acc_settings}
            saved, ring, seed = {}, [], 1000
            prev_body_poses = None
            hand_z, hand_v, rot_v, prev_pose, q_err = [], [], [], None, []
            render_ms = {}
            t_run = time.perf_counter()
            for f in range(args.frames + 1):
                if cr is not None:
                    set_setting(1, False, False)
                    br.core.set_seed(0)
                q = traj(f)
                show(q)
                q_err.append((robot.data.joint_pos.torch.float() - q).abs().max().item())
                p = robot.data.body_link_pos_w.torch[:, hand].float().clone()
                qw = robot.data.body_link_quat_w.torch[:, hand].float().clone()
                if f == caps[0]:
                    x, y, z, w = qw.unbind(-1)  # xyzw; hand +z = approach axis
                    ax = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
                    for e in range(min(4, args.num_envs)):
                        msg = f"[qm] frame {f} env {e}: hand {p[e].cpu().numpy().round(3)} approach {ax[e].cpu().numpy().round(2)}"
                        if cr is not None:
                            rd = next(r for r in cr._cameras if r.spec.cfg.prim_path.endswith("wrist_cam"))
                            c2w = cr._camera_c2w(rd)[e].cpu().numpy()
                            msg += f" | wrist cam at {c2w[:3, 3].round(3)} looking {c2w[:3, 2].round(2)}"
                        print(msg, flush=True)
                hand_z.append(p[:, 2].min().item())
                if prev_pose is not None:
                    hand_v.append((p - prev_pose[0]).norm(dim=-1).cpu())
                    dot = (qw * prev_pose[1]).sum(-1).abs().clamp(max=1.0)
                    rot_v.append(torch.rad2deg(2 * torch.acos(dot)).cpu())
                prev_pose = (p, qw)
                if cr is not None and args.debug_motion:
                    poses_now = cr._body_poses()[:, :3, :].clone()
                    if f == caps[0]:
                        drift_ref, drift_max, step_max = poses_now, torch.zeros(len(poses_now), device=poses_now.device), None
                    elif f > caps[0]:
                        drift_max = torch.maximum(drift_max, (poses_now - drift_ref).abs().amax((1, 2)))
                        st_ = (poses_now - drift_last).abs().amax((1, 2))
                        step_max = st_ if step_max is None else torch.maximum(step_max, st_)
                    drift_last = poses_now
                if cr is not None and args.debug_motion and f in (caps[0], caps[0] + 1, caps[0] + 2):
                    b, core = cr._binding, br.core
                    ids, envs = core.moved_objects(core.generation - 1)
                    path_of = {int(o): cr._body_paths[int(bi)] for o, bi in zip(b.object_ids, b.body_index.tolist())}
                    moved = sorted({path_of.get(int(o), f"<object {o}>") for o, e in zip(ids, envs) if e == 0})
                    print(f"[qm] frame {f}: {len(ids)} objects moved this frame; env 0 bodies: {moved}", flush=True)
                    poses = cr._body_poses().clone()
                    if f > caps[0]:
                        d = (poses - prev_body_poses).abs().amax((1, 2))
                        for bi in torch.nonzero(d > 1e-6).flatten().tolist():
                            if "/env_0/" in cr._body_paths[bi]:
                                print(f"[qm]   {cr._body_paths[bi].split('/env_0/')[1]}: max |d tf| {d[bi].item():.2e}", flush=True)
                    prev_body_poses = poses
                if cr is not None:
                    ring.append(grab("distance_to_image_plane")[..., 0].clone())
                    ring = ring[-9:]
                    for k, st in enumerate(acc_settings):  # every frame: the history needs them all
                        apply(st)
                        br.core.set_seed(1_000_000 + 10_000 * k + f)
                        cr.render_batch(cr._cameras)
                        torch.cuda.synchronize()
                        ms = cr.timings.get("cycles", 0.0) + cr.timings.get("denoise", 0.0)
                        acc_log[st["key"]].append({"frame": f, "ms": ms, **acc_stats()})
                        if args.debug_motion and k == 0:
                            h = next(h for key, h in br._histories.items() if key[0][0] == st["key"])
                            if len(h.onsets):
                                b = cr._binding
                                path_of = {int(o): cr._body_paths[int(bi)] for o, bi in zip(b.object_ids, b.body_index.tolist())}
                                names = sorted({path_of.get(int(o), f"<object {o}>").split("/envs/")[-1] for o in h.onsets})
                                print(f"[qm] frame {f}: motion onsets {names[:6]}", flush=True)
                        if f in caps:
                            saved.setdefault(f, {})[st["key"]] = grab()[..., :3].cpu().numpy()
                        if args.debug_motion and f in (caps[0], caps[len(caps) // 2]) and k == 0:
                            # rgb | touches: camera, specular, shadow, indirect, soft | fresh (dyn) | history / cap
                            h = next(h for key, h in br._histories.items() if key[0][0] == st["key"])
                            ty, tx, th, tw = h.grid
                            def tile(x, i=0):
                                return x.view(ty, th, tx, tw)[i // tx, :, i % tx].cpu().numpy()
                            fl, ctrl = h.flags_prev, h.ctrl
                            g = br.guard
                            masks = [((fl & b) != 0).to(torch.uint8) * 255 for b in (1, 2, 4, 8, 16)]
                            masks += [((ctrl >> 16) == 0).to(torch.uint8) * 255,
                                      (h.cnt / h._cap * 255).clamp(0, 255).to(torch.uint8)]
                            row = np.concatenate([tile(m)[g:th - g, g:tw - g] for m in masks], 1)
                            cnt0 = tile(h.cnt)[g:th - g, g:tw - g]
                            print(f"[qm] frame {f} env 0 front history: mean {cnt0.mean():.1f}, "
                                  f"quantiles 10/50/90% {np.percentile(cnt0, [10, 50, 90]).round(1).tolist()}", flush=True)
                            rgb = grab()[0, 0, ..., :3].cpu().numpy()
                            Image.fromarray(np.concatenate([rgb, np.stack([row] * 3, -1)], 1)).resize(
                                (rgb.shape[1] * 8 * 3, rgb.shape[0] * 3), Image.NEAREST).save(
                                os.path.join(args.out, f"debug_masks_{st['key']}_f{f}.png"))
                    if acc_settings:
                        set_setting(1, False, False)
                if f not in caps:
                    continue
                c = f
                store = saved.setdefault(c, {})
                if cr is None:
                    store["t"] = grab()[..., :3].cpu().numpy()
                    if args.rtx_depth:
                        store["depth"] = grab("distance_to_image_plane")[..., 0].half().cpu().numpy()
                    continue
                for spp in sweep:
                    for dn in (False, True):
                        set_setting(spp, dn, False)
                        seed += 1
                        store[setting_key(spp, dn)] = render_now(seed)
                        ms = cr.timings.get("cycles", 0.0) + cr.timings.get("denoise", 0.0)
                        render_ms.setdefault(setting_key(spp, dn), []).append(ms)
                set_setting(args.ref_spp, False, False)
                for k in range(2):
                    seed += 1
                    store[f"ref{k}"] = render_now(seed)
                render_ms.setdefault(f"ref{args.ref_spp}", []).append(cr.timings.get("cycles", 0.0))
                d = torch.stack(ring)  # (k, N, 2, H, W)
                fin = torch.isfinite(d)
                cur, cfin = d[-1], fin[-1]
                moved = torch.zeros_like(cur, dtype=torch.bool)
                for k in range(len(d) - 1):
                    both = fin[k] & cfin
                    moved |= (both & ((d[k] - cur).abs() > 1e-3)) | (fin[k] ^ cfin)
                store["mask"] = moved.cpu().numpy()
                store["depth"] = torch.nan_to_num(cur, posinf=0.0).half().cpu().numpy()
                np.savez_compressed(os.path.join(args.out, f"cycles_c{c:04d}.npz"), **store)
                saved.pop(c)
                print(f"[qm] frame {f}: captured {len(store)} arrays, moving pixels {moved.float().mean().item():.1%} "
                      f"(front {moved[:, 0].float().mean().item():.1%}, wrist {moved[:, 1].float().mean().item():.1%}), "
                      f"{time.perf_counter() - t_run:.0f} s", flush=True)
            if cr is not None and args.debug_motion and step_max is not None:
                for bi, path in enumerate(cr._body_paths):
                    if "/env_0/" in path and "/Robot/" not in path:
                        print(f"[qm] body {path.split('/env_0/')[1]}: frames {caps[0]}-{args.frames}: max |tf - tf({caps[0]})| "
                              f"{drift_max[bi].item():.2e}, max per-frame {step_max[bi].item():.2e}", flush=True)
            hv, rv = torch.stack(hand_v), torch.stack(rot_v)  # (frames, envs)
            meta["motion"] = {"hand_z_min": min(hand_z), "hand_speed_median_m_per_s": hv.median().item() * args.rate,
                              "hand_speed_max_m_per_s": hv.max().item() * args.rate,
                              "hand_rot_median_deg_per_frame": rv.median().item(), "hand_rot_max_deg_per_frame": rv.max().item(),
                              "joint_error_max_rad": max(q_err)}
            print(f"[qm] motion: {meta['motion']}", flush=True)
            if cr is not None:
                for key, log in acc_log.items():
                    steady = [e for e in log if e["frame"] >= args.capture_start]
                    render_ms[key] = [e["ms"] for e in steady]
                    meta.setdefault("acc_stats", {})[key] = {
                        k: float(np.mean([e[k] for e in steady])) for k in steady[0] if k not in ("frame",)}
                    meta.setdefault("acc_log", {})[key] = log
                    print(f"[qm] accumulation {key}: mean over frames >= {args.capture_start}: "
                          f"{json.dumps({k: round(v, 3) for k, v in meta['acc_stats'][key].items()})}", flush=True)
                meta["cycles_render_ms"] = {k: float(np.median(v)) for k, v in render_ms.items()}
                print(f"[qm] Cycles render ms (path tracing + OIDN, {args.num_envs} envs x 2 cams): "
                      f"{meta['cycles_render_ms']}", flush=True)
            else:
                t_hold = time.perf_counter()
                for c in caps:
                    store = saved.pop(c)
                    q = traj(c)
                    tail = []
                    for h in range(1, args.hold + 1):
                        show(q)
                        if h in HOLD_LIST:
                            store[f"hold{h}"] = grab()[..., :3].cpu().numpy()
                        if h > args.hold - TAIL:
                            tail.append(grab()[..., :3].cpu().numpy())
                    store["tail"] = np.stack(tail)
                    np.savez_compressed(os.path.join(args.out, f"rtx_c{c:04d}.npz"), **store)
                print(f"[qm] held {len(caps)} poses x {args.hold} frames in {time.perf_counter() - t_hold:.0f} s", flush=True)
            with open(os.path.join(args.out, f"meta_{args.renderer}.json"), "w") as fh:
                json.dump(meta, fh, indent=1, default=str)
            print(f"[qm] saved {args.out}", flush=True)
            return

        # ---------------------------------------------------------------- speed mode
        settings = [parse_setting(s) for s in args.settings.split(",")] if cr is not None else [None]
        robot.write_joint_state_to_sim_index(position=traj(0), velocity=torch.zeros_like(traj(0)))
        frame = 0
        for st in settings:
            if st is not None:
                br.clear_history()
                torch.cuda.empty_cache()
                apply(st, passes=True)
                quality = f"{st['spp']} spp" + (" + OIDN" if st["dn"] else "") + f", {args.max_bounces} bounces"
                if st["acc"] is not None:
                    a = st["acc"]
                    quality += (f", accumulation (static {a.static_spp} spp, max {a.max_samples}, "
                                f"predict {a.predict_dilate_px} px)")
                if st["wrist"]:
                    quality += f", wrist {st['wrist']} spp"
                quality += f" [{st['key']}]"
            else:
                quality = f"Isaac RTX (aa={args.rtx_aa}, dlss_mode={args.rtx_dlss_mode})"
            t_phys, t_cam, stats = [], [], []
            for _ in range(args.warmup + args.steps):
                robot.set_joint_position_target_index(target=traj(frame))
                frame += 1
                torch.cuda.synchronize(); t = time.perf_counter()
                scene.write_data_to_sim()
                sim.step()
                torch.cuda.synchronize(); t_phys.append(time.perf_counter() - t)
                t = time.perf_counter()
                scene.update(dt)
                torch.cuda.synchronize(); t_cam.append(time.perf_counter() - t)
                if st is not None and st["acc"] is not None:
                    stats.append(acc_stats())
            w = args.warmup
            phys, cam = 1e3 * np.median(t_phys[w:]), 1e3 * np.median(t_cam[w:])
            total = 1e3 * np.median(np.add(t_phys, t_cam)[w:])
            free, cap = torch.cuda.mem_get_info()
            ncam = len(CAMS) * args.num_envs
            print(f"[timing] renderer={args.renderer} scene=simready+franka(moving) envs={args.num_envs} res={args.res} "
                  f"outputs=rgb quality={quality} | step total {total:.1f} ms (physics {phys:.1f}, scene.update {cam:.1f}) "
                  f"| {ncam / total * 1e3:.0f} camera images/s | GPU memory used {(cap - free) / 2**30:.1f} GiB "
                  f"| median over {args.steps} steps after {w}", flush=True)
            if cr is not None:
                print(f"[qm] last frame inside the renderer: {cr.timings} accumulate {br.timings.get('accumulate_ms', 0.0):.1f} ms",
                      flush=True)
            if stats:
                steady = stats[w:]
                mean = {k: round(float(np.mean([e[k] for e in steady])), 3) for k in steady[0]}
                print(f"[qm] accumulation over the timed steps (means): {json.dumps(mean)}", flush=True)
        rows = [scene[c].data.output["rgb"].torch for c in CAMS]
        imgs = [r[:8, ..., :3].cpu().numpy() for r in rows]
        sheet = np.concatenate([np.concatenate(list(a), axis=1) for a in imgs], axis=0)
        Image.fromarray(sheet).save(os.path.join(args.out, f"speed_{args.renderer}_{args.num_envs}.png"))


if __name__ == "__main__":
    main()
