"""Full-HD renders and timings of the benchmark scene: Cycles and Isaac RTX on the same views.

The scene of benchmarks/quality_matched.py (kitchen island, 10 SimReady props, a Franka on a
pedestal that sweeps its hand over the counter), seen by cameras of --width x --height instead of
128 x 128: `wide`, `front` and `close` (fixed), `wrist` (on panda_hand), or any fixed view given
with --cam. Lights: the benchmark's dome and sun, or with --hdri a textured dome.

--mode images: the pose of every --frames entry (the benchmark's trajectory, written exactly as in
  its quality mode: props kinematic, arm gravity off). Cycles renders it at every --settings
  entry: a setting with accumulation (10daw2) on every frame of the run up to the pose, as it
  would in a rollout, the others once at the pose. With --renderer both or rtx, Isaac RTX's
  frame of the moving run is saved, and its frame after --hold frames at that pose.
  Writes <view>_f<frame>_<setting | rtx_moving | rtx_hold<n>>.png for env 0, a sheet of all envs
  when there are several, and meta.json with the render times. With --ref_spp also each
  renderer's converged image of the pose and the pixels that moved in the last 8 frames
  (refs_f<frame>.npz), which is what benchmarks/fhd_score_images.py scores the frames with.
  A frame of an accumulating setting depends on how long ago its history was dropped: a jointed
  part of a prop rocks under physics, and each time it starts again after a rest the env's history
  goes (--history_log prints it). The frames held for RTX shift those moments, so frames of
  accumulating settings that are to be scored come from a run of their own (--renderer cycles).
--mode speed: the benchmark's RL-style loop (PD targets, dynamic props, physics stepped), timed
  for every --settings entry (Cycles) or for RTX: median ms per step in speed.json.

Settings as in quality_matched.py: <spp>[d][a][w<wrist spp>][e<rendered guard px>], e.g. 64d
(64 spp + OIDN), 10daw2 (10 spp, accumulation, the wrist camera at 2 spp), 64de16 (guard band
rendered instead of mirrored, as the stock pipeline did).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python CUDA_VISIBLE_DEVICES=<gpu> python benchmarks/fhd_showcase.py \
        --simready <dir> --renderer both --settings 10daw2,64d,1024d --frames 96 --out <dir>
"""

import argparse
import glob
import json
import math
import os
import re
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--simready", required=True)
parser.add_argument("--mode", choices=("images", "speed"), default="images")
parser.add_argument("--renderer", choices=("cycles", "rtx", "both"), default="cycles", help="both: images mode only")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--env_spacing", type=float, default=5.0)
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--views", default="wide,front,close,wrist")
parser.add_argument("--cam", action="append", default=[],
                    help="name=ex,ey,ez,tx,ty,tz,hfov_deg: add or replace a fixed view (repeatable)")
parser.add_argument("--wrist_hfov", type=float, default=75.0)
parser.add_argument("--hdri", default="", help="equirectangular image for the dome light (default: constant color)")
parser.add_argument("--dome", type=float, default=400.0, help="dome light intensity")
parser.add_argument("--sun", type=float, default=1600.0, help="distant light intensity; 0: no sun")
parser.add_argument("--frames", default="96", help="images: trajectory frames whose pose is rendered")
parser.add_argument("--settings", default="64d", help="cycles: settings to render or time")
parser.add_argument("--max_bounces", type=int, default=8)
parser.add_argument("--denoise_quality", choices=("fast", "balanced", "high"), default="high")
parser.add_argument("--hold", type=int, default=96, help="images, rtx: frames the pose is held")
parser.add_argument("--motion_epsilon", type=float, default=None,
                    help="accumulation: a body counts as moved beyond this transform change (renderer default: 1e-3, "
                         "which is 2 pixels of the close view at 1920 x 1080)")
parser.add_argument("--history_log", action="store_true",
                    help="images: print when an accumulation history is dropped, the bodies whose motion onset did it, "
                         "and what moves while a pose is held")
parser.add_argument("--ref_spp", type=int, default=0,
                    help="images: also save each renderer's converged image of the pose in refs_f<frame>.npz: "
                         "Cycles as the mean of two renders at this spp without OIDN, RTX as the mean of its last "
                         "8 held frames (0: no references)")
parser.add_argument("--rate", type=float, default=50.0, help="camera frames per second of robot motion")
parser.add_argument("--steps", type=int, default=12, help="speed: timed steps per setting")
parser.add_argument("--warmup", type=int, default=3, help="speed: untimed steps per setting")
parser.add_argument("--budget", type=float, default=120.0,
                    help="speed: seconds per setting after which the timed steps stop (at least 3 are taken)")
parser.add_argument("--rtx_aa", choices=("default", "DLSS", "DLAA", "TAA", "FXAA", "Off"), default="default")
parser.add_argument("--out", default="fhd_showcase_out")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.renderer in ("rtx", "both")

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
PROPS = [  # same layout as quality_matched.py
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
VIEWS = {  # fixed views: (eye, target, horizontal field of view in degrees)
    "wide": ((-1.95, -1.90, 1.70), (0.10, 0.0, 0.88), 64.0),  # the island and the whole robot
    "front": ((-0.70, -0.95, 1.85), (0.15, 0.0, 1.12), 86.0),  # the benchmark's fixed camera; 16:9 with its 60 deg kept vertically
    "close": ((-0.62, -0.42, 1.16), (0.05, -0.22, 0.94), 70.0),  # low over the counter
}
WRIST_PATH = ("{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/"
              "panda_link5/panda_link6/panda_link7/panda_hand/wrist_cam")
WRIST_OFFSET_POS, WRIST_OFFSET_ROT = (0.13, 0.0, -0.15), (0.03701, 0.03701, -0.70614, -0.70614)  # ROS axes, xyzw
PEDESTAL = 0.30
TRAJ = {  # quality_matched.py: joint: (center, [(amplitude, frequency in Hz, phase), ...])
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

for spec in args.cam:
    name, vals = spec.split("=")
    v = [float(x) for x in vals.split(",")]
    VIEWS[name] = (tuple(v[0:3]), tuple(v[3:6]), v[6])
NAMES = [n.strip() for n in args.views.split(",") if n.strip()]
for n in NAMES:
    if n != "wrist" and n not in VIEWS:
        parser.error(f"unknown view {n!r}: wrist, {', '.join(VIEWS)} or one given with --cam")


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
    """'10daw2' -> dict(spp=10, dn=True, acc=TemporalAccumulation() or None, wrist=2 or None, edge, key)."""
    from cycles_batch import TemporalAccumulation

    s = s.strip()
    m = re.fullmatch(r"(\d+)(d?)(a?)(?:w(\d+))?(?:e(\d+))?", s)
    if m is None:
        raise ValueError(f"bad setting {s!r}")
    spp, dn, acc, wr, eg = m.groups()
    kw = {} if args.motion_epsilon is None else {"motion_epsilon": args.motion_epsilon}
    return {"spp": int(spp), "dn": bool(dn), "acc": TemporalAccumulation(**kw) if acc else None,
            "wrist": int(wr) if wr else None, "edge": int(eg) if eg else None, "key": s}


def describe(st):
    text = f"{st['spp']} spp" + (" + OIDN" if st["dn"] else "")
    if st["acc"] is not None:
        text += ", accumulation"
    if st["wrist"]:
        text += f", wrist {st['wrist']} spp"
    if st["edge"]:
        text += f", {st['edge']} px guard band rendered"
    return text


def build_scene_cfg(cyc, rtx, kinematic):
    cfg = InteractiveSceneCfg(num_envs=args.num_envs, env_spacing=args.env_spacing, lazy_sensor_update=False)
    cfg.ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    if args.hdri:
        dome = sim_utils.DomeLightCfg(intensity=args.dome, texture_file=args.hdri)
    else:
        dome = sim_utils.DomeLightCfg(intensity=args.dome, color=(0.9, 0.95, 1.0))
    cfg.dome = AssetBaseCfg(prim_path="/World/DomeLight", spawn=dome)
    if args.sun > 0:
        cfg.sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=args.sun, angle=1.0),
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
    cams = {}
    for name in NAMES:
        if name == "wrist":
            h_ap = 2 * 24.0 * math.tan(math.radians(args.wrist_hfov) / 2)
            spawn = sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0))
            path, off = WRIST_PATH, CameraCfg.OffsetCfg(pos=WRIST_OFFSET_POS, rot=WRIST_OFFSET_ROT, convention="ros")
            cams[name] = {"mount": "panda_hand", "hfov_deg": args.wrist_hfov}
        else:
            eye, target, hfov = VIEWS[name]
            h_ap = 2 * 18.0 * math.tan(math.radians(hfov) / 2)
            spawn = sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0))
            path = f"{{ENV_REGEX_NS}}/Cam_{name}"
            off = CameraCfg.OffsetCfg(pos=eye, rot=look_at_xyzw(eye, target), convention="ros")
            cams[name] = {"eye": eye, "target": target, "hfov_deg": hfov}
        if cyc is not None:  # depth: for the mask of moving pixels that goes with the references
            types = ["rgb", "distance_to_image_plane"] if args.mode == "images" and args.ref_spp else ["rgb"]
            setattr(cfg, name, CameraCfg(prim_path=path, spawn=spawn, offset=off, width=args.width, height=args.height,
                                         data_types=types, renderer_cfg=cyc))
        if rtx is not None:  # next to a Cycles camera: the same prim
            setattr(cfg, name + "_rtx" if cyc is not None else name,
                    CameraCfg(prim_path=path, spawn=None if cyc is not None else spawn, offset=off, width=args.width,
                              height=args.height, data_types=["rgb"], renderer_cfg=rtx))
    info = {"island_bounds": [ilo.tolist(), ihi.tolist()], "robot_base": [xr, 0.0, TOP], "cameras": cams}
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
        t = frame / args.rate + self.off  # (N, 1, 1)
        return (self.c + (self.a * torch.sin(self.w * t + self.p)).sum(1)).float().contiguous()


def main():
    os.makedirs(args.out, exist_ok=True)
    if args.mode == "speed" and args.renderer == "both":
        raise SystemExit("--mode speed times one renderer per process")
    sim_cfg = sim_utils.SimulationCfg(device=args.device)
    with launch_simulation(sim_cfg, args):
        from PIL import Image

        images = args.mode == "images"
        cyc = rtx = None
        settings = []
        if args.renderer in ("cycles", "both"):
            settings = [parse_setting(s) for s in args.settings.split(",")]
            cyc = CyclesRendererCfg(spp=1 if images else settings[0]["spp"], denoise=True,
                                    denoise_quality=args.denoise_quality, max_bounces=args.max_bounces,
                                    animate_seed=not images)
        if args.renderer in ("rtx", "both"):
            from isaaclab_physx.renderers import IsaacRtxRendererCfg
            from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

            rtx = IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(
                antialiasing_mode=None if args.rtx_aa == "default" else args.rtx_aa))
        sim = SimulationContext(sim_cfg)
        cfg, info = build_scene_cfg(cyc, rtx, kinematic=images)
        t0 = time.perf_counter()
        scene = instantiate(cfg)
        sim.reset()
        print(f"[fhd] scene built in {time.perf_counter() - t0:.1f} s; {json.dumps(info)}", flush=True)
        robot = scene["robot"]
        traj = Trajectory(robot)
        dt = sim.get_physics_dt()
        meta = {"args": vars(args), "scene": info, "settings": {st["key"]: describe(st) for st in settings}}
        rtx_names = {n: (n + "_rtx" if cyc is not None else n) for n in NAMES} if rtx is not None else {}

        def show(q):
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q)
            scene.write_data_to_sim()
            sim.step()  # renders RTX cameras (Kit update); Cycles renders in scene.update
            scene.update(dt)

        def save(tag, names):
            """PNG of env 0 per view (key: view name, value: scene entry), and a sheet of all envs."""
            for view, entry in names.items():
                rgb = scene[entry].data.output["rgb"].torch[..., :3].cpu().numpy()
                Image.fromarray(rgb[0]).save(os.path.join(args.out, f"{view}_{tag}.png"))
                if len(rgb) > 1:
                    cols = math.ceil(math.sqrt(len(rgb)))
                    rows = math.ceil(len(rgb) / cols)
                    sheet = np.zeros((rows * rgb.shape[1], cols * rgb.shape[2], 3), np.uint8)
                    for i, im in enumerate(rgb):
                        r, c = divmod(i, cols)
                        sheet[r * im.shape[0]:(r + 1) * im.shape[0], c * im.shape[1]:(c + 1) * im.shape[1]] = im
                    Image.fromarray(sheet).save(os.path.join(args.out, f"{view}_{tag}_sheet.png"))

        cr = br = None
        if cyc is not None:
            cr = scene[NAMES[0]]._renderer
            br = cr._renderer
            guard = cr.cfg.denoise_guard_px

            def apply(st, passes=False):
                br.spp = st["spp"]
                br.core.set_samples(st["spp"])
                br.denoise = st["dn"]
                br.guard = (cr.cfg.denoise_guard_render_px if st["edge"] is None else st["edge"]) if st["dn"] else 0
                br.mirror_guard = guard - br.guard if st["dn"] else 0
                br.accumulation = st["acc"]
                cr.history_tag = st["key"] if st["acc"] is not None else None
                cr.cfg.camera_spp = {"wrist_cam$": st["wrist"]} if st["wrist"] else {}
                if passes:
                    br._update_passes()

            idle = {"spp": 1, "dn": False, "acc": None, "wrist": None, "edge": None, "key": "idle"}

            def body_of(object_id):
                """Physics body path (below the env) of a Cycles object."""
                bd = cr._binding
                row = int(np.nonzero(np.asarray(bd.object_ids) == int(object_id))[0][0])
                return cr._body_paths[int(bd.body_index[row])].split("/env_", 1)[-1]

            def log_history(f, st):
                for key, hist in br._histories.items():
                    if key[0][0] != st["key"]:
                        continue
                    dropped = hist._stat_pending["tiles_reset"]
                    if dropped or len(hist.onsets) or f % 10 == 0 or f in frames:
                        print(f"[history] frame {f} {st['key']}: tiles dropped {dropped}, onsets {[body_of(i) for i in hist.onsets]}, "
                              f"mean samples of history {float(hist.cnt.float().mean()):.1f}", flush=True)
            cyc_names = {n: n for n in NAMES}

        if images:
            frames = sorted({int(f) for f in args.frames.split(",")})
            acc = [st for st in settings if st["acc"] is not None]
            once = [st for st in settings if st["acc"] is None]
            meta["renders"] = {}
            seed, ring = 1000, []
            t_run = time.perf_counter()

            def timed_render(s):
                br.core.set_seed(s)
                torch.cuda.synchronize(); t = time.perf_counter()
                cr.render_batch(cr._cameras)
                torch.cuda.synchronize()
                return {"wall_ms": 1e3 * (time.perf_counter() - t), **{k: float(v) for k, v in cr.timings.items()}}

            for f in range(frames[-1] + 1):
                if cr is not None:
                    apply(idle)
                    br.core.set_seed(0)
                q = traj(f)
                show(q)
                refs = {}
                if cr is not None and args.ref_spp:  # depth of the last 9 frames, from the 1 spp render above
                    ring.append({n: scene[n].data.output["distance_to_image_plane"].torch[..., 0].clone() for n in NAMES})
                    ring = ring[-9:]
                if cr is not None:
                    for k, st in enumerate(acc):  # every frame: the history needs them all
                        apply(st)
                        ms = timed_render(1_000_000 + 10_000 * k + f)
                        if args.history_log:
                            log_history(f, st)
                        if f in frames:
                            save(f"f{f:04d}_{st['key']}", cyc_names)
                            meta["renders"][f"f{f:04d}_{st['key']}"] = ms
                    if f in frames:
                        for st in once:
                            apply(st)
                            seed += 1
                            ms = timed_render(seed)
                            save(f"f{f:04d}_{st['key']}", cyc_names)
                            meta["renders"][f"f{f:04d}_{st['key']}"] = ms
                            print(f"[fhd] frame {f} {st['key']}: {ms['wall_ms']:.0f} ms "
                                  f"({json.dumps({k: round(v, 1) for k, v in ms.items()})})", flush=True)
                        if args.ref_spp:
                            apply({"spp": args.ref_spp, "dn": False, "acc": None, "wrist": None, "edge": None, "key": "ref"})
                            total = None
                            for k in range(2):
                                seed += 1
                                meta["renders"][f"f{f:04d}_ref{k}"] = timed_render(seed)
                                now = {n: scene[n].data.output["rgb"].torch[..., :3].float() for n in NAMES}
                                total = now if total is None else {n: total[n] + now[n] for n in NAMES}
                            refs.update({f"{n}_cycles_ref": (total[n] / 2).half().cpu().numpy() for n in NAMES})
                            for n in NAMES:  # pixels whose depth changed in the last 8 frames
                                d = torch.stack([r[n] for r in ring])
                                fin = torch.isfinite(d)
                                moved = torch.zeros_like(fin[-1])
                                for k in range(len(d) - 1):
                                    both = fin[k] & fin[-1]
                                    moved |= (both & ((d[k] - d[-1]).abs() > 1e-3)) | (fin[k] ^ fin[-1])
                                refs[f"{n}_moving"] = moved.cpu().numpy()
                            print(f"[fhd] frame {f} references: 2 x {args.ref_spp} spp", flush=True)
                    apply(idle)
                if f in frames and rtx is not None:
                    save(f"f{f:04d}_rtx_moving", rtx_names)
                    held = sorted({1, 4, 16, args.hold})
                    tail = None
                    for h in range(1, args.hold + 1):
                        gen = br.core.generation if br is not None else 0
                        show(q)
                        if args.history_log and br is not None and br.core.generation != gen:
                            print(f"[history] frame {f} held {h}: moved {sorted({body_of(i) for i in br.core.moved_objects(gen)[0]})}",
                                  flush=True)
                        if h in held:
                            save(f"f{f:04d}_rtx_hold{h}", rtx_names)
                        if args.ref_spp and h > args.hold - 8:
                            now = {n: scene[e].data.output["rgb"].torch[..., :3].float() for n, e in rtx_names.items()}
                            tail = now if tail is None else {n: tail[n] + now[n] for n in now}
                    if tail is not None:
                        refs.update({f"{n}_rtx_ref": (tail[n] / 8).half().cpu().numpy() for n in tail})
                if refs:
                    np.savez_compressed(os.path.join(args.out, f"refs_f{f:04d}.npz"), **refs)
                if f in frames:
                    print(f"[fhd] frame {f} saved, {time.perf_counter() - t_run:.0f} s", flush=True)
            with open(os.path.join(args.out, "meta.json"), "w") as fh:
                json.dump(meta, fh, indent=1, default=str)
            print(f"[fhd] wrote {args.out}", flush=True)
            return

        # ---------------------------------------------------------------- speed mode
        robot.write_joint_state_to_sim_index(position=traj(0), velocity=torch.zeros_like(traj(0)))
        frame, rows = 0, []
        for st in (settings if cr is not None else [None]):
            if st is not None:
                br.clear_history()
                torch.cuda.empty_cache()
                apply(st, passes=True)
                quality = f"{describe(st)}, {args.max_bounces} bounces, OIDN {args.denoise_quality} [{st['key']}]"
            else:
                quality = f"Isaac RTX (aa={args.rtx_aa})"
            t_phys, t_cam = [], []
            t_set = time.perf_counter()
            for i in range(args.warmup + args.steps):
                if i >= args.warmup + 3 and time.perf_counter() - t_set > args.budget:
                    break
                robot.set_joint_position_target_index(target=traj(frame))
                frame += 1
                torch.cuda.synchronize(); t = time.perf_counter()
                scene.write_data_to_sim()
                sim.step()
                torch.cuda.synchronize(); t_phys.append(time.perf_counter() - t)
                t = time.perf_counter()
                scene.update(dt)
                torch.cuda.synchronize(); t_cam.append(time.perf_counter() - t)
            w = args.warmup
            n = len(t_cam) - w
            phys, cam = 1e3 * np.median(t_phys[w:]), 1e3 * np.median(t_cam[w:])
            total = 1e3 * np.median(np.add(t_phys, t_cam)[w:])
            free, cap = torch.cuda.mem_get_info()
            row = {"renderer": args.renderer, "setting": st["key"] if st is not None else f"rtx_{args.rtx_aa}",
                   "quality": quality, "envs": args.num_envs, "views": NAMES, "width": args.width, "height": args.height,
                   "step_ms": float(total), "physics_ms": float(phys), "cameras_ms": float(cam), "timed_steps": n,
                   "steps_ms": [round(1e3 * (a + b), 2) for a, b in zip(t_phys[w:], t_cam[w:])],
                   "gpu_memory_gib": (cap - free) / 2**30}
            if cr is not None:
                row["inside_last_frame_ms"] = {k: float(v) for k, v in cr.timings.items()}
            rows.append(row)
            print(f"[timing] renderer={args.renderer} envs={args.num_envs} views={'+'.join(NAMES)} "
                  f"res={args.width}x{args.height} quality={quality} | step total {total:.1f} ms (physics {phys:.1f}, "
                  f"scene.update {cam:.1f}) | GPU memory used {row['gpu_memory_gib']:.1f} GiB | median over {n} steps "
                  f"after {w}" + (f" | last frame inside the renderer: {row['inside_last_frame_ms']}" if cr is not None else ""),
                  flush=True)
            save(f"speed_{row['setting']}", cyc_names if cr is not None else rtx_names)
        meta["speed"] = rows
        with open(os.path.join(args.out, "speed.json"), "w") as fh:
            json.dump(meta, fh, indent=1, default=str)
        print(f"[fhd] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
