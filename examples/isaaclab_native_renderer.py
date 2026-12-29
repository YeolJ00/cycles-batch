"""Cycles as a native Isaac Lab 3.x camera renderer: cameras are plain ``CameraCfg`` sensors with
``renderer_cfg=CyclesRendererCfg(...)``; no bridge code in the environment.

Scene per env: table, Franka (random joint targets), a falling cube and ball. Cameras: a front
camera and a wrist camera mounted on ``panda_hand`` (Isaac Lab's Franka stack-task mount).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python python examples/isaaclab_native_renderer.py --num_envs 16 --check

``--renderer rtx`` renders both cameras with Isaac RTX instead (same scene, same outputs; needs RT
cores) as a timing reference; ``--rgb_only`` drops depth/segmentation/normals. Every run prints a
``[timing]`` line: steady-state step time (physics + rendering), camera images/s, GPU memory.

``--rtx_compare`` adds an Isaac RTX camera sensor on the same front camera prim and compares
depth and color per pixel (needs an RTX GPU). Cycles' ``rgb`` follows RTX's camera exposure, light
units and tonemap (``--tonemap auto``, the default: ACES + sRGB like an RTX ``rgb`` camera;
``--fstop 10`` darkens both through the camera prim). Envs are isolated like Isaac RTX's per-env
scene partitions (each camera sees its env plus the shared ground and lights); try a small
``--env_spacing``, and ``--no_isolate`` to see every env in every camera.
"""

import argparse
import math
import os
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--env_spacing", type=float, default=5.0)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--spp", type=int, default=16)
parser.add_argument("--denoise", action="store_true")
parser.add_argument("--accumulate", action="store_true",
                    help="temporal accumulation: static pixels of fixed cameras reuse earlier frames' samples")
parser.add_argument("--out", default="isaaclab_native_out")
parser.add_argument("--check", action="store_true", help="assert outputs and physics consistency")
parser.add_argument("--rtx_compare", action="store_true", help="also render the front camera with Isaac RTX")
parser.add_argument("--no_isolate", action="store_true", help="render every env in every camera")
parser.add_argument("--tonemap", choices=("auto", "aces", "reinhard", "srgb", "clamp"), default="auto",
                    help="rgb encoding; auto = what Isaac RTX does for the camera (ACES + sRGB by default)")
parser.add_argument("--fstop", type=float, default=None,
                    help="author exposure:fStop on the front camera prims (RTX default f/5; 10 = 4x darker)")
parser.add_argument("--physics_engine", choices=("physx", "newton"), default="physx",
                    help="physx (Isaac Sim / Kit) or newton (MuJoCo-Warp, runs without Kit)")
parser.add_argument("--renderer", choices=("cycles", "rtx"), default="cycles",
                    help="renderer for both cameras: cycles, or Isaac RTX on the identical scene (timing "
                         "reference; needs RT cores)")
parser.add_argument("--rgb_only", action="store_true",
                    help="cameras output rgb only (the usual RL setup) instead of rgb, depth, segmentation, normals")
parser.add_argument("--warmup", type=int, default=10, help="steps left out of the timing medians")
add_launcher_args(parser)
args = parser.parse_args()
if args.rtx_compare or args.renderer == "rtx":
    args.enable_cameras = True
assert not (args.rtx_compare and args.renderer == "rtx"), "--rtx_compare compares Cycles against RTX"
assert not (args.rtx_compare and args.rgb_only), "--rtx_compare compares depth too"

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402
from isaaclab_assets import FRANKA_PANDA_CFG  # noqa: E402

from cycles_batch.isaaclab_renderer import CyclesAccumulationCfg, CyclesRendererCfg  # noqa: E402

WRIST_PATH = ("{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/"
              "panda_link5/panda_link6/panda_link7/panda_hand/wrist_cam")
WRIST_OFFSET_POS, WRIST_OFFSET_ROT = (0.13, 0.0, -0.15), (0.03701, 0.03701, -0.70614, -0.70614)  # ROS axes, xyzw
FRONT_EYE, FRONT_TARGET = np.array([1.7, -0.9, 1.3]), np.array([0.4, 0.0, 0.5])
FOCAL, HFOV_DEG = 24.0, 55.0


def _look_at_quat_xyzw(eye, target):
    """ROS-convention (x right, y down, z forward) camera orientation, quaternion (x, y, z, w)."""
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(fwd, right), fwd], axis=1)
    w = math.sqrt(max(0.0, 1 + np.trace(r))) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return (x, y, z, w)


def _pinhole():
    h_ap = 2 * FOCAL * math.tan(math.radians(HFOV_DEG) / 2)
    return sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0))


if args.renderer == "rtx":
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    RENDERER = IsaacRtxRendererCfg()  # Isaac Lab's defaults (headless rendering app settings)
else:
    RENDERER = CyclesRendererCfg(spp=args.spp, denoise=args.denoise, isolate_envs=not args.no_isolate,
                                 tonemap=args.tonemap,
                                 accumulation=CyclesAccumulationCfg() if args.accumulate else None)
FRONT_TYPES = ["rgb"] if args.rgb_only else ["rgb", "distance_to_image_plane", "instance_segmentation", "normals"]
WRIST_TYPES = ["rgb"] if args.rgb_only else ["rgb", "depth"]


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=1200.0, color=(0.8, 0.85, 1.0)))
    sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.2, 0.05), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.38, 0.22), roughness=0.6)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.45, 0.0, 0.375)),
    )
    robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06), rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.2), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.1, 0.1), roughness=0.4)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.15, 0.7)),
    )
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.04, rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(), mass_props=sim_utils.MassCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.7, 0.2), metallic=0.3, roughness=0.3)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, -0.2, 0.8)),
    )
    # Plain Isaac Lab cameras; only renderer_cfg selects Cycles.
    front = CameraCfg(
        prim_path="{ENV_REGEX_NS}/FrontCam", spawn=_pinhole(), width=args.res, height=args.res,
        data_types=FRONT_TYPES,
        offset=CameraCfg.OffsetCfg(pos=tuple(FRONT_EYE), rot=_look_at_quat_xyzw(FRONT_EYE, FRONT_TARGET),
                                   convention="ros"),
        renderer_cfg=RENDERER,
    )
    wrist = CameraCfg(
        # Literal path (Newton's frame views do not accept the regex form Isaac Lab's Franka tasks use).
        prim_path=WRIST_PATH,
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.1, 2.0)),
        width=args.res, height=args.res, data_types=WRIST_TYPES,
        offset=CameraCfg.OffsetCfg(pos=WRIST_OFFSET_POS, rot=WRIST_OFFSET_ROT, convention="ros"),
        renderer_cfg=RENDERER,
    )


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
    if args.physics_engine == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        sim_cfg = sim_utils.SimulationCfg(device=args.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    else:
        sim_cfg = sim_utils.SimulationCfg(device=args.device)
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        # Eager sensor updates let scene.update() hand all due cameras to the renderer at once
        # (one Cycles launch for front + wrist); lazy updates render each camera on .data access.
        scene_cfg = SceneCfg(num_envs=args.num_envs, env_spacing=args.env_spacing, lazy_sensor_update=False)
        if args.physics_engine == "newton":
            scene_cfg.robot.spawn.variants["Physics"] = "mujoco"
        if args.rtx_compare:
            from isaaclab_physx.renderers import IsaacRtxRendererCfg

            # Same camera prim as `front` (spawn=None): RTX and Cycles see exactly the same camera.
            scene_cfg.front_rtx = CameraCfg(prim_path="{ENV_REGEX_NS}/FrontCam", spawn=None, width=args.res,
                                            height=args.res, data_types=["rgb", "distance_to_image_plane"],
                                            renderer_cfg=IsaacRtxRendererCfg())
            scene_cfg.wrist_rtx = CameraCfg(prim_path=WRIST_PATH, spawn=None, width=args.res, height=args.res,
                                            data_types=["rgb", "depth"], renderer_cfg=IsaacRtxRendererCfg())
        scene = instantiate(scene_cfg)
        if args.fstop:  # camera exposure is a camera-prim attribute; both renderers read it
            from pxr import Sdf

            from isaaclab.sim.utils.stage import get_current_stage

            stage = get_current_stage()
            for i in range(args.num_envs):
                prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/FrontCam")
                attr = prim.GetAttribute("exposure:fStop") or prim.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float)
                attr.Set(float(args.fstop))
        sim.reset()
        robot, front, wrist = scene["robot"], scene["front"], scene["wrist"]
        dt = sim.get_physics_dt()
        default = robot.data.default_joint_pos.torch.clone()
        lims = robot.data.soft_joint_pos_limits.torch
        gen = torch.Generator(device=default.device).manual_seed(0)
        target, t_phys, t_cam = default.clone(), [], []
        for step in range(args.steps):
            if step % 30 == 0:
                noise = (torch.rand(default.shape, generator=gen, device=default.device) - 0.5) * 0.8
                target = torch.clamp(default + noise, lims[..., 0], lims[..., 1])
            robot.set_joint_position_target_index(target=target)
            torch.cuda.synchronize(); t = time.perf_counter()
            scene.write_data_to_sim()
            sim.step()
            torch.cuda.synchronize(); t_phys.append(time.perf_counter() - t)
            t = time.perf_counter()
            scene.update(dt)  # renders all cameras (eager sensor updates)
            torch.cuda.synchronize(); t_cam.append(time.perf_counter() - t)
            t = time.perf_counter()
            rgb_f = front.data.output["rgb"].torch  # already rendered by scene.update (eager)
            rgb_w = wrist.data.output["rgb"].torch
            if args.rtx_compare and step == args.steps - 2:  # previous frame: each renderer's noise floor
                prev = (rgb_f.clone(), scene["front_rtx"].data.output["rgb"].torch.clone())
        from PIL import Image

        Image.fromarray(contact_sheet([rgb_f, rgb_w])).save(os.path.join(args.out, f"{args.renderer}_front_wrist.png"))
        # Steady state: RTX compiles shaders and Cycles loads kernels in the first steps. With RTX,
        # Kit's render update can run inside sim.step() or scene.update(), so compare the totals.
        w = min(args.warmup, args.steps - 1)
        phys, cam = 1e3 * np.median(t_phys[w:]), 1e3 * np.median(t_cam[w:])
        total = 1e3 * np.median(np.add(t_phys, t_cam)[w:])
        free, cap = torch.cuda.mem_get_info()
        quality = f"{args.spp} spp" + (" + OIDN" if args.denoise else "") if args.renderer == "cycles" else rtx_settings()
        outputs = "rgb" if args.rgb_only else "rgb+depth+seg+normals / rgb+depth"
        if args.renderer == "cycles":
            print(f"[native] {args.num_envs} envs: physics step {phys:.1f} ms, "
                  f"scene.update incl. rendering both cameras {cam:.1f} ms per step "
                  f"(2 cams, {args.res}px, {args.spp} spp)")
        print(f"[timing] renderer={args.renderer} envs={args.num_envs} res={args.res} outputs={outputs} "
              f"quality={quality} | step total {total:.1f} ms (physics {phys:.1f}, scene.update {cam:.1f}) | "
              f"{2 * args.num_envs / total * 1e3:.0f} camera images/s | GPU memory used {(cap - free) / 2**30:.1f} GiB "
              f"| median over steps {w}..{args.steps - 1}")
        renderer = front._renderer
        if args.renderer == "cycles":
            print(f"[native] renderer {type(renderer).__name__}, shared by wrist: {wrist._renderer is renderer}, "
                  f"scene {renderer._binding.stats}")
            print(f"[native] last frame inside the renderer: {renderer.timings}")

        if args.check and args.renderer == "cycles":
            check(scene, front, wrist, renderer)
        if args.rtx_compare:
            rtx, wrist_rtx = scene["front_rtx"], scene["wrist_rtx"]
            med, frac = depth_agreement("front", front.data.output["distance_to_image_plane"],
                                        rtx.data.output["distance_to_image_plane"])
            wmed, wfrac = depth_agreement("wrist", wrist.data.output["depth"], wrist_rtx.data.output["depth"])
            wrist_pose_report(robot, wrist)
            Image.fromarray(contact_sheet([rgb_w, wrist_rtx.data.output["rgb"].torch])).save(
                os.path.join(args.out, "wrist_cycles_vs_rtx.png"))
            Image.fromarray(contact_sheet([rgb_f, rtx.data.output["rgb"].torch])).save(
                os.path.join(args.out, "cycles_vs_rtx.png"))
            color = compare_colors(front, rtx)
            np.savez_compressed(os.path.join(args.out, "cycles_vs_rtx.npz"), cycles=rgb_f.cpu().numpy(),
                                rtx=rtx.data.output["rgb"].torch.cpu().numpy(), cycles_prev=prev[0].cpu().numpy(),
                                rtx_prev=prev[1].cpu().numpy(),
                                depth=front.data.output["distance_to_image_plane"].torch.cpu().numpy())
            if args.check:
                assert med < 0.005 and frac > 0.9, "Cycles depth does not match Isaac RTX (front)"
                assert wmed < 0.005 and wfrac > 0.9, "Cycles depth does not match Isaac RTX (wrist)"
                if args.tonemap == "auto":
                    assert abs(color["hdr_ratio"] - 1.0) < 0.15, f"exposure/light units differ from RTX: {color}"
        print(f"[native] saved images to {args.out}")


def depth_agreement(name, cycles, rtx):
    """Per-pixel depth agreement of two cameras on the same prim (Cycles vs RTX)."""
    a = cycles.torch[..., 0].float()
    b = rtx.torch[..., 0].float().to(a.device)
    valid = torch.isfinite(a) & torch.isfinite(b) & (a > 0) & (b > 0) & (a < 50) & (b < 50)
    diff = (a - b).abs()[valid]
    med = float(diff.median()) if diff.numel() else float("inf")
    frac = float((diff < 0.01).float().mean()) if diff.numel() else 0.0
    print(f"[check] {name} depth vs Isaac RTX (same camera prim): {int(valid.sum())} px, median |dz| "
          f"{med * 1000:.2f} mm, within 1 cm: {100 * frac:.1f}%")
    return med, frac


def _qmul_xyzw(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _qrot_xyzw(q, v):
    zero = torch.zeros_like(v[..., :1])
    qv = torch.cat([v, zero], -1)
    conj = q * torch.tensor([-1.0, -1.0, -1.0, 1.0], device=q.device)
    return _qmul_xyzw(_qmul_xyzw(q, qv), conj)[..., :3]


def _qmat_xyzw(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def wrist_expected_pose(robot):
    """Where the wrist camera is: panda_hand's current link pose composed with the mount offset.
    Returns positions (N, 3) and camera-to-world rotations (N, 3, 3) in ROS/OpenCV camera axes."""
    hand = robot.find_bodies("panda_hand")[0][0]
    p_hand = robot.data.body_link_pos_w.torch[:, hand].float()
    q_hand = robot.data.body_link_quat_w.torch[:, hand].float()
    dev = p_hand.device
    p = p_hand + _qrot_xyzw(q_hand, torch.tensor(WRIST_OFFSET_POS, device=dev).expand_as(p_hand))
    q = _qmul_xyzw(q_hand, torch.tensor(WRIST_OFFSET_ROT, device=dev).expand_as(q_hand))
    return p, _qmat_xyzw(q / q.norm(dim=-1, keepdim=True))


def pose_error(p, R, p_ref, R_ref):
    """Max position (mm) and rotation (deg) error over views."""
    dp = (p - p_ref.to(p.device)).norm(dim=-1)
    cos = ((R.transpose(-1, -2) @ R_ref.to(R.device)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return 1e3 * float(dp.max()), float(torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))).max())


def wrist_pose_report(robot, wrist):
    """Isaac Lab's own wrist CameraData pose against the hand: it lags a moving mount unless
    CameraCfg.update_latest_camera_pose=True (Isaac RTX and Cycles render from the prim instead)."""
    p, R = wrist_expected_pose(robot)
    mm, deg = pose_error(wrist.data.pos_w.torch.float(), _qmat_xyzw(wrist.data.quat_w_ros.torch.float()), p, R)
    print(f"[info] Isaac Lab wrist CameraData pose (update_latest_camera_pose="
          f"{wrist.cfg.update_latest_camera_pose}) vs panda_hand x offset: {mm:.1f} mm, {deg:.1f} deg")


def rtx_settings():
    """The RTX settings that set its cost, as the run used them."""
    import carb

    get = carb.settings.get_settings().get
    aa = {0: "no AA", 1: "TAA", 2: "FXAA", 3: "DLSS", 4: "DLAA"}.get(get("/rtx/post/aa/op"), get("/rtx/post/aa/op"))
    return (f"{get('/rtx/rendermode')}, {aa} (exec mode {get('/rtx/post/dlss/execMode')}), "
            f"direct-light spp {get('/rtx/directLighting/sampledLighting/samplesPerPixel')}, "
            f"max bounces {get('/rtx/rtpt/maxBounces')}")


def compare_colors(front, rtx):
    """Per-pixel color agreement with Isaac RTX on the same camera prim: rgb (uint8, as delivered)
    and the exposed linear values decoded from both (median RTX / Cycles over unsaturated pixels:
    exposure and light units)."""
    from cycles_batch.renderer import decode_ldr
    from cycles_batch.usd import rtx_tonemap

    a8 = front.data.output["rgb"].torch[..., :3]
    b8 = rtx.data.output["rgb"].torch[..., :3].to(a8.device)
    a, b = a8.float(), b8.float()
    mae = float((a - b).abs().mean()) / 255.0
    psnr = float(10 * torch.log10(1.0 / ((a - b) / 255.0).pow(2).mean()))
    ha = decode_ldr(a8, rtx_tonemap() if args.tonemap == "auto" else args.tonemap)
    hb = decode_ldr(b8, rtx_tonemap())
    ok = (a8 > 12) & (a8 < 243) & (b8 > 12) & (b8 < 243)
    ratio = float((hb[ok] / ha[ok]).median()) if bool(ok.any()) else float("nan")
    mean_a, mean_b = float(a.mean()), float(b.mean())
    print(f"[check] color vs Isaac RTX ({args.tonemap}): rgb mean abs error {mae:.4f} ({255 * mae:.1f}/255), "
          f"PSNR {psnr:.1f} dB, mean rgb cycles {mean_a:.1f} rtx {mean_b:.1f}; linear RTX/Cycles median "
          f"{ratio:.3f} over {int(ok.sum())} values")
    return {"mae": mae, "psnr": psnr, "hdr_ratio": ratio}


def check(scene, front, wrist, renderer):
    n, res = args.num_envs, args.res
    out = front.data.output
    assert out["rgb"].torch.shape == (n, res, res, 3) and out["rgb"].torch.dtype == torch.uint8
    assert out["distance_to_image_plane"].torch.shape == (n, res, res, 1)
    assert out["normals"].torch.shape == (n, res, res, 3)
    assert wrist.data.output["depth"].torch.shape == (n, res, res, 1)
    assert float(out["rgb"].torch.float().mean()) > 20, "front image is black"
    # Instance segmentation: every label is a prim path; the cube of each env is labelled with its env.
    labels = front.data.info["instance_segmentation"]["idToLabels"]
    seg = out["instance_segmentation"].torch  # (N, H, W, 4) colors
    cube_colors = {k: v for k, v in labels.items() if str(v).endswith("/Cube")}
    assert len(cube_colors) == n, f"expected {n} cube labels, got {len(cube_colors)}"
    # Physics consistency: where the cube center projects into the front view, the pixel shows the
    # cube or something closer (the arm may occlude it or knock it off the table).
    cube_w = scene["cube"].data.root_pos_w.torch.cpu().numpy()
    pos = front.data.pos_w.torch.cpu().numpy()
    q = front.data.quat_w_ros.torch.cpu().numpy()  # (x, y, z, w), ROS axes
    K = front.data.intrinsic_matrices.torch.cpu().numpy()
    depth = out["distance_to_image_plane"].torch[..., 0].cpu().numpy()
    seg_np = seg.cpu().numpy()
    checked, bad = 0, []
    for i in range(n):
        x, y, z, w = q[i]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        p = R.T @ (cube_w[i] - pos[i])
        if p[2] <= 0.05:
            continue
        u, v = (K[i] @ p)[:2] / p[2]
        u, v = int(u), int(v)
        if not (2 <= u < res - 2 and 2 <= v < res - 2):
            continue
        if 0.06 * K[i][0, 0] / p[2] < 3.0:  # cube knocked far away: under 3 px, the center ray can miss it
            continue
        checked += 1
        label = labels.get(tuple(int(c) for c in seg_np[i, v, u]), "")
        if not (label.endswith(f"/env_{i}/Cube") or depth[i, v, u] < p[2] - 0.02):
            bad.append((i, label))
    assert checked > 0 and not bad, f"cube not rendered where physics puts it: {bad[:5]} ({checked} checked)"
    # Isolation: env i's image shows only env i's prims and shared ones (outside /World/envs).
    color_env = {}
    for color, path in labels.items():
        rest = str(path).split("/World/envs/env_", 1)
        color_env[color] = int(rest[1].split("/", 1)[0]) if len(rest) == 2 else -1
    foreign = 0
    for i in range(n):
        colors, counts = np.unique(seg_np[i].reshape(-1, 4), axis=0, return_counts=True)
        foreign += sum(int(c) for col, c in zip(colors, counts) if color_env.get(tuple(int(x) for x in col), -1) not in (-1, i))
    if renderer.cfg.isolate_envs:
        assert foreign == 0, f"{foreign} pixels show other envs' prims"
    # The wrist camera rides on panda_hand: Cycles must render from the hand's current pose, not
    # from the sensor pose (which lags unless update_latest_camera_pose=True).
    c2w = renderer._camera_c2w(wrist._render_data)
    p, R = wrist_expected_pose(scene["robot"])
    wrist_mm, wrist_deg = pose_error(c2w[:, :3, 3], c2w[:, :3, :3], p, R)
    rd = wrist._render_data
    assert wrist_mm < 1.0 and wrist_deg < 0.1, (
        f"wrist camera does not follow the hand: {wrist_mm} mm, {wrist_deg} deg; mounted views "
        f"{int((rd.mount_body >= 0).sum())}/{rd.num_views}, camera prim {list(rd.spec.camera_prim_paths or [])[:1]}, "
        f"hand bodies {[b for b in renderer._body_paths if b.endswith('hand')][:2]}")
    print(f"[check] native renderer OK: shapes/dtypes, {len(labels)} instance labels, cube consistent with "
          f"physics in {checked}/{n} envs where it is in view, pixels showing other envs: {foreign} "
          f"(isolate_envs={renderer.cfg.isolate_envs}), wrist shares the renderer: {wrist._renderer is renderer}, "
          f"wrist pose vs hand {wrist_mm:.2f} mm / {wrist_deg:.3f} deg")


if __name__ == "__main__":
    main()
