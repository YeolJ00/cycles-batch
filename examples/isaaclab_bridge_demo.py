"""Isaac Lab 3.x (PhysX, headless, no RTX cameras) + cycles_batch bridge, end to end.

Scene per env: table, Franka (random joint targets), a falling cube and ball. Two Cycles
cameras: one riding the Franka hand, one fixed in front. Physics runs in Isaac Lab; every
`--render_every` steps the bridge syncs body poses and renders all envs x cameras at once.

    OMNI_KIT_ACCEPT_EULA=yes python examples/isaaclab_bridge_demo.py --num_envs 16 --out /tmp/out
"""

import argparse
import os
import time

# cycles_batch first: its oneTBB must be the process TBB before Kit loads its own (see
# cycles_batch/_preload.py). cycles_batch.isaac (pxr) is imported after the launch.
import cycles_batch as cb  # noqa: E402,I001

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--env_spacing", type=float, default=5.0)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--render_every", type=int, default=10)
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--spp", type=int, default=16)
parser.add_argument("--denoise", action="store_true")
parser.add_argument("--render_device", default=None, help="defaults to the physics device")
parser.add_argument("--out", default="isaaclab_bridge_out")
parser.add_argument("--light_scale", type=float, default=1.0, help="multiplier on converted UsdLux intensities")
parser.add_argument("--no_isolate", action="store_true", help="render every env in every camera")
parser.add_argument("--check", action="store_true", help="assert bridge correctness (and depth vs RTX with --rtx_compare)")
parser.add_argument("--profile", action="store_true", help="split render time into scene update vs path tracing")
parser.add_argument("--rtx_compare", action="store_true",
                    help="also render the front camera with Isaac RTX (needs RT cores; implies --enable_cameras)")
add_launcher_args(parser)
args = parser.parse_args()
if args.rtx_compare:
    args.enable_cameras = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import configclass, instantiate, replace  # noqa: E402
from isaaclab_assets import FRANKA_PANDA_CFG  # noqa: E402


# Front camera, relative to each env origin: eye (1.7, -0.9, 1.3) looking at (0.4, 0, 0.5).
FRONT_EYE, FRONT_TARGET = np.array([1.7, -0.9, 1.3]), np.array([0.4, 0.0, 0.5])
FRONT_FOCAL, FRONT_HFOV_DEG = 24.0, 55.0


def _front_offset():
    """Isaac CameraCfg offset (ROS/OpenCV axes, quaternion x,y,z,w) for the front camera."""
    fwd = FRONT_TARGET - FRONT_EYE
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = np.stack([right, down, fwd], axis=1)
    w = np.sqrt(max(0.0, 1 + np.trace(r))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return CameraCfg.OffsetCfg(pos=tuple(FRONT_EYE), rot=(x, y, z, w), convention="ros")


@configclass
class DemoSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=1200.0, color=(0.8, 0.85, 1.0)))
    sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.2, 0.05),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.38, 0.22), roughness=0.6),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.45, 0.0, 0.375)),
    )
    robot = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.2),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.1, 0.1), roughness=0.4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.15, 0.7)),
    )
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.04,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.7, 0.2), metallic=0.3, roughness=0.3),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, -0.2, 0.8)),
    )


def front_camera_cfg(res, renderer_cfg):
    """A real Isaac camera prim. Isaac RTX renders through it; the Cycles front camera attaches
    to the same prim (pose and intrinsics from USD), so both see exactly the same view."""
    import math

    h_ap = 2 * FRONT_FOCAL * math.tan(math.radians(FRONT_HFOV_DEG) / 2)
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/FrontCam",
        offset=_front_offset(),
        spawn=sim_utils.PinholeCameraCfg(focal_length=FRONT_FOCAL, horizontal_aperture=h_ap, clipping_range=(0.01, 100.0)),
        width=res, height=res, data_types=["rgb", "distance_to_image_plane"], renderer_cfg=renderer_cfg,
    )


def find_prim(stage, root: str, name: str) -> str:
    from pxr import Usd

    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.GetName() == name:
            return str(prim.GetPath())
    raise KeyError(f"{name} not found under {root}")


def contact_sheet(rgb, max_envs=8):
    n, k, h, w, _ = rgb.shape
    n = min(n, max_envs)
    sheet = np.zeros((k * h, n * w, 3), np.uint8)
    a = rgb[:n].cpu().numpy()
    for i in range(n):
        for j in range(k):
            sheet[j * h:(j + 1) * h, i * w:(i + 1) * w] = a[i, j]
    return sheet


def check_bridge(bridge, scene, robot, offset, out):
    """Correctness assertions on a real Isaac Lab scene."""
    import cycles_batch as cb  # noqa: F811

    r = bridge.renderer
    n_links = len(robot.body_names)
    assert len(bridge._tracked) == n_links + 2, f"expected {n_links + 2} tracked bodies, got {len(bridge._tracked)}"
    # Wrist camera == hand pose @ offset (OpenCV axes), for every env.
    hi = robot.body_names.index("panda_hand")
    pos = robot.data.body_pos_w.torch[:, hi].cpu().numpy()
    q = robot.data.body_quat_w.torch[:, hi].cpu().numpy()  # x, y, z, w in Isaac Lab 3.x
    hand = cb.pose_to_matrix(pos, q[:, [3, 0, 1, 2]])
    want = hand @ offset
    got = r._c2w[:, r._camera_index("wrist")]
    err = np.abs(got - want).max()
    assert err < 1e-4, f"wrist camera does not follow the hand (max err {err})"
    # Physics vs render consistency: wherever the cube's physics position projects into the front
    # camera, that pixel shows the cube or something in front of it (the arm may occlude it or
    # knock it off the table, so plain visibility is not guaranteed).
    cube_id = next(i + 1 for i, tb in enumerate(bridge._tracked) if tb.handle.name == "cube")
    k = r._camera_index("front")
    ids = out["instance_id"][:, k, ..., 0].cpu().numpy()
    depth = out["depth"][:, k, ..., 0].cpu().numpy()
    cube_w = scene["cube"].data.root_pos_w.torch.cpu().numpy()
    checked, bad = 0, []
    for i in range(len(cube_w)):
        p = np.linalg.inv(r._c2w[i, k]) @ np.append(cube_w[i], 1.0)
        if p[2] <= r.cameras[k].near or p[2] >= r.cameras[k].far:
            continue
        uv = r._K[i, k] @ p[:3]
        u, v = int(uv[0] / uv[2]), int(uv[1] / uv[2])
        if not (2 <= u < ids.shape[2] - 2 and 2 <= v < ids.shape[1] - 2):
            continue
        if 0.06 * r._K[i, k][0, 0] / p[2] < 3.0:  # cube knocked far away: under 3 px, the center ray can miss it
            continue
        checked += 1
        if ids[i, v, u] != cube_id and not depth[i, v, u] < p[2] - 0.02:
            bad.append((i, f"cube at {p[2]:.2f} m, px ({u},{v}) id {int(ids[i, v, u])} depth {depth[i, v, u]:.2f}",
                        tuple(np.round(cube_w[i], 2))))
    assert checked > 0 and not bad, f"cube center not rendered where physics puts it in envs {bad} ({checked} checked)"
    print(f"[check] bridge OK: {len(bridge._tracked)} bodies, wrist cam err {err:.1e}, "
          f"cube consistent with physics in {checked}/{len(cube_w)} envs where it is in view")


def check_depth_vs_rtx(depth_cycles, depth_rtx):
    """Per-pixel z-depth agreement with Isaac RTX through the same USD camera."""
    a = depth_cycles[..., 0].float()
    b = depth_rtx.to(a.device)[..., 0].float()
    valid = torch.isfinite(a) & torch.isfinite(b) & (b > 0) & (a < 50) & (b < 50)
    diff = (a - b).abs()[valid]
    frac = float((diff < 0.01).float().mean())
    med = float(diff.median())
    print(f"[check] depth vs RTX: {int(valid.sum())} px, median |dz| {med * 1000:.2f} mm, within 1 cm: {100 * frac:.1f}%")
    assert med < 0.005 and frac > 0.9, "Cycles depth does not match Isaac RTX"


def main():
    os.makedirs(args.out, exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(device=args.device)
    with launch_simulation(sim_cfg, args):
        # Import after Kit is up: cycles_batch.isaac imports pxr, and loading any pxr build before
        # Isaac Sim's own breaks Kit's USD plugins.
        from cycles_batch.isaac import IsaacLabBridge
        from cycles_batch.renderer import decode_ldr
        from cycles_batch.usd import rtx_tonemap

        sim = SimulationContext(sim_cfg)
        scene_cfg = DemoSceneCfg(num_envs=args.num_envs, env_spacing=args.env_spacing)
        if args.rtx_compare:
            from isaaclab_physx.renderers import IsaacRtxRendererCfg

            scene_cfg.front_rtx = front_camera_cfg(args.res, IsaacRtxRendererCfg())
        scene = instantiate(scene_cfg)
        sim.reset()
        robot = scene["robot"]
        print(f"[demo] physics device {sim.device}, {scene.num_envs} envs, bodies: {robot.body_names}")

        hand = find_prim(scene.stage, "/World/envs/env_0/Robot", "panda_hand")
        rel_hand = hand.replace("/World/envs/env_0", "{ENV_REGEX_NS}")
        # Wrist camera mount from Isaac Lab's Franka visuomotor stack task (panda_hand frame,
        # ROS/OpenCV axes): pos (0.13, 0, -0.15), rot (x, y, z, w) (0.03701, 0.03701, -0.70614, -0.70614).
        qx, qy, qz, qw = 0.03701, 0.03701, -0.70614, -0.70614
        offset = cb.pose_to_matrix(np.array([0.13, 0.0, -0.15]), np.array([qw, qx, qy, qz]))
        cams = [
            cb.CameraSpec("wrist", args.res, args.res, fov_deg=75, prim_path=rel_hand, convention="opencv", offset=offset),
        ]
        if args.rtx_compare:
            # Attach to Isaac's camera prim: pose and intrinsics come from USD.
            cams.append(cb.CameraSpec("front", args.res, args.res, fov_deg=None,
                                      prim_path="{ENV_REGEX_NS}/FrontCam", convention="usd"))
        else:
            cams.append(cb.CameraSpec("front", args.res, args.res, fov_deg=FRONT_HFOV_DEG))
        render_device = args.render_device or (sim.device if str(sim.device).startswith("cuda") else "cuda:0")
        t0 = time.perf_counter()
        bridge = IsaacLabBridge(scene, cams, spp=args.spp, denoise=args.denoise, device=render_device,
                                outputs=("rgb", "rgb_hdr", "rgb_linear", "depth", "instance_id"), light_scale=args.light_scale,
                                isolate_envs=not args.no_isolate)
        t_build = time.perf_counter() - t0
        r = bridge.renderer
        if not args.rtx_compare:
            origins = scene.env_origins.cpu().numpy()
            r.set_camera_poses("front", np.stack([cb.look_at(o + FRONT_EYE, o + FRONT_TARGET) for o in origins]),
                               convention="opencv")
        print(f"[demo] bridge built in {t_build:.2f}s; bodies tracked: {len(bridge._tracked)}; "
              f"static: {[n for n in r._bodies if n.startswith('static')]}; materials: "
              f"{dict(bridge.loader.materials.report.converted)} fallback: {dict(bridge.loader.materials.report.fallback)}")

        dt = sim.get_physics_dt()
        default = robot.data.default_joint_pos.torch.clone()
        lo, hi = robot.data.soft_joint_pos_limits.torch[..., 0], robot.data.soft_joint_pos_limits.torch[..., 1]
        rng = torch.Generator(device=default.device).manual_seed(0)
        target = default.clone()
        t_phys, t_render, frames = [], [], 0
        for step in range(args.steps):
            if step % 40 == 0:
                noise = (torch.rand(default.shape, generator=rng, device=default.device) - 0.5) * 0.8
                target = torch.clamp(default + noise, lo, hi)
            robot.set_joint_position_target_index(target=target)
            t = time.perf_counter()
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt)
            torch.cuda.synchronize()
            t_phys.append(time.perf_counter() - t)
            if step % args.render_every == 0 or step == args.steps - 1:
                t = time.perf_counter()
                out = bridge.render()
                torch.cuda.synchronize()
                t_render.append(time.perf_counter() - t)
                if step in (0, args.steps // 2) or step == args.steps - 1:
                    from PIL import Image

                    Image.fromarray(contact_sheet(out["rgb"])).save(os.path.join(args.out, f"frame_{step:04d}.png"))
                    if args.rtx_compare:
                        rtx = scene["front_rtx"].data.output["rgb"].torch[..., :3]
                        cyc = out["rgb"][:, r._camera_index("front")]
                        both = torch.stack([cyc, rtx.to(cyc.device)], dim=1)  # (N, 2, H, W, 3): Cycles | RTX
                        Image.fromarray(contact_sheet(both)).save(os.path.join(args.out, f"cycles_vs_rtx_{step:04d}.png"))
                        err = (cyc.float() - rtx.to(cyc.device).float()).abs().mean()
                        # Exposure / light units: RTX's linear values decoded from its rgb vs Cycles' rgb_hdr.
                        ha = out["rgb_hdr"][:, r._camera_index("front")]
                        hb = decode_ldr(rtx.to(ha.device), rtx_tonemap())
                        ok = (rtx.to(ha.device) > 12) & (rtx.to(ha.device) < 243) & (ha > 0.005)
                        ratio = float((hb[ok] / ha[ok]).median()) if bool(ok.any()) else float("nan")
                        print(f"[demo] step {step}: mean rgb cycles {cyc.float().mean():.1f} rtx {rtx.float().mean():.1f}, "
                              f"mean abs error {err:.1f}/255, linear RTX/Cycles median {ratio:.3f}")
                        if args.check and step == args.steps - 1:
                            check_depth_vs_rtx(out["depth"][:, r._camera_index("front")],
                                               scene["front_rtx"].data.output["distance_to_image_plane"].torch)
                        np.savez(os.path.join(args.out, f"cmp_{step:04d}.npz"),
                                 cycles_linear=out["rgb_linear"][:, r._camera_index("front")].cpu().numpy(),
                                 rtx=rtx.cpu().numpy(), ids=out["instance_id"][:, r._camera_index("front")].cpu().numpy())
                    np.save(os.path.join(args.out, f"ids_{step:04d}.npy"), out["instance_id"][:8].cpu().numpy())
                frames += 1
        if args.check:
            check_bridge(bridge, scene, robot, offset, out)
            # TiledCamera-style sensor on the same bridge: one shared render per step.
            from cycles_batch.isaac import CyclesTiledCamera, advance

            wrist = CyclesTiledCamera(bridge, "wrist", data_types=("rgb", "distance_to_image_plane"))
            advance(bridge)
            wrist.update(dt)
            assert wrist.data.output["rgb"].shape == (args.num_envs, args.res, args.res, 3)
            assert wrist.data.output["distance_to_image_plane"].shape == (args.num_envs, args.res, args.res, 1)
            print("[check] CyclesTiledCamera sensor OK")
        if args.profile:
            def timed(fn, n=3):
                ts = []
                for _ in range(n):
                    torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
                    ts.append(1e3 * (time.perf_counter() - t))
                return float(np.median(ts))
            static = timed(lambda: r.render())
            def moved():
                for _ in range(2):
                    scene.write_data_to_sim(); sim.step(); scene.update(dt)
                bridge.render()
            dyn = timed(moved)
            phys = timed(lambda: (scene.write_data_to_sim(), sim.step(), scene.update(dt)))
            sync = timed(bridge.sync)
            n_obj = sum(h.object_ids.size for h in r._bodies.values())
            print(f"[profile] {args.num_envs} envs, {n_obj} Cycles objects: static render {static:.1f} ms, "
                  f"render after physics {dyn - 2 * phys:.1f} ms, sync {sync:.1f} ms, physics step {phys:.2f} ms")
        hand_z = robot.data.body_pos_w.torch[:, robot.body_names.index("panda_hand"), 2]
        print(f"[demo] hand z range over envs: {float(hand_z.min()):.3f}..{float(hand_z.max()):.3f}")
        print(f"[demo] physics step {1e3 * np.median(t_phys):.2f} ms; bridge render {1e3 * np.median(t_render):.1f} ms "
              f"({args.num_envs} envs x 2 cams, {args.res}px, {args.spp} spp); renderer timings {r.timings}")
        print(f"[demo] saved frames to {args.out}")


if __name__ == "__main__":
    main()
