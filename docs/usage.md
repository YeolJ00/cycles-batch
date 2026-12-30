# Using cycles-batch

The Isaac Lab backend, the standalone API, engine options, build options and limits.
[README](../README.md) has the short version.

## Build options

`scripts/build.sh` clones Cycles at the pinned commit, applies `patches/cycles-batch.patch`,
downloads Cycles' precompiled libraries (about 2.4 GB) and builds the native module and the CUDA
kernels. For Isaac Lab, build with that environment's Python (`PYTHON=<isaac lab python>`) and
run `pip install -e .` there. On 64 cores a build from nothing took 13 minutes with the release
set of kernels, and 3 minutes for one GPU architecture once the downloads were there.

- `CUDA_ARCHS`: without it, kernels are built for the GPUs found in the machine.
  `CUDA_ARCHS="sm_86;sm_90"` chooses them by hand and `CUDA_ARCHS=release` builds the release
  set (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`: A100, A6000 / RTX 30, L40S /
  RTX 40, H100 / H200, B200, RTX 50). Each one takes about 2 minutes, one after the other.
  Blackwell GPUs need a CUDA toolkit 12.8 or newer.
- `KERNEL_FEATURES=all` and `LEAN_SHADERS=0` build the Cycles features and shader nodes that
  the default kernels leave out ([design.md](design.md), "Lean CUDA kernels").
- `cmake` and `ninja` can come from pip, as in the README, or from the system; `git-lfs`
  fetches Cycles' libraries. `pip install -e .` installs `torch` unless it is there already.
  The README's lines after the clone were run as written in an empty environment, with
  Cycles and its libraries already fetched (cmake 4.5, PyTorch 2.16 with its own CUDA 13
  libraries next to a build with the CUDA 12.9 toolkit): 150 tests passed.
- `usd-core` (or Isaac Sim's `pxr`) is needed for USD scenes; without it the 18 tests that
  read USD are skipped. The Isaac Lab backend was developed with Isaac Sim 6.2 and Isaac Lab
  3.0. Python 3.10 is untested. OptiX is off.
- `scripts/gpu_check.py --device cuda:0` runs checks on a new GPU and prints a JSON report.
  `CYCLES_BATCH_TEST_DEVICE=cpu` runs the tests on the CPU.

## Standalone API

```python
import numpy as np, cycles_batch as cb
from cycles_batch import primitives as P

cams = [cb.CameraSpec("front", 128, 128, fov_deg=60)]
r = cb.BatchRenderer(num_envs=256, cameras=cams, spp=16, denoise=True, device="cuda:0",
                     outputs=("rgb", "depth", "instance_id"))
cube = r.spawn(P.asset("cube", P.box((0.1, 0.1, 0.1), cb.Material(base_color=(0.8, 0.1, 0.1)))), pass_id=1)
r.add_static(P.asset("ground", P.plane((500, 500))))
r.add_distant_light(direction=(-0.3, 0.2, -1.0), intensity=3.0)

r.set_camera_poses("front", c2w, convention="opengl")   # (N,4,4), or pos (N,3) + quat_wxyz (N,4)
r.set_body_poses(cube, pos, quat_wxyz)                  # torch tensors, any device
out = r.render()
out["rgb"]          # (N, K, H, W, 3) uint8, cuda (exposure, then tonemap: "srgb" by default)
out["depth"]        # (N, K, H, W, 1) float32, distance to image plane, inf = no hit
out["instance_id"]  # (N, K, H, W, 1) int32, the pass_id of the first hit (0 = background)
```

Other outputs: `rgb_hdr` (linear x `exposure`), `rgb_linear`, `rgba_linear`, `distance_to_camera`,
`normals` (world), `position`, `albedo`. `BatchRenderer(exposure=..., tonemap=...)` sets the color
transform: `tonemap` is `"srgb"` (clip + sRGB), `"aces"` (Isaac RTX's default), `"reinhard"` or
`"clamp"` (linear); `CameraSpec.exposure` / `render_cameras(exposure=...)` set it per camera. Camera conventions: `opengl`/`usd`, `opencv`/`ros`, `world` (Isaac Lab). Cameras with
different resolutions render in separate launches; the result is then keyed per camera name.

Envs are isolated (`isolate_envs=True`, the default): env i's cameras see the bodies spawned in
env i plus shared objects (`add_static`) and shared lights (added without `env_id`), however close
the envs are. Other envs neither show up nor cast shadows or light. `add_static(..., env_id=i)`
and `add_light(..., env_id=i)` tie props and lights to one env; `isolate_envs=False` shows every
env in every camera. `render_cameras(..., env_ids=...)` takes the env per camera (-1: sees all).

**Temporal accumulation** (for fixed cameras): `BatchRenderer(..., animate_seed=True,
accumulation=cb.TemporalAccumulation())` keeps a running sum of earlier frames' samples per film
pixel. Pixels whose content did not change take `static_spp` (default 1) new samples per frame and
converge up to `max_samples` (64) samples of history; pixels that change are rendered fresh at the
renderer's `spp`. What counts as changed is exact, not an image heuristic: the kernel flags every
pixel whose camera ray, mirror-like reflection or direct shadow ray hit an object that moved
(more than `motion_epsilon`, 1 mm) since the previous frame, and the renderer drops those pixels'
history in that frame and the next one (the latter covers what the object left behind). Rough
reflections of moving objects and their occlusion of the dome light only cap history at
`fade_samples` (16). A camera that moves drops its tile's history (wrist cameras gain nothing),
and so do scene changes and `r.reset_history(env_ids)`. OIDN runs on the accumulated image every
frame. `render_cameras(..., spp=...)` takes a sample count per camera (e.g. fewer for a wrist
camera that has no history to reuse); `r.accumulation_stats` reports the last frame's per-camera
sample counts and resets. It pays where most of a fixed camera's view is unaffected by moving
objects: on the quality-matched benchmark, far from the moving arm 8 spp with accumulation beats a
64-spp render, but within ~32 px of it the gain is small. Results: [results_summary.md](results_summary.md); design: `python/cycles_batch/accumulation.py`.

**Engine options** change speed, not images, and are on by default (all but `wide_bvh`). Each
is a `BatchRenderer` argument with an environment variable that overrides it for A/B runs (also under Isaac Lab):

| argument (default) | environment override | what it does |
|---|---|---|
| `bvh_refit=32` | `CYCLES_BATCH_BVH_REFIT=0` | pose updates refit the top-level BVH and upload only that; a full build every 33rd update |
| `single_pass=True` | `CYCLES_BATCH_SINGLE_PASS=0` | one wavefront pass per render instead of Cycles' "1 sample, then the rest" |
| `tuned_bvh=True` | `CYCLES_BATCH_TUNED_BVH=0` | mesh BVHs with spatial splits and at most 2 triangles per leaf |
| `merge_parts=True` | `CYCLES_BATCH_MERGE_PARTS=0` | the meshes of one rigid body become one mesh |
| `wavefront_scale` (4 from 64 GiB of GPU memory, else 2) | `CYCLES_BATCH_WAVEFRONT_SCALE=1` | path states, as a multiple of Cycles' own count (about 1.4 GiB per step of 1 on an H200) |
| `dense_paths=True` | `CYCLES_BATCH_DENSE_PATHS=0` | with per-pixel sample counts (accumulation, per-camera spp), only samples that are taken get a path state |
| `ray_refill=True` | `CYCLES_BATCH_RAY_REFILL=0` | rays are traced by persistent threads: a warp takes paths from a counter, and a thread whose ray is done takes the next one instead of waiting for the longest ray of its warp (CUDA; off with `KERNEL_FEATURES=all`) |
| `shadow_alloc=True` | `CYCLES_BATCH_SHADOW_ALLOC=0` | the threads of a warp that branch off shadow paths take their states with one counter update and get consecutive ones, so the writes that follow share cache lines (CUDA) |
| `compact_states=True` | `CYCLES_BATCH_COMPACT_STATES=0` | path states are compacted before a shading launch that less than half of them take part in, not only when camera paths are added (CUDA) |
| `light_tree_auto=True` | `CYCLES_BATCH_LIGHT_TREE_AUTO=0` | no light tree while the scene has one light and no emissive material: there is nothing to choose, and the tree's traversal is paid per shade |
| `env_roots=True` | `CYCLES_BATCH_ENV_ROOTS=0` | the top level of the BVH2 gets a subtree per env, and a ray starts in its own env's subtree instead of searching one tree over the objects of all envs (CUDA, with `ray_refill`) |
| `wide_bvh=0` | `CYCLES_BATCH_WIDE_BVH=1`, `2` or `3` | off by default: an 8-wide compressed tree next to the BVH2, for the shadow rays (1), the closest-hit rays (2) or both (3). Shadow rays take 11–14% less time in it and closest-hit rays 1–6% more. With 1 the path tracing takes 1–4% less time and the refit of the tree's own top level gives that back in the scene update: no gain in steps on the benchmark scene. With 2 or 3, a ray that meets two surfaces at exactly the same distance may report the other one (CUDA, with `ray_refill`) |

The first six make the step 1.3–1.9x faster on the quality-matched benchmark and the ray
refill another 1.1–1.4x; the last three, with the lean shader set of the build, make surface
shading 36% faster and the step another 1.1–1.2x from 64 envs up (1.04–1.15x at 16); the per-env
subtrees take 8–9% off the ray kernels' time and make the step another 1.02–1.05x at 256 and 1024
envs (1.00–1.03x at 64; not resolved at 16)
([results_summary.md](results_summary.md)). To see where a frame goes, run with `CYCLES_BATCH_LOG_LEVEL=info` (scene update and
path tracing ms per render; add `CYCLES_DEBUG_PER_KERNEL_PERFORMANCE=1` for the time of each
kernel, which syncs after every launch: use it for shares, not for totals) and summarise the log
with `benchmarks/engine_log_summary.py`.

## Isaac Lab 3.x: native camera renderer (recommended)

Cycles plugs into Isaac Lab 3.0's renderer interface (`isaaclab.renderers.BaseRenderer`, the same
interface as Newton Warp, OVRTX and Isaac RTX). Environment code keeps using plain `CameraCfg`
sensors; only `renderer_cfg` changes:

```python
from cycles_batch.isaaclab_renderer import CyclesRendererCfg

front = CameraCfg(prim_path="{ENV_REGEX_NS}/FrontCam", width=128, height=128,
                  data_types=["rgb", "distance_to_image_plane", "instance_segmentation"],
                  spawn=sim_utils.PinholeCameraCfg(...), offset=CameraCfg.OffsetCfg(...),
                  renderer_cfg=CyclesRendererCfg(spp=16, denoise=True))
...
rgb = scene["front"].data.output["rgb"].torch   # (N, H, W, 3) uint8, CUDA
```

- All cameras with equal `CyclesRendererCfg` share one renderer and one resident Cycles scene; every
  env x camera of a resolution is one tile of a single film, rendered in one launch.
- Outputs: `rgb`, `rgba`, `rgb_hdr`, `albedo`, `depth` / `distance_to_image_plane`,
  `distance_to_camera`, `normals`, `instance_segmentation` (colorized like Isaac's other renderers,
  with `info["instance_segmentation"]["idToLabels"]` mapping colors to env-specific prim paths).
  `depth_clipping_behavior` is honoured. No `semantic_segmentation` / `motion_vectors` yet.
- The scene is built from the scene's **clone plan** (like OVRTX): each cloned asset's source
  geometry is converted once and instanced per env; every rigid body published by the physics
  `SceneDataProvider` is matched to its source and moved each frame by one GPU gather. Works with
  **PhysX (Kit)** and **Newton (MuJoCo-Warp, no Kit)**; the other envs need not exist in USD.
- **Per-env isolation** (`isolate_envs=True`, default), like Isaac RTX's default per-env scene
  partitioning: a camera of env i sees env i's prims and lights plus everything outside the env
  namespace (ground, dome, global lights). The env of each instance comes from the clone plan, the
  env of each camera view from its prim path.
- **Colors as Isaac RTX renders them** (`tonemap="auto"`, `exposure=None`): each camera's exposure
  comes from its prim (`exposure:fStop/time/iso/responsivity`, RTX's physical camera model), UsdLux
  intensities are converted to RTX's units, and `rgb` is encoded the way RTX encodes that camera:
  ACES + sRGB (per RTX's `/rtx/post/tonemap` settings), or clipped linear if the camera also asks
  for `rgb_hdr`. `rgb_hdr` matches RTX's HdrColor. Stages without a dome light get RTX's ambient
  light (black sky). Details and measurements: "Color parity" in [design.md](design.md).
- **Cameras on moving bodies follow the body**, as in Isaac RTX (which reads the camera prim's
  Fabric transform): a camera prim under a physics body, such as a wrist camera under
  `panda_hand`, renders from the body's current pose times the camera's authored offset. Isaac
  Lab's own `CameraData.pos_w` / `quat_w_ros` lag such a camera unless
  `CameraCfg.update_latest_camera_pose=True` (default False); the renderer does not rely on them.
  Under Newton only env 0's camera prim exists in USD, so view i follows env i's copy of the body.
- **Temporal accumulation and per-camera samples**:
  `CyclesRendererCfg(spp=6, denoise=True, accumulation=CyclesAccumulationCfg(), camera_spp={"wrist_cam$": 2})`
  reuses samples on fixed cameras (see "Temporal accumulation" above; every field of
  `TemporalAccumulation` is a field of `CyclesAccumulationCfg`) and renders cameras whose prim
  path matches a `camera_spp` regex (first match) at their own sample count. `reset(env_ids)`
  (Isaac Lab's env reset) drops those envs' history.
- Instance colors are Isaac's `random_color_from_id`, made unique: Isaac's hash repeats colors
  from ~2.6k ids on, which would merge two prims in `idToLabels`.
- The Cycles core is built against oneTBB 2021.13 (Kit's version), so `cycles_batch` imports fine
  after Isaac Sim starts — required, since Isaac Lab creates renderers lazily.

End-to-end check (physics vs render consistency, output contract, renderer sharing, no pixel of
another env's prims in any camera, wrist camera pose = hand pose x mount offset; with
`--rtx_compare`, depth of both cameras and color vs Isaac RTX through the same camera prims, `--fstop 10` for a darker exposure; `--physics_engine newton` for the Kit-less path; `--env_spacing 2` packs envs so neighbours
would be in view; `--no_isolate` renders them):

```bash
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python python examples/isaaclab_native_renderer.py --num_envs 16 --check
```

With Newton physics (no Kit) the same checks pass (16 envs at 2 m spacing) and physics takes 0.9 ms/step.
With several cameras, set `lazy_sensor_update=False`; otherwise each camera's `.data` access
triggers its own launch.

## Isaac Lab bridge (Isaac Lab 2.x or 3.x, no renderer interface needed)

`cycles_batch.isaac.IsaacLabBridge` reads poses from `scene.rigid_objects` / `articulations`
directly and offers a `TiledCamera`-like sensor. Import it after Isaac Sim starts (it imports `pxr`).

```python
from cycles_batch.isaac import IsaacLabBridge, CyclesTiledCamera, advance   # after the app launches

bridge = IsaacLabBridge(env.scene, [
    cb.CameraSpec("wrist", 128, 128, fov_deg=None,            # None -> intrinsics from the USD camera
                  prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam", convention="usd"),
], spp=16, denoise=True, outputs=("rgb", "depth"), device="cuda:0")
cam = CyclesTiledCamera(bridge, "wrist", data_types=("rgb", "distance_to_image_plane"))

for step in range(T):
    env.step(actions)
    advance(bridge)              # one render per step for all sensors on the bridge
    cam.update(dt)
    rgb = cam.data.output["rgb"]  # (N, H, W, 3)
```

The bridge loads env_0's geometry from the stage once and instances it per env. It tracks every
`scene.rigid_objects` root, every `rigid_object_collections` body and every articulation link
(flat or nested link prims), clones non-physics env props by env origin, adds geometry outside
`/World/envs` once, and converts UsdLux lights. A camera prim under a link follows that link;
`CameraSpec.offset` mounts a camera on any prim like Isaac Lab's `OffsetCfg`. Colors default to
an Isaac RTX `rgb` camera's (RTX's tonemap, exposure from the camera prim).

End-to-end run and checks (wrist camera = hand pose × offset; rendered objects agree with
physics poses; sensor wrapper; with `--rtx_compare`, per-pixel depth and color vs Isaac RTX):

```bash
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=python python examples/isaaclab_bridge_demo.py \
    --num_envs 16 --check --profile [--rtx_compare] [--no_isolate] [--denoise]
```

## Limits

- **Tested hardware.** The current engine has run on an H200 only. An RTX A6000 ran the
  renderer up to 2026-12-23, before the ray-traversal, shading and per-environment-tree work.
  Kernels build for A100, A6000, L40S, H100 / H200 and Blackwell GPUs; all but the H200's are
  unverified, and thresholds and launch sizes were tuned on the H200. Run the test suite on your
  GPU first.
- **Materials.** UsdPreviewSurface and OmniPBR are converted to Cycles' Principled BSDF. The
  default kernels have no volumes, hair, subsurface scattering or motion blur; a scene that
  needs one raises an error, and `KERNEL_FEATURES=all LEAN_SHADERS=0` builds them in.
- **Outputs.** No `semantic_segmentation` or `motion_vectors` yet.
- **Speed claims** hold for the benchmark scene and its quality metric; see
  [results_summary.md](results_summary.md).
- **No wheels are published yet**: build from source. `scripts/release/build_wheel.py` makes a
  self-contained wheel from a build ([development.md](development.md), "Wheels").
