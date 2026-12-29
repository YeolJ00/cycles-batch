# cycles-batch

Batched path-traced camera rendering for robot-learning simulation on NVIDIA GPUs without
ray-tracing cores (H100 / H200 class). Physics stays in Isaac Lab; the cameras are rendered by a
patched [Cycles](https://www.cycles-renderer.org/) on CUDA. **N environments × K cameras are
drawn in one launch as tiles of a single film** and come back as `(N, K, H, W, C)` CUDA tensors
without a host copy. It also runs without Isaac Lab, on plain meshes and poses.

> Research code, version 0.1.0. The current engine has been run on an H200 only (see
> [Limits](#limits)). Interfaces may change.

## Why

GPUs built for AI training have no ray-tracing cores. Isaac Sim's RTX renderer runs on them, but
slower than on a workstation GPU that has such cores. Cycles' CUDA backend path-traces without
them, but it renders one camera of one scene at a time. This project turns Cycles into a batch
renderer for many environments, makes it follow Isaac RTX's cameras and colors, and then makes
it fast:

- **One launch for everything.** All environments and cameras are tiles of one film; each
  camera sees only its own environment, checked in the kernel.
- **Samples where they are needed.** Static pixels of fixed cameras accumulate over frames and
  each camera has its own sample count. What counts as changed is exact: the kernel flags the
  pixels that a moving object affects.
- **Engine work.** Top-level BVH refit, dense path states, ray kernels with persistent threads,
  a BVH subtree per environment, tighter shading.
- **Isaac Lab backend.** A renderer for Isaac Lab 3.0's `CameraCfg` sensors, for PhysX and
  Newton, with depth, normals and segmentation.

## Results in short

Milliseconds per simulation step (physics plus `rgb` for every camera) on one H200, with two
128 × 128 cameras per environment, a moving Franka arm and ten SimReady props per environment,
at the frame quality of Isaac RTX's default mode or better:

| environments | stock Cycles | cycles-batch | Isaac RTX default, same H200 | Isaac RTX default, RTX A6000 |
|---|---|---|---|---|
| 16 | 123.8 | 31.3 | 67.6 | 47.8 |
| 64 | 381.2 | 50.9 | 151.2 | 93.6 |
| 256 | 1,372.8 | 132.7 | 485.5 | 296.2 |
| 1024 | 4,664.7 | 443.2 | 1,620.8 | 938.7 |

That is 4 to 10x faster than stock Cycles on the same GPU, 2.2 to 3.7x faster than Isaac RTX
on that GPU, and 1.5 to 2.2x faster than Isaac RTX on an RTX A6000. At 1920 × 1080 a step with
two cameras takes 72 ms where Isaac RTX default takes 159 ms on the same H200. "Equal quality"
means PSNR against each renderer's own converged image, on one scene: the method, the split of
the factor, the full HD numbers and the limits are in
[docs/results_summary.md](docs/results_summary.md).

## Requirements

- Linux x86-64 and an NVIDIA GPU of compute capability 8.0 or newer with a current driver.
- To build: a CUDA toolkit 12.x (12.8 or newer for Blackwell GPUs; developed with 12.9), git,
  git-lfs, cmake, ninja, a C++ compiler, and a Python 3.11 or 3.12 (3.10 is untested) with
  `nanobind`, `numpy` and a CUDA build of `torch`.
- Optional: `usd-core` (or Isaac Sim's `pxr`) for USD scenes; Isaac Sim and Isaac Lab for the
  Isaac Lab backend (developed with Isaac Sim 6.2 and Isaac Lab 3.0).

## Build and install

```bash
git clone https://github.com/YeolJ00/cycles-batch.git && cd cycles-batch
conda create -p ./env -c conda-forge python=3.11 git-lfs cmake ninja nanobind numpy pillow
./env/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
./env/bin/pip install usd-core pytest
PYTHON=./env/bin/python CUDA_HOME=/usr/local/cuda scripts/build.sh
./env/bin/pip install -e .
./env/bin/python -m pytest -q          # needs a GPU; CYCLES_BATCH_TEST_DEVICE=cpu runs on the CPU
```

For Isaac Lab, build with that environment's Python instead (`PYTHON=<isaac lab python>`) and
run `pip install -e .` there.

`scripts/build.sh` clones Cycles at the pinned commit, applies `patches/cycles-batch.patch`,
downloads Cycles' precompiled libraries (about 2.4 GB) and builds the native module and the CUDA
kernels: about 15 minutes, plus 2 minutes per GPU architecture. By default it builds kernels for
the GPUs it finds in the machine. `CUDA_ARCHS="sm_86;sm_90"` chooses them by hand and
`CUDA_ARCHS=release` builds the release set (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`,
`sm_120`: A100, A6000 / RTX 30, L40S / RTX 40, H100 / H200, B200, RTX 50). OptiX is off. The
kernels are compiled without nvcc's split compilation and with a reduced feature and shader
node set (`KERNEL_FEATURES=all` and `LEAN_SHADERS=0` build everything): see "Design notes".

A first render without Isaac Lab:

```bash
./env/bin/python examples/demo_grid.py --num-envs 16 --res 128 --spp 16 --denoise --out grid.png
./env/bin/python scripts/gpu_check.py --device cuda:0      # checks on a new GPU, JSON report
```

## Use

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
64-spp render, but within ~32 px of it the gain is small. Results: [docs/results_summary.md](docs/results_summary.md); design: `python/cycles_batch/accumulation.py`.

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
([docs/results_summary.md](docs/results_summary.md)). To see where a frame goes, run with `CYCLES_BATCH_LOG_LEVEL=info` (scene update and
path tracing ms per render; add `CYCLES_DEBUG_PER_KERNEL_PERFORMANCE=1` for the time of each
kernel, which syncs after every launch: use it for shares, not for totals) and summarise the log
with `benchmarks/engine_log_summary.py`.

### Isaac Lab 3.x: native camera renderer (recommended)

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
  light (black sky). Details and measurements under "Color parity" below.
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

### Isaac Lab bridge (Isaac Lab 2.x or 3.x, no renderer interface needed)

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

## Design notes

- **Tiled cameras in the kernel.** `camera_sample()` switches to `camera_sample_tiled()` when
  `KernelCamera.tiled_tile_width > 0`. The tile index is computed from the integer pixel, and each
  tile reads its own pinhole camera from a `tiled_cameras` kernel array. Cycles samples the pixel
  filter by importance (no splatting), so pixels never mix across tiles; jitter past a tile edge
  only widens that tile's own frustum. The depth pass looks up the pixel's tile camera
  (`camera_tiled_z_depth`).
- **Denoising never mixes environments.** With `denoise=True` each tile gets a guard band
  (`denoise_guard_px`, default 16) made only of its own view. The whole film is denoised in one
  OIDN call (fast) and the guard bands are cropped. Tested: a black env next to bright envs stays
  black. Since 2026-12-23 the band mirrors the tile's own pixels instead of being traced: at 128²
  a traced band is 1.56x the pixels. PSNR changes by at most 0.15 dB per view; the outer 8 px of
  the moving wrist view lose 0.4–0.6 dB. `denoise_guard_render_px=16` restores the traced band.
- **Lean CUDA kernels.** `scripts/build.sh` compiles the kernels without the Cycles features this
  library never uses (hair, volumes, subsurface, motion blur, MNEE, ...). Images are equal to
  4e-7. A scene that needs a missing feature raises an error; `KERNEL_FEATURES=all` builds all.
  Since 2026-12-24 the kernels also have only the shader nodes that this library's materials,
  lights and backgrounds compile to (25 of Cycles' 102 node types) and the Principled BSDF
  without the layers it leaves off (sheen, coat, transmission, subsurface, thin film,
  anisotropy, diffuse roughness), and surface shading runs 16 warps per multiprocessor instead
  of 12. Against the full shader set, 14 of 1.66M color values differed by more than 1e-4 in a
  test render (float rounding that sends a path another way); depth and ids are identical. The
  core checks every compiled graph and raises an error for anything outside the set;
  `LEAN_SHADERS=0 scripts/build.sh` builds the full set (`BatchCore.lean_shaders` tells which
  one a build has).
- **Kernels are built without nvcc's split compilation.** Cycles' CMake adds `--split-compile=0`
  when it builds at most two architectures with CUDA 12.9 or newer. nvcc then optimises the
  module in pieces, and `shade_surface`, over a third of the kernel time, came out 12% slower on
  an H200, and 33% slower after an unrelated kernel was added to the file. `scripts/build.sh`
  passes `-DWITH_CYCLES_CUDA_BUILD_SERIAL=ON`, which drops the flag. Time kernel changes only
  with cubins built this way.
- **A frame costs what changed.** Between frames only poses change, so the scene update refits
  the top-level BVH in place and uploads those node ranges (`BVH2::batch_refit_top_level`,
  `device_vector::copy_to_device_range`); mesh trees, primitive arrays and attribute tables stay
  on the GPU. A full top-level build runs every `bvh_refit + 1` updates and whenever an object
  enters or leaves the tree. Scene update at 256 envs: 47 → 7 ms.
- **Dense path states.** Per-pixel sample counts make most scheduled samples no-ops (78% with
  accumulation on the benchmark). Cycles would still give each one a path state, so a kernel
  (`integrator_batch_sample_array`) first lists the samples that pixels take and
  `integrator_init_from_camera` starts paths from that list into consecutive states. Shadow
  catchers and baking keep Cycles' own scheduling.
- **Per-env isolation in the kernel.** Envs share one world at their Isaac Lab origins, like
  Isaac Lab itself. Objects (`KernelObject.env_id`) and tile cameras (`KernelTiledCamera.env_id`)
  carry an env id, -1 meaning shared. A path's env follows from its film pixel (the tile's
  camera), so camera rays, bounces, shadow and volume rays all carry it (`Ray.env_id`, default
  -1). BVH2 traversal skips a whole instance of another env at the instance push, before
  descending into it; lights of other envs are skipped when hit and rejected after next-event
  sampling (the light tree already favours nearby, i.e. same-env, lights, so the estimate stays
  unbiased and the cost is small). It is free in practice: isolated renders are ~5% faster than
  non-isolated ones because rays stop hitting neighbours. Cycles light linking couldn't do this:
  at most 64 sets (`uint64` masks). OptiX would need the same check in its any-hit/instance
  masks; it is off here anyway.
- **oneTBB compatibility.** One `libtbb.so.12` serves a process, and Kit ships oneTBB 2021.13 while
  Cycles' prebuilt libraries are 2022. The core is compiled against 2021.13 headers with Embree
  (CPU BVH only) and OpenVDB (volumes) disabled, so it runs on either runtime and import order
  does not matter; `tests/test_tbb_compat.py` checks every linked library's TBB symbols against the
  2021.13 runtime.
- **Zero-copy readback.** Cycles uses the CUDA primary context, so torch device pointers are valid
  for Cycles' film-convert kernels and OIDN. Passes are written directly into torch tensors.
- **Gotcha, fixed.** Cycles' inline socket setters (`Background::set_shader`,
  `Object::set_geometry`) silently bind a pointer to `Node::set(..., bool)` when the pointee
  class is incomplete in that translation unit. `batch_core.cpp` includes the complete node types first.
- **Color parity with Isaac RTX.** Measured on Isaac Sim 6.2 / Isaac Lab 3.0 by rendering the same
  camera prim with RTX's HdrColor and LdrColor AOVs and with Cycles, over light sweeps and per
  light type (probe scripts: dome, distant, sphere, rect, disk, none):
  - *Exposure.* RTX writes HdrColor = luminance [nits] x E with a physical camera model on the
    camera prim: E = `exposure:time` x `exposure:iso`/100 x `exposure:responsivity` /
    `exposure:fStop`^2. Kit authors f/5, 1/50 s and responsivity 1.1027 (ISO 100), so E ≈ 8.8e-4.
    Halving the f-number or quadrupling the ISO multiplies HdrColor by 4; ISO 0 turns the stage off
    (E = 1); the `exposure` (EV) attribute does nothing. Cycles reads the same attributes per camera
    (`usd.rtx_camera_exposure`).
  - *Tonemap.* An RTX `rgb` camera outputs sRGB(ACES(HdrColor)) with Narkowicz's per-channel ACES
    fit, 0.1–0.3 LSB mean error over a 2^-6…2^4 light sweep. `/rtx/post/tonemap/op` 2 (Reinhard)
    and 1 (no curve), and `enableSrgbToGamma`, change it as expected. **If the same camera also
    requests `rgb_hdr`, RTX's `rgb` becomes round(255 x clip(HdrColor)): linear, no curve**, exact to
    1 LSB. This is per render product; another camera on the same prim keeps ACES.
    `CyclesRendererCfg(tonemap="auto")` mirrors both (`renderer.encode_ldr`).
  - *Light units.* Cycles works in nits/683 (the exposure carries the 683). Dome, sphere, rect and
    disk intensities are emitted luminance in both renderers: a visible dome matches exactly, and
    lit surfaces come out 0.94–0.97 (shading, below). RTX lights a surface facing a distant light
    with irradiance π x intensity, so distant lights get x π.
  - *Ambient light.* RTX always adds `/rtx/sceneDb/ambientLightColor` x `ambientLightIntensity`
    (default 0.1 gray), whatever other lights exist. It acts as a uniform, occluded environment of
    ≈ 2540 nits per unit that only diffuse surfaces see: metals and the visible sky do not change
    with it. Without a dome light the sky is black. Cycles adds the same through its world shader,
    for diffuse bounces only (`BatchRenderer.set_ambient`).
  - *Albedo.* RTX's `albedo` is linear (0.96 x base color); so is Cycles' (sRGB only with
    `tonemap="srgb"`).
  - Result, Cycles `rgb` vs RTX `rgb` (A6000, 64 spp denoised, `tonemap="auto"`):

    | scene | mean abs error | PSNR | linear RTX / Cycles |
    |---|---|---|---|
    | demo (8 envs, Franka, dome + sun), RTX default exposure | 2.6/255 | 32.8 dB | 0.954 |
    | same, `--fstop 10` (mid-tones) | 5.2/255 | 29.2 dB | 0.959 |
    | same through the bridge | 2.7/255 | — | 0.95 |
    | SimReady kitchen island, 1280×800, 512 spp: wide / close-up / top | 2.8 / 4.9 / 4.9 /255 | 32.3 / 28.5 / 29.7 dB | |
    | cubes: dome / sun / sphere / no light (ambient only)¹ | 4.0 / 3.5 / 3.7 / 3.8 /255 | 30–33 dB | 0.936–0.951 |
    | demo, plain sRGB instead (`--tonemap srgb`) | 12.2/255 | 25.7 dB | |

    ¹ Diffuse cubes, measured before the ambient light was restricted to diffuse bounces.

  - What remains is lighting/shading, not the color pipeline. Each renderer's own frame-to-frame
    difference is ~42 dB (38 dB at f/10), far above the 30–33 dB between them. Pixels within 1 px of an
    edge (DLSS vs a 1.5 px Blackman-Harris filter) are ~25% of the image and carry 34–55% of the
    squared error. Lit surfaces are 1–4% brighter in Cycles; RTX's diffuse is 0.96 x base color, and
    the visible dome matches exactly. **Shadows (the darkest 10% of pixels, e.g. under the table)
    are ~22% darker in RTX**: the largest smooth difference, cause still open. Setting
    `/rtx/ambientOcclusion/enabled=false` or `/rtx/rtpt/maxBounces=8` through `--kit_args` left
    RTX's images byte-identical. RTX's DLSS/TAA also ghosts moving parts and softens textures.
    `light_scale=0.945` trades a 5% darker sky for closer surfaces (bridge: 2.3/255, ratio 0.99).
- **Pixel filter gotcha, fixed.** Cycles' `Integrator::use_pixel_jitter` is not filtering: it
  shifts every sample of a frame by one random sub-pixel offset (for temporal upscalers). With it
  on, images were not anti-aliased and were shifted per frame, which showed up as a 27 mm median
  depth error against RTX. It is now always off; the film's filter table importance-samples the
  pixel and sample 0 (which writes depth and ids) is the exact pixel center, as tested.
- **USD material inputs.** Isaac Lab 3.x robot assets connect UsdPreviewSurface inputs to the
  Material's interface inputs; values are resolved with `GetValueProducingAttributes`. Remote
  textures (http(s) or Isaac Lab's `/tmp/https/...` mirror) are fetched once into
  `~/.cache/cycles_batch/assets`. OmniPBR follows its MDL: roughness and metallic are
  `lerp(constant, texture or ORM channel, *_texture_influence)` (influence defaults to 0), and normal
  maps are DirectX-style unless `flip_tangent_v` is false (it defaults to true). SimReady assets use
  both conventions.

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
  [docs/results_summary.md](docs/results_summary.md).
- **No wheels are published yet**: build from source. `scripts/release/build_wheel.py` makes a
  self-contained wheel from a build ([docs/development.md](docs/development.md), "Wheels").

## More

- [docs/results_summary.md](docs/results_summary.md): measurements, method and limits.
- [docs/development.md](docs/development.md): how the patch is organised, conventions, how to
  measure.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Cycles is developed by the Blender
Foundation and the Cycles contributors under Apache-2.0; this project is not affiliated with or
endorsed by them, or by NVIDIA. Software the build downloads is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
