# Design notes

How the renderer is built and why, and what was measured on the way. [usage.md](usage.md) says how to use it.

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
