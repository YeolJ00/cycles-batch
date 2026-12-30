# Results

All speed numbers are from one NVIDIA H200 (driver 580, CUDA 12.9, Isaac Sim 6.2, Isaac Lab 3.0),
with nothing else running on the GPU, in December 2026. Isaac RTX was also timed on an RTX A6000
with the same scene. Read the limits at the end before quoting a number.

## What is compared

- **Scene.** Per environment: a kitchen island, ten NVIDIA SimReady props and a Franka arm, under
  a uniform sky and a sun. Two cameras per environment: one fixed in front, one on the wrist.
- **Step.** One simulation step of an RL-style loop: physics, then all cameras of all
  environments rendered to `rgb`. The robot moves every step. Times are medians in ms per step.
- **Stock Cycles.** Cycles as it comes on the same GPU, inside the same tiled pipeline: the
  full kernel set, Cycles' own scheduling, every engine option of this project off, one sample
  count for all cameras, and the denoiser's guard band path-traced. Where its sample count has
  a fraction (10.6, 14.4), that is the count at which its score meets Isaac RTX default's, and
  its time is interpolated between the measured counts on either side (10 and 11 samples per
  pixel at 128 x 128, 10 and 16 at full HD).
- **Isaac RTX default.** What Isaac Lab runs headless by default: real-time path tracing with
  DLSS (quality mode: about two thirds of the resolution, then upscaled), one light sample,
  three bounces. DLAA is the same at full resolution.
- **Equal quality.** A renderer's frame is scored by PSNR against that renderer's own converged
  image of the same pose (Cycles: thousands of samples per pixel; RTX: the pose held for 96
  frames). The score measures noise, blur and lag of the frame a policy would get. It does not
  say whose converged image is the better picture. Settings are compared when this renderer's
  scores are at least RTX's on the fixed camera, on its pixels where the robot moved, and on
  the wrist camera.

## Many small cameras (the case this renderer is built for)

16 to 1024 environments, two 128 x 128 cameras each, ms per step:

| environments | stock Cycles | cycles-batch | Isaac RTX default, same H200 | Isaac RTX default, RTX A6000 |
|---|---|---|---|---|
| 16 | 123.8 | 31.3 | 67.6 | 47.8 |
| 64 | 381.2 | 50.9 | 151.2 | 93.6 |
| 256 | 1,372.8 | 132.7 | 485.5 | 296.2 |
| 1024 | 4,664.7 | 443.2 | 1,620.8 | 938.7 |

- Against stock Cycles: 4.0 / 7.5 / 10.3 / 10.5x faster.
- Against Isaac RTX default on the same H200: 2.2 / 3.0 / 3.7 / 3.7x faster. Against Isaac RTX
  default on an RTX A6000, which has RT cores: 1.5 / 1.8 / 2.2 / 2.1x faster.
- Frame quality at these settings (fixed camera / its pixels where the robot moved / wrist
  camera): cycles-batch 36.1 / 28.7 / 32.3 dB, Isaac RTX default 35.8 / 27.1 / 31.9 dB.
- The cycles-batch setting: 10 samples per pixel where something changed, temporal accumulation
  on the fixed camera, 2 samples per pixel on the wrist camera, OIDN, 4 bounces:
  `CyclesRendererCfg(spp=10, denoise=True, accumulation=CyclesAccumulationCfg(), camera_spp={"wrist_cam$": 2})`.
  Stock Cycles needs 10.6 samples per pixel on every pixel for the same score on the fixed camera.

Where the factor over stock Cycles comes from, at 256 environments (10.3x):

| part | factor | what it is |
|---|---|---|
| kernel build | 1.45x | CUDA kernels compiled with only the features and shader nodes this renderer uses, without nvcc's split compilation |
| sampling | 3.2x | static pixels of fixed cameras accumulate over frames, the wrist camera has its own sample count, the denoiser's guard band is mirrored instead of traced |
| engine | 2.2x | top-level BVH refit, dense path states, persistent-thread ray kernels with triangles in traversal order, a BVH subtree per environment, shadow-path allocation, state compaction |

With the samples held equal (11 per pixel on both cameras, so no gain from sampling) the same
steps take 41.2 / 98.9 / 335.5 / 1,163.9 ms against 127.8 / 391.9 / 1,418.1 / 4,823.0 ms for
stock Cycles: 3.1 to 4.2x.

## Full HD cameras

One environment, the front and the wrist camera at 1920 x 1080, 8 bounces, ms per step:

| at Isaac RTX default's frame quality, robot moving | ms per step |
|---|---|
| cycles-batch: 16 spp where something changed, accumulation, wrist camera 4 spp | 71.6 |
| stock Cycles, 14.4 spp on both cameras | 442 |
| Isaac RTX default, same H200 | 159.2 |
| Isaac RTX DLAA, same H200 | 278.1 |

Frame quality behind that table, PSNR in dB against each renderer's converged image, mean of two
poses (whole frame / pixels where the robot moved):

| frame | front camera | counter close-up | wrist camera |
|---|---|---|---|
| cycles-batch, real-time setting above | 46.5 / 40.4 | 46.6 / 40.8 | 41.6 |
| Isaac RTX default | 45.4 / 35.2 | 41.2 / 36.7 | 40.5 |
| Isaac RTX DLAA | 45.3 / 34.3 | 41.6 / 37.5 | 40.4 |
| cycles-batch, single frame, 16 spp + OIDN | 45.9 / 41.1 | 45.3 / 45.9 | 45.1 |
| 64 spp | 49.1 / 46.1 | 48.9 / 49.4 | 47.9 |
| 1024 spp | 55.0 / 53.4 | 54.6 / 54.1 | 52.8 |

Single frames without history, both cameras, with the samples held equal:

| samples per pixel + OIDN | stock Cycles | cycles-batch | faster by |
|---|---|---|---|
| 16 | 483 ms | 214 ms | 2.3x |
| 64 | 1.71 s | 752 ms | 2.3x |
| 256 | 7.01 s | 2.97 s | 2.4x |
| 1024 | 28.5 s | 11.9 s | 2.4x |

The equal-samples factor is smaller than at 128 x 128 mostly because the guard band that stock
Cycles traces is 56% more pixels on a 128 x 128 tile and 5% on a full HD one. No RTX A6000 was
timed at this size.

## Agreement with Isaac RTX

- **Geometry.** Through the same USD camera prims, depth agrees with Isaac RTX to a median of
  0.02 mm for the fixed camera and 0.00 mm for the wrist camera on the moving hand; all pixels
  are within 1 cm.
- **Color.** Exposure, tonemap, light units and ambient light follow Isaac RTX's camera pipeline
  ([design.md](design.md), "Color parity"). On the demo scene `rgb` is within 2.6/255 mean absolute error of
  RTX's (PSNR 32.8 dB). The largest remaining difference: the darkest tenth of the pixels is
  about 22% darker in RTX, cause not found.
- **Isolation.** A camera sees its own environment and shared objects only; the test suite
  checks that no pixel of another environment appears, also with environments packed closely.

## Limits

- One scene family and one lighting. Other scenes (many lights, heavy textures, large meshes)
  will shift every number.
- Equal quality means PSNR against each renderer's own converged image. No perceptual metric
  and no downstream policy training were compared.
- The current engine has run on an H200 only. An RTX A6000 ran the renderer up to 2026-12-23,
  before the ray-traversal, shading and per-environment-tree work; kernels are built for A100,
  A6000, L40S, H100/H200 and Blackwell GPUs, and all but the H200's are unverified.
  Thresholds and launch sizes were tuned on the H200.
- At 16 environments a step varied by 8 to 19% between runs for a reason outside path tracing
  that was not found; differences of a few percent are not resolved there.
- With temporal accumulation, a frame's quality depends on when its history was last dropped.
  A prop that starts to move after a rest drops its environment's history (in the benchmark
  about once per environment in 240 frames); the frames right after are plain frames of the
  setting's sample count (about 1 dB lower at 1920 x 1080). The full HD scores above are from
  a frame with a full history; right after a drop the front camera scored 45.9 dB.
- Full HD quality was scored on two poses of one environment.

## Reproducing

The benchmarks need Isaac Lab 3.0 and a local copy of the SimReady assets:

```bash
# quality captures and matched speed at 128 x 128
python benchmarks/quality_matched.py --simready <dir> --renderer cycles --mode quality --out <dir>
python benchmarks/quality_matched.py --simready <dir> --renderer cycles --mode speed --settings 10daw2
# full HD images and step times
python benchmarks/fhd_showcase.py --simready <dir> --mode images --renderer cycles --out <dir>
python benchmarks/fhd_showcase.py --simready <dir> --mode speed --renderer cycles --settings 16daw4,16d
```

`--renderer rtx` runs Isaac RTX on the same scene. Share of each kernel in a render:
`CYCLES_BATCH_LOG_LEVEL=info CYCLES_DEBUG_PER_KERNEL_PERFORMANCE=1`, then
`benchmarks/engine_log_summary.py <log>`.
