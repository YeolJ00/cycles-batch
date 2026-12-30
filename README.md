<p align="center">
  <img src="docs/logo.svg" alt="cycles-batch" width="260">
</p>

# cycles-batch

Batched path-traced camera rendering for robot learning on NVIDIA GPUs without ray-tracing
cores (H100 / H200 class). On those GPUs Isaac Sim's RTX renderer runs slower than on a
workstation card, and Blender's [Cycles](https://www.cycles-renderer.org/), which needs no such
cores, renders one camera at a time. cycles-batch patches Cycles to render the cameras of every
Isaac Lab environment at once, straight into CUDA tensors.

## How

All environments and cameras are tiles of one film, traced in one launch, and each camera sees
only its own environment. On fixed cameras, pixels that nothing moving touches keep
accumulating samples over frames, so new samples go where the image changes. Under that,
Cycles' CUDA engine is reworked for many small scenes: the scene tree is refitted instead of
rebuilt, each ray starts in its own environment's subtree, and GPU threads that finish a ray
take the next one instead of idling.

## Results

| environments | stock Cycles (H200) | **cycles-batch, ours (H200)** | Isaac RTX (H200) | Isaac RTX (RTX A6000) |
|---|---|---|---|---|
| 16 | 123.8 | **31.3** | 67.6 | 47.8 |
| 64 | 381.2 | **50.9** | 151.2 | 93.6 |
| 256 | 1,372.8 | **132.7** | 485.5 | 296.2 |
| 1024 | 4,664.7 | **443.2** | 1,620.8 | 938.7 |
| 1, at 1920 × 1080 | 442 | **71.6** | 159.2 | not measured |

Milliseconds per simulation step with two cameras per environment (128 × 128 unless noted), at
the frame quality of Isaac RTX's default mode or better:
[how it was measured, and more results](docs/results_summary.md).

## Requirements

- Linux x86-64 and an NVIDIA GPU of compute capability 8.0 or newer.
- To build: CUDA toolkit 12.x, a C++ compiler, git-lfs and Python 3.11 or 3.12.
- The current version has run on an H200 only; kernels for other GPUs build but are untested.

## Build and install

```bash
git clone https://github.com/YeolJ00/cycles-batch.git && cd cycles-batch
pip install cmake ninja nanobind numpy pillow pytest
PYTHON=$(which python) CUDA_HOME=/usr/local/cuda scripts/build.sh
pip install -e .
```

Run this in the Python environment that will render (for Isaac Lab, Isaac Lab's own); the
first build downloads Cycles and its libraries (2.4 GB) and takes several minutes.

```bash
python -m pytest -q
python examples/demo_grid.py --num-envs 16 --res 128 --spp 16 --denoise --out grid.png
```

The tests need a GPU, and the second line renders a first image without Isaac Lab.

## Use

```python
from cycles_batch.isaaclab_renderer import CyclesRendererCfg

camera = CameraCfg(..., renderer_cfg=CyclesRendererCfg(spp=16, denoise=True))
```

An Isaac Lab 3.0 camera renders with Cycles once its `renderer_cfg` is set like this.

## Docs

- [Usage](docs/usage.md): Isaac Lab, the standalone API, options, build options and limits.
- [Results](docs/results_summary.md): measurements and how they were made.
- [Design](docs/design.md) and [development](docs/development.md) notes.

## License

Apache-2.0: see [LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Cycles is developed by the Blender Foundation
and the Cycles contributors; this project is not affiliated with or endorsed by them or by
NVIDIA.
