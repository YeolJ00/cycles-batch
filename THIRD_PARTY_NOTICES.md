# Third-party software

This repository holds only its own code and a patch. `scripts/build.sh` downloads everything
else at build time. This file names that software so that anyone who redistributes a build (a
wheel, a container image) knows whose license texts must travel with it.

## Cycles

- Source: https://projects.blender.org/blender/cycles, at the commit in `patches/CYCLES_COMMIT`
  (Cycles 5.4).
- License: Apache-2.0 for Cycles' own code. Cycles also contains code adapted from other sources
  under BSD-3-Clause, MIT and Zlib, marked by SPDX identifiers in its source files. The license
  texts are in Cycles' repository and are installed to `third_party/cycles/install/license/`.
- `patches/cycles-batch.patch` modifies 62 Cycles source files, all of them Apache-2.0. The
  patch is distributed under Apache-2.0 as well (see `LICENSE` and `NOTICE`).

## Libraries that Cycles' build downloads (Blender's precompiled libraries)

`make_update.py` of Cycles fetches them into `third_party/cycles/lib/`. The native module
`cycles_batch._core` links these, with the licenses their projects state:

| Library | License |
|---|---|
| Open Image Denoise | Apache-2.0 |
| oneTBB | Apache-2.0 |
| OpenImageIO | Apache-2.0 |
| OpenColorIO | BSD-3-Clause |
| OpenEXR, Imath | BSD-3-Clause |
| OpenSubdiv | TOST-1.0 (Apache-2.0 with a modified trademark clause) |
| OpenJPH | BSD-2-Clause |

These libraries contain others, compiled in: OpenImageIO holds libjpeg-turbo, libpng, LibTIFF,
WebP, OpenJPEG, pugixml, {fmt}, robin-map, zlib and **libheif, which is LGPL-3.0-or-later**
(with AOM, BSD-2-Clause); OpenColorIO holds Expat, minizip-ng, pystring and yaml-cpp; OpenEXR
holds libdeflate. Embree and OpenVDB are downloaded with the rest but not linked (the build
switches them off).

A binary distribution has to carry all their license texts.
`scripts/release/third_party_licenses.py` writes them into one file from the license document
that Blender publishes for these same builds, and `scripts/release/build_wheel.py --licenses`
puts that file into a wheel. Because of libheif, a wheel that bundles OpenImageIO distributes
LGPL code inside a shared library that stays replaceable; whoever publishes wheels should check
that this meets their obligations.

## Other build and run-time dependencies

| Software | Use | License |
|---|---|---|
| oneTBB 2021.13 headers (PyPI `tbb-devel`) | headers the core is compiled against | Apache-2.0 |
| nanobind | Python bindings, compiled into `_core` | BSD-3-Clause |
| NVIDIA CUDA Toolkit | `nvcc` compiles the kernels; not redistributed | NVIDIA CUDA EULA |
| PyTorch, NumPy | run-time dependencies, installed by the user | BSD-3-Clause |
| USD (`usd-core` or Isaac Sim's `pxr`) | optional, for `cycles_batch.usd` | see the USD project |
| Isaac Sim, Isaac Lab | optional, for the Isaac Lab backend; installed by the user | see NVIDIA's terms |

## Assets

The logo (`docs/logo.svg`) is set in Red Hat Display (Copyright 2024 The Red Hat Project
Authors, https://github.com/RedHatOfficial/RedHatFont, SIL Open Font License 1.1). The file
holds the outlines of its letters, not the font; `scripts/release/make_logo.py` draws it.

No 3D assets are part of this repository. The benchmarks load NVIDIA SimReady assets
(https://huggingface.co/datasets/nvidia/simready-assets, CC BY 4.0) and Isaac Sim's robot assets
from the user's own copies.
