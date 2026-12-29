#!/usr/bin/env bash
# Build patched Cycles (with its CUDA kernels) and the cycles_batch extension.
#
#   PYTHON=/path/to/python CUDA_HOME=/usr/local/cuda scripts/build.sh
#
# Env vars:
#   PYTHON       Python interpreter the extension is built for (needs nanobind installed).
#   CUDA_HOME    CUDA toolkit (default /usr/local/cuda). 12.x needed for sm_90.
#   CUDA_ARCHS   CUDA architectures to build kernels for, e.g. "sm_86;sm_90" (2 minutes each).
#                Default: the line in .cuda_archs at the repo root if that file exists, else the
#                architectures of this machine's GPUs (nvidia-smi), else "release".
#                "release" = sm_80;sm_86;sm_89;sm_90;sm_100;sm_120 (A100; A6000 / RTX 30;
#                L40S / RTX 40; H100 / H200; B200; RTX 50). At run time a GPU takes the kernel of
#                its own major version with the highest minor version not above its own.
#   KERNEL_FEATURES, LEAN_SHADERS   What the CUDA kernels are compiled with, see below.
#   JOBS         Parallel build jobs (default: all cores).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CYCLES="$ROOT/third_party/cycles"
PYTHON="${PYTHON:-python3}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
RELEASE_ARCHS="sm_80;sm_86;sm_89;sm_90;sm_100;sm_120"
if [ -z "${CUDA_ARCHS:-}" ]; then
  if [ -f "$ROOT/.cuda_archs" ]; then
    CUDA_ARCHS="$(tr -d '[:space:]' < "$ROOT/.cuda_archs")"
  elif command -v nvidia-smi >/dev/null; then
    # Compute capability "9.0" -> sm_90, one entry per GPU model of this machine.
    CUDA_ARCHS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
      | tr -d '. ' | grep -E '^[0-9]+$' | sort -un | sed 's/^/sm_/' | paste -sd ';' -)" || CUDA_ARCHS=""
  fi
  CUDA_ARCHS="${CUDA_ARCHS:-release}"
fi
if [ "$CUDA_ARCHS" = release ]; then
  CUDA_ARCHS="$RELEASE_ARCHS"
fi
echo "CUDA kernels for: $CUDA_ARCHS"
# Lean CUDA kernels: compile only the features cycles_batch can use (KERNEL_FEATURE_* bits of
# src/kernel/features.h: BSDF 0, emission 1, bump 3, bump state 4, light path 8, path tracing 11,
# transparent 19, denoising passes 30, light tree 31). Left out: hair, point clouds, splats, volumes,
# subsurface, motion blur, MNEE, AO, shadow catcher, light linking. Same images, ~1.2-1.3x faster.
# The core raises an error if a scene needs a feature left out. KERNEL_FEATURES=all builds everything.
#
# Lean shader set (LEAN_SHADERS, on with the lean features): the CUDA kernels also get only the
# shader nodes that cycles_batch's materials, lights and backgrounds compile to
# (batch_lean_svm_node() in kernel/svm/types.h) and the Principled BSDF without sheen, coat,
# transmission, subsurface, thin film, anisotropy and diffuse roughness; surface shading then runs
# 16 warps per multiprocessor. Same images up to float rounding, surface shading ~1.2x faster.
# The core raises an error for a graph with anything else. LEAN_SHADERS=0 builds the full set.
KERNEL_FEATURES="${KERNEL_FEATURES:-3221752091}"
LEAN_SHADERS="${LEAN_SHADERS:-1}"
if [ "$KERNEL_FEATURES" = all ]; then
  KERNEL_FEATURE_FLAGS=(-DCUDA_NVCC_FLAGS= -DCYCLES_BATCH_KERNEL_FEATURES= -DCYCLES_BATCH_LEAN_SHADERS=OFF)
elif [ "$LEAN_SHADERS" != 0 ]; then
  KERNEL_FEATURE_FLAGS=("-DCUDA_NVCC_FLAGS=-D__KERNEL_FEATURES__=${KERNEL_FEATURES}ULL;-D__BATCH_LEAN_SHADERS__" "-DCYCLES_BATCH_KERNEL_FEATURES=$KERNEL_FEATURES" -DCYCLES_BATCH_LEAN_SHADERS=ON)
else
  KERNEL_FEATURE_FLAGS=("-DCUDA_NVCC_FLAGS=-D__KERNEL_FEATURES__=${KERNEL_FEATURES}ULL" "-DCYCLES_BATCH_KERNEL_FEATURES=$KERNEL_FEATURES" -DCYCLES_BATCH_LEAN_SHADERS=OFF)
fi
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN)}"
export PATH="$CUDA_HOME/bin:$PATH"

command -v git-lfs >/dev/null || { echo "git-lfs is required (Cycles' precompiled libraries)"; exit 1; }
command -v cmake >/dev/null || { echo "cmake is required"; exit 1; }
"$PYTHON" -c "import nanobind" || { echo "nanobind is required for $PYTHON"; exit 1; }

# 1. Cycles source at the pinned commit, with our patch.
if [ ! -d "$CYCLES/.git" ]; then
  git clone https://projects.blender.org/blender/cycles.git "$CYCLES"
fi
COMMIT="$(cat "$ROOT/patches/CYCLES_COMMIT")"
cd "$CYCLES"
if ! git diff --quiet; then
  if git apply --reverse --check "$ROOT/patches/cycles-batch.patch" 2>/dev/null; then
    echo "cycles-batch patch already applied"
  else
    echo "third_party/cycles has local changes that are not the cycles-batch patch; refusing to continue"
    exit 1
  fi
else
  git fetch --depth 1 origin "$COMMIT" 2>/dev/null || true
  git checkout -q "$COMMIT"
  git apply "$ROOT/patches/cycles-batch.patch"
fi

# 2. Precompiled dependencies (OIIO, OIDN, Embree, TBB, ...).
if [ ! -d lib/linux_x64/openimagedenoise ]; then
  "$PYTHON" src/cmake/make_update.py
  git -C lib/linux_x64 lfs install --local
  git -C lib/linux_x64 lfs pull
fi

# 3. oneTBB 2021.13 headers. The core is compiled against them (and Embree/OpenVDB, prebuilt
#    against oneTBB 2022, are disabled) so it runs on Isaac Sim's oneTBB 2021.13 runtime as well as
#    the bundled 2022 one: cycles_batch can then be imported after Kit starts, which Isaac Lab's
#    lazily created renderer backends require. tests/test_tbb_compat.py checks the result against
#    the reference 2021.13 runtime kept in third_party/tbb2021/ref.
TBB="$ROOT/third_party/tbb2021"
if [ ! -f "$TBB/include/tbb/tbb.h" ] || [ ! -f "$TBB/ref/libtbb.so.12.13" ]; then
  rm -rf "$TBB" && mkdir -p "$TBB/lib" "$TBB/ref" "$TBB/dl"
  "$PYTHON" -m pip download --no-deps -q -d "$TBB/dl" "tbb-devel==2021.13.1" "tbb==2021.13.1"
  "$PYTHON" - "$TBB" <<'PY'
import glob, os, shutil, sys, zipfile
tbb = sys.argv[1]
for whl in glob.glob(os.path.join(tbb, "dl", "*.whl")):
    with zipfile.ZipFile(whl) as z:
        for name in z.namelist():
            if "/data/include/" in name and not name.endswith("/"):
                dest = os.path.join(tbb, "include", name.split("/data/include/", 1)[1])
            elif name.endswith("/data/lib/libtbb.so.12.13"):
                dest = os.path.join(tbb, "ref", "libtbb.so.12.13")
            else:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(name) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
shutil.rmtree(os.path.join(tbb, "dl"))
PY
fi
# Link against the bundled (newer, ABI-compatible) runtime.
for f in "$CYCLES"/lib/linux_x64/tbb/lib/libtbb.so*; do ln -sf "$f" "$TBB/lib/$(basename "$f")"; done

# 4. Configure and build. OptiX is off: the target GPUs have no RT cores.
# WITH_CYCLES_CUDA_BUILD_SERIAL: Cycles otherwise compiles the CUDA kernels with nvcc --split-compile=0
# (up to two architectures, CUDA 12.9+). nvcc then optimizes the module in pieces, and shade_surface,
# over a third of the kernel time, came out 12% slower on an H200, or 33% slower once an unrelated kernel was
# added to the file (docs/results_summary.md). Serial costs 2 min per architecture instead of 1.
# -U clears a previously cached interpreter so switching PYTHON rebuilds the extension for it
# (both cpython-3xx modules can coexist in python/cycles_batch).
cmake -S . -B build -G Ninja -U 'Python_*' -U '_Python_*' -U nanobind_DIR -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$CYCLES/install" \
  -DWITH_CYCLES_CUDA_BINARIES=ON -DCYCLES_CUDA_BINARIES_ARCH="$CUDA_ARCHS" \
  -DWITH_CYCLES_DEVICE_OPTIX=OFF -DWITH_CYCLES_DEVICE_HIP=OFF \
  -DWITH_CYCLES_HYDRA_RENDER_DELEGATE=OFF -DWITH_CYCLES_OSL=OFF -DWITH_CYCLES_ALEMBIC=OFF \
  -DWITH_CYCLES_USD=OFF -DWITH_STRICT_BUILD_OPTIONS=ON \
  -DWITH_CYCLES_EMBREE=OFF -DWITH_CYCLES_OPENVDB=OFF -DWITH_CYCLES_NANOVDB=OFF \
  -DTBB_INCLUDE_DIR="$TBB/include" -DTBB_LIBRARY="$TBB/lib/libtbb.so" \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DWITH_CYCLES_CUDA_BUILD_SERIAL=ON \
  "${KERNEL_FEATURE_FLAGS[@]}" \
  -DCYCLES_BATCH_SOURCE_DIR="$ROOT/csrc" -DCYCLES_BATCH_PY_DIR="$ROOT/python/cycles_batch" \
  -DPython_EXECUTABLE="$(command -v "$PYTHON")"
cmake --build build -j "$JOBS" --target install

echo
echo "Built. Use with:  PYTHONPATH=$ROOT/python $PYTHON -c 'import cycles_batch'"
