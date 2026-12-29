"""Shared-library load order for the native core.

The core and its dependencies are built against oneTBB 2021.13 headers (see scripts/build.sh), so
they run on any oneTBB >= 2021.13 runtime: Cycles' bundled libtbb.so.12.17 or the 12.13 that
Isaac Sim / Kit ships. One libtbb.so.12 serves the whole process, so import order does not
matter; if no TBB is loaded yet we load the newer bundled one globally.

tests/test_tbb_compat.py guards this property: the core must not need TBB symbols that are
missing from oneTBB 2021.13.
"""

from __future__ import annotations

import ctypes
import os


def _loaded_tbb() -> list[str]:
    try:
        with open("/proc/self/maps") as f:
            return sorted({line.split()[-1] for line in f if "/libtbb.so" in line})
    except OSError:
        return []


def install_dir() -> str:
    """The Cycles install directory: CUDA kernels and shared libraries in lib/, kernel sources.

    CYCLES_BATCH_INSTALL_DIR overrides it. A wheel carries it inside the package (_cycles); a
    build from source records its path in _build_config.py.
    """
    install = os.environ.get("CYCLES_BATCH_INSTALL_DIR")
    if install:
        return install
    bundled = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cycles")
    if os.path.isdir(os.path.join(bundled, "lib")):
        return bundled
    from ._build_config import CYCLES_INSTALL_DIR

    return CYCLES_INSTALL_DIR


def _install_lib_dir() -> str:
    return os.path.join(install_dir(), "lib")


def preload_shared_libs() -> None:
    if _loaded_tbb():
        return  # Use the process's TBB (e.g. Kit's); the core only needs oneTBB >= 2021.13.
    tbb = os.path.join(_install_lib_dir(), "libtbb.so.12")
    if os.path.exists(tbb):
        ctypes.CDLL(tbb, mode=ctypes.RTLD_GLOBAL)
