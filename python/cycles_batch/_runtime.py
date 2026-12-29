"""One-time process setup for the native core."""

from __future__ import annotations

import os

from . import _core
from ._preload import install_dir

_initialized = False


def ensure_initialized() -> None:
    """Point Cycles at its kernel binaries (see _preload.install_dir for where they are looked up)."""
    global _initialized
    if _initialized:
        return
    install = install_dir()
    if not os.path.isdir(os.path.join(install, "lib")):
        raise RuntimeError(f"Cycles install directory {install!r} has no lib/ (kernels); rebuild or set CYCLES_BATCH_INSTALL_DIR")
    _core.init_paths(install)
    _initialized = True
