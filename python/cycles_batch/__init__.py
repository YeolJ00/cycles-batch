"""cycles_batch: batched path-traced rendering of many simulation environments with Cycles.

Built for GPUs without RT cores or Vulkan graphics (e.g. H200), where Omniverse RTX is not
available: physics stays in Isaac Lab, rendering runs on Cycles' CUDA backend, and N envs x K
cameras are drawn in one launch as tiles of a single film.
"""

from ._preload import preload_shared_libs as _preload_shared_libs

_preload_shared_libs()  # must run before _core is imported; see _preload.py

from .accumulation import TemporalAccumulation
from .cameras import CameraSpec, TileLayout, convention_to_opencv, look_at, pose_to_matrix, raster_to_camera
from .renderer import Asset, AssetPart, BatchRenderer, BodyHandle, Material, MeshData
from . import primitives

__all__ = [
    "Asset",
    "AssetPart",
    "BatchRenderer",
    "BodyHandle",
    "CameraSpec",
    "Material",
    "MeshData",
    "TemporalAccumulation",
    "TileLayout",
    "convention_to_opencv",
    "look_at",
    "pose_to_matrix",
    "primitives",
    "raster_to_camera",
]
