"""Camera math: intrinsics, axis conventions, and the tiled film layout.

Internally every tiled camera uses the OpenCV convention: +X right, +Y down, +Z forward, with
raster (0, 0) at the top-left corner of the tile and pixel centers at half-integers. Output
images therefore come out top row first, ready for torch/OpenCV, with no flip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Rotation that maps camera-frame axes of each convention onto the OpenCV camera frame,
# i.e. c2w_cv = c2w_conv @ _TO_CV[conv] (applied to the rotation part).
_TO_CV = {
    # OpenCV / ROS optical frame: already +X right, +Y down, +Z forward.
    "opencv": np.eye(3),
    "ros": np.eye(3),
    # OpenGL / USD camera: +X right, +Y up, -Z forward.
    "opengl": np.diag([1.0, -1.0, -1.0]),
    "usd": np.diag([1.0, -1.0, -1.0]),
    # Isaac Lab "world" convention: +X forward, +Y left, +Z up.
    "world": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
}


def convention_to_opencv(c2w: np.ndarray, convention: str) -> np.ndarray:
    """Convert camera-to-world matrices (..., 3|4, 4) from `convention` to OpenCV axes."""
    try:
        r = _TO_CV[convention]
    except KeyError as exc:
        raise ValueError(f"unknown camera convention {convention!r}; use one of {sorted(_TO_CV)}") from exc
    out = np.array(c2w, dtype=np.float64, copy=True)
    out[..., :3, :3] = out[..., :3, :3] @ r
    return out


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV-convention camera-to-world (4, 4) looking from `eye` at `target`."""
    eye = np.asarray(eye, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("look_at: up vector is parallel to the view direction")
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, down, fwd, eye
    return m


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) unit quaternions (w, x, y, z), the Isaac Lab order, to (..., 3, 3) rotations."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def pose_to_matrix(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """(..., 3) positions and (..., 4) wxyz quaternions to (..., 4, 4) transforms."""
    pos = np.asarray(pos, dtype=np.float64)
    m = np.zeros(pos.shape[:-1] + (4, 4))
    m[..., :3, :3] = quat_wxyz_to_matrix(quat_wxyz)
    m[..., :3, 3] = pos
    m[..., 3, 3] = 1.0
    return m


@dataclass
class CameraSpec:
    """One camera per environment.

    Intrinsics are either a vertical field of view (`fov_deg`, square pixels, centered principal
    point) or an explicit 3x3 matrix `intrinsics` in pixels with the continuous convention (pixel
    (i, j) covers [i, i+1) x [j, j+1); a centered principal point is (W/2, H/2)), which is what
    Isaac Lab's PinholeCameraCfg produces.

    `prim_path` is a regex over USD prim paths (one match per env) whose world pose drives the
    camera, as in Isaac Lab. `offset` is a fixed camera-to-parent transform (4x4, in
    `convention` axes) applied on top of the prim pose. Leave `prim_path` empty and call
    `BatchRenderer.set_camera_poses` to drive cameras directly.

    `exposure` overrides `BatchRenderer.exposure` for this camera (linear multiplier on scene
    radiance before "rgb" encoding).
    """

    name: str
    width: int
    height: int
    fov_deg: float | None = 60.0
    intrinsics: np.ndarray | None = None
    near: float = 0.01
    far: float = 1000.0
    prim_path: str = ""
    convention: str = "opengl"
    offset: np.ndarray = field(default_factory=lambda: np.eye(4))
    exposure: float | None = None

    def intrinsic_matrix(self) -> np.ndarray:
        if self.intrinsics is not None:
            k = np.asarray(self.intrinsics, dtype=np.float64)
            if k.shape != (3, 3):
                raise ValueError(f"camera {self.name!r}: intrinsics must be 3x3")
            return k
        if self.fov_deg is None:
            raise ValueError(f"camera {self.name!r}: give fov_deg or intrinsics")
        fy = 0.5 * self.height / math.tan(math.radians(self.fov_deg) * 0.5)
        return np.array([[fy, 0.0, self.width / 2.0], [0.0, fy, self.height / 2.0], [0.0, 0.0, 1.0]])


def raster_to_camera(k: np.ndarray) -> np.ndarray:
    """(..., 3, 3) intrinsics to the (..., 4, 4) raster->camera projection the kernel expects.

    Maps tile-local raster (u, v) to the camera-space point ((u-cx)/fx, (v-cy)/fy, 1).
    """
    k = np.asarray(k, dtype=np.float64)
    fx, fy, cx, cy = k[..., 0, 0], k[..., 1, 1], k[..., 0, 2], k[..., 1, 2]
    skew = k[..., 0, 1]
    m = np.zeros(k.shape[:-2] + (4, 4))
    m[..., 0, 0] = 1.0 / fx
    m[..., 0, 1] = -skew / (fx * fy)
    m[..., 0, 3] = -cx / fx + skew * cy / (fx * fy)
    m[..., 1, 1] = 1.0 / fy
    m[..., 1, 3] = -cy / fy
    m[..., 2, 3] = 1.0
    m[..., 3, 3] = 1.0
    return m


@dataclass(frozen=True)
class TileLayout:
    """Placement of num_tiles equally sized tiles in a near-square grid."""

    num_tiles: int
    tile_width: int
    tile_height: int
    tiles_x: int

    @property
    def tiles_y(self) -> int:
        return -(-self.num_tiles // self.tiles_x)

    @property
    def film_width(self) -> int:
        return self.tiles_x * self.tile_width

    @property
    def film_height(self) -> int:
        return self.tiles_y * self.tile_height

    @staticmethod
    def make(num_tiles: int, tile_width: int, tile_height: int, max_film_side: int = 16384) -> "TileLayout":
        if num_tiles <= 0:
            raise ValueError("num_tiles must be positive")
        # Aim for a square film: tiles_x * tw ~= tiles_y * th.
        tiles_x = max(1, round(math.sqrt(num_tiles * tile_height / tile_width)))
        tiles_x = min(tiles_x, num_tiles)
        layout = TileLayout(num_tiles, tile_width, tile_height, tiles_x)
        if max(layout.film_width, layout.film_height) > max_film_side:
            raise ValueError(
                f"{num_tiles} tiles of {tile_width}x{tile_height} need a "
                f"{layout.film_width}x{layout.film_height} film, over the {max_film_side} limit; "
                "render in several batches"
            )
        return layout

    def tile_origin(self, tile: int) -> tuple[int, int]:
        return (tile % self.tiles_x) * self.tile_width, (tile // self.tiles_x) * self.tile_height
