"""High-level batch renderer: N environments x K cameras in one Cycles path-tracing launch."""

from __future__ import annotations

import os
import time
import weakref
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from . import _core
from ._runtime import ensure_initialized
from .accumulation import DATA_PASSES, SUM_PASSES, FilmHistory, TemporalAccumulation
from .cameras import CameraSpec, TileLayout, convention_to_opencv, quat_wxyz_to_matrix, raster_to_camera

# Output name -> Cycles passes it needs.
_OUTPUT_PASSES = {
    "rgb": ("combined",),
    "rgb_hdr": ("combined",),
    "rgb_linear": ("combined",),
    "rgba_linear": ("combined",),
    "depth": ("depth",),
    "distance_to_camera": ("depth",),
    "instance_id": ("object_id",),
    "normals": ("normal",),
    "position": ("position",),
    "albedo": ("albedo",),
}
_PASS_COMPONENTS = {
    "combined": 4,
    "depth": 1,
    "object_id": 1,
    "normal": 3,
    "position": 3,
    "albedo": 3,
    "denoise_normal": 3,
}
# Cycles writes this depth for rays that hit nothing.
_CYCLES_NO_HIT_DEPTH = 1e9


@dataclass
class Material:
    """Principled-BSDF material. Texture paths are image files Cycles can read (via OIIO)."""

    base_color: Sequence[float] = (0.8, 0.8, 0.8)
    roughness: float = 0.5
    metallic: float = 0.0
    opacity: float = 1.0
    emission_color: Sequence[float] = (0.0, 0.0, 0.0)
    emission_strength: float = 0.0
    ior: float = 1.5
    base_color_texture: str = ""
    roughness_texture: str = ""
    metallic_texture: str = ""
    normal_texture: str = ""
    opacity_texture: str = ""
    roughness_channel: int = -1
    metallic_channel: int = -1
    normal_strength: float = 1.0
    normal_flip_u: bool = False  # normal map convention: flip_v for DirectX-style maps (green = -V)
    normal_flip_v: bool = False
    roughness_texture_influence: float = 1.0  # value = lerp(constant, texture, influence)
    metallic_texture_influence: float = 1.0
    uv_scale: Sequence[float] = (1.0, 1.0)
    uv_offset: Sequence[float] = (0.0, 0.0)

    def to_desc(self) -> "_core.MaterialDesc":
        d = _core.MaterialDesc()
        for name in (
            "roughness", "metallic", "opacity", "emission_strength", "ior", "base_color_texture",
            "roughness_texture", "metallic_texture", "normal_texture", "opacity_texture",
            "roughness_channel", "metallic_channel", "normal_strength", "normal_flip_u", "normal_flip_v",
            "roughness_texture_influence", "metallic_texture_influence",
        ):
            setattr(d, name, getattr(self, name))
        d.base_color = [float(x) for x in self.base_color]
        d.emission_color = [float(x) for x in self.emission_color]
        d.uv_scale = [float(x) for x in self.uv_scale]
        d.uv_offset = [float(x) for x in self.uv_offset]
        return d


@dataclass
class MeshData:
    """Triangle mesh in its part's local frame."""

    positions: np.ndarray  # (V, 3) float
    triangles: np.ndarray  # (T, 3) int
    normals: np.ndarray | None = None  # (V, 3), per vertex
    corner_uvs: np.ndarray | None = None  # (T*3, 2), per triangle corner
    material_slots: np.ndarray | None = None  # (T,) index into `materials`
    materials: list[Material] = field(default_factory=lambda: [Material()])
    smooth: bool = True


@dataclass
class AssetPart:
    mesh: MeshData
    local_transform: np.ndarray = field(default_factory=lambda: np.eye(4))  # part -> body frame


@dataclass
class Asset:
    """A rigid set of mesh parts sharing one body frame (a rigid body or an articulation link)."""

    name: str
    parts: list[AssetPart]


def merge_asset_parts(asset: Asset) -> Asset:
    """`asset` with one mesh per rigid body where possible: parts baked into the body frame and
    concatenated. Parts stay apart if they differ in smooth shading or in having normals or UVs.

    The parts of a body move together, so separate instances only cost: each one is a leaf of the
    top-level BVH with its own box (the boxes of a link's material parts overlap, so a ray near
    the link enters several mesh BVHs), an object in every per-frame loop and a transform to
    upload. The merged mesh is not shared with other assets that use the same part meshes.
    """
    cached = getattr(asset, "_merged", None)
    if cached is not None:
        return asset if cached is True else cached
    groups: dict[tuple, list[AssetPart]] = {}
    for i, part in enumerate(asset.parts):
        m = part.mesh
        key = (bool(m.smooth), m.normals is not None, m.corner_uvs is not None)
        if not len(m.materials) or not len(m.triangles):
            key = ("single", i)  # default surface or empty: left as it is
        groups.setdefault(key, []).append(part)
    parts: list[AssetPart] = []
    for key, members in groups.items():
        if len(members) == 1:
            parts.append(members[0])
            continue
        smooth, has_normals, has_uvs = key
        positions, triangles, normals, uvs, slots, materials = [], [], [], [], [], []
        offset = 0
        for part in members:
            m = part.mesh
            tf = np.asarray(part.local_transform, dtype=np.float64)
            lin = tf[:3, :3]
            pos = np.asarray(m.positions, dtype=np.float64).reshape(-1, 3) @ lin.T + tf[:3, 3]
            tri = np.asarray(m.triangles, dtype=np.int64).reshape(-1, 3)
            # A mirroring part transform turns the winding around: reverse it to keep the outside out.
            mirrored = np.linalg.det(lin) < 0.0
            triangles.append((tri[:, ::-1] if mirrored else tri) + offset)
            positions.append(pos.astype(np.float32))
            offset += len(pos)
            if has_normals:
                n = np.asarray(m.normals, dtype=np.float64).reshape(-1, 3) @ np.linalg.inv(lin)
                normals.append((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)).astype(np.float32))
            if has_uvs:
                uv = np.asarray(m.corner_uvs, dtype=np.float32).reshape(-1, 3, 2)
                uvs.append(uv[:, ::-1] if mirrored else uv)
            slot = (np.zeros(len(tri), np.int64) if m.material_slots is None
                    else np.asarray(m.material_slots, dtype=np.int64).reshape(-1))
            slot = np.where((slot < 0) | (slot >= len(m.materials)), 0, slot)  # as the core does
            remap = np.empty(len(m.materials), np.int64)
            for k, mat in enumerate(m.materials):
                index = next((j for j, other in enumerate(materials) if other is mat), None)
                if index is None:
                    index = len(materials)
                    materials.append(mat)
                remap[k] = index
            slots.append(remap[slot])
        mesh = MeshData(
            positions=np.concatenate(positions),
            triangles=np.concatenate(triangles).astype(np.int32),
            normals=np.concatenate(normals) if has_normals else None,
            corner_uvs=np.concatenate(uvs).reshape(-1, 2) if has_uvs else None,
            material_slots=np.concatenate(slots).astype(np.int32),
            materials=materials,
            smooth=smooth,
        )
        parts.append(AssetPart(mesh, np.eye(4)))
    merged = asset if len(parts) == len(asset.parts) else Asset(asset.name, parts)
    # No reference to itself: only the cycle collector would free such an asset.
    asset._merged = True if merged is asset else merged
    return merged


@dataclass
class BodyHandle:
    """One spawned asset per environment. object_ids: (num_spawned_envs, num_parts)."""

    name: str
    env_ids: np.ndarray
    object_ids: np.ndarray
    part_transforms: torch.Tensor  # (P, 4, 4), on the renderer device
    _flat_ids: np.ndarray = field(repr=False, default=None)


def _as_tensor(x, device, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


def _quat_wxyz_to_matrix_t(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _pose_to_matrix_t(pos: torch.Tensor, quat_wxyz: torch.Tensor) -> torch.Tensor:
    m = torch.zeros(pos.shape[:-1] + (4, 4), device=pos.device, dtype=pos.dtype)
    m[..., :3, :3] = _quat_wxyz_to_matrix_t(quat_wxyz)
    m[..., :3, 3] = pos
    m[..., 3, 3] = 1.0
    return m


def _light_transform(position, direction) -> np.ndarray:
    """3x4 transform whose -Z axis (the Cycles light emission axis) points along `direction`."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    z = -d
    helper = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.zeros((3, 4))
    m[:, 0], m[:, 1], m[:, 2], m[:, 3] = x, y, z, np.asarray(position, dtype=np.float64)
    return m


def _srgb_encode(linear: torch.Tensor) -> torch.Tensor:
    x = linear.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.pow(1.0 / 2.4) - 0.055)


def _aces(x: torch.Tensor) -> torch.Tensor:
    """Narkowicz's ACES filmic fit, per channel (the curve Isaac RTX's tonemap op 6 applies)."""
    x = x.clamp(min=0.0)
    return (x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)


TONEMAPS = ("aces", "reinhard", "srgb", "clamp")
# Scene BVH: transform-only updates refit the top level in place this many times in a row, then
# build it again (0: build on every update). Overridden by CYCLES_BATCH_BVH_REFIT.
# Engine options of BatchRenderer: (environment override, default). They change speed, not images.
_ENGINE_ENV = {
    "bvh_refit": ("CYCLES_BATCH_BVH_REFIT", 32),
    "compact_states": ("CYCLES_BATCH_COMPACT_STATES", True),
    "dense_paths": ("CYCLES_BATCH_DENSE_PATHS", True),
    "env_roots": ("CYCLES_BATCH_ENV_ROOTS", True),
    "light_tree_auto": ("CYCLES_BATCH_LIGHT_TREE_AUTO", True),
    "merge_parts": ("CYCLES_BATCH_MERGE_PARTS", True),
    "ray_refill": ("CYCLES_BATCH_RAY_REFILL", True),
    "shadow_alloc": ("CYCLES_BATCH_SHADOW_ALLOC", True),
    "single_pass": ("CYCLES_BATCH_SINGLE_PASS", True),
    "tuned_bvh": ("CYCLES_BATCH_TUNED_BVH", True),
    "wide_bvh": ("CYCLES_BATCH_WIDE_BVH", 0),
    "wavefront_scale": ("CYCLES_BATCH_WAVEFRONT_SCALE", None),  # None: by device memory
}


def _engine_option(name: str, value, cast):
    """An engine option: the argument if given, else its environment variable, else the default."""
    env, default = _ENGINE_ENV[name]
    if value is not None:
        return cast(value)
    raw = os.environ.get(env, "")
    return cast(float(raw)) if raw != "" else default


def encode_ldr(x: torch.Tensor, tonemap: str) -> torch.Tensor:
    """Exposed linear values -> uint8 ``round(255 * y)``.

    Matches Isaac RTX's LdrColor (Isaac Sim 6.2 / Isaac Lab 3.0, measured against its HdrColor to
    0.1-0.3 LSB per pixel on average):
      "aces":     y = sRGB(ACES(x)): RTX's default (/rtx/post/tonemap/op 6, enableSrgbToGamma).
      "reinhard": y = sRGB(x / (1 + x)): RTX op 2.
      "srgb":     y = sRGB(clip(x)): no tone curve (RTX op 1, "Linear").
      "clamp":    y = clip(x), linear: what RTX cameras that also request ``rgb_hdr`` output.
    """
    return (_ldr_curve(x, tonemap) * 255.0 + 0.5).to(torch.uint8)


def _ldr_curve(x: torch.Tensor, tonemap: str) -> torch.Tensor:
    if tonemap == "aces":
        return _srgb_encode(_aces(x))
    if tonemap == "reinhard":
        x = x.clamp(min=0.0)
        return _srgb_encode(x / (1.0 + x))
    if tonemap == "srgb":
        return _srgb_encode(x)
    if tonemap == "clamp":
        return x.clamp(0.0, 1.0)
    raise ValueError(f"tonemap must be one of {TONEMAPS}, got {tonemap!r}")


def decode_ldr(u8: torch.Tensor, tonemap: str) -> torch.Tensor:
    """Inverse of `encode_ldr` up to quantization: exposed linear values from uint8, e.g. to
    compare an Isaac RTX ``rgb`` image with Cycles' ``rgb_hdr``. Saturated values (255) only give
    a lower bound."""
    xs = torch.logspace(-6, 3, 8193, dtype=torch.float64, device=u8.device)
    ys = _ldr_curve(xs, tonemap)
    v = u8.to(torch.float64) / 255.0
    i = torch.searchsorted(ys, v.contiguous()).clamp(1, len(xs) - 1)
    y0, y1, x0, x1 = ys[i - 1], ys[i], xs[i - 1], xs[i]
    t = ((v - y0) / (y1 - y0).clamp(min=1e-12)).clamp(0.0, 1.0)
    return (x0 + t * (x1 - x0)).to(torch.float32)


def _mirrored_tile_index(tiles: int, size: int, pad: int, device) -> torch.Tensor:
    """Source row (or column) in a film of `tiles` tiles of `size` px for every row of the film whose
    tiles are extended by `pad` px on each side, mirrored at the tile's edge pixels."""
    period = max(2 * (size - 1), 1)
    i = torch.arange(-pad, size + pad, device=device) % period
    i = torch.where(i >= size, period - i, i)
    return (torch.arange(tiles, device=device)[:, None] * size + i[None]).reshape(-1)


class BatchRenderer:
    """Renders `num_envs` environments x K cameras into (N, K, H, W, C) torch tensors.

    The Cycles scene is resident: build it once (assets, lights, background), then each step
    update body poses and camera poses and call `render()`.

    Args:
        num_envs: number of environments N.
        cameras: K camera specs; every env has each camera. Cameras with different resolutions
            are rendered in separate launches.
        spp: samples per pixel.
        denoise: run OIDN on the GPU. Each tile gets a guard band of `denoise_guard_px` pixels, the
            film is denoised in one call, and the guard bands are cropped, so denoising never
            mixes environments. The inner `denoise_guard_render_px` of the band are rendered (extra
            pixels of the tile's own view, traced like any other), the rest mirror the tile's own
            pixels, which costs no rays: at 128x128 a fully rendered 16 px band is 1.56x the pixels.
        outputs: which outputs `render()` may be asked for (decides the Cycles passes).
        device: "cuda:<i>" or "cpu".
        isolate_envs: each env's cameras see only that env's objects and lights plus shared ones
            (`add_static`, lights added without `env_id`), however close the envs are: camera
            rays, bounces and shadow rays skip other envs' instances in the BVH traversal. Can be
            toggled between renders; objects always remember their env.
        exposure: linear multiplier from scene radiance to output values ("rgb_hdr" and the
            input of "rgb"); `CameraSpec.exposure` and `render_cameras(exposure=...)` override it
            per camera. Settable between renders.
        tonemap: how "rgb" is encoded from the exposed linear values: "srgb" (clip + sRGB curve,
            the default), "aces" (Isaac RTX's default camera output), "reinhard" or "clamp"
            (clip only, linear). See `encode_ldr`. Settable between renders.
        accumulation: temporal accumulation (`cycles_batch.accumulation`): pixels whose content
            did not change keep their earlier samples and take `static_spp` new ones per frame,
            the others take `spp`. Needs `animate_seed` (fresh samples every frame). Settable
            between renders; `history_slot` selects independent histories (one per slot and
            film layout).

    Engine options change speed, not images (differences of float rounding order, about 4e-7).
    Each also reads an environment variable when the argument is None, for A/B runs:
        bvh_refit (`CYCLES_BATCH_BVH_REFIT`, default 32): when only object transforms or
            visibility changed, refit the top level of the scene BVH in place and upload only
            that, for this many updates in a row before building it again. 0 is stock Cycles:
            build the top level, merge every mesh BVH into the pack and upload all of it on
            every update.
        compact_states (`CYCLES_BATCH_COMPACT_STATES`, default on): before the surface shading
            kernel runs on few paths (less than half of the path states in use, as after the
            first bounce in an open scene), move them to the front of the states, so that the
            threads of a warp read and write neighbouring states. Off is Cycles' schedule: it
            compacts only when it adds camera paths, after those paths were shaded.
        dense_paths (`CYCLES_BATCH_DENSE_PATHS`, default on): with per-camera `spp` or
            accumulation, pixels skip most scheduled samples (e.g. 10 scheduled, 2 taken on
            average). Give path states only to the samples they take, so the wavefront is as
            full as in a render without skipped samples; off is Cycles' layout, one state
            per scheduled sample.
        env_roots (`CYCLES_BATCH_ENV_ROOTS`, default on): the top level of the scene BVH gets
            a subtree per env, and a ray of the refill kernels starts at its env's (and goes on
            to the objects of no env if it comes by their box) instead of finding its env from
            a root over all of them. Off is Cycles' top level, one tree over every instance.
            Needs `ray_refill`; `core.env_roots` tells if it is in use (not without envs).
        light_tree_auto (`CYCLES_BATCH_LIGHT_TREE_AUTO`, default on): sample lights without
            Cycles' light tree while the scene has a single light and no emissive material: the
            tree picks a light by its importance for the shading point, and with one light there
            is nothing to pick. Off: always with the tree. `core.light_tree` tells if it is in use.
        merge_parts (`CYCLES_BATCH_MERGE_PARTS`, default on): instance one mesh per rigid body
            instead of one per part (see `merge_asset_parts`); `BodyHandle.object_ids` then has
            fewer columns.
        ray_refill (`CYCLES_BATCH_RAY_REFILL`, default on): the two ray intersection kernels
            run with persistent threads: a launch has only as many thread blocks as the GPU runs
            at once, and a thread that has finished its ray takes the next one while the rest of
            its warp is still traversing. Off is Cycles' launch, one ray per thread. Needs the
            kernels of scripts/build.sh (triangles only); `core.ray_refill` tells if it is in use.
        shadow_alloc (`CYCLES_BATCH_SHADOW_ALLOC`, default on): the threads of a warp that
            start shadow rays together take their shadow path states with one update of the
            counter and get consecutive states; off is Cycles' update per path, after which a
            warp's shadow paths are scattered over the states.
        single_pass (`CYCLES_BATCH_SINGLE_PASS`, default on): trace all samples of a render in
            one wavefront launch; off is Cycles' schedule (one sample, then the rest).
        tuned_bvh (`CYCLES_BATCH_TUNED_BVH`, default on): mesh BVHs with spatial splits and
            at most 2 triangles per leaf; off is Cycles' default build (no splits, 8).
        wavefront_scale (`CYCLES_BATCH_WAVEFRONT_SCALE`): path states traced concurrently,
            relative to Cycles' size for the GPU (16 per hardware thread). Default 4 on GPUs with
            at least 64 GiB, else 2; on an H200 each unit takes about 1.4 GiB of GPU memory.
        wide_bvh (`CYCLES_BATCH_WIDE_BVH`, default 0): trace rays of the refill kernels in a
            compressed 8-wide tree (80 bytes per node; built next to the BVH2 from its mesh
            trees, with a top level per env) instead of the BVH2: 1 the shadow rays, 2 the
            closest-hit rays, 3 both. Off by default: on the benchmark scene its shadow rays are
            11–13% faster and its closest-hit rays 1–5% slower than the BVH2's, about 1% of the
            kernel time in all, for a second structure (43 MB there). A ray meets the triangles
            in another order: where two surfaces lie in the same place it can hit the other one.
            Needs `ray_refill` and instanced triangle meshes; `core.wide_bvh` tells what is in use.

    The CUDA kernels of scripts/build.sh also have a lean shader set (`_core.BatchCore.lean_shaders`):
    only the shader nodes and Principled BSDF layers that `Material` compiles to. That is a
    build option (`LEAN_SHADERS=0 scripts/build.sh` for the full set), not a renderer argument;
    the two kernels differ by float rounding, which moves a few paths per million.
    """

    def __init__(
        self,
        num_envs: int,
        cameras: Sequence[CameraSpec],
        *,
        spp: int = 16,
        denoise: bool = False,
        denoise_quality: str = "balanced",
        denoise_guard_px: int = 16,
        denoise_guard_render_px: int = 0,
        outputs: Sequence[str] = ("rgb",),
        device: str = "cuda:0",
        max_bounces: int = 4,
        pixel_filter_width: float = 1.5,
        seed: int = 0,
        animate_seed: bool = True,
        threads: int = 0,
        isolate_envs: bool = True,
        exposure: float = 1.0,
        tonemap: str = "srgb",
        accumulation: TemporalAccumulation | None = None,
        bvh_refit: int | None = None,
        compact_states: bool | None = None,
        dense_paths: bool | None = None,
        env_roots: bool | None = None,
        light_tree_auto: bool | None = None,
        merge_parts: bool | None = None,
        ray_refill: bool | None = None,
        shadow_alloc: bool | None = None,
        single_pass: bool | None = None,
        tuned_bvh: bool | None = None,
        wavefront_scale: float | None = None,
        wide_bvh: int | None = None,
    ):
        ensure_initialized()
        if accumulation is not None and not animate_seed:
            raise ValueError("accumulation needs animate_seed=True: every frame must add new samples")
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        # cameras may be empty when a caller drives cameras itself through render_cameras().
        names = [c.name for c in cameras]
        if len(set(names)) != len(names):
            raise ValueError(f"camera names must be unique, got {names}")
        for out in outputs:
            if out not in _OUTPUT_PASSES:
                raise ValueError(f"unknown output {out!r}; choose from {sorted(_OUTPUT_PASSES)}")

        self.num_envs = num_envs
        self.cameras = list(cameras)
        self.spp = spp
        self.denoise = denoise
        self.denoise_quality = denoise_quality
        if not 0 <= denoise_guard_render_px <= denoise_guard_px:
            raise ValueError("denoise_guard_render_px must be between 0 and denoise_guard_px")
        self.guard = int(denoise_guard_render_px) if denoise else 0  # rendered band, px per side
        self.mirror_guard = int(denoise_guard_px) - self.guard if denoise else 0  # mirrored band outside it
        self.outputs = tuple(outputs)
        self.seed = seed
        self.animate_seed = animate_seed
        self.isolate_envs = isolate_envs
        if tonemap not in TONEMAPS:
            raise ValueError(f"tonemap must be one of {TONEMAPS}, got {tonemap!r}")
        self.exposure = float(exposure)
        self.tonemap = tonemap
        self._frame = 0

        self.bvh_refit = _engine_option("bvh_refit", bvh_refit, int)
        self.compact_states = _engine_option("compact_states", compact_states, bool)
        self.dense_paths = _engine_option("dense_paths", dense_paths, bool)
        self.env_roots = _engine_option("env_roots", env_roots, bool)
        self.light_tree_auto = _engine_option("light_tree_auto", light_tree_auto, bool)
        self.merge_parts = _engine_option("merge_parts", merge_parts, bool)
        self.ray_refill = _engine_option("ray_refill", ray_refill, bool)
        self.shadow_alloc = _engine_option("shadow_alloc", shadow_alloc, bool)
        self.single_pass = _engine_option("single_pass", single_pass, bool)
        self.tuned_bvh = _engine_option("tuned_bvh", tuned_bvh, bool)
        self.wide_bvh = _engine_option("wide_bvh", wide_bvh, int)
        scale = _engine_option("wavefront_scale", wavefront_scale, float)

        dev = torch.device(device)
        self.device = dev
        if dev.type == "cuda":
            ordinal = dev.index if dev.index is not None else torch.cuda.current_device()
            torch.cuda.init()
            torch.cuda.set_device(ordinal)
            # Cycles and torch share the device's primary CUDA context, so device pointers from
            # torch tensors are valid for Cycles and OIDN.
            torch.zeros(1, device=dev)
            self.core = _core.BatchCore("cuda", ordinal, threads, self.single_pass, self.tuned_bvh)
            if scale is None:
                scale = 4.0 if torch.cuda.get_device_properties(ordinal).total_memory >= 64 * 2**30 else 2.0
            self.wavefront_scale = float(scale)
            self.core.set_wavefront_scale(self.wavefront_scale)
            self.core.set_dense_paths(self.dense_paths)
            self.core.set_ray_refill(self.ray_refill)
            self.core.set_wide_bvh(self.wide_bvh)
            self.core.set_env_roots(self.env_roots)
            self.core.set_shadow_alloc(self.shadow_alloc)
            self.core.set_compact_states(self.compact_states)
        elif dev.type == "cpu":
            self.core = _core.BatchCore("cpu", 0, threads, self.single_pass, self.tuned_bvh)
            self.wavefront_scale = 1.0
        else:
            raise ValueError(f"unsupported device {device!r}")

        self._passes: list[str] = []
        self._update_passes()
        self.core.set_samples(spp)
        self.core.set_seed(seed)
        self.core.set_max_bounces(max_bounces, max_bounces, max_bounces, max_bounces, 8)
        self.core.set_pixel_filter(pixel_filter_width)
        self.core.set_bvh_refit_limit(self.bvh_refit)
        self.core.set_light_tree_auto(self.light_tree_auto)

        # Camera state: c2w (N, K, 4, 4) in OpenCV axes and intrinsics (N, K, 3, 3).
        self._c2w = np.tile(np.eye(4), (num_envs, len(self.cameras), 1, 1))
        self._K = (np.stack([np.tile(c.intrinsic_matrix(), (num_envs, 1, 1)) for c in self.cameras], axis=1)
                   if self.cameras else np.zeros((num_envs, 0, 3, 3)))

        self._materials: dict[int, tuple[Material, int]] = {}
        self._meshes: dict[int, tuple[weakref.ref, int]] = {}
        self._bodies: dict[str, BodyHandle] = {}
        self._background_set = False
        self._background: tuple | None = None
        self._ambient = (0.0, 0.0, 0.0)
        self.timings: dict[str, float] = {}
        self._histories: dict[tuple, FilmHistory] = {}
        self._tile_ctrl: dict[tuple, torch.Tensor] = {}
        self.history_slot = "default"
        self._accumulation = None
        self.accumulation = accumulation

    @property
    def accumulation(self) -> TemporalAccumulation | None:
        return self._accumulation

    @accumulation.setter
    def accumulation(self, cfg: TemporalAccumulation | None) -> None:
        self._accumulation = cfg
        if cfg is not None:
            self.core.set_motion_epsilon(cfg.motion_epsilon)

    def reset_history(self, env_ids: Sequence[int] | None = None) -> None:
        """Drop accumulated history of the tiles of `env_ids` (all tiles if None) at their next
        render, e.g. after an env reset that changed something the renderer cannot see (lights,
        materials). Object motion and visibility changes are detected automatically."""
        for h in self._histories.values():
            h.request_reset(env_ids)

    def clear_history(self) -> None:
        """Free every accumulation history (GPU memory); they restart at the next render."""
        self._histories.clear()

    @property
    def accumulation_stats(self) -> dict[str, float]:
        """Last accumulated render_cameras() call: fraction of pixels that took the full spp ("dynamic_frac"),
        whose history was dropped ("reset_frac"), tiles reset, mean history length in samples,
        average samples per pixel traced."""
        h = getattr(self, "_last_hist", None)
        return dict(h.compute_stats()) if h is not None else {}

    def _update_passes(self) -> None:
        passes = {"combined"}
        for out in self.outputs:
            passes.update(_OUTPUT_PASSES[out])
        if self.denoise:
            passes.update(("albedo", "denoise_normal"))
        if sorted(passes) != self._passes:
            self._passes = sorted(passes)
            self.core.set_passes(self._passes)

    def enable_outputs(self, outputs: Sequence[str]) -> None:
        """Add outputs (and the Cycles passes they need) after construction."""
        for out in outputs:
            if out not in _OUTPUT_PASSES:
                raise ValueError(f"unknown output {out!r}; choose from {sorted(_OUTPUT_PASSES)}")
        self.outputs = tuple(sorted(set(self.outputs) | set(outputs)))
        self._update_passes()

    # ------------------------------------------------------------------ scene building

    def _material_id(self, mat: Material) -> int:
        # Keyed by identity; the Material is kept alive so its id() cannot be reused.
        key = id(mat)
        entry = self._materials.get(key)
        if entry is None:
            entry = (mat, self.core.add_material(mat.to_desc()))
            self._materials[key] = entry
        return entry[1]

    def prepare_asset(self, asset: Asset) -> Asset:
        """The asset as it is instanced: one mesh per body with `merge_parts` (see there)."""
        return merge_asset_parts(asset) if self.merge_parts else asset

    def _mesh_id(self, mesh: MeshData) -> int:
        # Meshes are shared by every instance: one Cycles Mesh per MeshData, found by identity.
        # The table is here and not on the mesh: a mesh that held the core kept a dropped
        # renderer, with its GPU memory, for as long as the asset lived. The mesh is not kept.
        entry = self._meshes.get(id(mesh))
        if entry is not None and entry[0]() is mesh:
            return entry[1]
        mat_ids = [self._material_id(m) for m in mesh.materials]
        mid = self.core.add_mesh(
            np.ascontiguousarray(mesh.positions, dtype=np.float32),
            np.ascontiguousarray(mesh.triangles, dtype=np.int32),
            None if mesh.normals is None else np.ascontiguousarray(mesh.normals, dtype=np.float32),
            None if mesh.corner_uvs is None else np.ascontiguousarray(mesh.corner_uvs, dtype=np.float32),
            None if mesh.material_slots is None else np.ascontiguousarray(mesh.material_slots, dtype=np.int32),
            mat_ids,
            mesh.smooth,
        )
        self._meshes[id(mesh)] = (weakref.ref(mesh), mid)
        return mid

    def spawn(
        self,
        asset: Asset,
        *,
        name: str | None = None,
        env_ids: Sequence[int] | None = None,
        pass_id: int = 0,
        poses: np.ndarray | None = None,
    ) -> BodyHandle:
        """Instance `asset` once per env (all envs by default). Geometry is shared.

        `pass_id` is what the "instance_id" output reports for this body (0 = background).
        `poses` (n, 4, 4) are initial body-to-world transforms; default identity.
        Each instance belongs to its env (see `isolate_envs`).
        """
        name = name or asset.name
        if name in self._bodies:
            raise ValueError(f"a body named {name!r} already exists")
        env_ids = np.arange(self.num_envs) if env_ids is None else np.asarray(env_ids, dtype=np.int64)
        n = len(env_ids)
        asset = self.prepare_asset(asset)
        mesh_ids = [self._mesh_id(p.mesh) for p in asset.parts]
        part_tf = np.stack([np.asarray(p.local_transform, dtype=np.float64) for p in asset.parts])
        poses = np.tile(np.eye(4), (n, 1, 1)) if poses is None else np.asarray(poses, dtype=np.float64)
        if poses.shape != (n, 4, 4):
            raise ValueError(f"poses must be ({n}, 4, 4)")
        obj = np.empty((n, len(asset.parts)), dtype=np.int32)
        for i in range(n):
            world = poses[i] @ part_tf
            for j, mid in enumerate(mesh_ids):
                obj[i, j] = self.core.add_object(
                    mid, np.ascontiguousarray(world[j, :3], dtype=np.float32), pass_id, 0, int(env_ids[i])
                )
        handle = BodyHandle(
            name=name,
            env_ids=env_ids,
            object_ids=obj,
            part_transforms=torch.as_tensor(part_tf, dtype=torch.float32, device=self.device),
            _flat_ids=np.ascontiguousarray(obj.reshape(-1)),
        )
        self._bodies[name] = handle
        return handle

    def add_static(self, asset: Asset, transform: np.ndarray | None = None, pass_id: int = 0,
                   env_id: int | None = None) -> list[int]:
        """Add one instance of `asset`: shared by all envs (e.g. a global ground plane), or part
        of env `env_id` only (non-tracked geometry under one env, e.g. a per-env table)."""
        tf = np.eye(4) if transform is None else np.asarray(transform, dtype=np.float64)
        env = -1 if env_id is None else int(env_id)
        ids = []
        for p in self.prepare_asset(asset).parts:
            world = tf @ np.asarray(p.local_transform, dtype=np.float64)
            ids.append(self.core.add_object(self._mesh_id(p.mesh), np.ascontiguousarray(world[:3], dtype=np.float32),
                                            pass_id, 0, env))
        return ids

    def add_distant_light(self, direction, color=(1.0, 1.0, 1.0), intensity: float = 3.0, angle_deg: float = 0.5,
                          env_id: int | None = None) -> int:
        """Sun light shining along `direction`; intensity in W/m^2 (Cycles sun strength).
        Shared by all envs unless `env_id` is given."""
        tf = _light_transform((0.0, 0.0, 0.0), direction)
        return self.core.add_light("sun", np.ascontiguousarray(tf, dtype=np.float32), list(color), intensity,
                                   np.radians(angle_deg), env_id=-1 if env_id is None else int(env_id))

    def add_light(self, kind: str, position, direction=(0.0, 0.0, -1.0), color=(1.0, 1.0, 1.0),
                  power_w: float = 100.0, size: Sequence[float] = (0.1, 0.1), spot_angle_deg: float = 45.0,
                  cast_shadow: bool = True, env_id: int | None = None) -> int:
        """Local light: kind in {"point", "sphere", "spot", "rect", "disk"}; power in watts.
        Shared by all envs unless `env_id` is given: with isolation, an env's light then only
        lights that env."""
        tf = _light_transform(position, direction)
        return self.core.add_light(
            kind, np.ascontiguousarray(tf, dtype=np.float32), list(color), power_w,
            float(size[0]), float(size[1] if len(size) > 1 else size[0]), np.radians(spot_angle_deg), cast_shadow,
            env_id=-1 if env_id is None else int(env_id),
        )

    def set_background(self, color=(0.05, 0.05, 0.05), strength: float = 1.0, hdri_path: str = "") -> None:
        """World background: radiance `color * strength`, optionally times an equirect HDRI."""
        self._background = (tuple(float(c) for c in color), float(strength), hdri_path)
        self._apply_background()

    def set_ambient(self, color=(0.0, 0.0, 0.0)) -> None:
        """Uniform radiance added to the background for diffuse lighting only: diffuse bounces see
        it (occluded like an environment), camera rays and glossy reflections do not, like Isaac
        RTX's ambient light. Black turns it off."""
        self._ambient = tuple(float(c) for c in color)
        self._apply_background()

    def _apply_background(self) -> None:
        color, strength, hdri = self._background or ((0.05, 0.05, 0.05), 1.0, "")
        self.core.set_background(list(color), strength, hdri, list(self._ambient))
        self._background_set = True

    # ------------------------------------------------------------------ per-step updates

    def body(self, name: str) -> BodyHandle:
        return self._bodies[name]

    def set_body_poses(self, body: BodyHandle | str, pos, quat_wxyz=None) -> None:
        """Set body-to-world poses for every spawned env of `body`.

        Either `pos` (n, 3) + `quat_wxyz` (n, 4) (Isaac Lab order), or `pos` as (n, 4, 4)
        matrices with `quat_wxyz=None`. Accepts torch tensors (any device) or numpy arrays.
        """
        h = self._bodies[body] if isinstance(body, str) else body
        dev = h.part_transforms.device
        if quat_wxyz is None:
            m = _as_tensor(pos, dev)
        else:
            m = _pose_to_matrix_t(_as_tensor(pos, dev), _as_tensor(quat_wxyz, dev))
        if m.shape != (len(h.env_ids), 4, 4):
            raise ValueError(f"{h.name}: expected poses for {len(h.env_ids)} envs, got {tuple(m.shape)}")
        world = m[:, None] @ h.part_transforms[None]  # (n, P, 4, 4)
        tf = world[..., :3, :].reshape(-1, 3, 4).contiguous().cpu().numpy()
        self.core.set_object_transforms(h._flat_ids, tf)

    def set_body_poses_many(self, updates: Sequence[tuple[BodyHandle, torch.Tensor]]) -> None:
        """Update several bodies with one host transfer and one core call.

        `updates`: (handle, poses) pairs with poses (n, 4, 4) torch tensors on the renderer device.
        """
        if not updates:
            return
        mats, ids = [], []
        for h, m in updates:
            m = _as_tensor(m, h.part_transforms.device)
            if m.shape != (len(h.env_ids), 4, 4):
                raise ValueError(f"{h.name}: expected poses for {len(h.env_ids)} envs, got {tuple(m.shape)}")
            mats.append((m[:, None] @ h.part_transforms[None])[..., :3, :].reshape(-1, 3, 4))
            ids.append(h._flat_ids)
        tf = torch.cat(mats).contiguous().cpu().numpy()
        self.core.set_object_transforms(np.concatenate(ids), tf)

    def set_camera_poses(self, camera: str, pos, quat_wxyz=None, convention: str = "opengl",
                         env_ids: Sequence[int] | None = None) -> None:
        """Camera-to-world poses for `camera` in all (or `env_ids`) envs.

        `convention` is the camera-frame axis convention of the given poses: "opengl"/"usd"
        (Isaac Sim prims), "ros"/"opencv", or "world" (Isaac Lab, +X forward).
        """
        k = self._camera_index(camera)
        if isinstance(pos, torch.Tensor):
            pos = pos.detach().cpu().numpy()
        if isinstance(quat_wxyz, torch.Tensor):
            quat_wxyz = quat_wxyz.detach().cpu().numpy()
        pos = np.asarray(pos, dtype=np.float64)
        if quat_wxyz is None:
            m = pos
        else:
            m = np.zeros(pos.shape[:-1] + (4, 4))
            m[..., :3, :3] = quat_wxyz_to_matrix(quat_wxyz)
            m[..., :3, 3] = pos
            m[..., 3, 3] = 1.0
        m = convention_to_opencv(m, convention)
        idx = slice(None) if env_ids is None else np.asarray(env_ids)
        self._c2w[idx, k] = m

    def set_camera_intrinsics(self, camera: str, K, env_ids: Sequence[int] | None = None) -> None:
        k = self._camera_index(camera)
        idx = slice(None) if env_ids is None else np.asarray(env_ids)
        self._K[idx, k] = np.asarray(K, dtype=np.float64)

    def _camera_index(self, name: str) -> int:
        for i, c in enumerate(self.cameras):
            if c.name == name:
                return i
        raise KeyError(f"no camera named {name!r}")

    # ------------------------------------------------------------------ rendering

    def render(self, outputs: Sequence[str] | None = None) -> dict[str, torch.Tensor]:
        """Render every camera; returns {output: (N, K, H, W, C)} for a single resolution, or
        {output: {camera_name: (N, H, W, C)}} when cameras have different resolutions."""
        outputs = tuple(outputs) if outputs is not None else self.outputs
        for out in outputs:
            if out not in self.outputs:
                raise ValueError(f"output {out!r} was not requested at construction (outputs={self.outputs})")
        self.begin_frame()

        groups: dict[tuple[int, int], list[int]] = {}
        for k, c in enumerate(self.cameras):
            groups.setdefault((c.width, c.height), []).append(k)

        results = {}
        t0 = time.perf_counter()
        for (w, h), ks in groups.items():
            results[(w, h)] = (ks, self._render_group(w, h, ks, outputs))
        self.timings["total_ms"] = (time.perf_counter() - t0) * 1e3

        if len(groups) == 1:
            return next(iter(results.values()))[1]
        per_cam: dict[str, dict[str, torch.Tensor]] = {o: {} for o in outputs}
        for ks, res in results.values():
            for o, t in res.items():
                for j, k in enumerate(ks):
                    per_cam[o][self.cameras[k].name] = t[:, j]
        return per_cam

    def begin_frame(self) -> None:
        """Per-frame bookkeeping before one or more render_cameras() calls: default background,
        per-frame sampling seed (animate_seed) and timing counters."""
        if not self._background_set:
            self.set_background()
        if self.animate_seed:
            self.core.set_seed(self.seed + self._frame)
        self._frame += 1
        self.timings = {"render_ms": 0.0, "readback_ms": 0.0, "denoise_ms": 0.0, "total_ms": 0.0}

    def _render_group(self, w: int, h: int, ks: list[int], outputs) -> dict[str, torch.Tensor]:
        n, kk = self.num_envs, len(ks)
        near_far = np.tile(np.array([[self.cameras[k].near, self.cameras[k].far] for k in ks]), (n, 1))
        env_ids = np.repeat(np.arange(n, dtype=np.int32), kk)  # tiles are env-major
        exposure = np.tile([self.exposure if self.cameras[k].exposure is None else self.cameras[k].exposure
                            for k in ks], n)
        res = self.render_cameras(self._c2w[:, ks].reshape(-1, 4, 4), self._K[:, ks].reshape(-1, 3, 3),
                                  near_far, w, h, outputs, env_ids=env_ids, exposure=exposure)
        return {o: t.reshape(n, kk, *t.shape[1:]) for o, t in res.items()}

    def _set_tile_ctrl(self, layout: TileLayout, tw: int, th: int, tile_spp: np.ndarray):
        """Without accumulation: every pixel of tile i takes tile_spp[i] samples, and the unused
        tiles of a partly filled last tile row (no camera) take none. Returns the samples to
        schedule and, if the tiles' spp differ, the (fh, fw) per-pixel sample counts (Cycles
        normalizes by the scheduled count; those pixels need rescaling)."""
        m = len(tile_spp)
        uniform = bool((tile_spp == tile_spp[0]).all())
        if m == layout.tiles_x * layout.tiles_y and uniform:
            self.core.set_pixel_state(0, 0, 0)
            return int(tile_spp[0]), None
        if int(tile_spp.max()) > 0x7FFF:
            raise ValueError("per-camera spp is limited to 32767")
        key = (layout.tiles_x, layout.tiles_y, tw, th, tile_spp.tobytes())
        ctrl = self._tile_ctrl.get(key)
        if ctrl is None:
            per_tile = torch.zeros(layout.tiles_y * layout.tiles_x, dtype=torch.int32, device=self.device)
            per_tile[:m] = torch.as_tensor(tile_spp, dtype=torch.int32, device=self.device)
            ctrl = per_tile.view(layout.tiles_y, layout.tiles_x).repeat_interleave(th, 0).repeat_interleave(tw, 1)
            if len(self._tile_ctrl) >= 4:
                self._tile_ctrl.clear()
            self._tile_ctrl[key] = ctrl.contiguous()
        self.core.set_pixel_state(self._tile_ctrl[key].data_ptr(), 0, 0)
        return int(tile_spp.max()), None if uniform else self._tile_ctrl[key]

    def render_cameras(self, c2w, K, near_far, width: int, height: int,
                       outputs: Sequence[str], env_ids=None, exposure=None, spp=None) -> dict[str, torch.Tensor]:
        """Render M arbitrary cameras of one resolution in a single launch.

        Args:
            c2w: (M, 4, 4) camera-to-world in OpenCV axes (+X right, +Y down, +Z forward).
            K: (M, 3, 3) pixel intrinsics (continuous convention, centered principal point = W/2).
            near_far: (M, 2) clip distances along the view axis.
            width, height: image size of every camera.
            outputs: names from the renderer's `outputs`.
            env_ids: (M,) env each camera belongs to. With `isolate_envs`, camera m sees only
                objects of env env_ids[m] and shared ones; -1 (or None for all) sees everything.
            exposure: scalar or (M,) per-camera exposure for "rgb" / "rgb_hdr"; default
                `self.exposure`.
            spp: scalar or (M,) per-camera samples per pixel (with accumulation: of the pixels
                rendered fresh); default `self.spp`. All cameras still trace in one launch.

        Returns:
            {output: (M, H, W, C)} tensors on the renderer device. The tile order is the camera
            order, so callers can map results back to their own camera bundles.
        """
        to_np = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)  # noqa: E731
        c2w, K, near_far = to_np(c2w).astype(np.float64), to_np(K).astype(np.float64), to_np(near_far)
        m, g, w, h = len(c2w), self.guard, int(width), int(height)
        if m == 0:
            return {}
        tw, th = w + 2 * g, h + 2 * g
        layout = TileLayout.make(m, tw, th)
        fw, fh = layout.film_width, layout.film_height
        Kg = K.copy()
        Kg[:, 0, 2] += g
        Kg[:, 1, 2] += g

        tile_envs = None
        if self.isolate_envs and env_ids is not None:
            tile_envs = np.ascontiguousarray(to_np(env_ids), dtype=np.int32).reshape(-1)
            if len(tile_envs) != m:
                raise ValueError(f"env_ids has {len(tile_envs)} entries for {m} cameras")

        self.core.set_film(fw, fh)
        self.core.set_tiled_cameras(
            tw, th, layout.tiles_x,
            np.ascontiguousarray(c2w[:, :3], dtype=np.float32),
            np.ascontiguousarray(raster_to_camera(Kg), dtype=np.float32),
            np.ascontiguousarray(near_far, dtype=np.float32),
            tile_envs,
        )

        needed = set()
        for o in outputs:
            needed.update(_OUTPUT_PASSES[o])
        if self.denoise and ({"rgb", "rgb_hdr", "rgb_linear", "rgba_linear"} & set(outputs)):
            needed.update(("albedo", "denoise_normal"))

        tile_spp = np.broadcast_to(np.asarray(self.spp if spp is None else spp, dtype=np.int64).reshape(-1), (m,)).copy()
        if (tile_spp < 1).any() or (tile_spp >= 1 << 16).any():
            raise ValueError("spp must be in [1, 65535]")
        acc, hist, counts = self._accumulation, None, None
        if acc is not None:
            t_acc = time.perf_counter()
            needed = set(self._passes)  # the history needs every pass of every frame
            key = (self.history_slot, layout.tiles_x, layout.tiles_y, tw, th, m)
            hist = self._histories.get(key)
            if hist is None:
                hist = self._histories[key] = FilmHistory(layout.tiles_x, layout.tiles_y, tw, th, m, self.device)
            scheduled = hist.begin(self.core, acc, tile_spp, (c2w, K, near_far), tile_envs,
                                   [p for p in DATA_PASSES if p in needed], [p for p in SUM_PASSES if p in needed])
            self.timings["accumulate_ms"] = self.timings.get("accumulate_ms", 0.0) + (time.perf_counter() - t_acc) * 1e3
        else:
            scheduled, counts = self._set_tile_ctrl(layout, tw, th, tile_spp)
        self.core.set_samples(scheduled)
        self.core.render()
        self.timings["render_ms"] = self.timings.get("render_ms", 0.0) + self.core.last_timing()["render_ms"]

        t1 = time.perf_counter()
        film = {}
        for p in sorted(needed):
            nc = _PASS_COMPONENTS[p]
            buf = torch.empty((fh, fw, nc), dtype=torch.float32, device=self.device)
            self.core.read_pass(p, buf.data_ptr(), nc)
            film[p] = buf
        self.timings["readback_ms"] = self.timings.get("readback_ms", 0.0) + (time.perf_counter() - t1) * 1e3
        if counts is not None:  # per-camera spp: Cycles divided every pixel by `scheduled`
            scale = (float(scheduled) / counts.clamp(min=1).float())[..., None]
            for p in SUM_PASSES:
                if p in film:
                    film[p].mul_(scale)
        if hist is not None:
            t_acc = time.perf_counter()
            hist.end(self.core, acc, film, scheduled)
            self._last_hist = hist
            self.timings["accumulate_ms"] += (time.perf_counter() - t_acc) * 1e3

        if self.denoise and "albedo" in film:
            pad = self.mirror_guard
            src = {p: film[p] for p in ("combined", "albedo", "denoise_normal")}
            if pad:
                iy = _mirrored_tile_index(layout.tiles_y, th, pad, self.device)
                ix = _mirrored_tile_index(layout.tiles_x, tw, pad, self.device)
                src = {p: x.index_select(0, iy).index_select(1, ix) for p, x in src.items()}
            dh, dw = src["combined"].shape[:2]
            rgb = torch.empty((dh, dw, 3), dtype=torch.float32, device=self.device)
            self.core.denoise(
                src["combined"].data_ptr(), 4, src["albedo"].data_ptr(),
                src["denoise_normal"].data_ptr(), rgb.data_ptr(), dw, dh, self.denoise_quality,
            )
            if pad:
                rgb = rgb.view(layout.tiles_y, th + 2 * pad, layout.tiles_x, tw + 2 * pad, 3)
                rgb = rgb[:, pad : pad + th, :, pad : pad + tw].reshape(fh, fw, 3)
            self.timings["denoise_ms"] = self.timings.get("denoise_ms", 0.0) + self.core.last_timing()["denoise_ms"]
            film["combined"] = torch.cat([rgb, film["combined"][..., 3:]], dim=-1)

        def tiles(x: torch.Tensor) -> torch.Tensor:
            c = x.shape[-1]
            x = x.view(layout.tiles_y, th, layout.tiles_x, tw, c).permute(0, 2, 1, 3, 4)
            x = x.reshape(layout.tiles_y * layout.tiles_x, th, tw, c)[:m]
            return x[:, g : g + h, g : g + w]

        res = {}
        hdr = None
        for o in outputs:
            if o in ("rgb", "rgb_hdr"):
                if hdr is None:
                    e = self.exposure if exposure is None else exposure
                    e = torch.as_tensor(np.broadcast_to(np.asarray(e, dtype=np.float32), (m,)).copy(),
                                        device=self.device)
                    hdr = tiles(film["combined"])[..., :3] * e[:, None, None, None]
                res[o] = encode_ldr(hdr, self.tonemap) if o == "rgb" else hdr.contiguous()
            elif o in ("rgb_linear", "rgba_linear"):
                rgba = tiles(film["combined"])
                if o == "rgb_linear":
                    res[o] = rgba[..., :3].contiguous()
                else:
                    res[o] = rgba.contiguous()
            elif o in ("depth", "distance_to_camera"):
                d = tiles(film["depth"]).clone()
                d[d >= _CYCLES_NO_HIT_DEPTH] = float("inf")
                if o == "distance_to_camera":
                    Kt = torch.as_tensor(K, dtype=torch.float32, device=self.device)  # (m, 3, 3)
                    u = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
                    v = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
                    xs = (u[None, None, :] - Kt[:, 0, 2, None, None]) / Kt[:, 0, 0, None, None]
                    ys = (v[None, :, None] - Kt[:, 1, 2, None, None]) / Kt[:, 1, 1, None, None]
                    d = d * torch.sqrt(1.0 + xs * xs + ys * ys)[..., None]
                res[o] = d
            elif o == "instance_id":
                res[o] = tiles(film["object_id"]).round().to(torch.int32)
            elif o == "normals":
                res[o] = tiles(film["normal"]).contiguous()
            elif o == "position":
                res[o] = tiles(film["position"]).contiguous()
            elif o == "albedo":
                res[o] = tiles(film["albedo"]).contiguous()
        return res
