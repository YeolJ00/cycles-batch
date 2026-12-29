"""Isaac Lab 3.x camera renderer backend built on cycles_batch.

Lifecycle (driven by :class:`~isaaclab.sensors.camera.Camera` and the simulation's render
context): ``prepare_stage`` -> ``create_render_data`` / ``set_outputs`` per camera ->
per frame ``update_camera`` (pose, intrinsics), ``update_transforms`` (physics -> scene),
``render_batch`` (all cameras) and ``read_output``.

Every camera sharing this renderer is drawn in one Cycles launch per resolution: each
environment's view is a tile of one film. Outputs are written straight into the camera's
pre-allocated buffers on the GPU.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp

from isaaclab.renderers import BaseRenderer, CameraRenderSpec, RenderBufferKind, RenderBufferSpec
from isaaclab.sim import SimulationContext

from ..accumulation import TemporalAccumulation
from ..renderer import BatchRenderer, _pose_to_matrix_t, encode_ldr
from ..usd import LUMENS_PER_WATT, rtx_camera_exposure, rtx_tonemap
from .scene_builder import IsaacLabSceneBuilder, SceneBinding

if TYPE_CHECKING:
    from isaaclab.sensors.camera.camera_data import CameraData
    from isaaclab.utils.warp import ProxyArray

    from .renderer_cfg import CyclesRendererCfg

logger = logging.getLogger(__name__)

# Isaac Lab output -> cycles_batch output it is derived from.
_SOURCE = {
    "rgba": "rgb_hdr",  # encoded per camera (tonemap)
    "rgb": "rgb_hdr",
    "rgb_hdr": "rgb_hdr",
    "albedo": "albedo",
    "depth": "depth",
    "distance_to_image_plane": "depth",
    "distance_to_camera": "distance_to_camera",
    "normals": "normals",
    "instance_segmentation": "instance_id",
}

# Rotation taking Isaac Lab's "world" camera axes (+X forward, +Y left, +Z up) to OpenCV axes.
_WORLD_TO_CV = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class CyclesCameraData:
    """Per-camera (one Isaac Camera sensor = N environment views) render state."""

    spec: CameraRenderSpec
    num_views: int
    width: int
    height: int
    near: float
    far: float
    depth_clipping: str
    data_types: tuple[str, ...]
    outputs: dict[str, torch.Tensor] = field(default_factory=dict)
    pos: torch.Tensor | None = None  # (N, 3)
    quat_xyzw: torch.Tensor | None = None  # (N, 4), world-convention camera axes
    K: torch.Tensor | None = None  # (N, 3, 3)
    env_ids: np.ndarray | None = None  # (N,) env each view renders (-1: sees every env)
    exposure: np.ndarray | None = None  # (N,) Cycles radiance -> rgb_hdr multiplier per view
    tonemap: str = "aces"  # rgb encoding (encode_ldr mode)
    # Views whose camera prim sits under a physics body follow that body, as in Isaac RTX (which
    # reads the prim's Fabric transform): the sensor's pose is only refreshed every frame with
    # CameraCfg.update_latest_camera_pose=True (default False), so it lags a moving mount.
    mount_body: torch.Tensor | None = None  # (N,) body index in the SceneDataProvider array, -1: none
    mount_local: torch.Tensor | None = None  # (N, 4, 4) OpenCV camera frame in its body's frame
    mounted: bool = False  # any view mounted

    def c2w_opencv(self) -> torch.Tensor:
        x, y, z, w = self.quat_xyzw.unbind(-1)
        m = _pose_to_matrix_t(self.pos, torch.stack([w, x, y, z], dim=-1))
        m[:, :3, :3] = m[:, :3, :3] @ _WORLD_TO_CV.to(m.device, m.dtype)
        return m


class CyclesRenderer(BaseRenderer):
    """Cycles path tracer as an Isaac Lab camera renderer (CUDA, no RT cores needed)."""

    cfg: CyclesRendererCfg

    def __init__(self, cfg: CyclesRendererCfg):
        self.cfg = cfg
        sim = SimulationContext.instance()
        device = cfg.device or str(sim.device)
        if device == "cuda":
            device = f"cuda:{torch.cuda.current_device()}"
        if not device.startswith("cuda"):
            raise ValueError(f"CyclesRenderer renders on CUDA; got device {device!r}")
        self.device = device
        self._sdp = sim.get_scene_data_provider()
        self._stage = None
        self._num_envs = 0
        self._renderer: BatchRenderer | None = None
        self._binding: SceneBinding | None = None
        self._cameras: list[CyclesCameraData] = []
        self._last_transforms_timestamp = None
        self._body_paths: list[str] = []
        self._env_rx = None  # matches env-namespace paths: (env index, rest of the path)
        self._env_template: str | None = None  # "/World/envs/env_{}"
        self._poses_cache: tuple[Any, torch.Tensor] | None = None  # (timestamp, body poses)
        self._palette: torch.Tensor | None = None
        self._id_to_labels: dict | None = None
        self.timings: dict[str, float] = {}
        self._env_of = None  # prim path -> env index (-1 outside the env namespace)
        self.history_tag = None  # extra key of the accumulation histories (benchmarks: one per setting)
        """Last frame, in ms: transforms (physics -> Cycles), cycles (path tracing incl. scene
        update), readback, denoise, write (into the camera buffers)."""

    # ------------------------------------------------------------------ contract

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        return self.cfg.supported_output_types()

    def prepare_stage(self, stage: Any, num_envs: int) -> None:
        self._stage = stage
        self._num_envs = int(num_envs)
        if self._renderer is None:
            c = self.cfg
            self._renderer = BatchRenderer(
                max(1, self._num_envs), [], spp=c.spp, denoise=c.denoise, denoise_quality=c.denoise_quality,
                denoise_guard_px=c.denoise_guard_px,
                denoise_guard_render_px=c.denoise_guard_render_px, outputs=("rgb",), device=self.device,
                max_bounces=c.max_bounces, pixel_filter_width=c.pixel_filter_width, seed=c.seed,
                animate_seed=c.animate_seed, isolate_envs=c.isolate_envs, accumulation=self._accumulation_settings(),
                bvh_refit=c.bvh_refit, merge_parts=c.merge_parts, wavefront_scale=c.wavefront_scale,
            )

    def _accumulation_settings(self) -> TemporalAccumulation | None:
        a = self.cfg.accumulation
        if a is None:
            return None
        names = [f.name for f in dataclasses.fields(TemporalAccumulation) if hasattr(a, f.name)]
        return TemporalAccumulation(**{n: (tuple(v) if isinstance(v, list) else v)
                                       for n in names for v in [getattr(a, n)]})

    def create_render_data(self, spec: CameraRenderSpec) -> CyclesCameraData:
        cfg = spec.cfg
        clip = getattr(cfg.spawn, "clipping_range", None) if cfg.spawn is not None else None
        near, far = (float(clip[0]), float(clip[1])) if clip is not None else (0.01, 1.0e6)
        supported = {str(k) for k in self.supported_output_types()}
        data_types = tuple(t for t in cfg.data_types if t in supported)
        if not data_types:
            raise ValueError(f"CyclesRenderer: none of {cfg.data_types} is supported ({sorted(supported)})")
        if "rgb" in data_types and "rgba" not in data_types:
            data_types = data_types + ("rgba",)  # rgb aliases the rgba buffer
        self._renderer.enable_outputs(sorted({_SOURCE[t] for t in data_types}))
        rd = CyclesCameraData(
            spec=spec, num_views=int(spec.view_count or spec.num_instances), width=int(cfg.width),
            height=int(cfg.height), near=near, far=far,
            depth_clipping=getattr(cfg, "depth_clipping_behavior", "none"), data_types=data_types,
        )
        rd.exposure = self._camera_exposure(spec, rd.num_views)
        if self.cfg.tonemap != "auto":
            rd.tonemap = self.cfg.tonemap
        else:  # as Isaac RTX: requesting HdrColor switches the camera's LdrColor to clipped linear
            rd.tonemap = "clamp" if "rgb_hdr" in cfg.data_types else rtx_tonemap()
        self._cameras.append(rd)
        return rd

    def set_outputs(self, render_data: CyclesCameraData, output_data: dict[str, ProxyArray]) -> None:
        render_data.outputs = {name: proxy.torch for name, proxy in output_data.items()}

    def update_camera(self, render_data: CyclesCameraData, positions: ProxyArray, orientations: ProxyArray,
                      intrinsics: ProxyArray) -> None:
        dev = self.device
        render_data.pos = positions.torch.to(dev, torch.float32).reshape(-1, 3).clone()
        render_data.quat_xyzw = orientations.torch.to(dev, torch.float32).reshape(-1, 4).clone()
        render_data.K = intrinsics.torch.to(dev, torch.float32).reshape(-1, 3, 3).clone()

    def update_camera_intrinsics(self, render_data: CyclesCameraData, intrinsics: wp.array, parameters: wp.array):
        render_data.K = wp.to_torch(intrinsics).to(self.device, torch.float32).reshape(-1, 3, 3).clone()

    def update_transforms(self) -> None:
        self._ensure_scene()
        b = self._binding
        if b is None or len(b.object_ids) == 0:
            return
        backend = self._sdp.backend
        stamp = getattr(backend, "transforms_timestamp", None)
        if stamp is not None and stamp == self._last_transforms_timestamp:
            return
        t0 = time.perf_counter()
        poses = self._body_poses()
        if poses is None:
            return
        world = poses[b.body_index] @ b.part_transforms  # (n_obj, 4, 4)
        tf = world[:, :3, :].contiguous().cpu().numpy()
        self._renderer.core.set_object_transforms(b.object_ids, tf)
        self._last_transforms_timestamp = stamp
        self.timings["transforms"] = 1e3 * (time.perf_counter() - t0)

    def update_geometries(self) -> None:
        """Deformable geometry is not supported yet; rigid bodies only."""
        return

    def render(self, render_data: CyclesCameraData) -> None:
        self.render_batch([render_data])

    def render_batch(self, render_data: Sequence[CyclesCameraData]) -> None:
        if not render_data:
            return
        self._ensure_scene()
        r = self._renderer
        r.begin_frame()
        t_write = 0.0
        groups: dict[tuple[int, int], list[CyclesCameraData]] = {}
        for rd in render_data:
            if rd.pos is None:
                raise RuntimeError("CyclesRenderer: camera pose not set (update_camera was not called)")
            groups.setdefault((rd.width, rd.height), []).append(rd)
        for (w, h), rds in groups.items():
            c2w = torch.cat([self._camera_c2w(rd) for rd in rds])
            K = torch.cat([rd.K for rd in rds])
            near_far = np.concatenate([np.tile([[rd.near, rd.far]], (rd.num_views, 1)) for rd in rds])
            env_ids = np.concatenate([self._view_envs(rd) for rd in rds])
            exposure = np.concatenate([rd.exposure for rd in rds])
            needed = sorted({_SOURCE[t] for rd in rds for t in rd.data_types})
            r.history_slot = (self.history_tag, tuple(id(rd) for rd in rds))  # accumulation history per camera group
            spp = [self._camera_spp(rd) for rd in rds]
            spp = None if all(x is None for x in spp) else np.concatenate(
                [np.full(rd.num_views, r.spp if x is None else x) for rd, x in zip(rds, spp)])
            res = r.render_cameras(c2w, K, near_far, w, h, needed, env_ids=env_ids, exposure=exposure, spp=spp)
            t0 = time.perf_counter()
            start = 0
            for rd in rds:
                stop = start + rd.num_views
                self._write_outputs(rd, {k: v[start:stop] for k, v in res.items()})
                start = stop
            t_write += time.perf_counter() - t0
        self.timings.update(cycles=r.timings.get("render_ms", 0.0), readback=r.timings.get("readback_ms", 0.0),
                            denoise=r.timings.get("denoise_ms", 0.0), write=1e3 * t_write)

    def read_output(self, render_data: CyclesCameraData, camera_data: CameraData) -> None:
        if "instance_segmentation" in render_data.data_types:
            camera_data.info["instance_segmentation"] = {"idToLabels": self._labels()}

    def _camera_spp(self, rd: CyclesCameraData) -> int | None:
        path = rd.spec.cfg.prim_path
        for pattern, spp in (self.cfg.camera_spp or {}).items():
            if re.search(pattern, path):
                return int(spp)
        return None

    def reset(self, render_data: CyclesCameraData | None, env_ids: Sequence[int] | None = None) -> None:
        """Env reset: drop the accumulated history of these envs' tiles (all cameras). Motion of
        objects is detected anyway; this also covers changes the renderer does not track."""
        if self._renderer is not None and self._renderer.accumulation is not None:
            ids = None if env_ids is None else [int(e) for e in (env_ids.tolist() if hasattr(env_ids, "tolist") else env_ids)]
            self._renderer.reset_history(ids)

    def cleanup(self, render_data: CyclesCameraData | None) -> None:
        if render_data is not None and render_data in self._cameras:
            self._cameras.remove(render_data)
        if self._renderer is not None:
            self._renderer.clear_history()  # histories are keyed by camera group; rebuilt on demand

    def close(self) -> None:
        self._cameras.clear()
        self._binding = None
        self._renderer = None  # releases the Cycles session

    # ------------------------------------------------------------------ internals

    def _ensure_scene(self) -> None:
        if self._binding is not None:
            return
        if self._renderer is None:
            raise RuntimeError("CyclesRenderer: prepare_stage() was not called")
        sim = SimulationContext.instance()
        plan = sim.get_clone_plan()
        body_paths = list(self._sdp.backend.transform_paths) if self._sdp.backend is not None else []
        self._body_paths = body_paths
        positions = self._env_positions(plan)
        builder = IsaacLabSceneBuilder(self._renderer, self._stage, plan, body_paths, positions,
                                       light_scale=self.cfg.light_scale)
        self._binding = builder.build()
        self._env_of = builder._env_of
        self._env_rx = builder._env_rx
        self._env_template = getattr(plan, "env_template", None) if plan is not None else None
        logger.info("CyclesRenderer scene: %s", self._binding.stats)
        self._last_transforms_timestamp = None

    def _camera_exposure(self, spec: CameraRenderSpec, n: int) -> np.ndarray:
        """Per-view multiplier from Cycles radiance (nits / 683) to Isaac RTX's exposed HdrColor."""
        if self.cfg.exposure is not None:
            return np.full(n, LUMENS_PER_WATT * float(self.cfg.exposure))
        paths = list(getattr(spec, "camera_prim_paths", None) or [])

        def one(path):
            prim = self._stage.GetPrimAtPath(path) if self._stage is not None and path else None
            return LUMENS_PER_WATT * rtx_camera_exposure(prim)

        if len(paths) == n:
            return np.array([one(p) for p in paths])
        return np.full(n, one(paths[0] if paths else None))

    def _view_envs(self, rd: CyclesCameraData) -> np.ndarray:
        """Env of each view of a camera: parsed from the camera prim paths, else view i = env i
        when the sensor has one view per env; cameras outside the env namespace see every env."""
        if rd.env_ids is None:
            paths = list(rd.spec.camera_prim_paths or ())
            if len(paths) == rd.num_views and self._env_of is not None:
                envs = [self._env_of(p) for p in paths]
            elif rd.num_views == self._num_envs:
                envs = list(range(rd.num_views))
            else:
                envs = [-1] * rd.num_views
            rd.env_ids = np.asarray(envs, dtype=np.int32)
        return rd.env_ids

    def _env_positions(self, plan) -> np.ndarray:
        if plan is not None and getattr(plan, "positions", None) is not None:
            return np.asarray(plan.positions, dtype=np.float64)
        scene = self._sdp.get_interactive_scene()
        if scene is not None:
            return scene.env_origins.detach().cpu().numpy().astype(np.float64)
        return np.zeros((max(1, self._num_envs), 3))

    def _body_poses(self) -> torch.Tensor | None:
        """Body poses of the current physics state, fetched once per SceneDataProvider timestamp."""
        stamp = getattr(self._sdp.backend, "transforms_timestamp", None)
        if stamp is not None and self._poses_cache is not None and self._poses_cache[0] == stamp:
            return self._poses_cache[1]
        poses = self._body_transforms()
        if poses is not None:
            self._poses_cache = (stamp, poses)
        return poses

    def _camera_c2w(self, rd: CyclesCameraData) -> torch.Tensor:
        """(N, 4, 4) OpenCV camera-to-world of a camera's views: the sensor pose, or for views
        mounted on a physics body, the body's current pose times the camera's offset on it."""
        c2w = rd.c2w_opencv()
        if rd.mount_body is None:
            self._find_mounts(rd)
        if rd.mounted:
            poses = self._body_poses()
            if poses is not None:
                m = rd.mount_body >= 0
                c2w[m] = poses[rd.mount_body[m]] @ rd.mount_local[m]
        return c2w

    def _find_mounts(self, rd: CyclesCameraData) -> None:
        """Nearest physics-body ancestor of each view's camera prim, and the camera's rigid offset
        from it (read from USD, where body and camera prims keep their authored relative pose).
        When only the source camera prim is authored (Newton keeps env 0's prims; the other envs
        exist only in the physics model), view i rides env i's copy of the source body."""
        n = rd.num_views
        body = np.full(n, -1, dtype=np.int64)
        local = np.tile(np.eye(4), (n, 1, 1))
        paths = list(rd.spec.camera_prim_paths or ())
        if paths and self._body_paths and self._stage is not None:
            from pxr import UsdGeom

            from ..usd import world_transform

            index = {p: i for i, p in enumerate(self._body_paths)}
            cache = UsdGeom.XformCache()

            def mount_of(path):
                anc = path.rsplit("/", 1)[0]
                while anc and anc not in index:
                    anc = anc.rsplit("/", 1)[0]
                cam, parent = self._stage.GetPrimAtPath(path), self._stage.GetPrimAtPath(anc) if anc else None
                if not anc or not cam or not parent:
                    return None
                wb = world_transform(parent, cache=cache)
                wb[:3, :3] /= np.linalg.norm(wb[:3, :3], axis=0)  # the body's rigid frame (physics poses)
                rel = np.linalg.inv(wb) @ world_transform(cam, cache=cache)
                rel[:3, :3] /= np.linalg.norm(rel[:3, :3], axis=0)
                rel[:3, :3] = rel[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # USD camera (-Z fwd, +Y up) -> OpenCV
                return anc, rel

            if len(paths) == n:
                for v, path in enumerate(paths):
                    hit = mount_of(path)
                    if hit is not None:
                        body[v], local[v] = index[hit[0]], hit[1]
            elif len(paths) == 1 and self._env_rx is not None and self._env_template:
                hit = mount_of(paths[0])
                m = self._env_rx.match(hit[0]) if hit is not None else None
                if m is not None:
                    rest = m.group(2) or ""
                    for v in range(n):
                        b = index.get(self._env_template.format(v) + rest)
                        if b is not None:
                            body[v], local[v] = b, hit[1]
        rd.mount_body = torch.as_tensor(body, device=self.device)
        rd.mount_local = torch.as_tensor(local, device=self.device, dtype=torch.float32)
        rd.mounted = bool((body >= 0).any())
        if rd.mounted:
            logger.info("CyclesRenderer: %d/%d views of %s follow their physics body", int((body >= 0).sum()), n,
                        paths[0] if paths else "?")

    def _body_transforms(self) -> torch.Tensor | None:
        """(num_bodies, 4, 4) world poses of all published physics bodies, on the render device."""
        from isaaclab.scene_data import SceneDataFormat

        out = SceneDataFormat.Transform()
        if not self._sdp.get_transforms(out):
            return None
        t = wp.to_torch(out.transforms).to(self.device, torch.float32).reshape(-1, 7)
        if t.shape[0] != self._binding.num_bodies:
            raise RuntimeError(
                f"CyclesRenderer: physics publishes {t.shape[0]} bodies but the scene was built for "
                f"{self._binding.num_bodies}; the body layout changed after the first render"
            )
        x, y, z, w = t[:, 3], t[:, 4], t[:, 5], t[:, 6]
        return _pose_to_matrix_t(t[:, :3], torch.stack([w, x, y, z], dim=-1))

    def _labels(self) -> dict:
        if self._id_to_labels is None:
            paths = {0: "BACKGROUND", 1: "UNLABELLED", **self._binding.instance_paths}
            if self.cfg.colorize_instance_segmentation:
                colors = self._palette_colors()
                self._id_to_labels = {colors[i]: p for i, p in paths.items()}
            else:
                self._id_to_labels = dict(paths)
        return self._id_to_labels

    def _palette_colors(self) -> list[tuple[int, int, int, int]]:
        """Isaac Lab's instance colors (``random_color_from_id``), made unique: its hash repeats
        colors from a few thousand ids on (ids 2649 and 3026 share one), which would merge two
        prims in ``idToLabels``. A repeated color is replaced by the next free rehash."""
        from isaaclab.renderers.segmentation_colors import random_color_from_id

        n = max(self._binding.instance_paths, default=1) + 1
        used, colors = set(), []
        for i in range(n):
            c, k = random_color_from_id(i), 0
            while c in used:
                k += 1
                c = random_color_from_id(i + k * 1_000_003)
            used.add(c)
            colors.append(c)
        return colors

    def _instance_palette(self) -> torch.Tensor:
        if self._palette is None:
            self._palette = torch.tensor(self._palette_colors(), dtype=torch.uint8, device=self.device)
        return self._palette

    def _write_outputs(self, rd: CyclesCameraData, res: dict[str, torch.Tensor]) -> None:
        for name, buf in rd.outputs.items():
            if name not in rd.data_types:
                continue
            if name == "rgb" and "rgba" in rd.outputs:
                continue  # rgb is a view into rgba
            src = res[_SOURCE[name]]
            if name == "rgba":
                buf[..., :3].copy_(encode_ldr(src, rd.tonemap))
                buf[..., 3] = 255
            elif name == "albedo":
                buf[..., :3].copy_(encode_ldr(src, "srgb" if self.cfg.tonemap == "srgb" else "clamp"))
                buf[..., 3] = 255
            elif name in ("depth", "distance_to_image_plane", "distance_to_camera"):
                d = src
                if rd.depth_clipping == "max":
                    d = torch.where(torch.isfinite(d), d.clamp(max=rd.far), torch.full_like(d, rd.far))
                elif rd.depth_clipping == "zero":
                    d = torch.where(torch.isfinite(d) & (d <= rd.far), d, torch.zeros_like(d))
                buf.copy_(d)
            elif name == "instance_segmentation":
                ids = src[..., 0].long()
                if self.cfg.colorize_instance_segmentation:
                    buf.copy_(self._instance_palette()[ids.clamp(max=len(self._instance_palette()) - 1)])
                else:
                    buf.copy_(src)
            else:
                buf.copy_(src.to(buf.dtype))
