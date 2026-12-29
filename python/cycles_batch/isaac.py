"""Isaac Lab bridge: mirror an InteractiveScene into a BatchRenderer and expose a
TiledCamera-like sensor.

Physics runs in Isaac Lab headless with RTX rendering disabled. Every render step the bridge
reads rigid-object root poses and articulation link poses (GPU tensors) and pushes them to the
Cycles scene in one call; cameras attached to links follow them.

Only the attributes below are used, so the bridge works with any object exposing them:

    scene.stage, scene.num_envs, scene.env_origins (N, 3) tensor,
    scene.rigid_objects:  {name: obj} with obj.cfg.prim_path and
                          obj.data.root_pos_w (N, 3) / obj.data.root_quat_w (N, 4),
    scene.articulations:  {name: art} with art.cfg.prim_path, art.body_names and
                          art.data.body_pos_w (N, L, 3) / art.data.body_quat_w (N, L, 4),
    scene.rigid_object_collections (optional): {name: coll} with coll.cfg.rigid_objects
                          {body_name: cfg with prim_path}, coll.body_names and
                          coll.data.body_pos_w (N, M, 3) / coll.data.body_quat_w (N, M, 4).

Works with Isaac Lab 2.x (torch tensors, quaternions w,x,y,z) and 3.x (ProxyArray data,
quaternions x,y,z,w); see `quat_order`.

Import this module only after Isaac Sim is launched (`launch_simulation` / `AppLauncher`): it
imports `pxr`, and loading a `pxr` build before Kit's own breaks Kit's USD plugins.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

import numpy as np
import torch

from .cameras import CameraSpec
from .renderer import BatchRenderer, BodyHandle, _pose_to_matrix_t
from .usd import (
    LUMENS_PER_WATT,
    UsdAssetLoader,
    add_usd_light,
    camera_intrinsics_from_usd,
    is_usd_light,
    rtx_camera_exposure,
    rtx_tonemap,
    set_rtx_ambient,
)

log = logging.getLogger(__name__)

try:
    from pxr import Usd, UsdGeom, UsdPhysics
except ImportError as exc:  # pragma: no cover
    raise ImportError("cycles_batch.isaac needs OpenUSD (Isaac Sim's pxr or usd-core)") from exc

ENV_REGEX_NS = "{ENV_REGEX_NS}"


@dataclass
class _TrackedBody:
    handle: BodyHandle
    source: object  # RigidObject or Articulation
    link_index: int | None  # None: rigid object root
    prim_path: str  # template (env 0) body prim path


def _as_torch(x) -> torch.Tensor:
    """Isaac Lab 3.x data properties are ProxyArray (zero-copy `.torch` view); 2.x are tensors."""
    t = getattr(x, "torch", None)
    return t if isinstance(t, torch.Tensor) else x


def _detect_quat_order(sample) -> str:
    # Isaac Lab 3.0 switched data to ProxyArray and quaternions to (x, y, z, w) in the same
    # release, so the container type tells the convention.
    return "xyzw" if isinstance(getattr(sample, "torch", None), torch.Tensor) else "wxyz"


def _template_path(prim_path: str, env_ns: str, env0: str) -> str:
    """'/World/envs/env_.*/Robot' or '{ENV_REGEX_NS}/Robot' -> '/World/envs/env_0/Robot'."""
    p = prim_path.replace(ENV_REGEX_NS, env_ns + "/env_.*")
    return re.sub(r"env_\.\*|env_\[[^\]]*\][*+]?", env0.rsplit("/", 1)[-1], p)


def _find_rigid_body(stage: Usd.Stage, root_path: str) -> Usd.Prim:
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        raise ValueError(f"prim {root_path} not found")
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
    return root


def _find_links(stage: Usd.Stage, root_path: str, body_names) -> dict[str, Usd.Prim]:
    root = stage.GetPrimAtPath(root_path)
    found = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() in body_names and prim.GetName() not in found:
            found[prim.GetName()] = prim
    missing = [b for b in body_names if b not in found]
    if missing:
        raise ValueError(f"articulation at {root_path}: no rigid-body prims for links {missing}")
    return found


class IsaacLabBridge:
    """Builds the Cycles scene from an Isaac Lab scene and keeps it in sync.

    Args:
        scene: Isaac Lab InteractiveScene (or a duck-typed equivalent).
        cameras: camera specs; `prim_path` (regex, env-relative or with {ENV_REGEX_NS}) attaches
            a camera to a prim that follows the physics body it belongs to. CameraSpec.fov_deg=None
            and intrinsics=None read intrinsics from a UsdGeom.Camera prim.
        env_ns: environment namespace in the stage.
        include_static: also render non-physics geometry inside env_0 (tables, walls...), cloned
            to every env, and geometry outside the env namespace (ground, global props).
        light_scale: multiplier on converted UsdLux intensities.
        isolate_envs: each env's cameras see only that env plus shared geometry and lights
            (ground, global lights), however close the envs are. Done in the Cycles kernel (rays
            skip other envs' instances), so neighbours neither show up nor cast shadows.
        **renderer_kwargs: forwarded to BatchRenderer (spp, denoise, outputs, device, ...).
            Colors default to what an Isaac RTX ``rgb`` camera outputs: ``tonemap`` from RTX's
            settings (`usd.rtx_tonemap`, ACES + sRGB by default) and each camera's exposure from
            its UsdGeom.Camera prim (`usd.rtx_camera_exposure`, RTX's defaults for other
            cameras). Passing ``exposure`` fixes it for every camera without its own
            `CameraSpec.exposure`.
    """

    def __init__(self, scene, cameras: list[CameraSpec], *, env_ns: str = "/World/envs",
                 include_static: bool = True, light_scale: float = 1.0, isolate_envs: bool = True,
                 quat_order: str = "auto", **renderer_kwargs):
        if quat_order not in ("auto", "wxyz", "xyzw"):
            raise ValueError("quat_order must be 'auto', 'wxyz' or 'xyzw'")
        self.quat_order = quat_order
        self.scene = scene
        self.stage: Usd.Stage = scene.stage
        self.num_envs = int(scene.num_envs)
        self.env_ns = env_ns
        self.env0 = f"{env_ns}/env_0"
        self.loader = UsdAssetLoader(self.stage)
        self.env_origins = torch.as_tensor(scene.env_origins, dtype=torch.float32)
        self._tracked: list[_TrackedBody] = []

        self._prim_exposure = "exposure" not in renderer_kwargs
        renderer_kwargs.setdefault("tonemap", rtx_tonemap())
        renderer_kwargs.setdefault("exposure", LUMENS_PER_WATT * rtx_camera_exposure(None))
        cameras = [self._resolve_camera(c) for c in cameras]
        self.renderer = BatchRenderer(self.num_envs, cameras, isolate_envs=isolate_envs, **renderer_kwargs)
        dev = self.renderer.device
        self.env_origins = self.env_origins.to(dev)
        self._origin0 = self.env_origins[0].clone()

        tracked_paths = []
        for name, obj in getattr(scene, "rigid_objects", {}).items():
            body = _find_rigid_body(self.stage, _template_path(obj.cfg.prim_path, env_ns, self.env0))
            tracked_paths.append(str(body.GetPath()))
            self._track(name, body, obj, None, pass_id=len(self._tracked) + 1)
        for name, coll in (getattr(scene, "rigid_object_collections", None) or {}).items():
            for bi, bname in enumerate(coll.body_names):
                obj_cfg = coll.cfg.rigid_objects.get(bname)
                if obj_cfg is None:
                    log.warning("collection %s: no cfg for body %s; skipped", name, bname)
                    continue
                body = _find_rigid_body(self.stage, _template_path(obj_cfg.prim_path, env_ns, self.env0))
                tracked_paths.append(str(body.GetPath()))
                self._track(f"{name}/{bname}", body, coll, bi, pass_id=len(self._tracked) + 1)
        for name, art in getattr(scene, "articulations", {}).items():
            root = _template_path(art.cfg.prim_path, env_ns, self.env0)
            links = _find_links(self.stage, root, list(art.body_names))
            link_paths = [str(p.GetPath()) for p in links.values()]
            tracked_paths.extend(link_paths)
            for li, bname in enumerate(art.body_names):
                prim = links[bname]
                here = str(prim.GetPath())
                # Links may be nested (child link prims under their parent link, as in Isaac Lab
                # 3.x flat assets): exclude only the subtrees of descendant links.
                below = [p for p in link_paths if p.startswith(here + "/")]
                self._track(f"{name}/{bname}", prim, art, li, pass_id=len(self._tracked) + 1, exclude=below)

        if include_static:
            self._add_static(tracked_paths)
        self._add_lights(light_scale)
        self._init_cameras()

    # ------------------------------------------------------------------ construction

    def _track(self, name, prim, source, link_index, pass_id, exclude=()):
        asset = self.loader.load_body(prim, name=name, exclude_paths=exclude)
        if not asset.parts:
            log.info("body %s has no render geometry; skipped", name)
            return
        handle = self.renderer.spawn(asset, name=name, pass_id=pass_id, poses=self._env_poses(self.loader.body_pose(prim)))
        self._tracked.append(_TrackedBody(handle, source, link_index, str(prim.GetPath())))

    def _env_poses(self, pose_env0: np.ndarray) -> np.ndarray:
        """Replicate an env_0 world pose to every env by its origin offset."""
        off = (self.env_origins - self.env_origins[0]).cpu().numpy()
        m = np.tile(pose_env0, (self.num_envs, 1, 1))
        m[:, :3, 3] += off
        return m

    def _add_static(self, tracked_paths):
        # 1. Non-physics geometry inside env_0, cloned to every env by origin offset. Tracked
        #    bodies are excluded (a robot root keeps only its non-link geometry).
        env0 = self.stage.GetPrimAtPath(self.env0)
        if env0 and env0.IsValid():
            for child in env0.GetChildren():
                if str(child.GetPath()) in tracked_paths:
                    continue
                asset = self.loader.load_body(child, name=f"static:{child.GetName()}", exclude_paths=tracked_paths)
                if asset.parts:
                    self.renderer.spawn(asset, name=asset.name, poses=self._env_poses(self.loader.body_pose(child)))
        # 2. Geometry outside the env namespace (ground plane, global props): one shared
        #    instance. Walk the ancestors of env_ns and take their other children.
        chain = []
        prim = self.stage.GetPrimAtPath(self.env_ns)
        while prim and prim.IsValid() and not prim.IsPseudoRoot():
            chain.append(prim)
            prim = prim.GetParent()
        if not chain:
            return
        on_chain = {str(p.GetPath()) for p in chain}
        for anc in [self.stage.GetPseudoRoot()] + chain[1:][::-1]:
            for child in anc.GetChildren():
                if str(child.GetPath()) in on_chain:
                    continue
                asset = self.loader.load_body(child, name=f"global:{child.GetPath()}")
                if asset.parts:
                    self.renderer.add_static(asset, transform=self.loader.body_pose(child))

    def _add_lights(self, scale: float):
        have_dome = False
        env_prefix = self.env_ns.rstrip("/") + "/env_"
        for prim in self.stage.Traverse():
            if is_usd_light(prim):
                # Lights inside an env (cloned to every env) light only their env.
                path, env_id = str(prim.GetPath()), None
                if path.startswith(env_prefix):
                    idx = path[len(env_prefix):].split("/", 1)[0]
                    env_id = int(idx) if idx.isdigit() else None
                have_dome |= add_usd_light(self.renderer, prim, self.loader.world(prim), scale, env_id=env_id) == "dome"
        if not have_dome:
            self.renderer.set_background((0.0, 0.0, 0.0), 0.0)  # as Isaac RTX: black sky
        set_rtx_ambient(self.renderer, scale)

    def _resolve_camera(self, spec: CameraSpec) -> CameraSpec:
        spec = CameraSpec(**{k: getattr(spec, k) for k in spec.__dataclass_fields__})
        spec._template = None
        if spec.prim_path:
            path = _template_path(spec.prim_path, self.env_ns, self.env0)
            prim = self.stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                raise ValueError(f"camera {spec.name!r}: prim {path} not found")
            spec._template = prim
            if spec.intrinsics is None and spec.fov_deg is None:
                if not prim.IsA(UsdGeom.Camera):
                    raise ValueError(f"camera {spec.name!r}: give fov_deg/intrinsics, {path} is not a UsdGeom.Camera")
                spec.intrinsics = camera_intrinsics_from_usd(prim, spec.width, spec.height)
            if spec.exposure is None and self._prim_exposure and prim.IsA(UsdGeom.Camera):
                spec.exposure = LUMENS_PER_WATT * rtx_camera_exposure(prim)
        return spec

    def _init_cameras(self):
        """For each prim-attached camera find the tracked body it rides on (if any)."""
        self._cam_attach = {}
        for spec in self.renderer.cameras:
            prim = getattr(spec, "_template", None)
            if prim is None:
                continue
            cam_w = self.loader.world(prim) @ np.asarray(spec.offset, dtype=np.float64)
            parent = None
            path = str(prim.GetPath())
            best = -1
            for i, tb in enumerate(self._tracked):
                if (path == tb.prim_path or path.startswith(tb.prim_path + "/")) and len(tb.prim_path) > best:
                    parent, best = i, len(tb.prim_path)
            if parent is None:
                self._cam_attach[spec.name] = (None, torch.as_tensor(self._env_poses(cam_w), dtype=torch.float32))
            else:
                body_w = self.loader.body_pose(self._tracked[parent].prim_path)
                rel = np.linalg.inv(body_w) @ cam_w
                self._cam_attach[spec.name] = (parent, torch.as_tensor(rel, dtype=torch.float32))

    # ------------------------------------------------------------------ per step

    def _body_matrices(self, tb: _TrackedBody) -> torch.Tensor:
        data = tb.source.data
        dev = self.renderer.device
        if tb.link_index is None:
            pos_src, quat_src = data.root_pos_w, data.root_quat_w
            pos, quat = _as_torch(pos_src), _as_torch(quat_src)
        else:
            quat_src = data.body_quat_w
            pos = _as_torch(data.body_pos_w)[:, tb.link_index]
            quat = _as_torch(quat_src)[:, tb.link_index]
        order = self.quat_order if self.quat_order != "auto" else _detect_quat_order(quat_src)
        quat = quat.to(dev, torch.float32)
        if order == "xyzw":
            quat = quat[..., [3, 0, 1, 2]]
        return _pose_to_matrix_t(pos.to(dev, torch.float32), quat)

    def sync(self) -> None:
        """Push current physics poses (bodies and attached cameras) to the renderer."""
        mats = {i: self._body_matrices(tb) for i, tb in enumerate(self._tracked)}
        self.renderer.set_body_poses_many([(tb.handle, mats[i]) for i, tb in enumerate(self._tracked)])
        for spec in self.renderer.cameras:
            att = self._cam_attach.get(spec.name)
            if att is None:
                continue
            parent, m = att
            if parent is None:
                c2w = m
            else:
                c2w = mats[parent] @ m.to(mats[parent].device)
            self.renderer.set_camera_poses(spec.name, c2w, convention=spec.convention)

    def render(self, outputs=None):
        self.sync()
        return self.renderer.render(outputs)


# Isaac Lab data-type names -> cycles_batch outputs.
_ISAAC_TYPES = {
    "rgb": "rgb",
    "rgba": "rgb",
    "depth": "depth",
    "distance_to_image_plane": "depth",
    "distance_to_camera": "distance_to_camera",
    "normals": "normals",
    "instance_id_segmentation_fast": "instance_id",
    "instance_segmentation_fast": "instance_id",
}


class CyclesTiledCameraData:
    def __init__(self):
        self.output: dict[str, torch.Tensor] = {}
        self.intrinsic_matrices: torch.Tensor | None = None
        self.image_shape: tuple[int, int] | None = None


class CyclesTiledCamera:
    """Drop-in for the parts of Isaac Lab's TiledCamera that RL / data code reads:
    `update(dt)` and `data.output[<type>]` with shape (num_envs, H, W, C).

    Several sensors can share one bridge: all cameras render in the same launch, once per step.
    """

    def __init__(self, bridge: IsaacLabBridge, camera_name: str, data_types=("rgb",), update_period: float = 0.0):
        self.bridge = bridge
        self.camera_name = camera_name
        self.data_types = list(data_types)
        for t in self.data_types:
            if t not in _ISAAC_TYPES:
                raise ValueError(f"unsupported data type {t!r}; supported: {sorted(_ISAAC_TYPES)}")
            if _ISAAC_TYPES[t] not in bridge.renderer.outputs:
                raise ValueError(f"data type {t!r} needs output {_ISAAC_TYPES[t]!r} in the renderer's outputs")
        self.update_period = update_period
        self._timer = 0.0
        self.data = CyclesTiledCameraData()
        spec = bridge.renderer.cameras[bridge.renderer._camera_index(camera_name)]
        self.data.image_shape = (spec.height, spec.width)

    def update(self, dt: float, force_recompute: bool = False) -> None:
        self._timer += dt
        if not force_recompute and self.update_period > 0 and self._timer < self.update_period:
            return
        self._timer = 0.0
        out = _shared_render(self.bridge)
        k = self.bridge.renderer._camera_index(self.camera_name)
        for t in self.data_types:
            src = out[_ISAAC_TYPES[t]]
            img = src[self.camera_name] if isinstance(src, dict) else src[:, k]
            if t == "rgba":
                alpha = torch.full_like(img[..., :1], 255)
                img = torch.cat([img, alpha], dim=-1)
            self.data.output[t] = img
        self.data.intrinsic_matrices = torch.as_tensor(self.bridge.renderer._K[:, k], dtype=torch.float32)


def _shared_render(bridge: IsaacLabBridge):
    """Render once per physics step for all sensors on a bridge."""
    step = getattr(bridge, "_step_counter", 0)
    cached = getattr(bridge, "_last_render", None)
    if cached is not None and cached[0] == step:
        return cached[1]
    out = bridge.render()
    bridge._last_render = (step, out)
    return out


def advance(bridge: IsaacLabBridge) -> None:
    """Call once per env step (after physics) so sensors render a fresh frame."""
    bridge._step_counter = getattr(bridge, "_step_counter", 0) + 1
