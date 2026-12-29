"""Build the Cycles scene for an Isaac Lab 3.x stage.

Inputs are the stage, the scene's :class:`~isaaclab.cloner.ClonePlan` and the physics body list
published by the :class:`~isaaclab.scene_data.SceneDataProvider` (one prim path per simulated rigid
body, across all environments). The construction mirrors the OVRTX renderer:

* Every cloned asset has a *source* prim (e.g. ``/World/envs/env_0/Robot``) and a destination
  *template* (``/World/envs/env_{}/Robot``) for a set of worlds. Geometry is converted once from
  the source and instanced per world, so build cost and memory scale with assets, not envs, and
  the other envs need not exist in USD.
* Physics bodies (matched to their source through the plan) become instances whose world pose
  comes from the SceneDataProvider every frame. Everything else in an asset is static and is
  placed per world from the plan's environment positions.
* Geometry and lights outside the environment namespace (ground plane, dome light) are added once.
* Every instance records the env (world) it belongs to, shared geometry and lights record -1, so
  the renderer can isolate envs: a camera of env i sees env i and the shared scene only.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from ..renderer import Asset, BatchRenderer
from ..usd import UsdAssetLoader, add_usd_light, is_usd_light, set_rtx_ambient

log = logging.getLogger(__name__)


@dataclass
class Route:
    """One cloned asset: `source` is instanced at `template.format(w)` for each world w."""

    source: str
    template: str
    worlds: np.ndarray
    _rx: re.Pattern = field(init=False, repr=False)
    _world_set: frozenset = field(init=False, repr=False)

    def __post_init__(self):
        prefix, suffix = self.template.split("{}", 1)
        self._rx = re.compile("^" + re.escape(prefix) + r"(\d+)" + re.escape(suffix) + r"(/.*)?$")
        self._world_set = frozenset(int(w) for w in self.worlds)

    def match(self, path: str) -> tuple[int, str] | None:
        """(world, path relative to the destination root) if `path` is in this route's copies."""
        m = self._rx.match(path)
        if m is None or int(m.group(1)) not in self._world_set:
            return None
        return int(m.group(1)), m.group(2) or ""

    def dest(self, world: int, rel: str = "") -> str:
        return self.template.format(world) + rel


def routes_from_plan(plan) -> list[Route]:
    """Per-world clone routes of a ClonePlan; shared-world assets stay at their own paths."""
    if plan is None:
        return []
    from isaaclab.cloner.clone_plan import path as cpath

    sources = cpath.get_asset_prototype_paths(plan)
    templates, starts, world_ids, world_starts = cpath.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    assets = np.asarray(plan.topology.world_prototypes)
    routes: list[Route] = []
    for group in range(1, len(starts) - 1):  # group 0 is the shared world
        worlds = np.asarray(world_ids[world_starts[group] : world_starts[group + 1]])
        members = list(range(int(starts[group]), int(starts[group + 1])))
        if not len(worlds) or not members:
            continue
        parents = cpath.get_parent_indices([templates[i] for i in members])
        for k, index in enumerate(members):
            source, template = sources[assets[index]], templates[index]
            if source is None or "{}" not in template:
                continue
            parent = int(parents[k])
            if parent != -1:
                ancestor = members[parent]
                suffix = cpath.relative_to(template, templates[ancestor])
                # Covered by the parent's copy (same source subtree): nothing separate to instance.
                if suffix is not None and source == sources[assets[ancestor]] + suffix:
                    continue
            routes.append(Route(source=source, template=template, worlds=worlds))
    return routes


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


@dataclass
class SceneBinding:
    """What the renderer needs per frame: one row per Cycles object driven by a physics body."""

    object_ids: np.ndarray  # (n_obj,) int32 Cycles object ids
    body_index: torch.Tensor  # (n_obj,) int64 index into the SceneDataProvider transform array
    part_transforms: torch.Tensor  # (n_obj, 4, 4) part -> body frame (scale included)
    instance_paths: dict[int, str]  # pass id (instance segmentation id) -> prim path
    num_bodies: int
    stats: dict


class IsaacLabSceneBuilder:
    """Populate a BatchRenderer from an Isaac Lab stage, clone plan and physics body paths."""

    def __init__(self, renderer: BatchRenderer, stage, plan, body_paths: list[str], env_positions: np.ndarray,
                 light_scale: float = 1.0, routes: list[Route] | None = None, env_template: str | None = None):
        self.r = renderer
        self.stage = stage
        self.plan = plan
        self.body_paths = list(body_paths)
        self.positions = np.asarray(env_positions, dtype=np.float64).reshape(-1, 3)
        self.light_scale = light_scale
        self.loader = UsdAssetLoader(stage)
        self.routes = routes if routes is not None else routes_from_plan(plan)
        template = env_template or (getattr(plan, "env_template", None) if plan is not None else None)
        if template:
            prefix, suffix = template.split("{}", 1)
            self._env_rx = re.compile("^" + re.escape(prefix) + r"(\d+)" + re.escape(suffix) + r"(/.*)?$")
            self.env_ns = prefix.rsplit("/", 1)[0]
        else:
            self._env_rx, self.env_ns = None, None
        self._next_pass_id = 2  # 0 = background, 1 = unlabelled (Isaac convention)
        self.instance_paths: dict[int, str] = {}

    # ------------------------------------------------------------------ helpers

    def _pass_id(self, path: str) -> int:
        pid = self._next_pass_id
        self._next_pass_id += 1
        self.instance_paths[pid] = path
        return pid

    def _translate(self, t) -> np.ndarray:
        m = np.eye(4)
        m[:3, 3] = t
        return m

    def _dest_root(self, route: Route, worlds: np.ndarray) -> np.ndarray:
        """(len(worlds), 4, 4) world transforms (rigid) of the route's destination roots."""
        src = self.loader.body_pose(route.source)
        m = self._env_rx.match(route.source) if self._env_rx else None
        if m is not None and int(m.group(1)) < len(self.positions):
            rel = np.linalg.inv(self._translate(self.positions[int(m.group(1))])) @ src
        else:
            # Source spawned outside the env namespace (explicit spawn_path): the copy keeps the
            # source's local transform under the destination parent, assumed to be the env root.
            from pxr import UsdGeom

            prim = self.stage.GetPrimAtPath(route.source)
            local = np.array(UsdGeom.Xformable(prim).GetLocalTransformation(), dtype=np.float64).T
            rel = local
        return np.stack([self._translate(self.positions[w]) @ rel for w in worlds])

    def _env_of(self, path: str) -> int:
        """Env index of a prim path inside the env namespace, -1 outside (shared)."""
        m = self._env_rx.match(path) if self._env_rx else None
        return int(m.group(1)) if m is not None else -1

    def _add_instances(self, asset: Asset, poses: np.ndarray, paths: list[str], envs) -> np.ndarray:
        """Instance `asset` at each pose; one pass id per instance, instance i belongs to env
        envs[i] (-1: shared). Returns (k, P) object ids."""
        r = self.r
        mesh_ids = [r._mesh_id(p.mesh) for p in asset.parts]
        part_tf = np.stack([np.asarray(p.local_transform, dtype=np.float64) for p in asset.parts])
        world = poses[:, None] @ part_tf[None]
        ids = np.empty((len(poses), len(mesh_ids)), dtype=np.int32)
        for i, path in enumerate(paths):
            pid = self._pass_id(path)
            for j, mid in enumerate(mesh_ids):
                ids[i, j] = r.core.add_object(mid, np.ascontiguousarray(world[i, j, :3], dtype=np.float32), pid, 0,
                                              int(envs[i]))
        return ids

    # ------------------------------------------------------------------ build

    def build(self) -> SceneBinding:
        stats = {"routes": len(self.routes), "bodies": len(self.body_paths), "body_assets": 0,
                 "static_assets": 0, "objects": 0, "lights": 0, "global_static": 0}

        # 1. Physics bodies -> (route, world, source path).
        body_src: list[tuple[Route | None, int, str]] = []
        for path in self.body_paths:
            best = None
            for route in self.routes:
                hit = route.match(path)
                if hit is not None and (best is None or len(route.template) > len(best[0].template)):
                    best = (route, hit[0], route.source + hit[1])
            body_src.append(best if best is not None else (None, -1, path))
        src_bodies = sorted({src for _, _, src in body_src})

        # Child routes nested in a route's destination: their geometry comes from their own source,
        # so the same subpath in the parent's source must not be loaded twice.
        nested_src: dict[int, list[str]] = {}
        for i, route in enumerate(self.routes):
            nested_src[i] = []
            for other in self.routes:
                if other is route or not other.template.startswith(route.template.split("{}")[0]):
                    continue
                rel = _relative_template(other.template, route.template)
                if rel:
                    nested_src[i].append(route.source + rel)

        # 2. Body instances, grouped by source body (geometry converted once per source).
        object_ids, body_index, part_tfs = [], [], []
        by_src: dict[str, list[int]] = {}
        for i, (_, _, src) in enumerate(body_src):
            by_src.setdefault(src, []).append(i)
        for src, members in by_src.items():
            route = body_src[members[0]][0]
            exclude = [b for b in src_bodies if _under(b, src) and b != src]
            if route is not None:
                exclude += nested_src[self.routes.index(route)]
            asset = self.r.prepare_asset(self.loader.load_body(src, name=src, exclude_paths=exclude))
            if not asset.parts:
                continue
            stats["body_assets"] += 1
            poses = np.tile(np.eye(4), (len(members), 1, 1))  # real poses arrive with the first update
            envs = [body_src[i][1] if body_src[i][0] is not None else self._env_of(self.body_paths[i])
                    for i in members]
            ids = self._add_instances(asset, poses, [self.body_paths[i] for i in members], envs)
            part_tf = np.stack([np.asarray(p.local_transform, dtype=np.float32) for p in asset.parts])
            for row, i in enumerate(members):
                object_ids.append(ids[row])
                body_index.append(np.full(len(asset.parts), i, dtype=np.int64))
                part_tfs.append(part_tf)

        # 3. Static geometry of each route, instanced per world.
        for i, route in enumerate(self.routes):
            exclude = [b for b in src_bodies if _under(b, route.source)] + nested_src[i]
            asset = self.r.prepare_asset(
                self.loader.load_body(route.source, name=f"static:{route.template}", exclude_paths=exclude))
            if asset.parts:
                stats["static_assets"] += 1
                self._add_instances(asset, self._dest_root(route, route.worlds),
                                    [route.dest(int(w)) for w in route.worlds], route.worlds)

        # 4. Geometry outside the environment namespace (and not a route source or a body), once.
        global_bodies = [src for route, _, src in body_src if route is None]
        skip_roots = [route.source for route in self.routes] + global_bodies
        for prim in self._global_roots():
            path = str(prim.GetPath())
            if any(_under(path, s) for s in skip_roots):
                continue
            asset = self.r.prepare_asset(self.loader.load_body(prim, name=f"global:{path}", exclude_paths=skip_roots))
            if asset.parts:
                stats["global_static"] += 1
                self._add_instances(asset, self.loader.body_pose(prim)[None], [path], [-1])

        # 5. Lights: per world inside routes, once outside the env namespace.
        have_dome = False
        for prim in self.stage.Traverse():
            if not is_usd_light(prim):
                continue
            path = str(prim.GetPath())
            route_i = next((i for i, rt in enumerate(self.routes) if _under(path, rt.source)
                            and not any(_under(path, n) for n in nested_src[i])), None)
            world = self.loader.world(prim)
            if route_i is not None:
                route = self.routes[route_i]
                rel = np.linalg.inv(self.loader.body_pose(route.source)) @ world
                for w, dest in zip(route.worlds, self._dest_root(route, route.worlds)):
                    have_dome |= add_usd_light(self.r, prim, dest @ rel, self.light_scale, env_id=int(w)) == "dome"
                    stats["lights"] += 1
            elif self.env_ns is None or not _under(path, self.env_ns):
                have_dome |= add_usd_light(self.r, prim, world, self.light_scale) == "dome"
                stats["lights"] += 1
        if not have_dome:
            self.r.set_background((0.0, 0.0, 0.0), 0.0)  # as Isaac RTX: black sky
        set_rtx_ambient(self.r, self.light_scale)  # RTX's ambient light, always on

        dev = self.r.device
        if object_ids:
            obj = np.concatenate(object_ids).astype(np.int32)
            bidx = torch.as_tensor(np.concatenate(body_index), device=dev)
            ptf = torch.as_tensor(np.concatenate(part_tfs), device=dev)
        else:
            obj = np.zeros(0, np.int32)
            bidx = torch.zeros(0, dtype=torch.int64, device=dev)
            ptf = torch.zeros((0, 4, 4), dtype=torch.float32, device=dev)
        stats["objects"] = int(self._next_pass_id - 2)
        stats["materials"] = dict(self.loader.materials.report.converted)
        stats["material_fallbacks"] = dict(self.loader.materials.report.fallback)
        return SceneBinding(obj, bidx, ptf, dict(self.instance_paths), len(self.body_paths), stats)

    def _global_roots(self):
        """Top-level prims outside the env namespace: children of the namespace's ancestors that
        are not on the path to it (everything at the top level when there is no namespace)."""
        root = self.stage.GetPseudoRoot()
        if self.env_ns is None:
            return list(root.GetChildren())
        chain = []
        prim = self.stage.GetPrimAtPath(self.env_ns)
        while prim and prim.IsValid() and not prim.IsPseudoRoot():
            chain.append(str(prim.GetPath()))
            prim = prim.GetParent()
        if not chain:
            return list(root.GetChildren())
        out = []
        for anc in [root] + [self.stage.GetPrimAtPath(p) for p in chain[1:][::-1]]:
            out.extend(c for c in anc.GetChildren() if str(c.GetPath()) not in chain)
        return out


def _relative_template(template: str, root_template: str) -> str | None:
    """'/World/envs/env_{}/Robot/Cam' under '/World/envs/env_{}/Robot' -> '/Cam'."""
    root = root_template.rstrip("/")
    if template.startswith(root + "/"):
        return template[len(root):]
    return None
