"""Load USD prims (Isaac Sim / SimReady assets) into cycles_batch Assets.

Geometry: UsdGeom.Mesh (any polygon counts, triangulated as fans; GeomSubset materials;
vertex / faceVarying normals and UVs) and the implicit gprims Cube, Sphere, Cylinder, Capsule,
Cone and Plane.

Materials: OmniPBR / OmniPBR_ClearCoat MDL shaders (the SimReady default) and
UsdPreviewSurface are converted to Cycles' Principled BSDF. Anything else gets a grey default
and is reported in `MaterialReport`, so conversion coverage can be measured over a whole asset
library.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .renderer import Asset, AssetPart, Material, MeshData

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
except ImportError as exc:  # pragma: no cover
    raise ImportError("cycles_batch.usd needs OpenUSD (pip install usd-core, or Isaac Sim's pxr)") from exc

log = logging.getLogger(__name__)

_OMNIPBR_NAMES = ("OmniPBR", "OmniPBR_ClearCoat", "OmniPBR_Opacity", "OmniPBRBase")


@dataclass
class MaterialReport:
    """Counts of how materials were converted, for auditing an asset library."""

    converted: Counter = field(default_factory=Counter)  # kind -> count
    fallback: Counter = field(default_factory=Counter)  # reason -> count
    fallback_examples: dict = field(default_factory=dict)  # reason -> material path

    def add_fallback(self, reason: str, path: str) -> None:
        self.fallback[reason] += 1
        self.fallback_examples.setdefault(reason, path)

    @property
    def fallback_rate(self) -> float:
        total = sum(self.converted.values()) + sum(self.fallback.values())
        return sum(self.fallback.values()) / total if total else 0.0


# ---------------------------------------------------------------------------- transforms


def _gf_to_np(m: Gf.Matrix4d) -> np.ndarray:
    # USD matrices are row-vector (p' = p M); transpose to column-vector convention.
    return np.array(m, dtype=np.float64).T


def world_transform(prim: Usd.Prim, time=Usd.TimeCode.Default(), cache: UsdGeom.XformCache | None = None) -> np.ndarray:
    cache = cache or UsdGeom.XformCache(time)
    return _gf_to_np(cache.GetLocalToWorldTransform(prim))


def stage_meters_per_unit(stage: Usd.Stage) -> float:
    return float(UsdGeom.GetStageMetersPerUnit(stage)) or 1.0


# ---------------------------------------------------------------------------- materials


def _resolve_input(inp: UsdShade.Input):
    """Follow connections (including material interface inputs) to what supplies the value.

    Returns (value, None, None) for a constant, or (None, upstream_shader, output_name) when the
    value comes from another shader's output (e.g. a UsdUVTexture).
    """
    attrs = inp.GetValueProducingAttributes(shaderOutputsOnly=False)
    if attrs:
        a = attrs[0]
        if UsdShade.Output.IsOutput(a):
            return None, UsdShade.Shader(a.GetPrim()), a.GetName().split(":", 1)[1]
        return a.Get(), None, None
    return inp.Get(), None, None


def _input(shader: UsdShade.Shader, name: str):
    inp = shader.GetInput(name)
    if not inp:
        return None
    value, upstream, out_name = _resolve_input(inp)
    if upstream:
        # A constant node feeding the input: use its same-named input if it has a value.
        up_in = upstream.GetInput(out_name)
        return up_in.Get() if up_in else None
    return value


ASSET_CACHE_DIR = os.environ.get("CYCLES_BATCH_ASSET_CACHE", os.path.expanduser("~/.cache/cycles_batch/assets"))
_REMOTE_TMP = re.compile(r"^/tmp/(https?)/(.+)$")  # Isaac Lab's local mirror of remote assets


def _localize(path: str) -> str:
    """Local file for `path`; remote (http/https, or Isaac Lab's /tmp/https/... mirror when the
    file is not mirrored yet) assets are downloaded once into ASSET_CACHE_DIR."""
    if os.path.exists(path):
        return path
    m = _REMOTE_TMP.match(path)
    if m:
        url = f"{m.group(1)}://{m.group(2)}"
    elif path.startswith(("http://", "https://")):
        url = path
    else:
        return ""
    rel = re.sub(r"^https?://", "", url)
    dest = os.path.join(ASSET_CACHE_DIR, rel)
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = f"{dest}.{hashlib.md5(url.encode()).hexdigest()[:8]}.part"
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
                f.write(resp.read())
            os.replace(tmp, dest)
        except OSError as exc:
            log.warning("could not fetch texture %s: %s", url, exc)
            return ""
    return dest


def _asset_path(value, anchor_layer: Sdf.Layer | None) -> str:
    if value is None:
        return ""
    if isinstance(value, Sdf.AssetPath):
        if value.resolvedPath and os.path.exists(value.resolvedPath):
            return value.resolvedPath
        path = value.path
    else:
        path = str(value)
    if not path:
        return ""
    if anchor_layer is not None and not os.path.isabs(path) and "://" not in path:
        path = anchor_layer.ComputeAbsolutePath(path)
    return _localize(path)


def _mdl_subidentifier(shader: UsdShade.Shader) -> tuple[str, str]:
    prim = shader.GetPrim()
    src_asset = prim.GetAttribute("info:mdl:sourceAsset").Get()
    sub = prim.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get() or ""
    asset = src_asset.path if isinstance(src_asset, Sdf.AssetPath) else str(src_asset or "")
    return os.path.basename(asset), str(sub)


def _shader_anchor(shader: UsdShade.Shader) -> Sdf.Layer | None:
    stack = shader.GetPrim().GetPrimStack()
    return stack[0].layer if stack else None


def convert_omnipbr(shader: UsdShade.Shader) -> Material:
    """OmniPBR inputs -> Principled BSDF. Mirrors OmniPBR.mdl's main paths."""
    g = lambda n, d=None: (v if (v := _input(shader, n)) is not None else d)  # noqa: E731
    layer = _shader_anchor(shader)
    tex = lambda n: _asset_path(_input(shader, n), layer)  # noqa: E731

    m = Material()
    m.base_color = tuple(g("diffuse_color_constant", (0.2, 0.2, 0.2)))
    m.base_color_texture = tex("diffuse_texture")
    tint = g("diffuse_tint", None)
    if m.base_color_texture:
        # OmniPBR: albedo = texture * diffuse_tint (the constant is ignored when a texture is set).
        m.base_color = tuple(tint) if tint is not None else (1.0, 1.0, 1.0)
    elif tint is not None:
        m.base_color = tuple(a * b for a, b in zip(m.base_color, tint))

    m.roughness = float(g("reflection_roughness_constant", 0.5))
    m.metallic = float(g("metallic_constant", 0.0))
    # OmniPBR: value = lerp(constant, texture, *_texture_influence), influences default to 0.
    m.roughness_texture_influence = float(g("reflection_roughness_texture_influence", 0.0))
    m.metallic_texture_influence = float(g("metallic_texture_influence", 0.0))
    if g("enable_ORM_texture", False) and tex("ORM_texture"):
        orm = tex("ORM_texture")  # R occlusion, G roughness, B metallic
        m.roughness_texture, m.roughness_channel = orm, 1
        m.metallic_texture, m.metallic_channel = orm, 2
    else:
        m.roughness_texture = tex("reflectionroughness_texture")
        m.metallic_texture = tex("metallic_texture")
    m.normal_texture = tex("normalmap_texture")
    m.normal_strength = float(g("bump_factor", 1.0))
    # OmniPBR reads normal maps DirectX-style by default (flip_tangent_v = true).
    m.normal_flip_u = bool(g("flip_tangent_u", False))
    m.normal_flip_v = bool(g("flip_tangent_v", True))

    if g("enable_opacity", False):
        m.opacity = float(g("opacity_constant", 1.0))
        if g("enable_opacity_texture", False) and tex("opacity_texture"):
            m.opacity_texture = tex("opacity_texture")
    if g("enable_emission", False):
        m.emission_color = tuple(g("emissive_color", (1.0, 0.1, 0.1)))
        # OmniPBR emissive_intensity is in nits-like units (default 40); Cycles emission
        # strength 1 ~= radiance 1. Scale chosen so the default reads as a visibly lit surface.
        m.emission_strength = float(g("emissive_intensity", 40.0)) / 40.0
    ts, tt = g("texture_scale", (1.0, 1.0)), g("texture_translate", (0.0, 0.0))
    m.uv_scale, m.uv_offset = (float(ts[0]), float(ts[1])), (float(tt[0]), float(tt[1]))
    return m


def convert_preview_surface(shader: UsdShade.Shader) -> Material:
    """UsdPreviewSurface (+ UsdUVTexture inputs) -> Principled BSDF."""
    m = Material()

    def value_or_texture(name, default):
        """(constant, texture) for an input; texture is (path, channel) or "" (none/unresolved)."""
        inp = shader.GetInput(name)
        if not inp:
            return default, ""
        value, up, out_name = _resolve_input(inp)
        if up:
            if up.GetIdAttr().Get() == "UsdUVTexture":
                file_in = up.GetInput("file")
                path = _asset_path(_resolve_input(file_in)[0] if file_in else None, _shader_anchor(up))
                if path:
                    return default, (path, {"r": 0, "g": 1, "b": 2}.get(out_name, -1))
            return default, ""
        return (value if value is not None else default), ""

    col, t = value_or_texture("diffuseColor", (0.18, 0.18, 0.18))
    m.base_color = tuple(col)
    if t:
        m.base_color_texture, m.base_color = t[0], (1.0, 1.0, 1.0)
    rough, t = value_or_texture("roughness", 0.5)
    m.roughness = float(rough)
    if t:
        m.roughness_texture, m.roughness_channel = t
    metal, t = value_or_texture("metallic", 0.0)
    m.metallic = float(metal)
    if t:
        m.metallic_texture, m.metallic_channel = t
    _, t = value_or_texture("normal", None)
    if t:
        m.normal_texture = t[0]
    op, t = value_or_texture("opacity", 1.0)
    m.opacity = float(op)
    if t:
        m.opacity_texture = t[0]
    em, _ = value_or_texture("emissiveColor", (0.0, 0.0, 0.0))
    if any(em):
        m.emission_color, m.emission_strength = tuple(em), 1.0
    ior, _ = value_or_texture("ior", 1.5)
    m.ior = float(ior)
    return m


def _display_color_material(prim: Usd.Prim) -> Material | None:
    gprim = UsdGeom.Gprim(prim)
    if not gprim:
        return None
    pv = gprim.GetDisplayColorPrimvar()
    if pv and pv.HasValue():
        c = pv.Get()
        if c is not None and len(c):
            return Material(base_color=tuple(float(x) for x in c[0]))
    return None


class MaterialConverter:
    """Converts and caches bound materials (one Material per USD material prim)."""

    def __init__(self):
        self.report = MaterialReport()
        self._cache: dict[str, Material] = {}
        self.default = Material(base_color=(0.5, 0.5, 0.5))

    def for_prim(self, prim: Usd.Prim) -> Material:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat:
            dc = _display_color_material(prim)
            if dc is not None:
                self.report.converted["displayColor"] += 1
                return dc
            self.report.add_fallback("unbound", str(prim.GetPath()))
            return self.default
        return self.convert(mat)

    def convert(self, mat: UsdShade.Material) -> Material:
        key = str(mat.GetPath())
        if key in self._cache:
            return self._cache[key]
        result = self._convert_uncached(mat)
        self._cache[key] = result
        return result

    def _convert_uncached(self, mat: UsdShade.Material) -> Material:
        path = str(mat.GetPath())
        # MDL first (Isaac / SimReady), then the universal render context.
        for ctx in ("mdl", ""):
            out = mat.GetSurfaceOutput(ctx) if ctx else mat.GetSurfaceOutput()
            if not out or not out.HasConnectedSource():
                continue
            src, _, _ = out.GetConnectedSource()
            shader = UsdShade.Shader(src.GetPrim())
            if not shader:
                continue
            if shader.GetImplementationSource() == UsdShade.Tokens.sourceAsset or shader.GetPrim().HasAttribute("info:mdl:sourceAsset"):
                asset, sub = _mdl_subidentifier(shader)
                name = sub or os.path.splitext(asset)[0]
                if name in _OMNIPBR_NAMES or os.path.splitext(asset)[0] in _OMNIPBR_NAMES:
                    self.report.converted["OmniPBR"] += 1
                    return convert_omnipbr(shader)
                if ctx == "mdl":
                    continue  # try the universal context before giving up
            elif shader.GetIdAttr().Get() == "UsdPreviewSurface":
                self.report.converted["UsdPreviewSurface"] += 1
                return convert_preview_surface(shader)
        reason = "unsupported_mdl"
        out = mat.GetSurfaceOutput("mdl")
        if out and out.HasConnectedSource():
            asset, sub = _mdl_subidentifier(UsdShade.Shader(out.GetConnectedSource()[0].GetPrim()))
            reason = f"mdl:{sub or asset}"
        self.report.add_fallback(reason, path)
        log.warning("material %s: %s not supported, using default", path, reason)
        return self.default


# ---------------------------------------------------------------------------- geometry


def _triangulate(counts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate polygons. Returns (corner indices (T, 3) into faceVertexIndices, face of
    each triangle (T,))."""
    counts = np.asarray(counts, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    base = starts[face]
    corners = np.stack([base, base + k + 1, base + k + 2], axis=1)
    return corners, face


def _mesh_from_usd_mesh(prim: Usd.Prim, mats: MaterialConverter, time) -> MeshData | None:
    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get(time)
    counts = mesh.GetFaceVertexCountsAttr().Get(time)
    idx = mesh.GetFaceVertexIndicesAttr().Get(time)
    if pts is None or counts is None or idx is None or len(pts) == 0 or len(counts) == 0:
        return None
    pts = np.asarray(pts, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.int64)
    corners, face = _triangulate(np.asarray(counts), idx)
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        corners = corners[:, [0, 2, 1]]
    tris = idx[corners].astype(np.int32)

    # Normals: vertex normals are used directly; faceVarying / uniform become per-corner, which
    # Cycles only supports per vertex, so split vertices per corner in that case.
    normals = mesh.GetNormalsAttr().Get(time)
    ninterp = mesh.GetNormalsInterpolation()
    pv_api = UsdGeom.PrimvarsAPI(prim)
    npv = pv_api.GetPrimvar("normals")
    if npv and npv.HasValue():
        normals, ninterp = npv.ComputeFlattened(time), npv.GetInterpolation()
    uv_corner = None
    for name in ("st", "st0", "UVMap", "uv", "texcoord"):
        pv = pv_api.GetPrimvar(name)
        if pv and pv.HasValue():
            uv = np.asarray(pv.ComputeFlattened(time), dtype=np.float32)
            interp = pv.GetInterpolation()
            if interp == UsdGeom.Tokens.faceVarying and len(uv) == len(idx):
                uv_corner = uv[corners].reshape(-1, 2)
            elif interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(uv) == len(pts):
                uv_corner = uv[tris].reshape(-1, 2)
            break

    vnormals = None
    smooth = True
    if normals is not None and len(normals):
        normals = np.asarray(normals, dtype=np.float32)
        if ninterp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(normals) == len(pts):
            vnormals = normals
        elif ninterp == UsdGeom.Tokens.faceVarying and len(normals) == len(idx):
            # Split: one vertex per triangle corner.
            pts = pts[tris.reshape(-1)]
            vnormals = normals[corners.reshape(-1)]
            tris = np.arange(len(pts), dtype=np.int32).reshape(-1, 3)
        elif ninterp == UsdGeom.Tokens.uniform:
            smooth = False
    else:
        smooth = mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none

    # Materials: GeomSubsets of familyName materialBind, else the prim binding.
    materials = [mats.for_prim(prim)]
    slots = None
    subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
    if subsets:
        face_slot = np.zeros(len(counts), dtype=np.int32)
        for s in subsets:
            fidx = np.asarray(s.GetIndicesAttr().Get(time) or [], dtype=np.int64)
            fidx = fidx[fidx < len(counts)]
            materials.append(mats.for_prim(s.GetPrim()))
            face_slot[fidx] = len(materials) - 1
        slots = face_slot[face]

    return MeshData(positions=pts, triangles=tris, normals=vnormals, corner_uvs=uv_corner,
                    material_slots=slots, materials=materials, smooth=smooth)


def _axis_rotation(axis: str) -> np.ndarray:
    """Rotation taking the canonical +Z axis to the gprim's `axis`."""
    if axis == "X":
        return np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32)
    if axis == "Y":
        return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
    return np.eye(3, dtype=np.float32)


def _revolve(profile: list[tuple[float, float]], segments=32) -> tuple[np.ndarray, np.ndarray]:
    """Surface of revolution around Z from a (radius, z) polyline; caps where radius > 0 at ends."""
    ring = []
    for r, z in profile:
        ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
        ring.append(np.stack([r * np.cos(ang), r * np.sin(ang), np.full(segments, z)], 1))
    pts = np.concatenate(ring).astype(np.float32)
    tris = []
    for i in range(len(profile) - 1):
        a, b = i * segments, (i + 1) * segments
        for s in range(segments):
            s1 = (s + 1) % segments
            tris += [[a + s, a + s1, b + s1], [a + s, b + s1, b + s]]
    for end, flip in ((0, True), (len(profile) - 1, False)):
        if profile[end][0] > 0:
            c = len(pts)
            pts = np.concatenate([pts, [[0, 0, profile[end][1]]]]).astype(np.float32)
            base = end * segments
            for s in range(segments):
                t = [c, base + (s + 1) % segments, base + s]
                tris.append(t if flip else [c, base + s, base + (s + 1) % segments])
    return pts, np.array(tris, np.int32)


def _mesh_from_gprim(prim: Usd.Prim, mats: MaterialConverter, time) -> MeshData | None:
    from . import primitives as P

    mat = mats.for_prim(prim)
    if prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get(time) or 2.0)
        m = P.box((s, s, s), mat)
        return m
    if prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get(time) or 1.0)
        return P.uv_sphere(r, material=mat)
    if prim.IsA(UsdGeom.Plane):
        g = UsdGeom.Plane(prim)
        w, l = float(g.GetWidthAttr().Get(time) or 2.0), float(g.GetLengthAttr().Get(time) or 2.0)
        m = P.plane((w, l), mat)
        m.positions = m.positions @ _axis_rotation(g.GetAxisAttr().Get(time) or "Z").T
        return m
    if prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Cone) or prim.IsA(UsdGeom.Capsule):
        h = float(prim.GetAttribute("height").Get(time) or 2.0)
        r = float(prim.GetAttribute("radius").Get(time) or 1.0)
        axis = prim.GetAttribute("axis").Get(time) or "Z"
        if prim.IsA(UsdGeom.Cylinder):
            profile = [(r, -h / 2), (r, h / 2)]
        elif prim.IsA(UsdGeom.Cone):
            profile = [(r, -h / 2), (0.0, h / 2)]
        else:
            n = 8
            bottom = [(r * math.sin(a), -h / 2 - r * math.cos(a)) for a in np.linspace(0, math.pi / 2, n)]
            top = [(r * math.cos(a), h / 2 + r * math.sin(a)) for a in np.linspace(0, math.pi / 2, n)]
            profile = [(0.0, -h / 2 - r)] + bottom[1:] + top[:-1] + [(0.0, h / 2 + r)]
            profile = [(max(x, 0.0), z) for x, z in profile]
        pts, tris = _revolve(profile)
        return MeshData(positions=pts @ _axis_rotation(axis).T, triangles=tris, materials=[mat], smooth=True)
    return None


def _is_visible_render_geometry(prim: Usd.Prim, time) -> bool:
    img = UsdGeom.Imageable(prim)
    if not img:
        return False
    if img.ComputeVisibility(time) == UsdGeom.Tokens.invisible:
        return False
    purpose = img.ComputePurpose()
    # Isaac colliders are usually purpose=guide or under a "collisions" scope.
    if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
        return False
    return True


_GPRIMS = (UsdGeom.Mesh, UsdGeom.Cube, UsdGeom.Sphere, UsdGeom.Cylinder, UsdGeom.Cone, UsdGeom.Capsule, UsdGeom.Plane)


def iter_render_prims(root: Usd.Prim, exclude_paths=(), skip_names=("collisions", "Collisions", "collision")):
    """Visible renderable gprims under root, skipping collision scopes and excluded subtrees."""
    excl = tuple(str(p) for p in exclude_paths)
    it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)))
    for prim in it:
        path = str(prim.GetPath())
        if prim != root and (prim.GetName() in skip_names or any(path == e or path.startswith(e + "/") for e in excl)):
            it.PruneChildren() if hasattr(it, "PruneChildren") else None
            continue
        if any(prim.IsA(t) for t in _GPRIMS):
            yield prim


class UsdAssetLoader:
    """Builds Assets from USD subtrees, sharing MeshData across identical source meshes.

    Meshes coming from the same referenced/instanced asset (same prototype or same authored
    points array) are converted once, so N cloned environments cost one copy of geometry.
    """

    def __init__(self, stage: Usd.Stage, time=Usd.TimeCode.Default()):
        self.stage = stage
        self.time = time
        self.materials = MaterialConverter()
        self.meters_per_unit = stage_meters_per_unit(stage)
        self._mesh_cache: dict = {}
        self._xf = UsdGeom.XformCache(time)

    def _mesh_key(self, prim: Usd.Prim):
        if prim.IsInstanceProxy():
            return ("proto", str(prim.GetPrimInPrototype().GetPath()), str(prim.GetPrimInPrototype().GetStage().GetRootLayer().identifier))
        # Same-asset clones share their composed spec stack; use the strongest spec's path + layer.
        stack = prim.GetPrimStack()
        if stack and len(stack) > 0:
            spec = stack[-1]  # weakest = the referenced asset's own spec
            return ("spec", spec.layer.identifier, str(spec.path), str(self._binding_path(prim)))
        return ("path", str(prim.GetPath()))

    @staticmethod
    def _binding_path(prim):
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        return mat.GetPath() if mat else None

    def mesh_for(self, prim: Usd.Prim) -> MeshData | None:
        key = self._mesh_key(prim)
        if key in self._mesh_cache:
            return self._mesh_cache[key]
        if prim.IsA(UsdGeom.Mesh):
            m = _mesh_from_usd_mesh(prim, self.materials, self.time)
        else:
            m = _mesh_from_gprim(prim, self.materials, self.time)
        if m is not None and self.meters_per_unit != 1.0:
            m.positions = m.positions * np.float32(self.meters_per_unit)
        self._mesh_cache[key] = m
        return m

    def world(self, prim: Usd.Prim) -> np.ndarray:
        m = _gf_to_np(self._xf.GetLocalToWorldTransform(prim))
        if self.meters_per_unit != 1.0:
            m[:3, 3] *= self.meters_per_unit
        return m

    def load_body(self, body_prim: Usd.Prim | str, name: str | None = None, exclude_paths=()) -> Asset:
        """All render geometry under `body_prim`, with part transforms relative to the body frame.

        Scale in the body's world transform is kept in the parts (physics poses carry only
        rotation + translation).
        """
        if isinstance(body_prim, str):
            body_prim = self.stage.GetPrimAtPath(body_prim)
        if not body_prim or not body_prim.IsValid():
            raise ValueError(f"invalid body prim {body_prim}")
        body_w = self.world(body_prim)
        body_rigid = _strip_scale(body_w)
        inv = np.linalg.inv(body_rigid)
        parts = []
        for prim in iter_render_prims(body_prim, exclude_paths):
            if not _is_visible_render_geometry(prim, self.time):
                continue
            mesh = self.mesh_for(prim)
            if mesh is None:
                continue
            parts.append(AssetPart(mesh, inv @ self.world(prim)))
        return Asset(name or body_prim.GetName(), parts)

    def body_pose(self, prim: Usd.Prim | str) -> np.ndarray:
        if isinstance(prim, str):
            prim = self.stage.GetPrimAtPath(prim)
        return _strip_scale(self.world(prim))


def _strip_scale(m: np.ndarray) -> np.ndarray:
    out = m.copy()
    r = m[:3, :3]
    u, _, vt = np.linalg.svd(r)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    out[:3, :3] = rot
    return out


def camera_intrinsics_from_usd(prim: Usd.Prim, width: int, height: int) -> np.ndarray:
    """3x3 pixel intrinsics of a UsdGeom.Camera at the given resolution (square pixels assumed
    from the horizontal aperture, matching Isaac Sim)."""
    cam = UsdGeom.Camera(prim)
    f = float(cam.GetFocalLengthAttr().Get())
    h_ap = float(cam.GetHorizontalApertureAttr().Get())
    h_off = float(cam.GetHorizontalApertureOffsetAttr().Get() or 0.0)
    v_off = float(cam.GetVerticalApertureOffsetAttr().Get() or 0.0)
    fx = width * f / h_ap
    fy = fx
    cx = width / 2.0 + h_off / h_ap * width
    cy = height / 2.0 + v_off / h_ap * width
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


# ---------------------------------------------------------------------------- exposure

# Isaac RTX's physical camera exposure. Camera prims carry OmniRtxCameraExposureAPI (Kit authors
# f/5, 1/50 s and responsivity 1.1027 from /rtx/post/tonemap/* when it renders a camera) and RTX
# writes HdrColor = luminance [nits] * E, E = time * iso / 100 * responsivity / fStop^2 (~8.8e-4).
# iso == 0 turns that stage off (E = 1). The `exposure` (EV) attribute has no effect in RTX.
# Measured on Isaac Sim 6.2 / Isaac Lab 3.0 against the HdrColor AOV.
RTX_EXPOSURE_DEFAULTS = {"exposure:time": 0.02, "exposure:iso": 100.0, "exposure:responsivity": 1.1026709,
                         "exposure:fStop": 5.0}


def _rtx_exposure_defaults() -> dict[str, float]:
    vals = dict(RTX_EXPOSURE_DEFAULTS)
    try:
        import carb

        st = carb.settings.get_settings()
        for key, setting in (("exposure:fStop", "fNumber"), ("exposure:iso", "filmIso"),
                             ("exposure:responsivity", "responsivity")):
            v = st.get(f"/rtx/post/tonemap/{setting}")
            if v is not None:
                vals[key] = float(v)
        shutter = st.get("/rtx/post/tonemap/cameraShutter")
        if shutter:
            vals["exposure:time"] = 1.0 / float(shutter)
    except Exception:  # no Kit
        pass
    return vals


def rtx_camera_exposure(prim: Usd.Prim | None) -> float:
    """Isaac RTX's linear exposure for a camera prim: rgb_hdr = luminance [nits] * exposure.

    Uses the prim's ``exposure:*`` attributes when authored or when Kit applied
    OmniRtxCameraExposureAPI to it, otherwise RTX's defaults (the /rtx/post/tonemap/* settings when
    Kit runs)."""
    vals = _rtx_exposure_defaults()
    if prim is not None and prim.IsValid():
        applied = any("OmniRtxCameraExposureAPI" in str(s) for s in prim.GetAppliedSchemas())
        for name in vals:
            attr = prim.GetAttribute(name)
            if attr and (applied or attr.HasAuthoredValue()):
                v = attr.Get()
                if v is not None:
                    vals[name] = float(v)
    if vals["exposure:iso"] <= 0.0:
        return 1.0
    return vals["exposure:time"] * vals["exposure:iso"] / 100.0 * vals["exposure:responsivity"] / vals["exposure:fStop"] ** 2


# Isaac RTX camera ``rgb`` (LdrColor) = tone curve of the exposed HdrColor, then sRGB, per
# /rtx/post/tonemap/op and enableSrgbToGamma, unless the camera also requests ``rgb_hdr``: then RTX
# outputs clip(HdrColor) (linear). Ops measured to match `renderer.encode_ldr`: 6 (ACES, default),
# 2 (Reinhard), 1 (none). Op 0 renders white.
_RTX_TONEMAP_OPS = {6: "aces", 2: "reinhard", 1: "srgb"}


def rtx_tonemap() -> str:
    """`renderer.encode_ldr` mode matching an Isaac RTX ``rgb`` camera under the current RTX
    settings (no Kit: RTX's defaults, "aces")."""
    op, gamma = 6, True
    try:
        import carb

        st = carb.settings.get_settings()
        if st.get("/rtx/post/tonemap/op") is not None:
            op = int(st.get("/rtx/post/tonemap/op"))
        if st.get("/rtx/post/tonemap/enableSrgbToGamma") is not None:
            gamma = bool(st.get("/rtx/post/tonemap/enableSrgbToGamma"))
    except Exception:  # no Kit
        pass
    if op == 1 and not gamma:
        return "clamp"
    mode = _RTX_TONEMAP_OPS.get(op)
    if mode is None or not gamma:
        log.warning("RTX tonemap op %d (sRGB %s) has no Cycles equivalent; using ACES + sRGB", op, gamma)
        return "aces"
    return mode


# ---------------------------------------------------------------------------- lights

# Cycles scene units: UsdLux luminance [nits] / 683 lm/W. Isaac parity: a camera's Cycles exposure is
# rtx_camera_exposure(prim) * LUMENS_PER_WATT, so rgb_hdr matches RTX's HdrColor.
LUMENS_PER_WATT = 683.0
# Isaac RTX lights a surface facing a distant light with irradiance pi * intensity (a white
# Lambertian surface shows luminance ~ intensity); Cycles' sun strength is irradiance. Dome, sphere,
# rect and disk intensities are emitted luminance in both (measured ratios 1.00, 0.97, 0.97, 0.97;
# the 3% is RTX's diffuse lobe losing its 4% specular share).
RTX_DISTANT_GAIN = math.pi
# RTX always adds an ambient light (/rtx/sceneDb/ambientLightColor * ambientLightIntensity, default
# 0.1 gray), with or without other lights: a uniform environment that is occluded and exposed like
# any light, but lights diffuse surfaces only (metals and the sky do not change with it). Without a
# dome light the sky is black. Measured luminance per unit of color * intensity (it adds the same to
# a lit floor with dome, sun, both or no lights):
RTX_AMBIENT_NITS = 2540.0


def rtx_ambient_nits() -> tuple[float, float, float]:
    """RTX's ambient-light luminance [nits] per channel (from the carb settings when Kit runs)."""
    color, intensity = (0.1, 0.1, 0.1), 1.0
    try:
        import carb

        st = carb.settings.get_settings()
        c = st.get("/rtx/sceneDb/ambientLightColor")
        i = st.get("/rtx/sceneDb/ambientLightIntensity")
        color = tuple(float(x) for x in c) if c is not None else color
        intensity = float(i) if i is not None else intensity
    except Exception:  # no Kit
        pass
    return tuple(RTX_AMBIENT_NITS * c * intensity for c in color)


def set_rtx_ambient(renderer, scale: float = 1.0) -> None:
    """Add Isaac RTX's ambient light (`BatchRenderer.set_ambient`)."""
    renderer.set_ambient(tuple(n * scale / LUMENS_PER_WATT for n in rtx_ambient_nits()))

_LIGHT_TYPES = (UsdLux.DistantLight, UsdLux.DomeLight, UsdLux.SphereLight, UsdLux.RectLight, UsdLux.DiskLight)


def is_usd_light(prim: Usd.Prim) -> bool:
    return prim.HasAPI(UsdLux.LightAPI) or any(prim.IsA(t) for t in _LIGHT_TYPES)


def add_usd_light(renderer, prim: Usd.Prim, world: np.ndarray, scale: float = 1.0,
                  env_id: int | None = None) -> str | None:
    """Add one UsdLux light to a BatchRenderer at the given world transform (4x4, lights emit
    along their -Z axis). Returns the light kind added, "dome" for a dome light (which becomes the
    background), or None if the prim is invisible or not a supported light. `env_id` ties the
    light to one env (it then lights only that env when envs are isolated); dome lights are always
    shared."""
    img = UsdGeom.Imageable(prim)
    if img and img.ComputeVisibility() == UsdGeom.Tokens.invisible:
        return None
    light = UsdLux.LightAPI(prim)
    intensity = float(light.GetIntensityAttr().Get() or 0.0) * 2.0 ** float(light.GetExposureAttr().Get() or 0.0)
    color = tuple(light.GetColorAttr().Get() or (1.0, 1.0, 1.0))
    pos, fwd = world[:3, 3], -world[:3, 2] / np.linalg.norm(world[:3, 2])
    radiance = intensity * scale / LUMENS_PER_WATT
    if prim.IsA(UsdLux.DistantLight):
        angle = float(UsdLux.DistantLight(prim).GetAngleAttr().Get() or 0.53)
        renderer.add_distant_light(direction=fwd, color=color, intensity=radiance * RTX_DISTANT_GAIN, angle_deg=angle,
                                   env_id=env_id)
        return "distant"
    if prim.IsA(UsdLux.DomeLight):
        tex = UsdLux.DomeLight(prim).GetTextureFileAttr().Get()
        renderer.set_background(color, radiance, _asset_path(tex, None) if tex is not None else "")
        return "dome"
    if prim.IsA(UsdLux.SphereLight):
        rad = float(UsdLux.SphereLight(prim).GetRadiusAttr().Get() or 0.5)
        renderer.add_light("sphere", pos, fwd, color, radiance * math.pi * 4 * math.pi * rad * rad, (rad, rad),
                           env_id=env_id)
        return "sphere"
    if prim.IsA(UsdLux.RectLight):
        lt = UsdLux.RectLight(prim)
        wdt, hgt = float(lt.GetWidthAttr().Get() or 1.0), float(lt.GetHeightAttr().Get() or 1.0)
        renderer.add_light("rect", pos, fwd, color, radiance * math.pi * wdt * hgt, (wdt, hgt), env_id=env_id)
        return "rect"
    if prim.IsA(UsdLux.DiskLight):
        rad = float(UsdLux.DiskLight(prim).GetRadiusAttr().Get() or 0.5)
        renderer.add_light("disk", pos, fwd, color, radiance * math.pi * math.pi * rad * rad, (2 * rad, 2 * rad),
                           env_id=env_id)
        return "disk"
    return None
