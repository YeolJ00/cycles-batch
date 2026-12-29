"""Procedural meshes for tests, examples and simple scenes."""

from __future__ import annotations

import numpy as np

from .renderer import Asset, AssetPart, Material, MeshData


def box(size=(1.0, 1.0, 1.0), material: Material | None = None) -> MeshData:
    """Axis-aligned box centered at the origin, flat shaded, with per-face UVs."""
    sx, sy, sz = (0.5 * float(s) for s in size)
    faces = [  # (normal axis, sign) -> 4 corners counter-clockwise seen from outside
        ((+1, 0, 0), [(+sx, -sy, -sz), (+sx, +sy, -sz), (+sx, +sy, +sz), (+sx, -sy, +sz)]),
        ((-1, 0, 0), [(-sx, +sy, -sz), (-sx, -sy, -sz), (-sx, -sy, +sz), (-sx, +sy, +sz)]),
        ((0, +1, 0), [(+sx, +sy, -sz), (-sx, +sy, -sz), (-sx, +sy, +sz), (+sx, +sy, +sz)]),
        ((0, -1, 0), [(-sx, -sy, -sz), (+sx, -sy, -sz), (+sx, -sy, +sz), (-sx, -sy, +sz)]),
        ((0, 0, +1), [(-sx, -sy, +sz), (+sx, -sy, +sz), (+sx, +sy, +sz), (-sx, +sy, +sz)]),
        ((0, 0, -1), [(-sx, +sy, -sz), (+sx, +sy, -sz), (+sx, -sy, -sz), (-sx, -sy, -sz)]),
    ]
    pos, tris, uvs = [], [], []
    quad_uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for _, corners in faces:
        b = len(pos)
        pos.extend(corners)
        for t in ((0, 1, 2), (0, 2, 3)):
            tris.append([b + t[0], b + t[1], b + t[2]])
            uvs.extend(quad_uv[i] for i in t)
    return MeshData(
        positions=np.array(pos, np.float32),
        triangles=np.array(tris, np.int32),
        corner_uvs=np.array(uvs, np.float32),
        materials=[material or Material()],
        smooth=False,
    )


def plane(size=(10.0, 10.0), material: Material | None = None, uv_tiles=(1.0, 1.0)) -> MeshData:
    """Plane in z=0 facing +Z."""
    hx, hy = 0.5 * size[0], 0.5 * size[1]
    pos = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    u, v = uv_tiles
    corner_uv = np.array([[0, 0], [u, 0], [u, v], [0, 0], [u, v], [0, v]], np.float32)
    return MeshData(positions=pos, triangles=tris, corner_uvs=corner_uv, materials=[material or Material()], smooth=False)


def uv_sphere(radius=0.5, segments=32, rings=16, material: Material | None = None) -> MeshData:
    """Smooth-shaded UV sphere centered at the origin."""
    verts, normals = [], []
    for r in range(rings + 1):
        th = np.pi * r / rings
        for s in range(segments + 1):
            ph = 2 * np.pi * s / segments
            n = (np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th))
            normals.append(n)
            verts.append(tuple(radius * c for c in n))
    tris = []
    row = segments + 1
    for r in range(rings):
        for s in range(segments):
            a, b = r * row + s, (r + 1) * row + s
            if r != 0:
                tris.append([a, b, a + 1])
            if r != rings - 1:
                tris.append([a + 1, b, b + 1])
    return MeshData(
        positions=np.array(verts, np.float32),
        triangles=np.array(tris, np.int32),
        normals=np.array(normals, np.float32),
        materials=[material or Material()],
        smooth=True,
    )


def asset(name: str, *meshes: MeshData) -> Asset:
    """Wrap meshes (all in the body frame) into a single-body Asset."""
    return Asset(name=name, parts=[AssetPart(m) for m in meshes])
