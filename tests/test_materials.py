"""Material conventions taken from OmniPBR: tangent-space normal map flips and texture influence."""

import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P

PIL = pytest.importorskip("PIL.Image")
DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")


def _png(path, rgb):
    PIL.fromarray(np.full((8, 8, 3), rgb, np.uint8)).save(path)
    return str(path)


def _plane_brightness(material, sun=(-1.0, 0.0, -1.0)):
    r = cb.BatchRenderer(1, [cb.CameraSpec("cam", 32, 32, fov_deg=30)], spp=8, device=DEVICE,
                         outputs=("rgb_linear",), seed=1, animate_seed=False)
    r.add_static(P.asset("plane", P.plane((4, 4), material)))
    r.add_distant_light(direction=sun, intensity=3.0)
    r.set_background((0.0, 0.0, 0.0), 0.0)
    r.set_camera_poses("cam", cb.look_at(np.array((0.0, 0.0, 3.0)), np.array((0.0, 0.01, 0.0)))[None], convention="opencv")
    return float(r.render()["rgb_linear"].mean())


def test_normal_map_flip_u(tmp_path):
    # Normal map tilted toward +U (= +X on this plane); the sun shines from +X.
    tex = _png(tmp_path / "n.png", (200, 128, 220))
    toward = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), roughness=1.0, normal_texture=tex))
    away = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), roughness=1.0, normal_texture=tex, normal_flip_u=True))
    flat = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), roughness=1.0))
    assert toward > flat * 1.1 and away < flat * 0.9, (toward, flat, away)


def test_texture_influence(tmp_path):
    const = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), metallic=0.0))
    # Metallic texture all 1 would turn the plane into a dark-ish mirror; influence 0 keeps the constant.
    white = _png(tmp_path / "w.png", (255, 255, 255))
    off = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), metallic=0.0, metallic_texture=white,
                                        metallic_texture_influence=0.0))
    on = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), metallic=0.0, metallic_texture=white))
    half = _plane_brightness(cb.Material(base_color=(0.8, 0.8, 0.8), metallic=0.0, metallic_texture=white,
                                         metallic_texture_influence=0.5))
    assert off == pytest.approx(const, rel=1e-3)
    assert on < half < off, (on, half, off)
