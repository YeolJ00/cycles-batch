"""Output colors: exposure, the uint8 encodings (Isaac RTX's ACES + sRGB and the others), the
camera-invisible background, and the UsdLux / camera conversions that match Isaac RTX."""

import math
import os

import numpy as np
import pytest
import torch

import cycles_batch as cb
from cycles_batch import primitives as P
from cycles_batch.renderer import TONEMAPS, decode_ldr, encode_ldr

DEVICE = os.environ.get("CYCLES_BATCH_TEST_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
RES = 48
EYE, TARGET = (0.0, -3.0, 1.0), (0.0, 0.0, 0.8)  # sky in the upper part of the image, ground below
RTX_DEFAULT_EXPOSURE = 0.02 * 1.1026709 / 5.0**2
# Isaac RTX (Isaac Sim 6.2, default /rtx/post/tonemap settings), gray pixels: (HdrColor, LdrColor / 255)
# medians from a camera rendering only rgb, against HdrColor of the same view.
RTX_ACES_SAMPLES = [(0.0093, 0.043), (0.0548, 0.251), (0.1248, 0.451), (0.2281, 0.622), (0.3793, 0.749),
                    (0.6362, 0.848), (1.2025, 0.925), (2.2786, 0.969), (4.418, 0.992), (14.06, 1.0)]


def _scene(cameras=None, outputs=("rgb", "rgb_hdr", "rgb_linear", "depth"), **kw):
    cameras = cameras or [cb.CameraSpec("cam", RES, RES, fov_deg=70)]
    r = cb.BatchRenderer(1, cameras, spp=8, device=DEVICE, outputs=outputs, seed=1, animate_seed=False, **kw)
    r.add_static(P.asset("ground", P.plane((6, 6), cb.Material(base_color=(0.5, 0.5, 0.5), roughness=1.0))))
    r.add_distant_light(direction=(0.3, 0.2, -1.0), intensity=4.0)
    r.set_background((0.2, 0.3, 0.5), 1.0)
    pose = cb.look_at(np.array(EYE), np.array(TARGET))[None]
    for c in cameras:
        r.set_camera_poses(c.name, pose, convention="opencv")
    return r


def test_rgb_is_the_encoded_exposed_hdr():
    r = _scene(exposure=1.7, tonemap="clamp")
    out = r.render()
    lin, hdr, rgb = out["rgb_linear"][0, 0], out["rgb_hdr"][0, 0], out["rgb"][0, 0]
    torch.testing.assert_close(hdr, lin * 1.7)
    assert bool((hdr > 1).any()) and bool(((hdr > 0.05) & (hdr < 0.95)).any()), "want clipped and unclipped pixels"
    # Isaac RTX's LdrColor: clip and quantize, no curve.
    torch.testing.assert_close(rgb, (hdr.clamp(0, 1) * 255 + 0.5).to(torch.uint8), rtol=0, atol=0)

    r.tonemap = "srgb"
    out = r.render()
    hdr2 = out["rgb_hdr"][0, 0]
    torch.testing.assert_close(hdr2, hdr, rtol=1e-3, atol=1e-4)  # same seed, same image
    torch.testing.assert_close(out["rgb"][0, 0], encode_ldr(hdr2, "srgb"), rtol=0, atol=0)
    mid = (hdr2 > 0.05) & (hdr2 < 0.95)
    assert bool((out["rgb"][0, 0][mid] > rgb[mid]).all()), "sRGB lifts mid-tones above the linear encoding"

    with pytest.raises(ValueError):
        cb.BatchRenderer(1, [], device=DEVICE, tonemap="filmic")


def test_aces_matches_rtx_ldr_color():
    hdr = torch.tensor([h for h, _ in RTX_ACES_SAMPLES])
    got = encode_ldr(hdr, "aces").float() / 255
    want = torch.tensor([y for _, y in RTX_ACES_SAMPLES])
    assert float((got - want).abs().max()) <= 1.5 / 255


@pytest.mark.parametrize("tonemap", TONEMAPS)
def test_decode_inverts_encode(tonemap):
    x = torch.logspace(-3, 1, 400)
    u8 = encode_ldr(x, tonemap)
    back = decode_ldr(u8, tonemap)
    torch.testing.assert_close(encode_ldr(back, tonemap), u8, rtol=0, atol=1)
    ok = (u8 > 12) & (u8 < 243)
    assert float(((back[ok] - x[ok]).abs() / x[ok]).max()) < 0.08  # within 8-bit quantization


def test_per_camera_exposure():
    r = _scene()
    cam = r.cameras[0]
    c2w = cb.look_at(np.array(EYE), np.array(TARGET))
    res = r.render_cameras(np.stack([c2w, c2w]), np.stack([cam.intrinsic_matrix()] * 2), np.array([[0.01, 100.0]] * 2),
                           RES, RES, ["rgb_hdr", "rgb_linear"], exposure=[0.5, 2.0])
    torch.testing.assert_close(res["rgb_hdr"][0], res["rgb_linear"][0] * 0.5)
    torch.testing.assert_close(res["rgb_hdr"][1], res["rgb_linear"][1] * 2.0)

    # CameraSpec.exposure overrides the renderer's exposure for that camera only.
    r = _scene(cameras=[cb.CameraSpec("a", RES, RES, fov_deg=70, exposure=3.0), cb.CameraSpec("b", RES, RES, fov_deg=70)],
               exposure=0.5)
    out = r.render(["rgb_hdr", "rgb_linear"])
    torch.testing.assert_close(out["rgb_hdr"][0, 0], out["rgb_linear"][0, 0] * 3.0)
    torch.testing.assert_close(out["rgb_hdr"][0, 1], out["rgb_linear"][0, 1] * 0.5)


def test_ambient_lights_but_is_hidden_from_camera():
    r = _scene(tonemap="clamp")
    base = r.render()
    r.set_ambient((0.4, 0.4, 0.4))
    amb = r.render()
    depth = base["depth"][0, 0, ..., 0]
    hit = torch.isfinite(depth).float()[None, None]
    near_hit = torch.nn.functional.max_pool2d(hit, 5, 1, 2)[0, 0] > 0  # pixel filters mix across the horizon
    near_sky = torch.nn.functional.max_pool2d(1 - hit, 5, 1, 2)[0, 0] > 0
    sky, ground = ~near_hit, ~near_sky
    assert int(sky.sum()) > 50 and int(ground.sum()) > 50
    # Camera rays still see the background alone ...
    torch.testing.assert_close(amb["rgb_linear"][0, 0][sky], base["rgb_linear"][0, 0][sky], rtol=1e-3, atol=1e-4)
    # ... while the ground gets ~albedo * ambient more light (unoccluded plane, albedo 0.5).
    gain = float((amb["rgb_linear"][0, 0][ground] - base["rgb_linear"][0, 0][ground]).mean())
    assert 0.15 < gain < 0.22, gain

    # Diffuse bounces only, like RTX's ambient light: a metal surface does not change.
    m = cb.BatchRenderer(1, [cb.CameraSpec("cam", RES, RES, fov_deg=70)], spp=8, device=DEVICE,
                         outputs=("rgb_linear",), seed=1, animate_seed=False)
    m.add_static(P.asset("ground", P.plane((6, 6), cb.Material(base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.3))))
    m.add_distant_light(direction=(0.3, 0.2, -1.0), intensity=4.0)
    m.set_background((0.2, 0.3, 0.5), 1.0)
    m.set_camera_poses("cam", cb.look_at(np.array(EYE), np.array(TARGET))[None], convention="opencv")
    metal = m.render()["rgb_linear"][0, 0]
    m.set_ambient((0.4, 0.4, 0.4))
    torch.testing.assert_close(m.render()["rgb_linear"][0, 0], metal, rtol=1e-3, atol=1e-4)

    # Ambient with a black sky: the background renders black but the ground is still lit.
    r.set_background((0.0, 0.0, 0.0), 0.0)
    dark_sky = r.render()
    assert float(dark_sky["rgb_linear"][0, 0][sky].abs().max()) == 0.0
    assert float(dark_sky["rgb_linear"][0, 0][ground].mean()) > gain * 0.9


# ---------------------------------------------------------------------------- USD conversions


class _Recorder:
    def __init__(self):
        self.calls = []

    def add_distant_light(self, **kw):
        self.calls.append(("distant", kw["intensity"]))

    def add_light(self, kind, pos, fwd, color, power, size, env_id=None):
        self.calls.append((kind, power))

    def set_background(self, color, strength=1.0, hdri_path=""):
        self.calls.append(("background", tuple(color), strength))

    def set_ambient(self, color):
        self.calls.append(("ambient", tuple(color)))


def test_rtx_camera_exposure():
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom

    from cycles_batch.usd import rtx_camera_exposure

    stage = Usd.Stage.CreateInMemory()
    cam = UsdGeom.Camera.Define(stage, "/Cam").GetPrim()
    # Nothing authored: RTX's defaults (f/5, 1/50 s, ISO 100, responsivity 1.1027), not USD's neutral fallbacks.
    assert rtx_camera_exposure(cam) == pytest.approx(RTX_DEFAULT_EXPOSURE)
    assert rtx_camera_exposure(None) == pytest.approx(RTX_DEFAULT_EXPOSURE)
    cam.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(2.5)
    assert rtx_camera_exposure(cam) == pytest.approx(4 * RTX_DEFAULT_EXPOSURE)
    cam.CreateAttribute("exposure", Sdf.ValueTypeNames.Float).Set(3.0)  # RTX ignores the EV attribute
    assert rtx_camera_exposure(cam) == pytest.approx(4 * RTX_DEFAULT_EXPOSURE)
    cam.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(0.0)  # RTX's exposure stage off
    assert rtx_camera_exposure(cam) == pytest.approx(1.0)


def test_usd_lights_match_rtx_units():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdLux

    from cycles_batch.usd import LUMENS_PER_WATT, add_usd_light, set_rtx_ambient

    stage = Usd.Stage.CreateInMemory()
    sun = UsdLux.DistantLight.Define(stage, "/Sun")
    sun.CreateIntensityAttr(1000.0)
    sphere = UsdLux.SphereLight.Define(stage, "/Sphere")
    sphere.CreateIntensityAttr(1000.0)
    sphere.CreateRadiusAttr(0.1)
    dome = UsdLux.DomeLight.Define(stage, "/Dome")
    dome.CreateIntensityAttr(1000.0)
    rec = _Recorder()
    for prim in (sun, sphere, dome):
        add_usd_light(rec, prim.GetPrim(), np.eye(4))
    radiance = 1000.0 / LUMENS_PER_WATT
    # RTX lights a surface facing a distant light with irradiance pi * intensity.
    assert rec.calls[0] == ("distant", pytest.approx(math.pi * radiance))
    # Area lights and the dome emit luminance = intensity (Cycles takes sphere power in W).
    assert rec.calls[1] == ("sphere", pytest.approx(radiance * math.pi * 4 * math.pi * 0.01))
    assert rec.calls[2][0] == "background" and rec.calls[2][2] == pytest.approx(radiance)

    rec = _Recorder()
    set_rtx_ambient(rec)  # no Kit: RTX's default ambient light, 0.1 gray
    kind, color = rec.calls[0]
    assert kind == "ambient" and color == pytest.approx((2540.0 * 0.1 / LUMENS_PER_WATT,) * 3)
