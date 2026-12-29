"""Configuration for the Cycles camera renderer backend (Isaac Lab 3.x)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import warp as wp

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .cycles_renderer import CyclesRenderer


@configclass
class CyclesAccumulationCfg:
    """Temporal accumulation for :class:`CyclesRendererCfg`; fields as in
    ``cycles_batch.TemporalAccumulation`` (see ``cycles_batch.accumulation``).

    Pixels whose content did not change since the previous frame keep their samples and add
    ``static_spp`` new ones per frame (up to ``max_samples`` of history); pixels that see, reflect
    (mirror-like) or are shadowed by a moving object, and every pixel of a camera that moved, are
    rendered fresh with the full ``spp``. Fixed cameras on mostly static scenes then converge over
    time while costing far fewer samples per frame. Camera resets of an env drop its history.
    """

    static_spp: int = 1
    """Samples per frame of pixels not expected to change."""

    max_samples: int = 64
    """History cap [samples]; older samples then fade out as an exponential moving average.
    Bounds how long changes the renderer does not reset on (indirect light) linger."""

    fade_samples: int = 16
    """History cap of pixels with a soft change (rough reflection or dome-light occlusion of a
    moving object)."""

    predict_dilate_px: int = 2
    """Pixels this close to one that saw motion in the previous frame take the full spp."""

    reset_dilate_px: int = 1
    """Pixels this close to one that sees motion drop their history too."""

    reset_on: tuple[str, ...] = ("camera", "specular", "shadow")
    """Hits on moving objects that drop history: "camera", "specular", "shadow", "soft", "indirect"."""

    fade_on: tuple[str, ...] = ("soft",)
    """Hits on moving objects that cap history at ``fade_samples``."""

    sharp_pdf: float = 10.0
    """Bounces sampled with a pdf below this [1/sr] are rough (not mirror-like)."""

    motion_window: int = 32
    """Renders a paused object stays tracked (a restart then drops only its old footprint's history)."""

    motion_epsilon: float = 1e-3
    """Rigid-body transform changes up to this (largest 3x4 entry change) are not motion."""

    camera_epsilon: float = 1e-6
    """Camera pose / intrinsics changes below this (largest entry change) keep the tile's history."""


@configclass
class CyclesRendererCfg(RendererCfg):
    """Path-traced camera rendering with Blender Cycles on CUDA, without RT cores or Vulkan.

    All cameras whose ``renderer_cfg`` compares equal share one renderer (one resident Cycles scene)
    and are rendered together: every environment x camera of a given resolution is one tile of a
    single film, drawn in one path-tracing launch.

    Use it like any Isaac Lab renderer::

        CameraCfg(..., renderer_cfg=CyclesRendererCfg(spp=16, denoise=True))

    With several cameras, set ``InteractiveSceneCfg.lazy_sensor_update = False`` so
    ``scene.update()`` renders all due cameras in one launch; with lazy updates each camera is
    rendered separately when its ``.data`` is read.
    """

    class_type: type[CyclesRenderer] | str = "{DIR}.cycles_renderer:CyclesRenderer"
    """Renderer implementation class."""

    renderer_type: str = "cycles"
    """Type identifier for the Cycles renderer."""

    device: str | None = None
    """CUDA device for rendering, e.g. ``"cuda:0"``. Defaults to the simulation device."""

    spp: int = 16
    """Path-tracing samples per pixel."""

    camera_spp: dict[str, int] = {}
    """Per-camera spp overrides: ``{regex: spp}``, matched (``re.search``) against each camera's
    prim path; the first match wins, other cameras use ``spp``. E.g. ``{"wrist": 2}`` for a moving
    wrist camera next to a fixed camera that accumulates. Cameras still render in one launch."""

    denoise: bool = False
    """Denoise RGB with OIDN on the GPU. Tiles carry a guard band so environments never mix."""

    denoise_quality: Literal["fast", "balanced", "high"] = "balanced"
    """OIDN quality preset."""

    denoise_guard_px: int = 16
    """Guard band around each tile when denoising, px per side."""

    denoise_guard_render_px: int = 0
    """How much of the guard band is rendered (extra pixels of the tile's own camera). The rest
    mirrors the tile's own pixels and costs no rays."""

    max_bounces: int = 4
    """Maximum light bounces (diffuse, glossy and transmission each)."""

    pixel_filter_width: float = 1.5
    """Blackman-Harris pixel filter width [px]; ``0`` renders pixel-center rays only."""

    light_scale: float = 1.0
    """Multiplier on UsdLux intensities (and RTX's ambient light). 1.0 lights the scene as Isaac RTX does."""

    tonemap: Literal["auto", "aces", "reinhard", "srgb", "clamp"] = "auto"
    """How ``rgb``/``rgba`` are encoded from the exposed linear ``rgb_hdr`` (see ``cycles_batch.renderer.encode_ldr``).
    ``"auto"`` does what Isaac RTX does for each camera: a camera that also requests ``rgb_hdr`` gets the clipped
    linear values (``"clamp"``); other cameras get RTX's tone curve then sRGB, per ``/rtx/post/tonemap/op`` and
    ``enableSrgbToGamma`` (ACES + sRGB by default). ``albedo`` is linear, like RTX's, except with ``"srgb"``."""

    exposure: float | None = None
    """Linear camera exposure, as in Isaac RTX: ``rgb_hdr`` = luminance [nits] x exposure. ``None`` reads each
    camera prim like RTX does: ``exposure:time * exposure:iso / 100 * exposure:responsivity / exposure:fStop**2``
    (Kit's defaults f/5, 1/50 s, ISO 100, responsivity 1.1027 give ~8.8e-4; ISO 0 disables it). Read when the
    camera is created."""

    seed: int = 0
    """Sampling seed."""

    animate_seed: bool = True
    """Change the seed every frame so noise is not correlated across frames."""

    isolate_envs: bool = True
    """Per-env isolation, like Isaac RTX's default per-env scene partitioning: a camera of env i
    sees env i's prims and lights plus the shared scene outside the env namespace (ground, dome
    and global lights), however close the envs are. Other envs' geometry is skipped during BVH
    traversal, so it neither shows up nor casts shadows. ``False`` renders every env in every
    camera."""

    bvh_refit: int | None = None
    """Engine option (speed only, same images): after a step that only moved prims, refit the top
    level of the scene BVH in place for this many steps in a row before building it again.
    ``None``: the renderer's default (32); 0: build on every step, as stock Cycles does."""

    merge_parts: bool | None = None
    """Engine option (speed only): instance one mesh per rigid body instead of one per mesh prim
    (a Franka's 11 links are 58 mesh prims). ``None``: the renderer's default (on)."""

    wavefront_scale: float | None = None
    """Engine option (speed only): path states traced concurrently, relative to Cycles' size for
    the GPU. ``None``: 4 on GPUs with at least 64 GiB, else 2. On an H200 each unit of scale
    takes about 1.4 GiB of GPU memory."""

    accumulation: CyclesAccumulationCfg | None = None
    """Temporal accumulation across frames (``CyclesAccumulationCfg()`` to enable): static pixels reuse
    earlier frames' samples and take fewer new ones. Requires ``animate_seed``."""

    colorize_instance_segmentation: bool = True
    """``instance_segmentation`` as ``(N, H, W, 4) uint8`` colors (True) or ``(N, H, W, 1) int32`` ids.
    ``camera.data.info["instance_segmentation"]["idToLabels"]`` maps colors/ids to prim paths."""

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec]:
        """Per-output layouts the Cycles renderer writes."""
        return {
            RenderBufferKind.RGBA: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
            RenderBufferKind.RGB_HDR: RenderBufferSpec(3, wp.float32),
            RenderBufferKind.ALBEDO: RenderBufferSpec(4, wp.uint8),
            RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.DISTANCE_TO_IMAGE_PLANE: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.DISTANCE_TO_CAMERA: RenderBufferSpec(1, wp.float32),
            RenderBufferKind.NORMALS: RenderBufferSpec(3, wp.float32),
            RenderBufferKind.INSTANCE_SEGMENTATION: (
                RenderBufferSpec(4, wp.uint8) if self.colorize_instance_segmentation else RenderBufferSpec(1, wp.int32)
            ),
        }
