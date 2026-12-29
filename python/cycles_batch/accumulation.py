"""Temporal accumulation: reuse path-tracing samples across frames where the image did not change.

A fixed camera sees mostly static scenery. With ``BatchRenderer(accumulation=TemporalAccumulation())``
every film pixel keeps a running sum of the samples of earlier frames and adds new ones each frame,
so static pixels converge over time while pixels that change are rendered fresh.

What drops a pixel's history (exact for rigid motion, no image heuristics):

- The kernel flags every pixel whose camera ray, mirror-like reflection or direct shadow ray
  towards a lamp hits an object that moved since the film's previous render by more than
  ``motion_epsilon`` (``BatchCore.set_pixel_state``). A pixel flagged in this or the previous
  render drops its history (dilated by ``reset_dilate_px``): the previous render's flags cover
  what the moving object left behind (disocclusion, its old shadow). Objects that paused within
  the last ``motion_window`` renders are tracked too (flagged without dropping history), so when
  they move again their last footprint drops its history.
  Rough reflections of moving objects and their occlusion of the dome light ("soft") cap the
  pixel's history at ``fade_samples`` instead.
- A tile drops its history when its camera moved or changed intrinsics, clip range or env.
- All tiles of an env drop their history at a motion onset: an object of that env moves after
  resting longer than ``motion_window`` renders (it was not tracked, so its old footprint is
  unknown), or is shown/hidden. Robots in motion, and props that rock or pause briefly, do not
  trigger this; bodies that start moving after a long rest (a pushed cube) do, once; env resets
  usually go through ``reset_history`` anyway.
- Every tile drops its history on scene changes: lights, background, render settings, new objects.
- ``BatchRenderer.reset_history(env_ids)`` (``CyclesRenderer.reset`` calls it on env resets).
- History is capped at ``max_samples`` (an exponential moving average beyond), which bounds how
  long an unflagged change lingers: indirect light from moving objects (``reset_on`` leaves out
  "indirect" by default), transform changes below ``motion_epsilon``.

Sample budget per frame: pixels expected to change (flagged in the previous render, dilated by
``predict_dilate_px``; tiles that reset; pixels with less than the renderer's ``spp`` samples of
history) take ``spp`` samples starting at Cycles' sample 0 (the pixel-center ray, so their data
passes are exact). The others take ``static_spp`` filter-jittered samples, so their history
converges to the anti-aliased image; their data passes (depth, position, instance id) are carried
over from the last pixel-center sample, which is exact while the pixel's camera ray sees nothing
that moved. Unused tiles of the film's last row take no samples at all.

Static samples continue one stratified sequence across frames: they use a fixed seed per film
history (the kernel's ``BATCH_CTRL_STATIC_SEED``) and an offset into the sequence that advances
by ``static_spp`` every frame, so a pixel's history is a contiguous run of one Sobol sequence and
converges like a single render of that many samples. (Fresh per-frame seeds would make them
independent samples: about half as effective at 64 samples.) Pixels rendered fresh use the
renderer's per-frame seed, so their noise still changes from frame to frame.

The noisy sums are accumulated; OIDN (``denoise=True``) runs on the accumulated image each frame
and its output is never fed back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

# BatchTouch bits of the kernel (kernel/geom/object.h).
TOUCH_BITS = {"camera": 1, "specular": 2, "shadow": 4, "indirect": 8, "soft": 16}
# batch_pixel_ctrl word: (start << 16) | CTRL_STATIC_SEED? | count (kernel/geom/object.h).
CTRL_STATIC_SEED = 0x8000
CTRL_MAX_COUNT = 0x7FFF
# Static samples walk sequence indices 1 .. STATIC_WRAP (index 0 is the pixel-center ray).
STATIC_WRAP = 1 << 15
# Passes Cycles averages over samples (accumulated) and first-sample passes (carried over).
SUM_PASSES = ("combined", "albedo", "denoise_normal", "normal")
DATA_PASSES = ("depth", "position", "object_id")


@dataclass(frozen=True)
class TemporalAccumulation:
    """Settings of temporal accumulation (see the module docstring)."""

    static_spp: int = 1
    """Samples per frame of pixels not expected to change."""

    max_samples: int = 64
    """History cap in samples; older samples then fade as an exponential moving average. Bounds
    how long changes that drop no history (indirect light of moving objects) linger."""

    fade_samples: int = 16
    """History cap of pixels with a `fade_on` change in this or the previous render: soft changes
    (a moving object in a rough reflection or occluding part of the dome light) fade in within
    about this many frames instead of max_samples."""

    reset_dilate_px: int = 1
    """Flagged pixels drop the history of their neighbours within this radius too (catches rays
    that happened to miss a thin or partly covered moving object)."""

    predict_dilate_px: int = 2
    """Pixels within this radius of a pixel flagged in the previous render take the full spp:
    about the screen-space motion per frame plus a margin (pixels a moving object reaches
    unpredicted get static_spp for one frame)."""

    reset_on: Sequence[str] = ("camera", "specular", "shadow")
    """Kinds of hits on moving objects that drop history: "camera" (camera rays, through
    transparency), "specular" (after mirror-like bounces only, see sharp_pdf), "shadow" (shadow
    rays towards lamps from such paths), "soft" (after a rough glossy bounce; shadow rays towards
    the background / dome light), "indirect" (after a diffuse bounce)."""

    fade_on: Sequence[str] = ("soft",)
    """Kinds of hits on moving objects that cap history at fade_samples."""

    sharp_pdf: float = 10.0
    """Bounces whose sampled direction had a pdf below this [1/sr] are rough (GGX roughness above
    about 0.3); a diffuse bounce is below 1/pi."""

    motion_window: int = 32
    """Renders of a film during which an object that stopped is still tracked: where it is gets
    recorded (no history is dropped), so when it moves again only its last footprint drops
    history. An object that moves after resting longer than this costs its env's tiles their
    whole history (its old footprint is unknown). Slow joints reversing can rest below
    motion_epsilon for ~10 frames, intermittently rocking props for longer."""

    motion_epsilon: float = 1e-3
    """Transform changes up to this (largest 3x4 entry change since the object's last counted
    move: metres for translation) do not count as moves: physics jitter of resting bodies (a
    kinematic SimReady plate creeps 0.6 mm, the island jitters 0.01 mm). A body may creep this
    far without dropping history: 1 mm is about 0.5 px at 1280 px and 1 m."""

    camera_epsilon: float = 1e-6
    """Camera pose / intrinsics changes below this (largest entry change) keep the tile's history."""

    def __post_init__(self):
        for name in ("reset_on", "fade_on"):
            unknown = set(getattr(self, name)) - set(TOUCH_BITS)
            if unknown:
                raise ValueError(f"{name}: unknown kinds {sorted(unknown)}; choose from {sorted(TOUCH_BITS)}")
        if self.static_spp < 1:
            raise ValueError("static_spp must be >= 1")
        if self.motion_window < 1:
            raise ValueError("motion_window must be >= 1")

    @property
    def touch_mask(self) -> int:
        return sum(TOUCH_BITS[k] for k in set(self.reset_on))

    @property
    def fade_mask(self) -> int:
        return sum(TOUCH_BITS[k] for k in set(self.fade_on) - set(self.reset_on))


def _dilate(mask: torch.Tensor, r: int, grid: tuple[int, int, int, int]) -> torch.Tensor:
    """Max-filter a (fh, fw) bool mask with a (2r+1)^2 window inside each tile (no bleeding into
    neighbouring tiles, which belong to other cameras)."""
    if r <= 0:
        return mask
    ty, tx, th, tw = grid
    dt = torch.float16 if mask.is_cuda else torch.float32
    x = mask.view(ty, th, tx, tw).permute(0, 2, 1, 3).reshape(ty * tx, 1, th, tw).to(dt)
    x = F.max_pool2d(x, kernel_size=(1, 2 * r + 1), stride=1, padding=(0, r))
    x = F.max_pool2d(x, kernel_size=(2 * r + 1, 1), stride=1, padding=(r, 0))
    return x.view(ty, tx, th, tw).permute(0, 2, 1, 3).reshape(ty * th, tx * tw) > 0


class FilmHistory:
    """Accumulation state of one film layout (one tile size and tile count) of a BatchRenderer."""

    def __init__(self, tiles_x: int, tiles_y: int, tile_w: int, tile_h: int, num_tiles: int,
                 device: torch.device):
        self.grid = (tiles_y, tiles_x, tile_h, tile_w)
        self.m = num_tiles
        fh, fw = tiles_y * tile_h, tiles_x * tile_w
        self.shape = (fh, fw)
        self.device = device
        tile = torch.arange(tiles_y * tiles_x, device=device).view(tiles_y, tiles_x)
        self.tile_of_px = tile.repeat_interleave(tile_h, 0).repeat_interleave(tile_w, 1)
        self.used_px = self.tile_of_px < num_tiles
        self.last_gen: int | None = None  # core generation of the previous render; None: no history
        self.gens: list[int] = []  # core generation after each of the last motion_window renders
        self.window_prev = np.zeros(0, dtype=np.int64)  # objects tracked at the previous render
        self.moving_prev = np.zeros(0, dtype=np.int64)  # objects moving at the previous render
        self.cam: tuple | None = None
        self.cnt = torch.zeros(self.shape, device=device)
        self.sums: dict[str, torch.Tensor] = {}
        self.data: dict[str, torch.Tensor] = {}
        self.ctrl = torch.zeros(self.shape, dtype=torch.int32, device=device)
        self.flags = torch.zeros(self.shape, dtype=torch.int32, device=device)
        self.flags_prev = torch.zeros(self.shape, dtype=torch.int32, device=device)
        self.tile_envs: np.ndarray | None = None
        self.reset_all = False
        self.reset_envs: set[int] = set()
        self.onsets = np.zeros(0, dtype=np.int64)
        self.static_seed = int(np.random.default_rng().integers(1, 1 << 32, dtype=np.uint64))
        self.static_index = 0  # sequence offset of this render's static samples, minus 1
        self._ndyn_key, self._ndyn = None, None
        self._stat_pending: dict = {}
        self._stat_src: dict | None = None
        self._stats: dict | None = None

    def request_reset(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            self.reset_all = True
        else:
            self.reset_envs.update(int(e) for e in env_ids)

    # ------------------------------------------------------------------ before the render

    def begin(self, core, cfg: TemporalAccumulation, tile_spp: np.ndarray, cam: tuple, tile_envs: np.ndarray | None,
              need_data: Sequence[str], need_sums: Sequence[str]) -> int:
        """Decide this render's per-pixel sample ranges and hand them to the core. Returns the
        number of samples to schedule. `tile_spp`: (m,) samples of the pixels rendered fresh, per
        tile; `cam` = (c2w, K, near_far) arrays of the m tiles; `tile_envs` the tiles' env ids
        under per-env isolation, else None."""
        m, dev = self.m, self.device
        n_st = int(cfg.static_spp)
        if n_st > CTRL_MAX_COUNT // 2 or int(np.max(tile_spp)) > CTRL_MAX_COUNT:
            raise ValueError(f"samples per pixel and render are limited to {CTRL_MAX_COUNT}")
        tile_spp = np.asarray(tile_spp, dtype=np.int64)
        key = tile_spp.tobytes()
        if key != self._ndyn_key:
            per_tile = torch.ones(self.grid[0] * self.grid[1], dtype=torch.int32, device=dev)
            per_tile[:m] = torch.as_tensor(tile_spp, dtype=torch.int32, device=dev)
            self._ndyn_key, self._ndyn = key, per_tile[self.tile_of_px]
        n_dyn = self._ndyn
        self._cap = float(max(cfg.max_samples, int(tile_spp.max()) + n_st))

        # Objects that moved since the previous render are moving (kernel: low flag byte); those
        # that moved within the motion window but not since are paused (tracked: high byte).
        first = self.last_gen is None
        since = core.generation - 1 if first else self.gens[0]
        since_now = core.generation - 1 if first else self.last_gen
        ids, _ = core.moved_objects(since)
        ids = np.asarray(ids, dtype=np.int64)
        ids_now, envs_now = core.moved_objects(since_now)
        ids_now, envs_now = np.asarray(ids_now, dtype=np.int64), np.asarray(envs_now, dtype=np.int64)
        restart_envs: set[int] = set()

        reset_t = np.zeros(m, dtype=bool)
        self.onsets = np.zeros(0, dtype=np.int64)
        missing = any(p not in self.sums for p in need_sums)
        if (self.last_gen is None or self.reset_all or missing or core.scene_change_generation > self.last_gen
                or self.cam is None or any(a.shape != b.shape for a, b in zip(cam, self.cam))):
            reset_t[:] = True
        else:
            # Onset: moving now, untracked at the previous render, so its old footprint is unknown.
            # Restart: tracked but paused then; its old footprint is the previous high byte.
            is_onset = ~np.isin(ids_now, self.window_prev)
            self.onsets, onset = ids_now[is_onset], envs_now[is_onset]
            is_restart = ~is_onset & ~np.isin(ids_now, self.moving_prev)
            restart_envs = set(envs_now[is_restart].tolist())
            reset = set(onset.tolist()) | set(core.visibility_change_envs(self.last_gen)) | self.reset_envs
            if reset:
                if tile_envs is None or -1 in reset:
                    reset_t[:] = True
                else:
                    reset_t |= np.isin(tile_envs, sorted(reset)) | (tile_envs < 0)
            for a, b in zip(cam, self.cam):
                d = np.abs(np.asarray(a, dtype=np.float64) - b).reshape(m, -1).max(axis=1)
                reset_t |= d > cfg.camera_epsilon
            if tile_envs is not None and self.tile_envs is not None:
                reset_t |= tile_envs != self.tile_envs
        self.reset_all, self.reset_envs = False, set()
        self.window_prev, self.moving_prev = np.unique(ids), np.unique(ids_now)
        self.cam = tuple(np.array(a, dtype=np.float64, copy=True) for a in cam)
        self.tile_envs = None if tile_envs is None else np.array(tile_envs, copy=True)

        if reset_t.all():
            self._reset_px = torch.ones(self.shape, dtype=torch.bool, device=dev)
        elif reset_t.any():
            rt = torch.ones(self.grid[0] * self.grid[1], dtype=torch.bool, device=dev)
            rt[:m] = torch.as_tensor(reset_t, device=dev)
            self._reset_px = rt[self.tile_of_px]
        else:
            self._reset_px = None
        prev = (self.flags_prev & cfg.touch_mask) != 0
        self._restart_px = None
        if restart_envs:
            rs = np.ones(m, dtype=bool) if (tile_envs is None or -1 in restart_envs) else (
                np.isin(tile_envs, sorted(restart_envs)) | (tile_envs < 0))
            rst = torch.zeros(self.grid[0] * self.grid[1], dtype=torch.bool, device=dev)
            rst[:m] = torch.as_tensor(rs, device=dev)
            self._restart_px = rst[self.tile_of_px] & (((self.flags_prev >> 8) & cfg.touch_mask) != 0)
            prev = prev | self._restart_px
        dyn = _dilate(prev, cfg.predict_dilate_px, self.grid) | (self.cnt < n_dyn)
        if self._reset_px is not None:
            dyn |= self._reset_px
        if any(p not in self.data for p in need_data):
            dyn = torch.ones_like(dyn)  # first-sample passes need a center sample everywhere once
        count = torch.where(dyn, n_dyn, n_st) * self.used_px  # unused tiles: no samples
        if self.static_index + n_st > STATIC_WRAP:
            self.static_index = 0
        static_ctrl = ((1 + self.static_index) << 16) | CTRL_STATIC_SEED
        self.static_index += n_st
        torch.bitwise_or(torch.where(dyn, 0, static_ctrl), count, out=self.ctrl)
        self.ctrl.masked_fill_(~self.used_px, 0)
        self._count = count.float()
        self.flags.zero_()
        core.set_pixel_state(self.ctrl.data_ptr(), self.flags.data_ptr(), int(since), int(since_now),
                             float(cfg.sharp_pdf), self.static_seed)
        self._stat_pending = {"dyn": dyn, "count": self._count, "tiles_reset": int(reset_t.sum()),
                              "onsets": len(self.onsets), "restart_envs": len(restart_envs)}
        return max(int(tile_spp.max()), n_st)

    # ------------------------------------------------------------------ after the render

    def end(self, core, cfg: TemporalAccumulation, film: dict[str, torch.Tensor], scheduled: int) -> None:
        """Blend this render's passes (as read: sums / `scheduled`) into the history and replace
        them in `film` by the accumulated averages and carried-over data passes."""
        mask = cfg.touch_mask
        touched = (self.flags & mask) != 0
        prev = (self.flags_prev & mask) != 0
        if self._restart_px is not None:
            prev |= self._restart_px
        reset = _dilate(touched | prev, cfg.reset_dilate_px, self.grid)
        if self._reset_px is not None:
            reset |= self._reset_px
        n = self._count
        if cfg.fade_mask:
            fade = ((self.flags | self.flags_prev) & cfg.fade_mask) != 0
            cap = torch.where(fade, float(max(cfg.fade_samples, 1)), self._cap)
        else:
            cap = self._cap
        keep = ((cap - n) / self.cnt.clamp(min=1e-6)).clamp_(0.0, 1.0)
        keep.masked_fill_(reset | (self.cnt <= 0), 0.0)
        for p in [p for p in self.sums if p not in film] + [p for p in self.data if p not in film]:
            self.sums.pop(p, None)  # not rendered this time: its history would go stale
            self.data.pop(p, None)
        for p in SUM_PASSES:
            if p not in film:
                continue
            s = film[p] * float(scheduled)
            self.sums[p] = s if p not in self.sums else torch.addcmul(s, self.sums[p], keep[..., None])
        self.cnt = torch.addcmul(n, self.cnt, keep)
        inv = self.cnt.clamp(min=1e-6).reciprocal_().masked_fill_(self.cnt <= 0, 0.0)[..., None]
        for p in SUM_PASSES:
            if p in film:
                film[p] = self.sums[p] * inv

        # First-sample passes depend on the camera ray only: refresh them where it was the pixel
        # center, or where the camera ray saw something move (then even a jittered sample is
        # better than a stale one; the next frame takes a center sample there).
        cam_bits = TOUCH_BITS["camera"]
        moved_view = ((self.flags | self.flags_prev) & cam_bits) != 0
        fresh = ((self.ctrl >> 16) == 0) | _dilate(moved_view, cfg.reset_dilate_px, self.grid)
        if self._reset_px is not None:
            fresh |= self._reset_px
        for p in DATA_PASSES:
            if p not in film:
                continue
            if p in self.data:
                self.data[p] = torch.where(fresh[..., None], film[p], self.data[p])
            else:
                self.data[p] = film[p].clone()
            film[p] = self.data[p]

        self.flags, self.flags_prev = self.flags_prev, self.flags
        self.last_gen = core.generation
        self.gens = (self.gens + [self.last_gen])[-cfg.motion_window:]
        # Kept for compute_stats(): this render's flags (swapped above) stay intact until the
        # second render from now zeroes them, and the stats source is replaced at the next end().
        self._stat_src = dict(self._stat_pending, reset=reset, flags=self.flags_prev, cnt=self.cnt)
        self._stats = None

    def compute_stats(self) -> dict:
        """Statistics of the last render (computed on demand: one device-to-host copy)."""
        if self._stats is not None or self._stat_src is None:
            return self._stats or {}
        src, m = self._stat_src, self.m
        ty, tx, th, tw = self.grid
        rows = [src["dyn"], src["count"], src["reset"], src["cnt"]]
        rows += [(src["flags"] & bit) != 0 for bit in TOUCH_BITS.values()]
        per_tile = torch.stack([r.float().view(ty, th, tx, tw).mean((1, 3)).flatten()[:m] for r in rows]).cpu().numpy()
        st = {"dynamic_frac": float(per_tile[0].mean()), "avg_spp": float(per_tile[1].mean()),
              "reset_frac": float(per_tile[2].mean()), "mean_history": float(per_tile[3].mean()),
              "tiles_reset": src["tiles_reset"], "onsets": src["onsets"], "restart_envs": src["restart_envs"],
              "tile_spp": per_tile[1], "tile_reset": per_tile[2]}
        for i, kind in enumerate(TOUCH_BITS):
            st[f"tile_touch_{kind}"] = per_tile[4 + i]
        self._stats = st
        return st
