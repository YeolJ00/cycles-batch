"""Cycles as a native Isaac Lab 3.x camera renderer.

    from cycles_batch.isaaclab_renderer import CyclesRendererCfg

    CameraCfg(prim_path=..., data_types=["rgb", "depth"], width=128, height=128,
              spawn=sim_utils.PinholeCameraCfg(...), renderer_cfg=CyclesRendererCfg(spp=16, denoise=True))

Fixed cameras on mostly static scenes: ``CyclesRendererCfg(spp=8, denoise=True,
accumulation=CyclesAccumulationCfg())`` reuses earlier frames' samples where nothing changed.

Isaac Lab imports the renderer implementation (and with it pxr) lazily when the first camera is
created. `CyclesRendererCfg` needs Isaac Lab; `scene_builder` does not.
"""

__all__ = ["CyclesAccumulationCfg", "CyclesRendererCfg"]


def __getattr__(name):
    if name in __all__:
        from . import renderer_cfg

        return getattr(renderer_cfg, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
