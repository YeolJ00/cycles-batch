"""Throughput vs number of environments for the tiled renderer, and the per-env loop baseline.

    python benchmarks/bench_scaling.py --res 128 --spp 8 --envs 1 4 16 64 256 1024
Prints one JSON line per configuration.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from demo_grid import build, randomize  # noqa: E402


def timed(fn, sync=True):
    t = time.perf_counter()
    fn()
    if sync:
        torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3


def bench_tiled(n, res, spp, denoise, frames, device, isolate=True):
    r, objects, origins = build(n, res, spp, denoise, device)
    r.isolate_envs = isolate
    r.cameras = r.cameras[:1]  # one camera per env for the scaling curve
    r._c2w, r._K = r._c2w[:, :1], r._K[:, :1]
    rng = np.random.default_rng(0)
    randomize(r, objects, origins, rng, device)
    r.render(("rgb",))  # warm-up: kernel load, BVH build, image upload
    pose_ms, frame_ms, render_ms = [], [], []
    for _ in range(frames):
        pose_ms.append(timed(lambda: randomize(r, objects, origins, rng, device)))
        frame_ms.append(timed(lambda: r.render(("rgb",))))
        render_ms.append(r.timings["render_ms"])
    static_ms = np.median([timed(lambda: r.render(("rgb",))) for _ in range(max(2, frames // 2))])
    f = np.median(frame_ms) + np.median(pose_ms)
    return {
        "mode": "tiled", "envs": n, "res": res, "spp": spp, "denoise": denoise, "isolate": r.isolate_envs,
        "pose_update_ms": round(float(np.median(pose_ms)), 2),
        "frame_ms": round(float(np.median(frame_ms)), 2),
        "cycles_render_ms": round(float(np.median(render_ms)), 2),
        "static_frame_ms": round(float(static_ms), 2),
        "env_frames_per_s": round(n * 1e3 / f, 1),
        "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }


def bench_loop(n, res, spp, frames, device):
    """Baseline: same scene, one camera, render each env separately (one launch per env)."""
    r, objects, origins = build(n, res, spp, False, device)
    r.cameras = r.cameras[:1]
    full_c2w = r._c2w[:, :1].copy()
    r.num_envs = 1
    r._K = r._K[:1, :1]
    rng = np.random.default_rng(0)
    r._c2w = full_c2w[:1]
    r.render(("rgb",))
    ts = []
    for _ in range(frames):
        t = time.perf_counter()
        randomize(r, objects, origins, rng, device)
        for i in range(n):
            r._c2w = full_c2w[i:i + 1]
            r.render(("rgb",))
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    f = float(np.median(ts))
    return {"mode": "loop", "envs": n, "res": res, "spp": spp, "frame_ms": round(f, 2),
            "env_frames_per_s": round(n * 1e3 / f, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024])
    ap.add_argument("--loop-envs", type=int, nargs="*", default=[1, 4, 16, 64])
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--spp", type=int, default=8)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-isolate", action="store_true", help="every camera sees every env")
    a = ap.parse_args()
    print(json.dumps({"gpu": torch.cuda.get_device_name(a.device)}), flush=True)
    for n in a.loop_envs:
        print(json.dumps(bench_loop(n, a.res, a.spp, a.frames, a.device)), flush=True)
    for n in a.envs:
        torch.cuda.reset_peak_memory_stats()
        print(json.dumps(bench_tiled(n, a.res, a.spp, a.denoise, a.frames, a.device, not a.no_isolate)),
              flush=True)


if __name__ == "__main__":
    main()
