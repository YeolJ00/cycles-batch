"""Stage-0 bring-up check for a new GPU (e.g. H200): kernels, render, OIDN, throughput.

    PYTHONPATH=python python scripts/gpu_check.py --device cuda:0

Prints a JSON report; exits non-zero if any check fails.
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bench-envs", type=int, nargs="+", default=[64, 256, 1024])
    a = ap.parse_args()
    report, ok = {}, True
    dev = torch.device(a.device)
    props = torch.cuda.get_device_properties(dev)
    sm = f"sm_{props.major}{props.minor}"
    report["gpu"] = {"name": props.name, "arch": sm, "sms": props.multi_processor_count,
                     "mem_gb": round(props.total_memory / 1e9, 1)}

    import cycles_batch as cb
    from cycles_batch._build_config import CYCLES_INSTALL_DIR

    cubins = sorted(f for f in os.listdir(os.path.join(CYCLES_INSTALL_DIR, "lib")) if f.startswith("kernel_sm_"))
    report["cubins"] = cubins
    if not any(c.startswith(f"kernel_{sm}.") for c in cubins):
        report["cubin_warning"] = f"no prebuilt {sm} kernel; rebuild with CUDA_ARCHS including {sm}"
        ok = False

    def step(name, fn):
        nonlocal ok
        t = time.perf_counter()
        try:
            res = fn()
            report[name] = {"ok": True, "s": round(time.perf_counter() - t, 3), **(res or {})}
        except Exception as e:  # noqa: BLE001
            ok = False
            report[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}

    from demo_grid import build, randomize

    def render():
        r, objs, origins = build(4, 64, 8, False, a.device)
        randomize(r, objs, origins, np.random.default_rng(0), a.device)
        out = r.render(("rgb",))
        mean = float(out["rgb"].float().mean())
        assert mean > 5, f"image is black (mean {mean})"
        return {"device": r.core.device_description, "mean_rgb": round(mean, 1)}

    def denoise():
        r, objs, origins = build(4, 64, 4, True, a.device)
        randomize(r, objs, origins, np.random.default_rng(0), a.device)
        out = r.render(("rgb",))
        assert float(out["rgb"].float().mean()) > 5
        return {"denoise_ms": round(r.timings["denoise_ms"], 2)}

    step("cuda_render", render)
    step("oidn_gpu_denoise", denoise)

    from bench_scaling import bench_tiled

    report["throughput"] = []
    for n in a.bench_envs:
        for res, spp in ((128, 8), (256, 16)):
            try:
                report["throughput"].append(bench_tiled(n, res, spp, False, 4, a.device))
            except Exception as e:  # noqa: BLE001
                report["throughput"].append({"envs": n, "res": res, "spp": spp, "error": str(e)})
    print(json.dumps(report, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
