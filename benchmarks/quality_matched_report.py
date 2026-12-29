"""Score benchmarks/quality_matched.py captures: every renderer against its own converged image.

    python benchmarks/quality_matched_report.py --cycles <cycles quality dir> \\
        --rtx default=<rtx quality dir> [--rtx DLAA=<dir> ...] --out <dir>

Per camera (front, wrist) and region (full frame; "motion": pixels whose depth changed during the
8 frames before the capture, from the Cycles run), over all envs and capture frames:

- PSNR from the MSE against the reference, minus the reference's own expected noise (Cycles: the
  two reference seeds differ by 2x the variance of their mean, so it is mean((ref0 - ref1)^2) / 4;
  RTX: the variance across the last held frames / their count); MAE; SSIM on luma.
- Cycles: every swept setting (spp, with and without OIDN) against the mean of its two references.
- RTX: the moving frame against the held pose (mean of the tail frames), and the frames 1..32
  after jumping to the pose (how fast RTX recovers, e.g. after an env reset).
- Cross-renderer: RTX converged vs the Cycles reference (static color parity) and RTX moving vs the
  Cycles reference.
- Matching: the Cycles spp (interpolated on log2 spp) whose PSNR equals RTX's moving-frame PSNR.
- Other Cycles settings in the captures (temporal accumulation, per-camera spp: keys like s8da,
  s8daw2): scored the same way, with the per-frame spp they are worth on each view (on the
  sweep's curves) and, from meta_cycles.json, their samples per pixel and render time.

Writes report.json and side-by-side images (compare_<cam>.png) to --out and prints tables.
"""

import argparse
import glob
import json
import math
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter

parser = argparse.ArgumentParser()
parser.add_argument("--cycles", required=True)
parser.add_argument("--rtx", action="append", default=[], help="label=dir of an RTX quality run")
parser.add_argument("--out", required=True)
parser.add_argument("--sheet_capture", type=int, default=None, help="capture frame for the images (default: middle)")
args = parser.parse_args()
CAMS = ("front", "wrist")
REGIONS = ("full", "motion")


def luma(x):
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


def ssim(a, b):
    """Mean SSIM of luma images (..., H, W), 8-bit range, Gaussian window sigma 1.5."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    f = lambda x: gaussian_filter(x, sigma=(0,) * (x.ndim - 2) + (1.5, 1.5), truncate=3.5)  # noqa: E731
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.reshape(-1, *s.shape[-2:]).mean(axis=(-2, -1))  # per image


class Acc:
    """Error accumulator of one image set against its reference, per camera and region."""

    def __init__(self):
        self.d = {(c, r): {"se": 0.0, "ae": 0.0, "n": 0, "noise": 0.0} for c in range(2) for r in REGIONS}
        self.ssim = {c: [] for c in range(2)}

    def add(self, x, ref, mask, noise_px):
        """x, ref: (N, 2, H, W, 3) float; mask: (N, 2, H, W) bool; noise_px: (N, 2, H, W) expected
        squared reference noise per pixel (per channel)."""
        err = x - ref
        se, ae = (err ** 2).mean(-1), np.abs(err).mean(-1)
        for c in range(2):
            for r in REGIONS:
                m = np.ones_like(mask[:, c]) if r == "full" else mask[:, c]
                e = self.d[(c, r)]
                e["se"] += float(se[:, c][m].sum())
                e["ae"] += float(ae[:, c][m].sum())
                e["noise"] += float(noise_px[:, c][m].sum())
                e["n"] += int(m.sum())
            self.ssim[c].extend(ssim(luma(x[:, c]), luma(ref[:, c])).tolist())

    def result(self):
        out = {}
        for c in range(2):
            for r in REGIONS:
                e = self.d[(c, r)]
                if e["n"] == 0:
                    continue
                mse, noise = e["se"] / e["n"], e["noise"] / e["n"]
                mse_c = max(mse - noise, 1e-6)
                out[f"{CAMS[c]}/{r}"] = {"psnr": 10 * math.log10(255 ** 2 / mse_c), "psnr_raw": 10 * math.log10(255 ** 2 / mse),
                                         "mae": e["ae"] / e["n"], "mse": mse_c, "ref_noise_mse": noise, "pixels": e["n"]}
            out[f"{CAMS[c]}/full"]["ssim"] = float(np.mean(self.ssim[c]))
        return out


def equivalent_spp(sweep, ys, target):
    """spp (log2-interpolated) at which the curve ys over sweep reaches target, or a bound."""
    xs = [math.log2(s) for s in sweep]
    if target <= ys[0]:
        return f"<= {sweep[0]}"
    if target >= ys[-1]:
        return f">= {sweep[-1]}"
    i = next(i for i in range(len(ys) - 1) if ys[i] <= target <= ys[i + 1] or ys[i] >= target >= ys[i + 1])
    f = (target - ys[i]) / (ys[i + 1] - ys[i])
    return round(2 ** (xs[i] + f * (xs[i + 1] - xs[i])), 2)


def is_extra(k):
    return re.fullmatch(r"s\d+d?[a-z].*", k) is not None and re.fullmatch(r"s\d+d?", k) is None


def captures(d, prefix):
    return {int(re.search(r"_c(\d+)\.npz$", p).group(1)): p for p in sorted(glob.glob(os.path.join(d, f"{prefix}_c*.npz")))}


def main():
    os.makedirs(args.out, exist_ok=True)
    cyc = captures(args.cycles, "cycles")
    rtx_dirs = dict(s.split("=", 1) for s in args.rtx)
    rtx = {k: captures(v, "rtx") for k, v in rtx_dirs.items()}
    caps = sorted(set(cyc).intersection(*[set(v) for v in rtx.values()]) if rtx else cyc)
    if not caps:
        raise SystemExit("no common capture frames")
    sheet_cap = args.sheet_capture if args.sheet_capture in caps else caps[len(caps) // 2]
    accs, keep, depth_check = {}, {}, {}
    for c in caps:
        z = np.load(cyc[c])
        r0, r1 = z["ref0"].astype(np.float64), z["ref1"].astype(np.float64)
        ref = (r0 + r1) / 2
        noise = ((r0 - r1) ** 2).mean(-1) / 4
        mask = z["mask"]
        settings = [k for k in z.files if re.fullmatch(r"s\d+d?", k) or is_extra(k)]
        for k in settings:
            accs.setdefault(("cycles", k), Acc()).add(z[k].astype(np.float64), ref, mask, noise)
        if c == sheet_cap:
            keep["cycles"] = {k: z[k] for k in settings} | {"ref": ref, "mask": mask}
        accs.setdefault(("cycles", "ref0"), Acc()).add(r0, r1, mask, np.zeros_like(noise))  # ref vs ref: 2x its noise
        for label, files in rtx.items():
            y = np.load(files[c])
            tail = y["tail"].astype(np.float64)
            rref = tail.mean(0)
            rnoise = tail.var(0).mean(-1) / len(tail)
            accs.setdefault((label, "moving"), Acc()).add(y["t"].astype(np.float64), rref, mask, rnoise)
            for h in sorted(int(k[4:]) for k in y.files if k.startswith("hold")):
                accs.setdefault((label, f"hold{h}"), Acc()).add(y[f"hold{h}"].astype(np.float64), rref, mask, rnoise)
            accs.setdefault((label, "tail_frame"), Acc()).add(tail[-1], rref, mask, np.zeros_like(rnoise))
            accs.setdefault((label, "converged_vs_cycles"), Acc()).add(rref, ref, mask, noise + rnoise)
            accs.setdefault((label, "moving_vs_cycles"), Acc()).add(y["t"].astype(np.float64), ref, mask, noise)
            if "depth" in y.files:  # pose check: RTX depth vs Cycles depth (same poses)
                dc, dr = z["depth"].astype(np.float64), y["depth"].astype(np.float64)
                ok = (dc > 0) & np.isfinite(dr) & (dr > 0) & (dr < 1e3)
                for ci, cam in enumerate(CAMS):
                    for region, m in (("full", ok[:, ci]), ("motion", ok[:, ci] & mask[:, ci])):
                        dd = np.abs(dc[:, ci] - dr[:, ci])[m]
                        depth_check.setdefault(f"{label}/{cam}/{region}", []).append(dd)
            if c == sheet_cap:
                keep[label] = {"t": y["t"], "ref": rref}
    res = {f"{a}/{b}": acc.result() for (a, b), acc in accs.items()}

    # Cycles curves and the RTX match
    sweep = sorted({int(k[1:].rstrip("d")) for (a, k) in accs if a == "cycles" and re.fullmatch(r"s\d+d?", k)})
    extras = sorted({k for (a, k) in accs if a == "cycles" and is_extra(k)})
    report = {"captures": caps, "sweep": sweep, "results": res, "match": {}, "depth_check": {}, "extra": {}}
    meta_path = os.path.join(args.cycles, "meta_cycles.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for k in extras:
        e = {"equivalent_spp": {}, "stats": meta.get("acc_stats", {}).get(k, {}),
             "render_ms": meta.get("cycles_render_ms", {}).get(k)}
        for cam in CAMS:
            for region in REGIONS:
                key = f"{cam}/{region}"
                if key not in res[f"cycles/{k}"]:
                    continue
                target = res[f"cycles/{k}"][key]["psnr"]
                e["equivalent_spp"][key] = {
                    ("oidn" if dn else "plain"): equivalent_spp(sweep, [res[f"cycles/s{s}{'d' if dn else ''}"][key]["psnr"]
                                                                        for s in sweep], target)
                    for dn in (False, True)}
        report["extra"][k] = e
    for k, v in depth_check.items():
        dd = np.concatenate(v)
        report["depth_check"][k] = {"median_mm": float(np.median(dd) * 1e3), "within_1cm": float((dd < 0.01).mean()),
                                    "pixels": int(dd.size)}
        print(f"depth check {k}: median |RTX - Cycles| {np.median(dd) * 1e3:.2f} mm, {(dd < 0.01).mean():.1%} within 1 cm")
    for label in rtx:
        for cam in CAMS:
            for region in REGIONS:
                key = f"{cam}/{region}"
                target = res[f"{label}/moving"][key]["psnr"]
                m = {}
                for dn in (False, True):
                    xs = [math.log2(s) for s in sweep]
                    ys = [res[f"cycles/s{s}{'d' if dn else ''}"][key]["psnr"] for s in sweep]
                    if target <= ys[0]:
                        m["oidn" if dn else "plain"] = f"<= {sweep[0]}"
                    elif target >= ys[-1]:
                        m["oidn" if dn else "plain"] = f">= {sweep[-1]}"
                    else:
                        i = next(i for i in range(len(ys) - 1) if ys[i] <= target <= ys[i + 1] or ys[i] >= target >= ys[i + 1])
                        f = (target - ys[i]) / (ys[i + 1] - ys[i])
                        m["oidn" if dn else "plain"] = round(2 ** (xs[i] + f * (xs[i + 1] - xs[i])), 2)
                report["match"][f"{label}/{key}"] = {"rtx_psnr": target, "cycles_spp_equivalent": m}
            # the same on full-frame SSIM
            target = res[f"{label}/moving"][f"{cam}/full"]["ssim"]
            m = {}
            for dn in (False, True):
                ys = [res[f"cycles/s{s}{'d' if dn else ''}"][f"{cam}/full"]["ssim"] for s in sweep]
                xs = [math.log2(s) for s in sweep]
                if target <= ys[0] or target >= ys[-1]:
                    m["oidn" if dn else "plain"] = f"<= {sweep[0]}" if target <= ys[0] else f">= {sweep[-1]}"
                else:
                    i = next(i for i in range(len(ys) - 1) if ys[i] <= target <= ys[i + 1])
                    f = (target - ys[i]) / (ys[i + 1] - ys[i])
                    m["oidn" if dn else "plain"] = round(2 ** (xs[i] + f * (xs[i + 1] - xs[i])), 2)
            report["match"][f"{label}/{cam}/ssim"] = {"rtx_ssim": target, "cycles_spp_equivalent": m}
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)

    # tables
    def row(name, r):
        cells = []
        for cam in CAMS:
            for region in REGIONS:
                v = r.get(f"{cam}/{region}")
                cells.append(f"{v['psnr']:5.1f} / {v['mae']:4.2f}" if v else "-")
            cells.append(f"{r[f'{cam}/full']['ssim']:.3f}")
        return f"| {name} | " + " | ".join(cells) + " |"
    print(f"captures {caps}; images per cell: {res['cycles/s1']['front/full']['pixels'] // (128 * 128)} (front)")
    print("| PSNR dB / MAE (/255) vs own reference | front full | front motion | front SSIM | wrist full | wrist motion | wrist SSIM |")
    print("|---|---|---|---|---|---|---|")
    for s in sweep:
        for dn in (False, True):
            print(row(f"Cycles {s} spp" + (" + OIDN" if dn else ""), res[f"cycles/s{s}{'d' if dn else ''}"]))
    for k in extras:
        print(row(f"Cycles {k[1:]}", res[f"cycles/{k}"]))
    for label in rtx:
        print(row(f"RTX {label}, moving", res[f"{label}/moving"]))
        for h in (1, 2, 4, 8, 16, 32, 64):
            if f"{label}/hold{h}" in res:
                print(row(f"RTX {label}, {h} frames after a jump", res[f"{label}/hold{h}"]))
        print(row(f"RTX {label}, one converged frame", res[f"{label}/tail_frame"]))
    print(row("Cycles reference seed vs seed", res["cycles/ref0"]))
    for label in rtx:
        print(row(f"cross: RTX {label} converged vs Cycles ref", res[f"{label}/converged_vs_cycles"]))
        print(row(f"cross: RTX {label} moving vs Cycles ref", res[f"{label}/moving_vs_cycles"]))
    for k, v in report["match"].items():
        what = f"PSNR {v['rtx_psnr']:.1f} dB" if "rtx_psnr" in v else f"SSIM {v['rtx_ssim']:.3f}"
        print(f"match {k}: RTX {what} = Cycles {v['cycles_spp_equivalent']} spp")
    for k, e in report["extra"].items():
        eq = "; ".join(f"{view} = {v['oidn']} spp + OIDN" for view, v in e["equivalent_spp"].items())
        st = e["stats"]
        spp = ", ".join(f"{c} {st[f'{c}_spp']:.2f}" for c in CAMS if f"{c}_spp" in st)
        print(f"extra {k}: worth {eq} | samples per pixel traced: {spp or '-'} | render {e['render_ms'] or 0:.1f} ms")

    # side-by-side images of the sheet capture, envs 0-3, x3 nearest
    from PIL import Image

    def up(x):
        return np.repeat(np.repeat(np.clip(x, 0, 255).astype(np.uint8), 3, 0), 3, 1)

    def err(x, ref):
        e = np.clip(np.abs(x.astype(np.float64) - ref).mean(-1) * 4, 0, 255).astype(np.uint8)
        return np.stack([e] * 3, -1)
    cy = keep["cycles"]
    for ci, cam in enumerate(CAMS):
        cols = [("Cycles ref", cy["ref"][:, ci])]
        for label in rtx:
            cols += [(f"RTX {label} converged", keep[label]["ref"][:, ci]), (f"RTX {label} moving", keep[label]["t"][:, ci]),
                     (f"|RTX {label} moving - converged| x4", err(keep[label]["t"][:, ci], keep[label]["ref"][:, ci]))]
        for k in ("s1d", "s4d", "s16", "s16d"):
            if k in cy:
                cols += [(k, cy[k][:, ci]), (f"|{k} - ref| x4", err(cy[k][:, ci], cy["ref"][:, ci]))]
        n = min(4, cy["ref"].shape[0])
        grid = np.concatenate([np.concatenate([up(img[e]) for _, img in cols], 1) for e in range(n)], 0)
        Image.fromarray(grid).save(os.path.join(args.out, f"compare_{cam}.png"))
        with open(os.path.join(args.out, f"compare_{cam}.txt"), "w") as fh:
            fh.write(f"capture frame {sheet_cap}, envs 0-{n - 1} (rows); columns: " + "; ".join(c for c, _ in cols) + "\n")
    print(f"[report] wrote {args.out}")


if __name__ == "__main__":
    main()
