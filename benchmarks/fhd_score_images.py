"""Scores the frames of benchmarks/fhd_showcase.py --mode images --ref_spp <n> against each
renderer's own converged image of the same pose, as benchmarks/quality_matched_report.py does for
the 128 px benchmark: PSNR of the 8-bit image, over the whole frame and over the pixels that moved
in the last 8 frames.

    python score_images.py <out dir> [--refs <out dir of another run of the same poses>] [--views a,b] [--json scores.json]

Cycles frames are scored against the mean of two renders at the reference spp without OIDN, RTX
frames against the mean of RTX's last 8 held frames. What the run's own refs_f<frame>.npz lacks
comes from --refs: the masks for an RTX-only run (it has no depth), references and masks for a
run made without --ref_spp.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--refs", default="")
parser.add_argument("--views", default="", help="only these views (a run whose other cameras differ from the references')")
parser.add_argument("--json", default="")
args = parser.parse_args()


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        if not mask.any():
            return float("nan")
        d = d[mask]
    return float(10 * np.log10(255.0 ** 2 / d.mean()))


scores = {}
for path in sorted(glob.glob(os.path.join(args.refs or args.out, "refs_f*.npz"))):
    frame = re.search(r"refs_(f\d+)\.npz", path).group(1)
    refs = dict(np.load(path))
    own = os.path.join(args.out, os.path.basename(path))
    if args.refs and os.path.exists(own):
        refs.update(np.load(own))
    masks = refs
    for png in sorted(glob.glob(os.path.join(args.out, f"*_{frame}_*.png"))):
        name = os.path.basename(png)[:-4]
        if name.endswith("_sheet"):
            continue
        view, tag = name.split(f"_{frame}_")
        if args.views and view not in args.views.split(","):
            continue
        ref = refs.get(f"{view}_{'rtx' if tag.startswith('rtx') else 'cycles'}_ref")
        if ref is None:
            continue
        img = np.asarray(Image.open(png).convert("RGB"))
        mask = masks.get(f"{view}_moving")
        entry = {"whole": psnr(img, ref[0].astype(np.float32))}
        if mask is not None:
            entry["moving"] = psnr(img, ref[0].astype(np.float32), mask[0])
            entry["moving_share"] = float(mask[0].mean())
        scores.setdefault(view, {}).setdefault(tag, {})[frame] = entry

print(f"{args.out}: PSNR in dB against the renderer's own converged image, whole frame / moving pixels")
for view, tags in scores.items():
    frames = sorted({f for t in tags.values() for f in t})
    print(f"\n{view}" + "".join(f"{f:>22}" for f in frames) + f"{'mean':>22}")
    for tag, by_frame in tags.items():
        cells = []
        for f in frames:
            e = by_frame.get(f)
            cells.append(f"{e['whole']:6.2f} / {e.get('moving', float('nan')):6.2f}" if e else "")
        whole = np.mean([e["whole"] for e in by_frame.values()])
        moving = np.nanmean([e.get("moving", float("nan")) for e in by_frame.values()])
        by_frame["mean"] = {"whole": float(whole), "moving": float(moving)}
        print(f"  {tag:<14}" + "".join(f"{c:>22}" for c in cells) + f"{whole:13.2f} / {moving:6.2f}")
    share = [e["moving_share"] for t in tags.values() for k, e in t.items() if k != "mean" and "moving_share" in e]
    if share:
        print(f"  moving pixels: {100 * min(share):.1f}-{100 * max(share):.1f}% of the frame")
if args.json:
    with open(args.json, "w") as fh:
        json.dump(scores, fh, indent=1)
