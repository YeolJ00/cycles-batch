"""Summarise logs of `quality_matched.py --mode speed` runs: step times, and where a Cycles frame goes.

    python benchmarks/engine_log_summary.py <log or folder> [...]

Every run prints one `[timing]` line per setting (median step time). With `CYCLES_BATCH_LOG_LEVEL=info`
the core also prints, per render,

    batch: update_scene_ms <ms>                      Cycles' scene update (transforms, BVH, uploads)
    batch: render_samples ... mean_busy <paths> time_ms <ms>     one wavefront launch

and with `CYCLES_DEBUG_PER_KERNEL_PERFORMANCE=1` in addition

    batch: kernels <kernel>:<ms>ms/<launches>/<work items> ...

That mode synchronises after every kernel launch: read its shares, not its step times. The medians
below are over the last renders before each `[timing]` line (the timed steps).
"""

import collections
import glob
import os
import re
import statistics
import sys

TIMING = re.compile(r"\[timing\] renderer=(\w+).*?envs=(\d+).*?(?:\[(s\w+)\] )?\| step total ([0-9.]+) ms "
                    r"\(physics ([0-9.]+), scene\.update ([0-9.]+)\).*?GPU memory used ([0-9.]+) GiB")
SAMPLES = re.compile(r"batch: render_samples start (\d+) num (\d+) iterations (\d+) init_launches (\d+) "
                     r"max_paths (\d+) mean_busy ([0-9.e+]+) time_ms ([0-9.]+)")
KERNEL = re.compile(r" (\w+):([0-9.]+)ms/(\d+)/(\d+)")


def median(values):
    return statistics.median(values) if values else float("nan")


def summarise(path: str, last: int = 12) -> None:
    text = open(path, errors="replace").read()
    name = os.path.basename(path)
    prev = 0
    for m in TIMING.finditer(text):
        section, prev = text[prev:m.start()], m.end()
        renderer, envs, key, step, physics, update, mem = m.groups()
        line = (f"{name:>22} {envs:>5} envs {key or renderer:>12}: step {float(step):7.1f} ms "
                f"(physics {float(physics):5.1f}, cameras {float(update):7.1f}), {mem} GiB")
        scene = [float(x) for x in re.findall(r"batch: update_scene_ms ([0-9.]+)", section) if float(x) > 0.5]
        renders = SAMPLES.findall(section)
        if renders:
            # Cycles' own schedule renders sample 0 on its own first (start 0), then the rest.
            first = [float(r[6]) for r in renders if r[0] == "0"][-last:]
            rest = [float(r[6]) for r in renders if r[0] != "0"][-last:]
            busy = [float(r[5]) / float(r[4]) for r in renders][-2 * last:]
            line += f" | scene update {median(scene[-last:]):6.1f}, path tracing {median(first):7.1f}"
            if rest:
                line += f" + {median(rest):7.1f}"
            line += f" ms, wavefront {100 * median(busy):.0f}% busy"
        print(line)
        kernels = re.findall(r"batch: kernels(.*)", section)[-last:]
        if kernels:
            total = collections.defaultdict(lambda: [0.0, 0, 0.0])
            for report in kernels:
                for kernel, ms, launches, work in KERNEL.findall(report):
                    entry = total[kernel]
                    entry[0] += float(ms)
                    entry[1] += int(launches)
                    entry[2] += float(work)
            all_ms = sum(e[0] for e in total.values())
            for kernel, (ms, launches, work) in sorted(total.items(), key=lambda kv: -kv[1][0]):
                if ms < 0.005 * all_ms:
                    continue
                print(f"{'':>30}{100 * ms / all_ms:5.1f}%  {ms / len(kernels):8.2f} ms per render, "
                      f"{launches / len(kernels):5.1f} launches, {1e6 * ms / max(work, 1):5.2f} ns per item  "
                      f"{kernel.replace('integrator_', '')}")


def main() -> None:
    paths = []
    for arg in sys.argv[1:]:
        paths += sorted(glob.glob(os.path.join(arg, "*.log"))) if os.path.isdir(arg) else [arg]
    if not paths:
        sys.exit(__doc__)

    def order(path):
        m = re.search(r"_(\d+)(?:_\w+)?\.log$", path)
        return (int(m.group(1)) if m else 0, path)

    for path in sorted(paths, key=order):
        summarise(path)


if __name__ == "__main__":
    main()
