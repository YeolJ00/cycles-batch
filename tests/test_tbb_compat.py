"""The native core must run on Isaac Sim's oneTBB 2021.13 as well as the bundled 2022 runtime,
so cycles_batch can be imported after Kit starts (Isaac Lab instantiates renderer backends lazily).
"""

import glob
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "third_party", "tbb2021", "ref", "libtbb.so.12.13")


def _symbols(path, defined):
    flag = "--defined-only" if defined else "--undefined-only"
    out = subprocess.run(["nm", "-D", flag, path], capture_output=True, text=True, check=True).stdout
    return {line.split()[-1].split("@")[0] for line in out.splitlines() if line.strip()}


@pytest.mark.skipif(not os.path.exists(REF), reason="reference oneTBB 2021.13 runtime not present")
def test_core_needs_only_onetbb_2021_13_symbols():
    available = _symbols(REF, defined=True)
    cores = glob.glob(os.path.join(ROOT, "python", "cycles_batch", "_core.cpython-*.so"))
    assert cores
    for core in cores:
        deps = subprocess.run(["ldd", core], capture_output=True, text=True, check=True).stdout
        libs = [core] + [line.split("=>")[1].split()[0] for line in deps.splitlines()
                         if "=>" in line and "cycles/install" in line]
        for lib in libs:
            assert "embree" not in lib and "openvdb" not in lib, f"{lib} is built against oneTBB 2022"
            missing = {s for s in _symbols(lib, defined=False) if s.startswith("_ZN3tbb")} - available
            assert not missing, f"{os.path.basename(lib)} needs TBB symbols missing from 2021.13: {sorted(missing)}"
