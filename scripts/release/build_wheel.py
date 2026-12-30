#!/usr/bin/env python3
"""Assemble a self-contained wheel from a finished build of this tree.

    <python> scripts/release/build_wheel.py --out <dir> [--platform manylinux_2_28_x86_64]
                                            [--licenses <file>] [--allow-build-paths]

Run it with the Python that scripts/build.sh built `_core` for, in the tree it built. The wheel
holds the package, that Python's `_core`, and under `cycles_batch/_cycles/` what `_core` needs
from the Cycles install directory: the CUDA kernels, the shared libraries that `_core` links
(under their sonames: a wheel has no symlinks), Open Image Denoise's CPU and CUDA modules, and
the license texts. `_preload.install_dir()` finds that directory, and the script sets the
RUNPATH of the wheel's `_core` to `$ORIGIN/_cycles/lib` alone (with patchelf), so nothing points
back at the build tree.

Cycles' log and assert messages hold the paths of its source files, so the directory the tree
was built in ends up in `_core`. The script refuses a build directory that is inside your home
directory or has your user name in it: build the tree at a neutral path (in a container, bind
it to `/work`), or pass `--allow-build-paths` for a wheel that stays on your machines.

The libraries are not renamed (no `auditwheel repair`): one `libtbb.so.12` has to serve the
whole process under Isaac Sim, and Open Image Denoise loads its device modules by name.

`--platform` only renames the wheel's platform tag. It is true only if the build ran on a
system whose glibc is that old (a manylinux_2_28 container); the script checks the glibc symbol
versions that `_core` and the bundled libraries ask for against it. `--licenses` adds a file
with the license texts of the bundled third-party libraries (scripts/release/
third_party_licenses.py writes it); without it the wheel is for testing, not for distribution.
"""
import argparse
import getpass
import glob
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(ROOT, "python", "cycles_batch")
OIDN_MODULES = ("cpu", "cuda")  # hip and sycl are for other vendors' GPUs

SETUP_PY = '''from setuptools import setup
from setuptools.dist import Distribution


class BinaryDistribution(Distribution):
    def has_ext_modules(self):  # the package holds a compiled module: a platform wheel
        return True


setup(distclass=BinaryDistribution)
'''


def run(*cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


def needed_from(lib_dir, path):
    """soname -> real file, for the libraries `path` links that live in lib_dir."""
    out = {}
    for line in run("ldd", path, env={**os.environ, "LD_LIBRARY_PATH": lib_dir}).splitlines():
        m = re.match(r"\s*(\S+) => (\S+)", line)
        if m and os.path.dirname(os.path.realpath(m.group(2))) == os.path.realpath(lib_dir):
            out[m.group(1)] = os.path.realpath(m.group(2))
    return out


def max_glibc(path):
    versions = re.findall(r"GLIBC_(\d+)\.(\d+)", run("objdump", "-T", path))
    return max(((int(a), int(b)) for a, b in versions), default=(0, 0))


def private_path(path):
    """True if `path` tells who built the wheel: inside the home directory, or the user name in it."""
    home = os.path.realpath(os.path.expanduser("~"))
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = ""
    return os.path.realpath(path).startswith(home + os.sep) or bool(user) and user in path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--platform", default=None, help="platform tag to give the wheel, e.g. manylinux_2_28_x86_64")
    ap.add_argument("--licenses", default=None, help="file with the license texts of the bundled third-party libraries")
    ap.add_argument("--allow-build-paths", action="store_true", help="accept a build directory that names you in the wheel's binaries")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "python"))
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    core = os.path.join(PKG, "_core" + ext)
    if not os.path.exists(core):
        sys.exit(f"{core} is missing: run scripts/build.sh with this Python first")
    namespace = {}
    exec(open(os.path.join(PKG, "_build_config.py")).read(), namespace)
    install = namespace["CYCLES_INSTALL_DIR"]
    lib_dir = os.path.join(install, "lib")
    patchelf = shutil.which("patchelf")
    if not patchelf:
        sys.exit("patchelf is missing (pip install patchelf): it takes the build tree out of _core's RUNPATH")

    stage = tempfile.mkdtemp(prefix="cycles_batch_wheel_")
    pkg = os.path.join(stage, "cycles_batch")
    shutil.copytree(PKG, pkg, ignore=shutil.ignore_patterns("__pycache__", "*.so", "_build_config.py", "_cycles"))
    staged_core = shutil.copy2(core, pkg)
    run(patchelf, "--set-rpath", "$ORIGIN/_cycles/lib", staged_core)
    if run(patchelf, "--print-rpath", staged_core).strip() != "$ORIGIN/_cycles/lib":
        sys.exit("patchelf did not set the RUNPATH of _core")
    out_lib = os.path.join(pkg, "_cycles", "lib")
    os.makedirs(out_lib)

    libs = needed_from(lib_dir, core)
    modules = []
    for name in OIDN_MODULES:
        found = [p for p in glob.glob(os.path.join(lib_dir, f"libOpenImageDenoise_device_{name}.so.*")) if not os.path.islink(p)]
        if len(found) != 1:
            sys.exit(f"expected one Open Image Denoise {name} module in {lib_dir}, found {found}")
        modules.append(found[0])
        libs.update(needed_from(lib_dir, found[0]))
    for soname, real in sorted(libs.items()):
        shutil.copy2(real, os.path.join(out_lib, soname))
    for path in modules:
        shutil.copy2(path, out_lib)
    kernels = sorted(glob.glob(os.path.join(lib_dir, "kernel_*.zst")))
    if not kernels:
        sys.exit(f"no CUDA kernels in {lib_dir}")
    for path in kernels:
        shutil.copy2(path, out_lib)
    shutil.copytree(os.path.join(install, "license"), os.path.join(pkg, "_cycles", "license"))
    if args.licenses:
        shutil.copy2(args.licenses, os.path.join(pkg, "_cycles", "license", "THIRD-PARTY-LICENSES.txt"))
        # nanobind is compiled into _core and is not one of Blender's libraries
        import importlib.metadata
        texts = [f for f in importlib.metadata.files("nanobind") or [] if os.path.basename(str(f)).upper().startswith("LICENSE")]
        if not texts:
            sys.exit("the installed nanobind has no license file to put into the wheel")
        shutil.copy2(texts[0].locate(), os.path.join(pkg, "_cycles", "license", "nanobind-LICENSE.txt"))

    # what the binaries tell about the build machine and ask of the user's
    binaries = [staged_core] + sorted(p for p in glob.glob(os.path.join(out_lib, "*")) if not p.endswith(".zst"))
    named = {}
    for place in (ROOT, sys.prefix, os.path.realpath(os.path.expanduser("~"))):
        count = sum(open(p, "rb").read().count(place.encode()) for p in binaries)
        if count:
            named[place] = count
    private = [place for place in named if private_path(place)]
    if private and not args.allow_build_paths:
        sys.exit(f"the wheel's binaries name {', '.join(private)} ({sum(named[p] for p in private)} strings), which tells who "
                 "built it: build the tree at a neutral path (in a container, bind it to /work), with a Python "
                 "environment at one too, or pass --allow-build-paths")
    glibc, glibc_of = max((max_glibc(p), os.path.basename(p)) for p in binaries)

    for name in ("README.md", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(os.path.join(ROOT, name), stage)
    project = open(os.path.join(ROOT, "pyproject.toml")).read()
    # the README becomes the wheel's description, which a package index shows away from the
    # repository: point its relative links and images at the repository (branch main)
    repo = re.search(r'(?m)^Repository = "https://github\.com/([^"/]+/[^"/]+?)/?"', project)
    if repo:
        readme = open(os.path.join(stage, "README.md"), encoding="utf-8").read()
        readme = re.sub(r'src="(?![a-z]+:)([^"]+)"', rf'src="https://raw.githubusercontent.com/{repo.group(1)}/main/\1"', readme)
        readme = re.sub(r"\]\((?![a-z]+:|#)([^)\s]+)\)", rf"](https://github.com/{repo.group(1)}/blob/main/\1)", readme)
        open(os.path.join(stage, "README.md"), "w", encoding="utf-8").write(readme)
    a = 'package-dir = {"" = "python"}\n'
    b = 'cycles_batch = ["*.so", "_build_config.py"]\n'
    if a not in project or b not in project:
        sys.exit("pyproject.toml no longer has the lines this script rewrites")
    c = 'packages = ["cycles_batch", "cycles_batch.isaaclab_renderer"]\n'
    d = 'license = "Apache-2.0"\n'
    e = 'license-files = ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"]\n'
    if c not in project or d not in project or e not in project:
        sys.exit("pyproject.toml no longer has the packages and license lines this script rewrites")
    if args.licenses:
        # the wheel holds other people's libraries: its metadata names their licenses and texts too
        line = [x for x in open(args.licenses, encoding="utf-8") if x.startswith("SPDX identifiers of the licenses below: ")]
        if len(line) != 1:
            sys.exit(f"{args.licenses} has no line of SPDX identifiers: write it with scripts/release/third_party_licenses.py")
        idents = ["Apache-2.0"] + [i for i in line[0].split(": ", 1)[1].split(" AND ") if i.strip() != "Apache-2.0"]
        project = project.replace(d, 'license = "' + " AND ".join(i.strip() for i in idents) + '"\n')
        project = project.replace(e, e[:-2] + ', "cycles_batch/_cycles/license/*"]\n')
    # setuptools takes every directory for a package: name the data directories as such
    project = project.replace(a, "").replace(b, 'cycles_batch = ["*.so"]\n"cycles_batch._cycles.lib" = ["*"]\n"cycles_batch._cycles.license" = ["*"]\n')
    project = project.replace(c, c[:-2] + ', "cycles_batch._cycles", "cycles_batch._cycles.lib", "cycles_batch._cycles.license"]\n')
    open(os.path.join(stage, "pyproject.toml"), "w").write(project)
    open(os.path.join(stage, "setup.py"), "w").write(SETUP_PY)

    os.makedirs(args.out, exist_ok=True)
    built = tempfile.mkdtemp(prefix="cycles_batch_dist_")
    pip = subprocess.run([sys.executable, "-m", "pip", "wheel", stage, "--no-deps", "--no-build-isolation", "-w", built, "-q"],
                         text=True, capture_output=True)
    if pip.returncode:
        sys.exit(pip.stdout[-3000:] + pip.stderr[-3000:])
    (wheel,) = glob.glob(os.path.join(built, "*.whl"))
    staged = {os.path.relpath(os.path.join(d, f), stage) for d, _, files in os.walk(pkg) for f in files}
    with zipfile.ZipFile(wheel) as z:
        missing = sorted(staged - set(z.namelist()))
    if missing:
        sys.exit(f"the wheel lacks {len(missing)} staged files, e.g. {missing[:5]}")
    if args.platform:
        m = re.match(r"manylinux_(\d+)_(\d+)_", args.platform)
        if m and glibc > (int(m.group(1)), int(m.group(2))):
            sys.exit(f"{glibc_of} needs glibc {glibc[0]}.{glibc[1]}: the wheel cannot be tagged {args.platform}. "
                     "Build in a container of that glibc.")
        name = run(sys.executable, "-m", "wheel", "tags", "--platform-tag", args.platform, "--remove", wheel).strip().splitlines()[-1]
        wheel = os.path.join(built, name)
    final = shutil.copy2(wheel, args.out)
    shutil.rmtree(stage)
    shutil.rmtree(built)
    print(f"{final}: {os.path.getsize(final) / 1e6:.1f} MB, {len(libs)} libraries, {len(modules)} denoiser modules, "
          f"{len(kernels)} kernels ({', '.join(os.path.basename(k).split('.')[0][7:] for k in kernels)}), needs glibc {glibc[0]}.{glibc[1]}, "
          f"paths of the build machine in the binaries: {', '.join(f'{p} ({n} strings)' for p, n in named.items()) or 'none'}"
          + ("" if args.licenses else "; NO third-party license texts: not for distribution"))


if __name__ == "__main__":
    main()
