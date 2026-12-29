#!/usr/bin/env python3
"""Write the license texts of the third-party libraries that a wheel bundles.

    python scripts/release/third_party_licenses.py <blender license.md> <output file>
        [--deps third_party/cycles/lib/linux_x64/deps.md] [--append <notice file> ...]

The libraries are Blender's precompiled ones (third_party/cycles/lib, fetched by the Cycles
build). Blender publishes one document for them, `release/license/license.md` in
https://projects.blender.org/blender/blender, with a section per license: a table of libraries
(name, version, copyright) and the license text. This script keeps the rows of the libraries
named in BUNDLED and the text of every license that still has a row. It fails if a library has
no row, so the list cannot go stale silently.

`--deps` names the version list that comes with the libraries: the script then fails if the
license document describes another version of a bundled library than the one that was
downloaded. `--append` adds notice files word for word; use it for the third-party-programs
files of Open Image Denoise (third-party-programs.txt and third-party-programs-oneTBB.txt at
the tag of the bundled version in https://github.com/RenderKit/oidn), which cover what is
compiled into its modules.

BUNDLED is the closure of what `_core` links: see THIRD_PARTY_NOTICES.md. nanobind, which is
compiled into `_core`, is not in Blender's set: build_wheel.py copies its license itself.
"""
import argparse
import os
import re
import sys

BUNDLED = [
    # linked by _core
    "OpenImageDenoise", "oneTBB", "OpenImageIO", "OpenColorIO", "Openexr", "Imath", "OpenSubdiv", "OpenJPH", "Zstd",
    "Cuda Wrangler",
    # compiled into OpenImageIO
    "libjpeg-turbo", "libpng", "LibTIFF", "Webp", "OpenJPEG", "Pugixml", "Fmt", "Robinmap", "Zlib", "Libheif", "Aom",
    # compiled into OpenColorIO and OpenEXR
    "Expat", "minizip-ng", "Pystring", "Yamlcpp", "Deflate",
]

HEAD = """Third-party software in this wheel
==================================

cycles_batch/_cycles/lib holds shared libraries built by the Blender project (its precompiled
library set for Linux x86-64) and CUDA kernels compiled from Cycles. This file lists those
libraries, and the libraries compiled into them, with their copyright lines and license texts.
It is derived from the license document that Blender publishes for the same builds
(release/license/license.md in https://projects.blender.org/blender/blender).

cycles-batch itself and its patch to Cycles are under the Apache License 2.0 (see the LICENSE
and NOTICE files of the distribution). Cycles' own license texts are next to this file, and so
is the license of nanobind, which is compiled into the native module. The notice files of Open
Image Denoise for the software compiled into its modules are at the end of this file.

Note on libheif: it is licensed under the GNU Lesser General Public License v3.0 or later and
is compiled into libOpenImageIO. That library is a separate shared object in
cycles_batch/_cycles/lib and can be replaced by another build of OpenImageIO 3.1.

"""
SPDX_LINE = "SPDX identifiers of the licenses below: "  # build_wheel.py reads this line


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def url_key(url):
    return re.sub(r"^https?://(www\.)?", "", url.strip().lower()).rstrip("/")


def downloaded_versions(path):
    """Versions in the libraries' deps.md, by homepage and by name."""
    by_url, by_name = {}, {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\| `([^`]+)` \| `([^`]*)` \| <([^>]*)> \|", line)
        if m:
            by_url[url_key(m.group(3))] = m.group(2)
            by_name[norm(m.group(1))] = m.group(2)
    return by_url, by_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("license_md")
    ap.add_argument("output")
    ap.add_argument("--deps", default=None)
    ap.add_argument("--append", action="append", default=[])
    args = ap.parse_args()
    text = open(args.license_md, encoding="utf-8").read()
    wanted = {norm(name): name for name in BUNDLED}
    by_url, by_name = downloaded_versions(args.deps) if args.deps else ({}, {})
    found = set()
    checked, differ = 0, []
    out = [HEAD]
    # sections start at "## "; the document's preamble (Blender's own license) is skipped
    spdx = []
    for part in re.split(r"(?m)^## ", text)[1:]:
        title, _, body = part.partition("\n")
        link = re.search(r"\]\((.*)\)\s*$", title.strip())
        title = re.sub(r"\]\(.*\)\s*$", "", title.strip()).lstrip("[")
        rows = []
        for line in body.splitlines():
            # "| [Name](homepage) | version | `copyright` |", a few rows have a bare name
            m = re.match(r"\| (?:\[([^\]]+)\]\(([^)]*)\)[^|]*|([^|\[]+?)\s*)\| ([^|]*)\| (.*)\|\s*$", line)
            if not m:
                continue
            name, homepage = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), "")
            key = norm(name)
            if key in wanted:
                found.add(key)
                have = by_url.get(url_key(homepage)) if homepage else None
                have = have if have is not None else by_name.get(key)
                if have is not None:
                    checked += 1
                    if have != m.group(4).strip():
                        differ.append(f"{name}: license document {m.group(4).strip()}, downloaded {have}")
                rows.append(f"  {name} {m.group(4).strip()}\n" + (f"    {homepage}\n" if homepage else "")
                            + f"    {m.group(5).strip().strip('`').strip()}")
        if not rows:
            continue
        m = re.search(r"<details>\s*<summary>.*?</summary>\s*(.*?)</details>", body, re.S)
        if not m:
            sys.exit(f"no license text in the section {title!r}")
        # the heading links to the license: an SPDX page gives its identifier, anything else a LicenseRef
        ident = re.sub(r"\.(html|txt)$", "", link.group(1).rstrip("/").rsplit("/", 1)[-1]) if link else ""
        if not re.fullmatch(r"[A-Za-z0-9.-]+", ident):
            sys.exit(f"no license identifier in the heading of the section {title!r}")
        spdx.append(ident if "spdx.org/licenses/" in link.group(1) else "LicenseRef-" + ident)
        out.append(f"{title}\n{'-' * len(title)}\n\n" + "\n\n".join(rows) + "\n\n" + m.group(1).strip("\n") + "\n\n\n")
    if any("Lesser General Public License v3" in block.split("\n", 1)[0] for block in out[1:]):
        # the LGPL v3 is a set of permissions added to the GPL v3 and asks for a copy of both
        m = re.search(r"<details>\s*<summary>GNU General Public License v3.0 or later</summary>\s*(.*?)</details>",
                      re.split(r"(?m)^## ", text)[0], re.S)
        if not m:
            sys.exit("the license document has no text of the GNU General Public License v3.0 for the LGPL to refer to")
        title = "GNU General Public License v3.0"
        out.append(f"{title}\n{'-' * len(title)}\n\n  No library in this wheel is under this license. The GNU Lesser General Public License v3.0\n"
                   "  above is written as additional permissions on top of it, so its text is given here.\n\n"
                   + m.group(1).strip("\n") + "\n\n\n")
    missing = sorted(wanted[k] for k in set(wanted) - found)
    if missing:
        sys.exit(f"no row in the license document for: {', '.join(missing)}")
    if differ:
        sys.exit("the license document is for other versions than the downloaded libraries:\n  " + "\n  ".join(differ))
    licenses = len(out) - 1  # with the GPL text, if the LGPL brought it in
    out[0] += SPDX_LINE + " AND ".join(spdx) + "\n\n\n"
    for path in args.append:
        title = f"Notices of a bundled library, word for word: {os.path.basename(path)}"
        out.append(f"{title}\n{'-' * len(title)}\n\n" + open(path, encoding="utf-8").read().strip("\n") + "\n\n\n")
    open(args.output, "w", encoding="utf-8").write("".join(out))
    print(f"{args.output}: {len(found)} libraries, {licenses} licenses, {len(args.append)} appended notice files"
          + (f", {checked} versions checked against {os.path.basename(args.deps)}" if args.deps else ""))


if __name__ == "__main__":
    main()
