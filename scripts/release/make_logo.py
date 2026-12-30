#!/usr/bin/env python3
"""Draw the logo, docs/logo.svg: the word "cycles" three times, stacked.

    python scripts/release/make_logo.py <Red Hat Display variable font .ttf> [output .svg]

The letters go into the SVG as outlines, so the image needs no font where it is shown. The font
is Red Hat Display (Copyright 2024 The Red Hat Project Authors, SIL Open Font License 1.1) at
weight 900: `ofl/redhatdisplay/RedHatDisplay[wght].ttf` in https://github.com/google/fonts.

The three lines are packed closer than lines of text: only the "y" goes below the baseline and
only the "l" rises above the other letters, in different columns, so the tail of one line and
the stem of the next share a band. The colors keep a contrast of 3:1 or more on a white page
and on GitHub's dark one (printed at the end). Needs fontTools.
"""
import os
import sys

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

WORD = "cycles"
COLORS = ("#F36810", "#E5407F", "#4F6BE8")   # top to bottom
WEIGHT = 900
SIZE = 100.0          # font size in SVG units
TRACKING = -0.02      # em between letters
CLEARANCE = 0.085     # em between the tail of a line and the letters of the next
PAD = 6.0             # empty border, SVG units


def draw(font, pen_class, x0, baseline):
    """Run the word through a pen with its origin at (x0, baseline), y pointing down."""
    upm = font["head"].unitsPerEm
    s = SIZE / upm
    cmap, glyphs, hmtx = font.getBestCmap(), font.getGlyphSet(), font["hmtx"]
    pen = pen_class(glyphs)
    x = 0.0
    for i, ch in enumerate(WORD):
        name = cmap[ord(ch)]
        glyphs[name].draw(TransformPen(pen, (s, 0, 0, -s, x0 + x * s, baseline)))
        x += hmtx[name][0] + (TRACKING * upm if i < len(WORD) - 1 else 0)
    return pen


def glyph_box(font, ch):
    upm = font["head"].unitsPerEm
    pen = BoundsPen(font.getGlyphSet())
    font.getGlyphSet()[font.getBestCmap()[ord(ch)]].draw(pen)
    return [v * SIZE / upm for v in pen.bounds]


def luminance(color):
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    out = sys.argv[2] if len(sys.argv) == 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "logo.svg")
    font = instantiateVariableFont(TTFont(sys.argv[1]), {"wght": WEIGHT})
    xmin, top, xmax, bottom = draw(font, BoundsPen, 0.0, 0.0).bounds          # ink box, baseline at 0
    x_height = glyph_box(font, "x")[3]
    rise = -top - x_height                                                   # the "l" above the other letters
    tail = bottom                                                            # the "y" below the baseline
    pitch = x_height + max(rise, tail) + CLEARANCE * SIZE
    width = xmax - xmin + 2 * PAD
    height = -top + 2 * pitch + bottom + 2 * PAD
    paths = []
    for i, color in enumerate(COLORS):
        pen = draw(font, lambda glyphs: SVGPathPen(glyphs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip(".")), PAD - xmin, PAD - top + i * pitch)
        paths.append(f'  <path fill="{color}" d="{pen.getCommands()}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.1f} {height:.1f}" width="{width:.0f}" height="{height:.0f}" role="img" '
           'aria-label="cycles-batch">\n  <title>cycles-batch</title>\n'
           "  <!-- Letter outlines from Red Hat Display, Copyright 2024 The Red Hat Project Authors, SIL Open Font License 1.1. "
           "Drawn by scripts/release/make_logo.py. -->\n" + "\n".join(paths) + "\n</svg>\n")
    open(out, "w", encoding="utf-8").write(svg)
    print(f"{os.path.normpath(out)}: {width:.0f} x {height:.0f}, {len(svg) / 1000:.1f} kB, line pitch {pitch / SIZE:.3f} em")
    for color in COLORS:
        print(f"  {color}: contrast {contrast(color, '#FFFFFF'):.2f} on white, {contrast(color, '#0D1117'):.2f} on GitHub's dark page")


if __name__ == "__main__":
    main()
