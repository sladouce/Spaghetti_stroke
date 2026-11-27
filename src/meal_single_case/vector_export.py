"""Save a figure as PNG plus an SVG that stays editable in PowerPoint.

Two matplotlib defaults make an exported SVG hard to edit downstream:

* ``svg.fonttype`` defaults to ``"path"``, which converts every label into
  outlines. The result looks identical but cannot be retyped or restyled.
  Writing ``"none"`` keeps labels as ``<text>`` elements.
* The text is then tagged with whichever font matplotlib resolved, which on a
  Linux build is DejaVu Sans. That font is absent on most Windows machines, so
  PowerPoint substitutes silently. Rewriting the family to Arial with generic
  fallbacks makes the substitution explicit and predictable. Arial is narrower
  than DejaVu Sans at the same size, so labels laid out against DejaVu metrics
  shrink slightly rather than overflowing.

Raster content stays raster: the plate photograph, the setup line drawing and
the ``imshow`` heatmaps are embedded as images inside the SVG. Everything drawn
by matplotlib itself - axes, ticks, frames, curves, arrows, text - is vector and
can be selected individually after PowerPoint's "Convert to Shape".
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

# Families matplotlib may resolve to on this machine; each is rewritten to a
# stack that PowerPoint on Windows and macOS can both honour.
_FONT_SUBSTITUTIONS = ("DejaVu Sans", "Ubuntu Sans")


def save_figure(fig, png_path: Path, *, dpi: int = 300, **savefig_kwargs) -> tuple[Path, Path]:
    """Write ``png_path`` and a sibling ``.svg``; return both paths.

    ``savefig_kwargs`` is forwarded to both writers so the two files share a
    bounding box. ``dpi`` applies to the PNG and to any raster content embedded
    in the SVG.
    """
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, **savefig_kwargs)

    svg_path = png_path.with_suffix(".svg")
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        fig.savefig(svg_path, dpi=dpi, format="svg", **savefig_kwargs)

    markup = svg_path.read_text(encoding="utf-8")
    # Matplotlib writes the family both bare and single-quoted depending on the
    # element, so match either form rather than substituting fixed strings.
    pattern = re.compile(
        r"font-family:\s*'?(?:%s)'?" % "|".join(re.escape(name) for name in _FONT_SUBSTITUTIONS)
    )
    markup = pattern.sub("font-family: Arial, Helvetica, sans-serif", markup)
    svg_path.write_text(markup, encoding="utf-8")
    return png_path, svg_path
