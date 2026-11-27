"""Rearrange the tabletop of the setup drawing so that it matches the reference photograph.

assets/setup.png shows the participant from the opposite side of the table, with the objects
spread over the table. The reference photograph (assets/plate.png) shows the actual setting:
a tray holding the plate, the fork on the participant's left, the knife on the right, the
spoon beyond the plate, the grinder beyond the fork and the glass beyond the knife.

This script lifts the drawn objects off the table and puts them back in that arrangement, on a
tray. Positions are given in "plate units" in the plane of the table: x to the participant's
right and y away from the participant, both in multiples of the plate radius, with the origin
at the plate centre. Because the drawing faces the participant, the participant's right is on
the left of the drawing and "away from the participant" is towards the bottom.

The drawing remains a schematic. Two liberties are taken so that every object stays visible
from this viewpoint: the glass and the grinder are drawn smaller than the other objects, and
they stand slightly further from the participant than in the photograph.

Output: assets/setup_tray.png, at four times the resolution of assets/setup.png. Coordinates
quoted in scripts/build_figure1_setup.py refer to the original 605 x 403 grid.

Usage:
    python scripts/build_setup_drawing.py [--project-root DIR] [--output PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

WORK = 8                 # working scale relative to the original drawing
OUT = 4                  # scale of the saved drawing
INK = 45                 # grey level of drawn lines
LINE = 1.4               # line width in original pixels

# Geometry of the rearranged tabletop, in original pixels.
PLATE_CENTRE = (302.5, 260.0)            # below the midline of the glasses
PLATE_SEMI = (63.0, 38.5)                # outer edge of the plate
INNER_RING_RATIO = 36.87 / 60.05         # inner edge of the rim / outer edge, from plate.png
TABLE_WIDTH_AT = (204.0, 640.0, 1.524)   # row of the far edge, width there, widening per row

# Objects in the original drawing: (first row, last row, first column, last column).
SOURCE_BOXES = {
    "plate": (211, 288, 233, 359),
    "knife": (217, 283, 199, 221),
    "fork": (217, 277, 376, 397),
    "food": (219, 277, 250, 342),
    "grinder": (273, 332, 417, 445),
    "glass": (275, 332, 129, 169),
    "spoon": (297, 313, 254, 340),
}

# Placement: object -> (x, y of the anchor in plate units, anchor, scale, mirror, see-through).
# Listed from the participant's side to the viewer's side, which is the drawing order.
PLACEMENT = [
    ("knife", 1.25, 0.65, "bottom", 0.85, False, False),
    ("fork", -1.25, 0.72, "bottom", 0.85, False, False),
    ("spoon", -0.12, 1.16, "centre", 0.85, True, False),
    ("glass", 1.00, 1.28, "bottom", 0.72, False, True),
    ("grinder", -1.00, 1.28, "bottom", 0.72, False, False),
]
TRAY = {"half_width": 1.70, "near": -1.13, "far": 1.52, "corner": 11.0, "rim": 5.0}


def _width_ratio(row: float) -> float:
    """Width of the table at a row, relative to its width at the row of the plate centre."""
    far_row, far_width, slope = TABLE_WIDTH_AT
    width = lambda r: far_width + slope * (r - far_row)   # noqa: E731
    return width(row) / width(PLATE_CENTRE[1])


def to_drawing(x_plate: float, y_plate: float) -> tuple[float, float]:
    """Plate units -> original pixel coordinates (column, row)."""
    row = PLATE_CENTRE[1] + y_plate * PLATE_SEMI[1]
    column = PLATE_CENTRE[0] - x_plate * PLATE_SEMI[0] * _width_ratio(row)
    return column, row


def _rounded_polygon(corners: list[tuple[float, float]], radius: float, steps: int = 12):
    """Points along a polygon whose corners are rounded with quadratic curves."""
    points = []
    count = len(corners)
    for index in range(count):
        before = np.array(corners[index - 1], dtype=float)
        corner = np.array(corners[index], dtype=float)
        after = np.array(corners[(index + 1) % count], dtype=float)
        start = corner + (before - corner) / np.linalg.norm(before - corner) * radius
        end = corner + (after - corner) / np.linalg.norm(after - corner) * radius
        for t in np.linspace(0.0, 1.0, steps):
            points.append(tuple((1 - t) ** 2 * start + 2 * (1 - t) * t * corner + t ** 2 * end))
    return points


def _stroke(draw: ImageDraw.ImageDraw, points, width: float) -> None:
    scaled = [(x * WORK, y * WORK) for x, y in points]
    draw.line(scaled + scaled[:2], fill=INK, width=int(round(width * WORK)), joint="curve")


def _ellipse(draw: ImageDraw.ImageDraw, centre, semi, fill=None) -> None:
    angles = np.linspace(0.0, 2 * np.pi, 361)
    points = [(centre[0] + semi[0] * np.cos(a), centre[1] + semi[1] * np.sin(a)) for a in angles]
    if fill is not None:
        draw.polygon([(x * WORK, y * WORK) for x, y in points], fill=fill)
    _stroke(draw, points[:-1], LINE)


def _cut(grey: np.ndarray, labels: np.ndarray, box) -> tuple[Image.Image, Image.Image]:
    """Return an object's lines and its filled silhouette, both at the working scale."""
    row0, row1, col0, col1 = box
    pad = 2
    window = (slice(row0 - pad, row1 + pad), slice(col0 - pad, col1 + pad))
    inside = labels[window]
    ident = np.bincount(inside[inside > 0]).argmax()
    own = ndi.binary_dilation(inside == ident, iterations=2)
    lines = np.where(own, grey[window], 255.0)
    silhouette = ndi.binary_fill_holes(lines < 200)
    size = ((col1 - col0 + 2 * pad) * WORK, (row1 - row0 + 2 * pad) * WORK)
    lines_image = Image.fromarray(lines.astype(np.uint8)).resize(size, Image.LANCZOS)
    mask_image = Image.fromarray((silhouette * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
    return lines_image, mask_image


def _paste(canvas: Image.Image, lines: Image.Image, mask: Image.Image, centre, anchor: str,
           scale: float, mirror: bool, see_through: bool) -> None:
    size = (max(1, int(round(lines.width * scale))), max(1, int(round(lines.height * scale))))
    lines, mask = lines.resize(size, Image.LANCZOS), mask.resize(size, Image.LANCZOS)
    if mirror:
        lines, mask = lines.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
    left = int(round(centre[0] * WORK - size[0] / 2))
    top = int(round(centre[1] * WORK - (size[1] if anchor == "bottom" else size[1] / 2)))
    region = canvas.crop((left, top, left + size[0], top + size[1]))
    if not see_through:        # an opaque object hides what lies behind it
        region = Image.composite(Image.new("L", size, 255), region, mask)
    canvas.paste(Image.fromarray(np.minimum(np.asarray(region), np.asarray(lines))), (left, top))


def build(source: Path, destination: Path) -> Path:
    original = Image.open(source).convert("RGBA")
    white = Image.new("RGBA", original.size, (255, 255, 255, 255))
    grey = np.asarray(Image.alpha_composite(white, original).convert("L")).astype(float)
    labels, _ = ndi.label(grey < 200, structure=np.ones((3, 3)))

    cuts = {name: _cut(grey, labels, box) for name, box in SOURCE_BOXES.items()}
    cleared = grey.copy()
    for row0, row1, col0, col1 in SOURCE_BOXES.values():
        cleared[row0 - 2:row1 + 2, col0 - 2:col1 + 2] = 255.0
    size = (original.width * WORK, original.height * WORK)
    canvas = Image.fromarray(cleared.astype(np.uint8)).resize(size, Image.LANCZOS)
    draw = ImageDraw.Draw(canvas)

    # Tray: outer edge and raised rim.
    for inset in (0.0, TRAY["rim"]):
        near, far = TRAY["near"], TRAY["far"]
        half = TRAY["half_width"]
        corners = [to_drawing(half, near), to_drawing(-half, near), to_drawing(-half, far),
                   to_drawing(half, far)]
        centre = np.mean(corners, axis=0)
        shrunk = []
        for column, row in corners:
            shrunk.append((column + np.sign(centre[0] - column) * inset,
                           row + np.sign(centre[1] - row) * inset * 0.7))
        outline = _rounded_polygon(shrunk, TRAY["corner"] - inset * 0.6)
        if inset == 0.0:
            draw.polygon([(x * WORK, y * WORK) for x, y in outline], fill=255)
        _stroke(draw, outline, LINE if inset == 0.0 else LINE * 0.7)

    placed = {name: rest for name, *rest in PLACEMENT}
    for name in ("knife", "fork"):
        x_plate, y_plate, anchor, scale, mirror, see_through = placed[name]
        _paste(canvas, *cuts[name], to_drawing(x_plate, y_plate), anchor, scale, mirror, see_through)

    # Plate: outer edge, inner edge of the rim, and the food inside the rim.
    _ellipse(draw, PLATE_CENTRE, PLATE_SEMI, fill=255)
    inner = (PLATE_SEMI[0] * INNER_RING_RATIO, PLATE_SEMI[1] * INNER_RING_RATIO)
    _ellipse(draw, PLATE_CENTRE, inner)
    food_box = SOURCE_BOXES["food"]
    food_scale = 0.93 * 2 * inner[0] / (food_box[3] - food_box[2])
    _paste(canvas, *cuts["food"], PLATE_CENTRE, "centre", food_scale, False, True)

    for name in ("spoon", "glass", "grinder"):
        x_plate, y_plate, anchor, scale, mirror, see_through = placed[name]
        _paste(canvas, *cuts[name], to_drawing(x_plate, y_plate), anchor, scale, mirror, see_through)

    result = canvas.resize((original.width * OUT, original.height * OUT), Image.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", default=None)
    arguments = parser.parse_args()
    root = Path(arguments.project_root)
    destination = Path(arguments.output) if arguments.output else root / "assets" / "setup_tray.png"
    print(build(root / "assets" / "setup.png", destination))


if __name__ == "__main__":
    main()
