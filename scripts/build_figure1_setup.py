"""Build Figure 1: the recording situation and the plate-centred reference frame.

Panel a is a line drawing of the recording situation seen from the side of the table
opposite the participant, so the participant's left falls on the right of the drawing. The
tabletop is arranged as in the reference photograph (scripts/build_setup_drawing.py). A
transparent field of view runs from the eye-tracking glasses to the table and is divided
into the three regions used in the analysis.

Panel b shows the table from the participant's viewpoint, which is the view recorded by the
scene camera and the frame in which every gaze measure is expressed. The limits of the
central region correspond to the inner edge of the rim of the plate, so the photograph is
scaled until that edge coincides with the limits; the same scaling is used for the gaze maps
in Figure 2 (see the constants in meal_single_case.spatial_visualizations).

Panels c and d illustrate one example of how gaze laterality is divided into the direction of the
head relative to the plate and the position of the eyes in the head (Section 2.6). Panel c is a top
view of the participant at the table. The table, the tray and the objects on it keep the proportions
and arrangement of panel a (TABLE, TRAY_PU and OBJECTS_PU, in multiples of the plate radius), and the
field of view of the scene camera is centred on the head direction. Panel d is the same moment as
seen by the scene camera: the image centre lies straight ahead of the head, the plate centre appears
to its left, and the gaze point lies to its right, on the blade of the knife. In both panels the
participant holds the fork in the left hand and the knife in the right, with the index finger along
the handle. The panels are drawn in the line style of panel a and reuse its food, spoon, glass and
grinder.

Conventions: displacement is in degrees of visual angle; negative values are to the left of
the plate centre and positive values to the right; the regions keep the same colours in
both panels; all lines are plain.

Run scripts/build_setup_drawing.py first.

Usage:
    python scripts/build_figure1_setup.py [--project-root DIR] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import image as mpimg  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.patches import Ellipse, Polygon, Rectangle  # noqa: E402

BASE, SMALL, TICK = 8.0, 7.0, 6.5
LEFT_COLOR, CENTRAL_COLOR, RIGHT_COLOR = "#1A9FB0", "#E3B11C", "#D1495B"
LEFT_TEXT, CENTRAL_TEXT, RIGHT_TEXT = "#0E6F7C", "#8A6A00", "#A32D40"
LINE = "#333333"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_setup_drawing import INNER_RING_RATIO, PLATE_CENTRE, PLATE_SEMI  # noqa: E402

# Positions in the setup drawing, on the 605 x 403 grid of assets/setup.png.
DRAWING_SIZE = (605.0, 403.0)
GLASSES_CENTRE = (302.5, 63.5)
GLASSES_EDGE = (335.0, 63.5)
SENSOR_EDGE = (290.0, 147.5)       # left edge of the sensor housing on the chest belt
PLATE_ROW = PLATE_CENTRE[1]
INNER_LEFT_X = PLATE_CENTRE[0] - PLATE_SEMI[0] * INNER_RING_RATIO    # inner edge of the rim
INNER_RIGHT_X = PLATE_CENTRE[0] + PLATE_SEMI[0] * INNER_RING_RATIO
TABLE_FAR_ROW, TABLE_NEAR_ROW = 205.0, 343.0   # participant's edge and the opposite edge
OUTER_LEFT_X, OUTER_RIGHT_X = 97.0, 505.0      # where the field of view meets the opposite edge
VIEW_LIMIT_DEG = 30.0              # horizontal extent shown in panel b


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": BASE,
            "axes.labelsize": BASE,
            "xtick.labelsize": TICK,
            "ytick.labelsize": TICK,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
        }
    )


def _halo(width: float = 2.2):
    return [patheffects.withStroke(linewidth=width, foreground="white")]


def _ray_x(x_at_row: float, row: float, target_row: float) -> float:
    """Horizontal position at target_row of the ray from the glasses through (x_at_row, row)."""
    x0, y0 = GLASSES_CENTRE
    return x0 + (x_at_row - x0) * (target_row - y0) / (row - y0)


def panel_a(ax, asset: Path) -> None:
    ax.imshow(mpimg.imread(asset), extent=(0, DRAWING_SIZE[0], DRAWING_SIZE[1], 0),
              interpolation="antialiased", zorder=0)

    # Rays that bound the regions, as horizontal positions on the far and near table edges.
    # The central region is bounded by the rays through the inner edge of the rim of the plate.
    bounds_near = [OUTER_LEFT_X, _ray_x(INNER_LEFT_X, PLATE_ROW, TABLE_NEAR_ROW),
                   _ray_x(INNER_RIGHT_X, PLATE_ROW, TABLE_NEAR_ROW), OUTER_RIGHT_X]
    bounds_far = [_ray_x(x, TABLE_NEAR_ROW, TABLE_FAR_ROW) for x in bounds_near]
    # The drawing faces the participant, so the participant's right is on the left of the drawing.
    regions = [("Right region", RIGHT_COLOR, RIGHT_TEXT), ("Central\nregion", CENTRAL_COLOR, CENTRAL_TEXT),
               ("Left region", LEFT_COLOR, LEFT_TEXT)]
    for index, (label, color, text_color) in enumerate(regions):
        near = (bounds_near[index], bounds_near[index + 1])
        far = (bounds_far[index], bounds_far[index + 1])
        # From the glasses to the table edge nearest the participant ...
        ax.add_patch(Polygon([GLASSES_CENTRE, (far[0], TABLE_FAR_ROW), (far[1], TABLE_FAR_ROW)],
                             closed=True, facecolor=color, edgecolor="none", alpha=0.20, zorder=2))
        # ... and its projection onto the table.
        ax.add_patch(Polygon([(far[0], TABLE_FAR_ROW), (far[1], TABLE_FAR_ROW),
                              (near[1], TABLE_NEAR_ROW), (near[0], TABLE_NEAR_ROW)],
                             closed=True, facecolor=color, edgecolor="none", alpha=0.38, zorder=2))
        ax.text(sum(near) / 2 + (-4 if index == 0 else 4 if index == 2 else 0), TABLE_NEAR_ROW - 11,
                label, color=text_color, fontsize=SMALL, fontweight="bold", ha="center",
                va="center", linespacing=0.95, zorder=5, path_effects=_halo())
    for x_near in bounds_near[1:3]:
        ax.plot([GLASSES_CENTRE[0], x_near], [GLASSES_CENTRE[1], TABLE_NEAR_ROW], color=LINE,
                linewidth=0.7, zorder=3)

    for text, xy, xytext, align in (
        ("Eye-tracking glasses\n(scene camera)", GLASSES_EDGE, (452.0, 42.0), "left"),
        ("Motion sensor\non the trunk", SENSOR_EDGE, (150.0, 118.0), "right"),
    ):
        ax.annotate(text, xy=xy, xytext=xytext, fontsize=SMALL, ha=align, va="center",
                    color="#1A1A1A", zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=LINE, shrinkA=2, shrinkB=0))
    ax.set_xlim(40, 570)
    ax.set_ylim(372, 2)
    ax.axis("off")


def panel_b(ax, asset: Path, central_deg: float, constants) -> None:
    (centre_x, centre_y), inner_semi_x, rim_centre_x, rim_semi_x, rim_semi_y = constants
    photo = mpimg.imread(asset)
    if photo.max() > 1.0:
        photo = photo.astype(float) / 255.0
    photo = photo[:, :, :3]
    height, width = photo.shape[:2]
    scale = central_deg / inner_semi_x                 # degrees per pixel of the photograph
    left, right = (0 - centre_x) * scale, (width - centre_x) * scale
    top, bottom = (centre_y - 0) * scale, (centre_y - height) * scale   # upwards is positive
    ax.imshow(photo, extent=(left, right, bottom, top), origin="upper", interpolation="bilinear",
              zorder=0)

    ax.axvspan(-VIEW_LIMIT_DEG, -central_deg, facecolor=LEFT_COLOR, alpha=0.30, linewidth=0, zorder=1)
    ax.axvspan(central_deg, VIEW_LIMIT_DEG, facecolor=RIGHT_COLOR, alpha=0.30, linewidth=0, zorder=1)
    ax.axvspan(-central_deg, central_deg, facecolor=CENTRAL_COLOR, alpha=0.16, linewidth=0, zorder=1)
    for xpos in (-central_deg, central_deg):
        ax.axvline(xpos, color=LINE, linewidth=0.9, zorder=3)
    ax.axvline(0, color=LINE, linewidth=0.5, zorder=3)          # plate centre
    ax.add_patch(Ellipse(((rim_centre_x - centre_x) * scale, 0), 2 * rim_semi_x * scale,
                         2 * rim_semi_y * scale, fill=False, edgecolor="#D62728", linewidth=1.0,
                         zorder=4))

    ax.set_xlim(-VIEW_LIMIT_DEG, VIEW_LIMIT_DEG)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ticks = [-30, -20, -10, 0, 10, 20, 30]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t).replace("-", "−") for t in ticks])
    ax.set_yticks([-10, 0, 10, 20])
    ax.set_yticklabels(["−10", "0", "10", "20"])
    ax.set_xlabel("Gaze laterality (°)")
    ax.set_ylabel("Vertical (°)")
    for x, label, color in ((-(VIEW_LIMIT_DEG + central_deg) / 2, "Left region", LEFT_TEXT),
                            (0.0, "Central region", CENTRAL_TEXT),
                            ((VIEW_LIMIT_DEG + central_deg) / 2, "Right region", RIGHT_TEXT)):
        ax.text(x, top + 0.9, label, color=color, fontsize=SMALL, fontweight="bold", ha="center",
                va="bottom")
    # Direction markers on the same line as the axis label.
    ax.figure.canvas.draw()
    label_box = ax.xaxis.label.get_window_extent().transformed(ax.transAxes.inverted())
    label_row = (label_box.y0 + label_box.y1) / 2
    ax.text(0.0, label_row, "← left", transform=ax.transAxes, ha="left", va="center",
            fontsize=SMALL, color="#555555")
    ax.text(1.0, label_row, "right →", transform=ax.transAxes, ha="right", va="center",
            fontsize=SMALL, color="#555555")


HEAD_COLOR, EYE_COLOR, GAZE_COLOR = "#2B5C8A", "#1A9FB0", "#111111"
GAZE_DOT = "#D62728"
INK = "#2D2D2D"                    # grey of the lines in the setup drawing (panel a)
INK_WIDTH = 0.7
LAP = "#E9E9E6"                    # below the participant's edge of the table, in panel d
# Illustrative example shared by panels c and d (degrees; positive is to the participant's right).
HEAD_DEG, EYE_DEG = 10.0, 5.0
GAZE_DEG = HEAD_DEG + EYE_DEG

# Tabletop of panel a in "plate units" (multiples of the plate radius; x to the participant's right,
# y away from the participant, origin at the plate centre), measured on assets/setup_tray.png.
TABLE = {"half_width": 2.95, "near": -1.43, "far": 2.16, "corner": 0.15}
TRAY_PU = {"half_width": 1.70, "near": -1.13, "far": 1.52, "corner": 0.17, "rim": 0.08}
OBJECTS_PU = {"spoon": (-0.12, 1.16), "glass": (1.00, 1.30), "grinder": (-1.00, 1.30)}
HEAD_PU = (0.0, -2.40)             # centre of the head, seen from above
KNIFE_LENGTH_PU, FORK_LENGTH_PU = 1.55, 1.40


def _cutouts(asset: Path) -> dict:
    """Objects of the setup drawing as RGBA arrays (lines in ink, opaque inside the outline)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    from build_setup_drawing import SOURCE_BOXES, WORK, _cut

    original = Image.open(asset).convert("RGBA")
    white = Image.new("RGBA", original.size, (255, 255, 255, 255))
    grey = np.asarray(Image.alpha_composite(white, original).convert("L")).astype(float)
    labels, _ = ndi.label(grey < 200, structure=np.ones((3, 3)))
    result = {}
    for name in ("food", "glass", "grinder", "spoon"):
        lines, mask = _cut(grey, labels, SOURCE_BOXES[name])
        lines = np.asarray(lines).astype(float) / 255.0
        mask = np.asarray(mask).astype(float) / 255.0
        rgba = np.ones(lines.shape + (4,))
        rgba[..., :3] = lines[..., None]
        # The glass and the food are see-through: only their lines are opaque.
        rgba[..., 3] = 1.0 - lines if name in ("glass", "food") else np.maximum(mask, 1.0 - lines)
        result[name] = (rgba, 1.0 / WORK)          # array and original pixels per array pixel
    return result


def _place(ax, cutout, centre, units_per_px: float, zorder: float = 3, stretch: float = 1.0):
    """Draw a cutout centred at `centre`; `stretch` scales it vertically."""
    rgba, px = cutout
    height, width = rgba.shape[:2]
    half_w, half_h = width * px * units_per_px / 2, height * px * units_per_px / 2 * stretch
    return ax.imshow(rgba, extent=(centre[0] - half_w, centre[0] + half_w, centre[1] - half_h,
                                   centre[1] + half_h), interpolation="antialiased", zorder=zorder)


def _utensil(ax, kind: str, start, end, zorder: float = 3, line: float = INK_WIDTH) -> None:
    """Line drawing of a table knife or fork (as in the setup drawing) from the handle end to the tip."""
    import numpy as np
    from matplotlib.patches import Polygon as Poly

    start, end = np.asarray(start, float), np.asarray(end, float)
    length = np.linalg.norm(end - start)
    d = (end - start) / length
    n = np.array([-d[1], d[0]])
    at = lambda s, t: start + length * (s * d + t * n)     # noqa: E731
    arc = lambda centre_s, radius, a0, a1: [(centre_s + radius * np.cos(a), radius * np.sin(a))  # noqa: E731
                                            for a in np.linspace(a0, a1, 12)]
    if kind == "knife":
        outline = (arc(0.04, 0.040, np.pi / 2, 3 * np.pi / 2)
                   + [(0.44, -0.030), (0.47, -0.026), (0.50, -0.030), (0.62, -0.040), (0.80, -0.040),
                      (0.92, -0.032), (0.975, -0.016), (0.995, 0.004), (0.985, 0.022), (0.95, 0.034),
                      (0.50, 0.034), (0.47, 0.026), (0.44, 0.030)])
        details = [[(0.47, -0.026), (0.47, 0.026)], [(0.53, -0.031), (0.53, 0.033)]]
    else:
        tine_w, gap = 0.016, 0.0093
        half = (4 * tine_w + 3 * gap) / 2
        outline = arc(0.04, 0.038, np.pi / 2, 3 * np.pi / 2) + [(0.52, -0.024), (0.64, -0.016), (0.72, -0.032),
                                                                  (0.76, -half)]
        edges = [-half + k * (tine_w + gap) for k in range(4)]
        for k, left in enumerate(edges):
            right = left + tine_w
            outline += [(0.985, left), (1.0, left + tine_w / 2), (0.985, right)]
            if k < 3:
                outline += [(0.80, right), (0.79, right + gap / 2), (0.80, right + gap)]
        outline += [(0.76, half), (0.72, 0.032), (0.64, 0.016), (0.52, 0.024)]
        details = []
    ax.add_patch(Poly([at(s, t) for s, t in outline], closed=True, facecolor="white", edgecolor=INK,
                      linewidth=line, joinstyle="round", zorder=zorder))
    for segment in details:
        ax.plot(*np.array([at(s, t) for s, t in segment]).T, color=INK, linewidth=line * 0.6, zorder=zorder + 0.01)


def _smooth(points, closed: bool = True, count: int = 200):
    """Smooth curve through the given points (periodic spline when closed)."""
    import numpy as np
    from scipy.interpolate import splev, splprep

    points = np.asarray(points, float)
    if closed:
        points = np.vstack([points, points[:1]])
    tck, _ = splprep(points.T, s=0, per=closed, k=3 if len(points) > 3 else len(points) - 1)
    return np.array(splev(np.linspace(0, 1, count), tck)).T


def _capsule(start, end, width_start: float, width_end: float, count: int = 24):
    """Outline of a finger: a tapered band with rounded ends."""
    import numpy as np

    start, end = np.asarray(start, float), np.asarray(end, float)
    d = (end - start) / np.linalg.norm(end - start)
    n = np.array([-d[1], d[0]])
    base = np.arctan2(n[1], n[0])
    tip = [end + width_end / 2 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(base - np.pi, base, count)]
    back = [start + width_start / 2 * np.array([np.cos(a), np.sin(a)])
            for a in np.linspace(base, base + np.pi, count)]
    return np.array(tip + back)


def _hand(ax, wrist, angle: float, right: bool, size: float, kind: str, length: float,
          zorder: float = 6, line: float = INK_WIDTH, forearm: float = 4.0):
    """A hand seen from above, holding a knife or fork as at table (palm down).

    The handle lies in the palm under the stretched index finger, the thumb presses on its inner
    side, and the other fingers curl under it, so that only their knuckles show. `wrist` and `size`
    (wrist to middle knuckle) are in data units; `angle` is the direction of the hand (degrees,
    anticlockwise from +x); `length` is the length of the utensil and `forearm` the visible length of
    the sleeve, in units of `size`.
    """
    import numpy as np
    from matplotlib.patches import Polygon as Poly

    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    inner = np.array([-d[1], d[0]]) * (1 if right else -1)   # towards the thumb
    wrist = np.asarray(wrist, float)
    at = lambda u, v: wrist + size * (u * d + v * inner)     # noqa: E731
    pts = lambda seq: np.array([at(u, v) for u, v in seq])     # noqa: E731

    def shape(outline, z, width=line):
        ax.add_patch(Poly(outline, closed=True, facecolor="white", edgecolor=INK, linewidth=width,
                          joinstyle="round", zorder=z))

    def stroke(seq, z, width=line * 0.6):
        xy = _smooth(pts(seq), closed=False, count=30) if len(seq) > 2 else pts(seq)
        ax.plot(*xy.T, color=INK, linewidth=width, solid_capstyle="round", zorder=z)

    axis_v = 0.17                                    # the handle runs under the index finger
    start = at(0.10, axis_v)
    tip = start + d * length
    _utensil(ax, kind, start, tip, zorder=zorder, line=line)

    # Forearm, widening towards the elbow, with the cuff of the sleeve.
    shape(pts([(-forearm, -0.50), (-0.55, -0.36), (0.12, -0.31), (0.12, 0.31), (-0.55, 0.36),
               (-forearm, 0.50)]), zorder + 0.25)
    elbow = [(-forearm - 0.53 * np.sin(a), 0.53 * np.cos(a)) for a in np.linspace(0, np.pi, 16)]
    shape(pts([(-0.75, -0.42), (-0.70, -0.20), (-0.68, 0.0), (-0.70, 0.20), (-0.75, 0.42)] + elbow),
          zorder + 0.30)
    # Thumb, lying along the inner side of the handle.
    thumb = _smooth(pts([(0.30, 0.34), (0.55, 0.43), (0.82, 0.42), (0.98, 0.36), (1.02, 0.30),
                         (0.92, 0.25), (0.65, 0.25), (0.42, 0.22)]))
    shape(thumb, zorder + 0.35)
    stroke([(0.90, 0.39), (0.97, 0.33), (0.93, 0.27)], zorder + 0.36)          # thumbnail
    # Back of the hand, ending in the knuckles of the curled middle, ring and little fingers.
    back = _smooth(pts([(0.08, -0.31), (0.40, -0.39), (0.66, -0.43), (0.82, -0.42), (0.90, -0.36),
                        (0.92, -0.29), (0.99, -0.24), (1.03, -0.15), (1.02, -0.08), (1.08, -0.03),
                        (1.11, 0.05), (1.09, 0.12), (1.00, 0.20), (0.84, 0.29), (0.60, 0.33),
                        (0.34, 0.32), (0.08, 0.31)]))
    shape(back, zorder + 0.40)
    for seq in (((0.91, -0.285), (0.84, -0.27), (0.76, -0.25)),     # clefts between the knuckles
                ((1.02, -0.085), (0.95, -0.08), (0.86, -0.07)),
                ((0.72, -0.30), (0.62, -0.30), (0.50, -0.27)),          # tendons on the back of the hand
                ((0.78, -0.13), (0.62, -0.12), (0.45, -0.10)),
                ((0.82, 0.05), (0.64, 0.05), (0.46, 0.04))):
        stroke(list(seq), zorder + 0.41, width=line * 0.45)
    # Index finger stretched along the top of the handle.
    index = _capsule(at(0.94, axis_v + 0.02), at(1.72, axis_v), size * 0.21, size * 0.17)
    shape(index, zorder + 0.50)
    for u in (1.24, 1.50):           # joint creases
        stroke([(u, axis_v - 0.055), (u + 0.02, axis_v), (u, axis_v + 0.055)], zorder + 0.51, width=line * 0.45)
    nail = _capsule(at(1.60, axis_v), at(1.70, axis_v), size * 0.10, size * 0.10, count=10)
    shape(nail, zorder + 0.52, width=line * 0.5)
    return start, tip


def _rounded_rect(ax, half_width: float, near: float, far: float, corner: float, sx: float, sy: float,
                  origin, z: float, face="none", width: float = INK_WIDTH):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((origin[0] - half_width * sx, origin[1] + near * sy), 2 * half_width * sx,
                                (far - near) * sy, boxstyle=f"round,pad=0,rounding_size={corner * sx}",
                                facecolor=face, edgecolor=INK, linewidth=width, zorder=z,
                                mutation_aspect=sy / sx))


def panel_c(ax, cut: dict) -> None:
    """Top view of the example, with the tabletop of panel a: head direction and eye-in-head position."""
    import numpy as np
    from matplotlib.patches import Arc, Wedge
    from matplotlib.patches import Polygon as Poly

    head = np.array(HEAD_PU)
    plate = np.array([0.0, 0.0])
    azimuth = lambda deg, r: head + r * np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg))])  # noqa: E731
    ink = dict(edgecolor=INK, linewidth=INK_WIDTH)
    px = 1.0 / 63.0                                 # plate units per pixel of the original drawing

    # Table, tray, plate and the objects on the tray, laid out as in panel a.
    _rounded_rect(ax, TABLE["half_width"], TABLE["near"], TABLE["far"], TABLE["corner"], 1, 1, plate, 0.5,
                  face="white")
    _rounded_rect(ax, TRAY_PU["half_width"], TRAY_PU["near"], TRAY_PU["far"], TRAY_PU["corner"], 1, 1, plate, 1)
    rim = TRAY_PU["rim"]
    _rounded_rect(ax, TRAY_PU["half_width"] - rim, TRAY_PU["near"] + rim, TRAY_PU["far"] - rim,
                  TRAY_PU["corner"] - rim / 2, 1, 1, plate, 1, width=INK_WIDTH * 0.7)
    ax.add_patch(Ellipse(plate, 2, 2, facecolor="none", zorder=1.2, **ink))
    ax.add_patch(Ellipse(plate, 2 * INNER_RING_RATIO, 2 * INNER_RING_RATIO, facecolor="none", zorder=1.2, **ink))
    food_scale = 0.93 * 2 * INNER_RING_RATIO / (342 - 250)
    _place(ax, cut["food"], plate, food_scale, zorder=1.3, stretch=(342 - 250) / (277 - 219))
    _place(ax, cut["spoon"], OBJECTS_PU["spoon"], px * 0.85, zorder=1.3)
    glass = np.array(OBJECTS_PU["glass"])
    ax.add_patch(Ellipse(glass, 0.46, 0.46, facecolor="none", zorder=1.3, **ink))
    ax.add_patch(Ellipse(glass, 0.34, 0.34, facecolor="none", zorder=1.3, edgecolor=INK,
                         linewidth=INK_WIDTH * 0.5))
    grinder = np.array(OBJECTS_PU["grinder"])
    for diameter, face in ((0.34, "white"), (0.24, "none"), (0.10, "white")):
        ax.add_patch(Ellipse(grinder, diameter, diameter, facecolor=face, zorder=1.3, **ink))
    # Field of view of the scene camera, centred on the head direction.
    ax.add_patch(Wedge(head, 4.6, 90 - HEAD_DEG - 30, 90 - HEAD_DEG + 30, facecolor="#9A9A9A", alpha=0.13,
                       edgecolor="none", zorder=1.1))

    # Chair back, trunk and arms.
    ax.add_patch(Poly(_smooth([(-1.25, -3.35), (0, -3.45), (1.25, -3.35), (1.25, -3.18), (0, -3.28),
                               (-1.25, -3.18)]), closed=True, facecolor="white", zorder=2, **ink))
    trunk = _smooth([(-1.55, -2.55), (-1.45, -2.25), (-0.6, -2.05), (0.6, -2.05), (1.45, -2.25), (1.55, -2.55),
                     (1.4, -2.95), (0, -3.1), (-1.4, -2.95)])
    ax.add_patch(Poly(trunk, closed=True, facecolor="white", zorder=2.4, **ink))
    gaze_distance = -HEAD_PU[1] / np.cos(np.radians(GAZE_DEG))
    gaze = azimuth(GAZE_DEG, gaze_distance)
    for right, wrist, target, kind, length in ((True, (1.10, -1.42), gaze, "knife",
                                                KNIFE_LENGTH_PU),
                                               (False, (-1.14, -1.40), np.array([-0.40, -0.05]), "fork",
                                                FORK_LENGTH_PU)):
        size, angle = 0.60, 90.0
        for _ in range(20):          # point the utensil at the target
            d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            start = np.asarray(wrist) + size * (0.10 * d + 0.17 * np.array([-d[1], d[0]]) * (1 if right else -1))
            aim = np.asarray(target) - start
            angle = np.degrees(np.arctan2(aim[1], aim[0]))
        _hand(ax, wrist, angle, right, size, kind, length, zorder=2.0, line=INK_WIDTH * 0.8, forearm=1.45)

    # Head with the eye-tracking glasses, turned to the right.
    rotate = lambda u, v: head + u * np.array([np.sin(np.radians(HEAD_DEG)), np.cos(np.radians(HEAD_DEG))]) + \
        v * np.array([np.cos(np.radians(HEAD_DEG)), -np.sin(np.radians(HEAD_DEG))])  # noqa: E731
    skull = _smooth([rotate(u, v) for u, v in ((0.62, 0.0), (0.52, 0.36), (0.20, 0.50), (-0.25, 0.48),
                                                (-0.58, 0.25), (-0.62, 0.0), (-0.58, -0.25), (-0.25, -0.48),
                                                (0.20, -0.50), (0.52, -0.36))])
    for side in (-1, 1):
        ax.add_patch(Poly(_smooth([rotate(u, side * v) for u, v in ((0.10, 0.46), (0.08, 0.57), (-0.12, 0.58),
                                                                     (-0.16, 0.46))]),
                          closed=True, facecolor="white", zorder=3.8, **ink))
    ax.add_patch(Poly(skull, closed=True, facecolor="white", zorder=4, **ink))
    nose = [rotate(0.58, -0.08), rotate(0.72, 0.0), rotate(0.58, 0.08)]
    ax.add_patch(Poly(nose, closed=False, facecolor="white", zorder=3.9, **ink))
    frame = _smooth([rotate(u, v) for u, v in ((0.42, -0.50), (0.58, -0.30), (0.63, 0.0), (0.58, 0.30),
                                                (0.42, 0.50))], closed=False)
    ax.plot(*frame.T, color="#111111", linewidth=2.2, solid_capstyle="round", zorder=4.2)
    for side in (-1, 1):
        ax.plot(*np.array([rotate(0.42, side * 0.50), rotate(0.02, side * 0.50)]).T, color="#111111",
                linewidth=1.6, solid_capstyle="round", zorder=4.2)

    # Lines of sight: to the plate centre, straight ahead of the head, and gaze.
    reach = 4.85
    ax.plot(*np.array([head, azimuth(0, reach)]).T, color=INK, linewidth=0.8, zorder=5)
    ax.plot(*plate, marker="+", markersize=6, color=INK, markeredgewidth=1.0, zorder=5.5)
    ahead = azimuth(HEAD_DEG, 5.25)
    ax.plot(*np.array([head, ahead]).T, color=LINE, linewidth=0.8, linestyle=(0, (4, 2)), zorder=5)
    ax.plot(*np.array([head, gaze]).T, color=GAZE_DOT, linewidth=0.9, zorder=5)
    ax.plot(*np.array([gaze, azimuth(GAZE_DEG, reach)]).T, color=GAZE_DOT, linewidth=0.6,
            linestyle=(0, (1, 1.5)), zorder=5)
    ax.plot(*gaze, marker="o", markersize=4.5, color=GAZE_DOT, markeredgecolor="#111111",
            markeredgewidth=0.6, zorder=6)
    # Angles: head direction and eye-in-head position on one arc, gaze laterality on an outer arc.
    for radius, start, stop, color in ((4.32, 0, HEAD_DEG, HEAD_COLOR), (4.32, HEAD_DEG, GAZE_DEG, EYE_COLOR),
                                       (4.78, 0, GAZE_DEG, GAZE_COLOR)):
        ax.add_patch(Arc(head, 2 * radius, 2 * radius, theta1=90 - stop, theta2=90 - start, color=color,
                         linewidth=1.4, zorder=5.5))
    style = dict(fontsize=SMALL, fontweight="bold", va="center", zorder=6, path_effects=_halo())
    ax.text(-0.08, head[1] + 4.32, f"+{HEAD_DEG:.0f}°", ha="right", color=HEAD_COLOR, **style)
    for radius, value, color in ((4.32, EYE_DEG, EYE_COLOR), (4.78, GAZE_DEG, GAZE_COLOR)):
        end = azimuth(GAZE_DEG, radius)
        ax.text(end[0] + 0.12, end[1], f"+{value:.0f}°", ha="left", color=color, **style)
    ax.text(ahead[0] + 0.08, ahead[1], "Straight ahead\nof the head", ha="left", va="bottom",
            fontsize=SMALL, color="#1A1A1A", linespacing=1.0)
    ax.text(-3.05, head[1] + 5.55, "Top view", ha="left", va="top", fontsize=SMALL, color="#555555",
            fontstyle="italic")
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-3.55, head[1] + 5.65)
    ax.set_aspect("equal")
    ax.axis("off")


def panel_d(ax, cut: dict) -> None:
    """The same example in the scene camera image: head direction + eye-in-head position = gaze laterality."""
    half_w, half_h = 30.0, 16.9                     # a 16:9 frame, in schematic degrees
    plate_x, plate_y = -HEAD_DEG, 1.5
    sx, sy = 13.0, 10.25                            # plate radius, horizontally and vertically
    gaze_x = EYE_DEG
    ax.set_xlim(-half_w - 0.6, half_w + 0.6)
    ax.set_ylim(-29.8, half_h + 4.6)
    ax.set_aspect("equal")
    ax.axis("off")
    # The image is drawn in its own axes, which clip everything to the frame.
    img = ax.inset_axes([-half_w, -half_h, 2 * half_w, 2 * half_h], transform=ax.transData)
    img.set_xlim(-half_w, half_w)
    img.set_ylim(-half_h, half_h)
    img.set_aspect("equal")
    img.set_xticks([])
    img.set_yticks([])
    img.set_facecolor(LAP)
    for spine in img.spines.values():
        spine.set_linewidth(0.9)
        spine.set_edgecolor(LINE)
    ink = dict(edgecolor=INK, linewidth=INK_WIDTH)
    origin = (plate_x, plate_y)
    to_image = lambda x, y: (plate_x + x * sx, plate_y + y * sy)  # noqa: E731

    # Table, tray, plate and objects, as seen by the scene camera (looking down at the table).
    table_edge = plate_y + TABLE["near"] * sy
    img.add_patch(Rectangle((-half_w - 1, table_edge), 2 * half_w + 2, half_h - table_edge + 1,
                            facecolor="white", zorder=0.5, **ink))
    _rounded_rect(img, TRAY_PU["half_width"], TRAY_PU["near"], TRAY_PU["far"], TRAY_PU["corner"], sx, sy,
                  origin, 1, face="white")
    rim = TRAY_PU["rim"]
    _rounded_rect(img, TRAY_PU["half_width"] - rim, TRAY_PU["near"] + rim, TRAY_PU["far"] - rim,
                  TRAY_PU["corner"] - rim / 2, sx, sy, origin, 1, width=INK_WIDTH * 0.7)
    img.add_patch(Ellipse(origin, 2 * sx, 2 * sy, facecolor="white", zorder=2, **ink))
    img.add_patch(Ellipse(origin, 2 * sx * INNER_RING_RATIO, 2 * sy * INNER_RING_RATIO, facecolor="none",
                          zorder=2, **ink))
    px = sx / 63.0                                  # units per pixel of the original drawing
    food_scale = 0.93 * 2 * sx * INNER_RING_RATIO / (342 - 250)
    _place(img, cut["food"], origin, food_scale, zorder=2.5)
    _place(img, cut["spoon"], to_image(*OBJECTS_PU["spoon"]), px * 0.85, zorder=3)
    for name in ("grinder", "glass"):
        x, y = OBJECTS_PU[name]
        _place(img, cut[name], (plate_x + x * sx * 1.15, plate_y + 0.95 * sy), px * 0.72, zorder=3)
    # Fork in the left hand and knife in the right hand, both reaching into the plate.
    start, tip = _hand(img, (12.4, -15.6), 115, True, 6.6, "knife", KNIFE_LENGTH_PU * sx, zorder=5)
    _hand(img, (-26.6, -15.2), 57, False, 6.6, "fork", FORK_LENGTH_PU * sx, zorder=5)
    # The gaze point lies on the blade of the knife.
    gaze_y = start[1] + (gaze_x - start[0]) * (tip[1] - start[1]) / (tip[0] - start[0])

    img.plot([0, 0], [-half_h, half_h], color=LINE, linewidth=0.8, linestyle=(0, (4, 2)), zorder=8)
    img.plot([plate_x], [plate_y], marker="+", markersize=6, color=INK, markeredgewidth=1.0, zorder=8)
    img.plot([gaze_x], [gaze_y], marker="o", markersize=5, color=GAZE_DOT, markeredgecolor="#111111",
             markeredgewidth=0.6, zorder=8)
    ax.text(-half_w, half_h + 1.0, "Scene camera image", ha="left", va="bottom", fontsize=SMALL,
            color="#555555", fontstyle="italic")
    ax.text(0.8, half_h + 1.0, "Image centre", ha="left", va="bottom", fontsize=SMALL, color="#1A1A1A")
    ax.plot([0, 0], [half_h, half_h + 1.8], color=LINE, linewidth=0.8, linestyle=(0, (4, 2)))

    # Components, drawn below the image.
    rows = ((f"Head direction +{HEAD_DEG:.0f}°", plate_x, 0.0, -20.6, HEAD_COLOR),
            (f"Eye-in-head +{EYE_DEG:.0f}°", 0.0, gaze_x, -24.4, EYE_COLOR),
            (f"Gaze laterality +{GAZE_DEG:.0f}°", plate_x, gaze_x, -28.2, GAZE_COLOR))
    for x in (plate_x, 0.0, gaze_x):
        ax.plot([x, x], [-29.2, -half_h], color="#8A8A8A", linewidth=0.5, linestyle=(0, (1, 1.5)))
    for x, top in ((plate_x, plate_y), (gaze_x, gaze_y)):
        img.plot([x, x], [-half_h, top], color="#8A8A8A", linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=7.5)
    for label, x0, x1, y, color in rows:
        ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=9,
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=color, shrinkA=0, shrinkB=0,
                                    mutation_scale=7))
        ax.text(gaze_x + 2.2, y, label, ha="left", va="center", fontsize=SMALL, color=color,
                fontweight="bold", zorder=9)


def main() -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output-dir", default=None)
    arguments = parser.parse_args()
    root = Path(arguments.project_root)
    sys.path.insert(0, str(root / "src"))
    from meal_single_case.config import load_config
    from meal_single_case.spatial_visualizations import (
        PLATE_IMAGE_CENTER_XY,
        PLATE_IMAGE_INNER_SEMI_AXIS_X,
        PLATE_IMAGE_RIM_CENTER_X,
        PLATE_IMAGE_SEMI_AXIS_X,
        PLATE_IMAGE_SEMI_AXIS_Y,
    )
    from meal_single_case.vector_export import save_figure

    config = load_config(root / "config" / "analysis.json")
    central_deg = float(config["gaze_central_half_width_degrees"])
    _style()

    width, top_h, bottom_h = 7.48, 3.05, 2.75
    height = top_h + bottom_h
    # panels a and b keep their original positions within the top 3.05 inches
    top = lambda l, b, w, h: [l, (bottom_h + b * top_h) / height, w, h * top_h / height]
    bottom = lambda l, b, w, h: [l, b * bottom_h / height, w, h * bottom_h / height]
    fig = plt.figure(figsize=(width, height))
    ax_a = fig.add_axes(top(0.005, 0.085, 0.475, 0.813))
    panel_a(ax_a, root / "assets" / "setup_tray.png")
    ax_b = fig.add_axes(top(0.565, 0.164, 0.425, 0.741))
    panel_b(ax_b, root / "assets" / "plate.png", central_deg,
            (PLATE_IMAGE_CENTER_XY, PLATE_IMAGE_INNER_SEMI_AXIS_X, PLATE_IMAGE_RIM_CENTER_X,
             PLATE_IMAGE_SEMI_AXIS_X, PLATE_IMAGE_SEMI_AXIS_Y))
    cut = _cutouts(root / "assets" / "setup.png")
    ax_c = fig.add_axes(bottom(0.03, 0.01, 0.45, 0.93))
    panel_c(ax_c, cut)
    ax_d = fig.add_axes(bottom(0.55, 0.01, 0.445, 0.93))
    panel_d(ax_d, cut)
    for x, y, letter in ((0.008, bottom_h + 0.975 * top_h, "a"), (0.505, bottom_h + 0.975 * top_h, "b"),
                         (0.008, bottom_h - 0.02, "c"), (0.505, bottom_h - 0.02, "d")):
        fig.text(x, y / height, letter, fontsize=10, fontweight="bold", ha="left", va="top")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_text().strip() and text.get_visible():
            extent = text.get_window_extent(renderer)
            if not (extent.x0 >= 0 and extent.x1 <= fig.bbox.x1 and extent.y0 >= 0
                    and extent.y1 <= fig.bbox.y1):
                raise AssertionError(f"text outside the figure: {text.get_text()!r}")

    out_dir = Path(arguments.output_dir) if arguments.output_dir else root / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "figure1_setup_and_reference_frame.png"
    save_figure(fig, destination, dpi=400, facecolor="white")
    plt.close(fig)
    print(destination)
    return destination


if __name__ == "__main__":
    main()
