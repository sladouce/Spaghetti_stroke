"""Build the single results figure: where, how far and when gaze departed from the plate centre.

Panels
    a  Two-dimensional gaze maps over the reference photograph (comparison mean, Patients 1-4)
    b  Distributions of gaze laterality
    c  Mean gaze laterality per participant
    d  Share of observations in the left and right regions per participant
    e  Eye-in-head position against head direction relative to the plate (Section 2.6)

A second figure, Figure S1, shows gaze laterality across the recording in 30-s bins.

Layout: panel a spans the top; below it, panel b is a tall panel on the left, with panels c
and d above panel e on its right.

Panels a and b reuse the arrays written by ``create_spatial_visualizations``. Panels c and d
read the participant-level features and the corrected single-case results. Panel e reads
results/tables/eye_head_components*.csv (scripts/build_eye_head_analyses.py). Figure S1 applies
the same exclusions as ``scripts/build_table_s2.py`` (stale plate centres, analysis window) before
binning.

Conventions: gaze laterality is in degrees of visual angle (the processing conversion in
config/analysis.json); negative values are to the left of the plate centre and positive values
to the right; all lines are plain; each patient keeps one colour and one marker in every panel.

Usage:
    python scripts/build_figure2_gaze_composite.py [--project-root DIR] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PATIENT_MARKERS = {"Patient 1": "o", "Patient 2": "s", "Patient 3": "^", "Patient 4": "D"}
COMPARISON_GREY = "#8A8A8A"
BASE, SMALL, TICK = 8.0, 7.0, 6.5
VIEW_LIMIT_DEG = 25.0
BIN_S = 30.0
MIN_BIN_OBS = 150  # a 30-s bin holds at most 750 observations at 25 frames per second
FIG_W, FIG_H = 7.48, 6.9
DIRECTION = "← left          right →"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": BASE,
            "axes.labelsize": BASE,
            "axes.titlesize": BASE,
            "xtick.labelsize": TICK,
            "ytick.labelsize": TICK,
            "legend.fontsize": SMALL,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _axes(fig, left: float, bottom: float, width: float, height: float):
    """Add axes at a position given in inches."""
    return fig.add_axes([left / FIG_W, bottom / FIG_H, width / FIG_W, height / FIG_H])


def _minus(values) -> list[str]:
    return [f"{value:g}".replace("-", "−") for value in values]


def _load(root: Path, config: dict) -> dict:
    scale = config["pixels_to_degrees"]
    viz = config["results_dir"] / "visualization_data"
    maps = np.load(viz / "meal_plate_relative_heatmaps.npz")
    older_density = pd.read_csv(viz / "older_group_horizontal_gaze_density.csv")
    patient_density = pd.read_csv(viz / "patient_horizontal_gaze_density.csv")
    assert int(older_density["n_participants"].iloc[0]) == config["expected_normative_n"]

    wide = pd.read_csv(config["analysis_ready_dir"] / "meal_features_wide.csv")
    wide = wide[~wide["participant"].isin(config["excluded_controls"])].copy()
    assert (wide["group"] == config["normative_group"]).sum() == config["expected_normative_n"]

    results = pd.read_csv(config["results_dir"] / "tables" / "single_case_results_all.csv")
    significant = {
        feature: set(
            results.loc[
                (results["feature"] == feature) & (results["significant_fdr"].astype(bool)),
                "participant",
            ]
        )
        for feature in ("gaze_mean_deg", "gaze_prop_left", "gaze_prop_right")
    }

    from meal_single_case.config import read_gaze

    gaze = read_gaze(config["data_files"]["gaze"], config)
    gaze = gaze[~gaze["participant"].isin(config["excluded_controls"])].copy()
    threshold = config["stale_plate_threshold_s"]
    if threshold is not None:
        gaze = gaze[gaze["plate_centre_unchanged_s"] <= threshold]
    gaze = gaze[gaze["gaze_laterality_deg"].abs() <= config["gaze_limit_degrees"]].copy()
    gaze["bin"] = (gaze["time_s"] // BIN_S).astype(int)
    binned = (
        gaze.groupby(["group", "participant", "bin"])["gaze_laterality_deg"]
        .agg(["mean", "size"])
        .reset_index()
    )
    binned = binned[binned["size"] >= MIN_BIN_OBS].copy()
    binned["time_mid_s"] = (binned["bin"] + 0.5) * BIN_S

    tables = config["results_dir"] / "tables"
    components = pd.read_csv(tables / "eye_head_components.csv")
    component_tests = pd.read_csv(tables / "eye_head_components_tests.csv")
    head_significant = set(component_tests.loc[
        (component_tests["component"] == "Head direction relative to the plate")
        & (component_tests["q"] < config["fdr_alpha"]), "participant"])

    return {
        "components": components,
        "head_significant": head_significant,
        "maps": maps,
        "older_density": older_density,
        "patient_density": patient_density,
        "wide": wide,
        "significant": significant,
        "binned": binned,
        "central_deg": float(config["gaze_central_half_width_degrees"]),
        "scale": scale,
    }


def _panel_maps(fig, positions, data: dict, config: dict, root: Path, helpers) -> list:
    older_color, patient_colors, heatmap_rgba, plate_backdrop = helpers
    maps, scale = data["maps"], data["scale"]
    x_edges, y_edges = maps["x_edges_px"] * scale, maps["y_edges_px"] * scale
    patients = config["patients"]
    stack = [maps["older_group_mean"], *[maps[p] for p in patients]]
    positive = np.concatenate([m[m > 0] for m in stack])
    vmax = float(np.quantile(positive, 0.995))
    backdrop = plate_backdrop(root / "assets" / "plate.png", VIEW_LIMIT_DEG / scale)
    labels = [(f"Comparison (n = {config['expected_normative_n']})", older_color)] + [
        (p, patient_colors[p]) for p in patients
    ]

    axes = []
    for index, ((label, color), heatmap) in enumerate(zip(labels, stack)):
        ax = _axes(fig, *positions[index])
        axes.append(ax)
        # The stored maps and the photograph count the vertical coordinate downwards;
        # the extents below turn it over so that upwards is positive on the axis.
        if backdrop is not None:
            photo, (left, right, top, bottom) = backdrop
            ax.imshow(photo, extent=(left * scale, right * scale, -bottom * scale, -top * scale),
                      origin="upper", interpolation="bilinear", zorder=0)
        ax.imshow(heatmap_rgba(heatmap.T, vmax),
                  extent=[x_edges[0], x_edges[-1], -y_edges[0], -y_edges[-1]],
                  origin="lower", interpolation="bilinear", zorder=1)
        for xpos in (-data["central_deg"], data["central_deg"]):
            ax.axvline(xpos, color="white", linewidth=0.6, alpha=0.8, zorder=2)
        ax.axvline(0, color="white", linewidth=0.9, alpha=0.95, zorder=2)
        ax.set_xlim(-VIEW_LIMIT_DEG, VIEW_LIMIT_DEG)
        ax.set_ylim(-VIEW_LIMIT_DEG, VIEW_LIMIT_DEG)
        ax.set_aspect("equal")
        ax.set_xticks([-20, 0, 20])
        ax.set_xticklabels(_minus([-20, 0, 20]))
        ax.set_yticks([-20, 0, 20])
        ax.set_yticklabels(_minus([-20, 0, 20]) if index == 0 else [])
        if index == 0:
            ax.set_ylabel("Vertical (°)")
        ax.set_title(label, color=color, fontweight="bold", pad=3)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(1.8)
        ax.text(0.05, 0.04, "L", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=SMALL, fontweight="bold", color="#222222")
        ax.text(0.95, 0.04, "R", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=SMALL, fontweight="bold", color="#222222")

    first, last = positions[0], positions[-1]
    row = first[1] - 0.36
    fig.text(first[0] / FIG_W, row / FIG_H, "Gaze laterality (°)",
             ha="left", va="center", fontsize=BASE)
    bar_ax = _axes(fig, last[0] + last[2] - 1.62, row - 0.035, 1.25, 0.07)
    strip = np.linspace(0.0, vmax, 256)[None, :]
    bar_ax.imshow(np.ones((1, 256, 3)), extent=(0, vmax, 0, 1), aspect="auto")
    bar_ax.imshow(heatmap_rgba(strip, vmax), extent=(0, vmax, 0, 1), aspect="auto")
    bar_ax.set_yticks([])
    bar_ax.set_xticks([])
    bar_ax.text(-0.03, 0.5, "Gaze probability:  low", transform=bar_ax.transAxes, ha="right",
                va="center", fontsize=SMALL)
    bar_ax.text(1.03, 0.5, "high", transform=bar_ax.transAxes, ha="left", va="center",
                fontsize=SMALL)
    for spine in bar_ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    print(f"shared colour-scale maximum: {vmax:.2e}")
    return axes


def _panel_density(ax, data: dict, config: dict, helpers) -> None:
    older_color, patient_colors = helpers[0], helpers[1]
    scale = data["scale"]
    older = data["older_density"]
    x = older["x_px"] * scale
    mean, spread = older["density_mean"] / scale, older["density_sd"] / scale   # per degree
    guide_top = 0.10    # the guides and the vertical axis stop at the last tick
    for xpos in (-data["central_deg"], data["central_deg"]):
        ax.plot([xpos, xpos], [0, guide_top], color="#9A9A9A", linewidth=0.6, zorder=0)
    ax.plot([0, 0], [0, guide_top], color="#444444", linewidth=0.8, zorder=0)
    ax.fill_between(x, np.clip(mean - spread, 0, None), mean + spread, color=older_color,
                    alpha=0.14, linewidth=0, label="Comparison ±1 SD")
    ax.plot(x, mean, color=older_color, linewidth=1.8, label="Comparison mean")
    for patient in config["patients"]:
        curve = data["patient_density"][data["patient_density"]["participant"] == patient]
        ax.plot(curve["x_px"] * scale, curve["density"] / scale, color=patient_colors[patient],
                linewidth=1.5, label=patient)
    ax.set_xlim(-VIEW_LIMIT_DEG, VIEW_LIMIT_DEG)
    ax.set_ylim(0, 0.132)
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.spines["left"].set_bounds(0, guide_top)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_xticklabels(_minus([-20, -10, 0, 10, 20]))
    ax.set_xlabel("Gaze laterality (°)")
    ax.set_ylabel("Probability density (per °)")
    legend = ax.legend(frameon=False, ncol=2, loc="upper center", handlelength=1.6,
                       columnspacing=1.2, borderaxespad=0.0, borderpad=0.2)
    # Direction markers below the legend, above the curves.
    ax.text(0, 0.1085, DIRECTION, ha="center", va="center", fontsize=SMALL, color="#555555")


def _rows(ax, config: dict, patient_colors: dict, show_labels: bool) -> None:
    ax.set_yticks(range(5))
    ax.set_ylim(4.6, -0.7)  # comparison sample on top, then Patients 1-4
    if show_labels:
        ax.set_yticklabels(["Comparison", *config["patients"]])
        for tick, patient in zip(ax.get_yticklabels()[1:], config["patients"]):
            tick.set_color(patient_colors[patient])
            tick.set_fontweight("bold")
        ax.tick_params(axis="y", labelsize=SMALL, length=0)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)


def _panel_mean(ax, data: dict, config: dict, helpers) -> None:
    """Mean horizontal displacement, drawn along the same left-right axis as panels a and b."""
    patient_colors = helpers[1]
    wide = data["wide"]
    comparison = wide.loc[wide["group"] == config["normative_group"], "gaze_mean_deg"].to_numpy()
    rng = np.random.default_rng(config["random_seed"])
    ax.axvline(0, color="#555555", linewidth=0.7, zorder=0)
    ax.boxplot(comparison, positions=[0], widths=0.55, orientation="horizontal", showfliers=False,
               patch_artist=True,
               boxprops=dict(facecolor="#EFEFEF", edgecolor="#666666", linewidth=0.9),
               medianprops=dict(color="#222222", linewidth=1.4),
               whiskerprops=dict(color="#666666", linewidth=0.8),
               capprops=dict(color="#666666", linewidth=0.8), zorder=1)
    ax.scatter(comparison, rng.uniform(-0.17, 0.17, comparison.size), s=8,
               color=COMPARISON_GREY, edgecolor="white", linewidth=0.3, zorder=2)
    for row, patient in enumerate(config["patients"], start=1):
        value = float(wide.loc[wide["participant"] == patient, "gaze_mean_deg"].iloc[0])
        ax.plot([0, value], [row, row], color=patient_colors[patient], linewidth=1.0, zorder=2)
        ax.scatter([value], [row], s=34, marker=PATIENT_MARKERS[patient],
                   color=patient_colors[patient], edgecolor="#111111", linewidth=0.6, zorder=3)
        if patient in data["significant"]["gaze_mean_deg"]:
            ax.text(value + (1.7 if value > 0 else -1.7), row + 0.16, "*",
                    ha="center", va="center", fontsize=BASE + 3, fontweight="bold",
                    color=patient_colors[patient])
    ax.set_xlim(-12, 12)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xticklabels(_minus([-10, -5, 0, 5, 10]))
    ax.set_xlabel("Mean gaze laterality (°)")
    ax.set_title(DIRECTION, fontsize=SMALL, color="#555555", pad=3)
    _rows(ax, config, patient_colors, show_labels=True)


def _panel_regions(ax, data: dict, config: dict, helpers) -> None:
    """Share of observations in the left and right regions, drawn on their own sides."""
    patient_colors = helpers[1]
    wide = data["wide"]
    older = wide[wide["group"] == config["normative_group"]]
    rng = np.random.default_rng(config["random_seed"] + 1)
    ax.axvline(0, color="#555555", linewidth=0.7, zorder=0)
    for column, sign in (("gaze_prop_left", -1.0), ("gaze_prop_right", 1.0)):
        values = older[column].to_numpy() * 100.0
        ax.barh(0, sign * values.mean(), height=0.62, color="#DADADA", edgecolor="#666666",
                linewidth=0.8, zorder=1)
        ax.scatter(sign * values, rng.uniform(-0.17, 0.17, values.size), s=8,
                   color=COMPARISON_GREY, edgecolor="white", linewidth=0.3, zorder=2)
        for row, patient in enumerate(config["patients"], start=1):
            value = float(wide.loc[wide["participant"] == patient, column].iloc[0]) * 100.0
            ax.barh(row, sign * value, height=0.62, color=patient_colors[patient],
                    edgecolor="#111111", linewidth=0.5, zorder=1)
            if patient in data["significant"][column]:
                ax.text(sign * (value + 4.5), row + 0.16, "*", ha="center", va="center",
                        fontsize=BASE + 3, fontweight="bold", color=patient_colors[patient])
    ax.set_xlim(-52, 52)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_xticklabels(["40", "20", "0", "20", "40"])
    ax.set_xlabel("Observations in the left\nor right region (%)")
    ax.set_title(DIRECTION, fontsize=SMALL, color="#555555", pad=3)
    _rows(ax, config, patient_colors, show_labels=False)


def _panel_time(ax, data: dict, config: dict, helpers) -> None:
    patient_colors = helpers[1]
    binned = data["binned"]
    older = binned[binned["group"] != config["patient_group"]]
    for _, series in older.groupby("participant"):
        ax.plot(series["time_mid_s"], series["mean"], color=COMPARISON_GREY, linewidth=0.6,
                alpha=0.6, zorder=1)
    ax.axhline(0, color="#555555", linewidth=0.7, zorder=0)
    # Label position relative to the last plotted point: (dx in s, dy in degrees, alignment)
    label_at = {"Patient 1": (0.0, 2.6, "center"), "Patient 2": (12.0, 0.0, "left"),
                "Patient 3": (12.0, 0.0, "left"), "Patient 4": (14.0, 2.7, "right")}
    halo = [patheffects.withStroke(linewidth=2.0, foreground="white")]
    for patient in config["patients"]:
        series = binned[binned["participant"] == patient]
        ax.plot(series["time_mid_s"], series["mean"], color=patient_colors[patient],
                linewidth=1.6, marker=PATIENT_MARKERS[patient], markersize=3.0,
                markeredgecolor="#111111", markeredgewidth=0.4, zorder=3)
        dx, dy, align = label_at[patient]
        ax.text(series["time_mid_s"].iloc[-1] + dx, series["mean"].iloc[-1] + dy, patient,
                color=patient_colors[patient], fontsize=SMALL, fontweight="bold", ha=align,
                va="center", zorder=4, path_effects=halo)
    ax.set_xlabel("Time since start of meal (s)")
    ax.set_ylabel("Mean gaze laterality (°)")
    ax.set_xlim(0, 640)
    ax.set_xticks([0, 200, 400, 600])
    limit = float(np.ceil(binned["mean"].abs().max() * 1.06 / 2.5) * 2.5)
    ax.set_ylim(-limit, limit)  # every plotted bin lies inside the axis
    ax.set_yticks([-10, 0, 10])
    ax.set_yticklabels(_minus([-10, 0, 10]))
    ax.text(0.985, 0.985, "right ↑", transform=ax.transAxes, ha="right", va="top",
            fontsize=SMALL, color="#555555")
    ax.text(0.985, 0.015, "left ↓", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=SMALL, color="#555555")


def _panel_components(ax, data: dict, config: dict, helpers) -> None:
    """Mean eye-in-head position against mean head direction relative to the plate.

    Gaze laterality is the sum of the two, so every point on a line of slope -1 has the same gaze
    laterality. The grey band shows the comparison mean +/- 2 SD of mean gaze laterality.
    """
    patient_colors = helpers[1]
    comp = data["components"]
    older = comp[comp["group"] == "comparison"]
    m, sd = older["gaze_laterality_deg"].mean(), older["gaze_laterality_deg"].std(ddof=1)
    x_lim, y_lim = 9.0, 5.5
    xs = np.array([-x_lim - 1, x_lim + 1])
    ax.fill_between(xs, (m - 2 * sd) - xs, (m + 2 * sd) - xs, color="#E6E6E6", linewidth=0, zorder=0)
    ax.plot(xs, m - xs, color="#9A9A9A", linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#BBBBBB", linewidth=0.5, zorder=0)
    ax.axvline(0, color="#BBBBBB", linewidth=0.5, zorder=0)
    ax.scatter(older["head_direction_deg"], older["eye_in_head_deg"], s=9, color=COMPARISON_GREY,
               edgecolor="white", linewidth=0.3, zorder=2)
    halo = [patheffects.withStroke(linewidth=2.0, foreground="white")]
    # label offsets (dx, dy in degrees) and alignment
    label_at = {"Patient 1": (0.0, -1.05, "center"), "Patient 2": (-0.55, 0.0, "right"),
                "Patient 3": (0.55, 0.0, "left"), "Patient 4": (-0.55, 0.0, "right")}
    for patient in config["patients"]:
        row = comp[comp["participant"] == patient].iloc[0]
        x, y = row["head_direction_deg"], row["eye_in_head_deg"]
        ax.scatter([x], [y], s=34, marker=PATIENT_MARKERS[patient], color=patient_colors[patient],
                   edgecolor="#111111", linewidth=0.6, zorder=4)
        dx, dy, align = label_at[patient]
        label = patient + (" *" if patient in data["head_significant"] else "")
        ax.text(x + dx, y + dy, label, color=patient_colors[patient], fontsize=SMALL,
                fontweight="bold", ha=align, va="center", zorder=5, path_effects=halo)
    ax.text(0.985, 0.97, "gaze further right ↗", transform=ax.transAxes, ha="right", va="top",
            fontsize=SMALL, color="#555555")
    ax.text(0.015, 0.03, "↙ gaze further left", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=SMALL, color="#555555")
    ax.set_xlim(-x_lim, x_lim)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_xticklabels(_minus([-8, -4, 0, 4, 8]))
    ax.set_yticks([-4, 0, 4])
    ax.set_yticklabels(_minus([-4, 0, 4]))
    ax.set_xlabel("Head direction relative to the plate (°)")
    ax.set_ylabel("Eye-in-head position (°)")


def build_figure_s1(data: dict, config: dict, helpers, out_dir: Path, save_figure) -> Path:
    """Figure S1: mean gaze laterality in successive 30-s bins (formerly Figure 2e)."""
    fig = plt.figure(figsize=(4.6, 2.5))
    ax = fig.add_axes([0.13, 0.19, 0.84, 0.77])
    _panel_time(ax, data, config, helpers)
    destination = out_dir / "figure_s1_time_course.png"
    save_figure(fig, destination, dpi=300, facecolor="white")
    plt.close(fig)
    print(destination)
    return destination


def main() -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output-dir", default=None)
    arguments = parser.parse_args()
    root = Path(arguments.project_root)
    sys.path.insert(0, str(root / "src"))
    from meal_single_case.config import load_config
    from meal_single_case.spatial_visualizations import (
        OLDER_COLOR,
        PATIENT_COLORS,
        _heatmap_rgba,
        _plate_backdrop,
    )
    from meal_single_case.vector_export import save_figure

    helpers = (OLDER_COLOR, PATIENT_COLORS, _heatmap_rgba, _plate_backdrop)
    config = load_config(root / "config" / "analysis.json")
    data = _load(root, config)
    _style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # Positions in inches: (left, bottom, width, height).
    map_left, map_gap, map_top = 0.62, 0.09, FIG_H - 0.30
    side = (FIG_W - map_left - 0.08 - 4 * map_gap) / 5
    map_positions = [(map_left + i * (side + map_gap), map_top - side, side, side) for i in range(5)]
    map_axes = _panel_maps(fig, map_positions, data, config, root, helpers)

    block_top, block_bottom = map_top - side - 1.00, 0.50
    density_ax = _axes(fig, 0.62, block_bottom, 2.72, block_top - block_bottom)
    _panel_density(density_ax, data, config, helpers)

    right_left, right_edge, lower_height = 4.40, FIG_W - 0.10, 1.62
    upper_bottom = block_bottom + lower_height + 0.86
    column_gap = 0.14
    column = (right_edge - right_left - column_gap) / 2
    mean_ax = _axes(fig, right_left, upper_bottom, column, block_top - upper_bottom)
    _panel_mean(mean_ax, data, config, helpers)
    regions_ax = _axes(fig, right_left + column + column_gap, upper_bottom, column,
                       block_top - upper_bottom)
    _panel_regions(regions_ax, data, config, helpers)
    components_ax = _axes(fig, right_left, block_bottom, right_edge - right_left, lower_height)
    _panel_components(components_ax, data, config, helpers)

    letter_row = (block_top + 0.17) / FIG_H
    for letter, x_in, y_fig in (("a", 0.06, (map_top + 0.05) / FIG_H), ("b", 0.06, letter_row),
                                ("c", 3.52, letter_row),
                                ("d", right_left + column + 0.02, letter_row),
                                ("e", 3.52, (block_bottom + lower_height + 0.05) / FIG_H)):
        fig.text(x_in / FIG_W, y_fig, letter, fontsize=10, fontweight="bold", ha="left",
                 va="bottom")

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
    destination = out_dir / "figure2_gaze_composite.png"
    save_figure(fig, destination, dpi=300, facecolor="white")
    plt.close(fig)
    print(destination)
    build_figure_s1(data, config, helpers, out_dir, save_figure)
    return destination


if __name__ == "__main__":
    main()
