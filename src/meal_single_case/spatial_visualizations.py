from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from .vector_export import save_figure  # noqa: E402
from .config import drop_excluded_controls, drop_stale_plate_samples, read_gaze  # noqa: E402
from scipy.ndimage import gaussian_filter, gaussian_filter1d  # noqa: E402


PATIENT_COLORS = {
    "Patient 1": "#4C78A8",
    "Patient 2": "#F58518",
    "Patient 3": "#7A5195",
    "Patient 4": "#54A24B",
}
OLDER_COLOR = "#252525"


def _file_slug(label: str) -> str:
    return label.lower().replace(" ", "_")


def normalized_heatmap(
    x_deg: np.ndarray,
    y_px: np.ndarray,
    *,
    x_limit_deg: float,
    y_min_px: float,
    y_max_px: float,
    bins_x: int,
    bins_y: int,
    sigma_bins: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return a smoothed, normalized 2D histogram in the supplied coordinates.

    ``x_deg`` and ``x_limit_deg`` are retained as keyword names for compatibility
    with earlier callers; the plotting pipeline now supplies scene-camera pixels.
    """
    x = np.asarray(x_deg, dtype=float)
    y = np.asarray(y_px, dtype=float)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= -x_limit_deg)
        & (x <= x_limit_deg)
        & (y >= y_min_px)
        & (y <= y_max_px)
    )
    x = x[valid]
    y = y[valid]
    if len(x) == 0:
        raise ValueError("No valid samples remain inside the configured heatmap window")
    counts, x_edges, y_edges = np.histogram2d(
        x,
        y,
        bins=(bins_x, bins_y),
        range=((-x_limit_deg, x_limit_deg), (y_min_px, y_max_px)),
    )
    smoothed = gaussian_filter(counts.astype(float), sigma=sigma_bins, mode="constant")
    total = float(smoothed.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Heatmap is empty after smoothing")
    return smoothed / total, x_edges, y_edges, int(len(x))


def smoothed_horizontal_density(
    x_deg: np.ndarray,
    *,
    x_limit_deg: float,
    bins: int,
    sigma_bins: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Estimate a smoothed density in the supplied horizontal coordinate units.

    ``x_deg`` and ``x_limit_deg`` are retained as keyword names for compatibility
    with earlier callers; the plotting pipeline now supplies scene-camera pixels.
    """
    x = np.asarray(x_deg, dtype=float)
    x = x[np.isfinite(x) & (x >= -x_limit_deg) & (x <= x_limit_deg)]
    if len(x) == 0:
        raise ValueError("No valid horizontal gaze samples inside the configured window")
    counts, edges = np.histogram(
        x, bins=bins, range=(-x_limit_deg, x_limit_deg), density=False
    )
    bin_width = float(edges[1] - edges[0])
    density = counts.astype(float) / (counts.sum() * bin_width)
    density = gaussian_filter1d(density, sigma=sigma_bins, mode="nearest")
    centers = (edges[:-1] + edges[1:]) / 2
    # np.trapz was removed in NumPy 2; getattr's default argument is evaluated
    # eagerly, so the original fallback raised before trapezoid could be used.
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    area = float(integrate(density, centers))
    if area > 0:
        density = density / area
    return centers, density, int(len(x))


def _side_labels(ax) -> None:
    ax.text(
        0.0,
        1.025,
        "LEFT  |  negative displacement",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        color="#4D4D4D",
        fontweight="bold",
    )
    ax.text(
        1.0,
        1.025,
        "positive displacement  |  RIGHT",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#4D4D4D",
        fontweight="bold",
    )


def _plot_heatmap(
    heatmap: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    title: str,
    output_path: Path,
    vmax: float,
    central_half_width_px: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    cmap = matplotlib.colormaps["turbo"].copy()
    image = ax.imshow(
        heatmap.T,
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        interpolation="bilinear",
    )
    ax.set_box_aspect(1)
    # gaze_vertical_px is an image-coordinate offset: positive is BELOW the plate
    # centre. Invert the axis so the panel matches the physical scene.
    ax.invert_yaxis()
    ax.axvline(0, color="white", linewidth=1.1, alpha=0.9)
    ax.axvline(-central_half_width_px, color="white", linewidth=0.8, linestyle="--", alpha=0.72)
    ax.axvline(central_half_width_px, color="white", linewidth=0.8, linestyle="--", alpha=0.72)
    ax.axhline(0, color="white", linewidth=0.8, linestyle=":", alpha=0.8)
    ax.set_xlabel("Plate-referenced horizontal scene-image displacement (pixels; − left, + right)")
    ax.set_ylabel("Plate-referenced vertical scene-image displacement (pixels; + below)")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=22)
    _side_labels(ax)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Within-participant gaze probability per bin")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_heatmap_annotation_free(
    heatmap: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    output_path: Path,
    vmax: float,
) -> None:
    """Export a square, annotation-free heatmap on the shared colour scale."""
    fig = plt.figure(figsize=(6.0, 6.0), frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(
        heatmap.T,
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        origin="lower",
        aspect="auto",
        cmap=matplotlib.colormaps["turbo"],
        vmin=0,
        vmax=vmax,
        interpolation="bilinear",
    )
    ax.set_xlim(float(x_edges[0]), float(x_edges[-1]))
    ax.set_ylim(float(y_edges[-1]), float(y_edges[0]))
    ax.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def _plot_density(
    x: np.ndarray,
    mean: np.ndarray,
    *,
    output_path: Path,
    title: str,
    color: str,
    ymax: float,
    sd: np.ndarray | None = None,
    axes: bool = True,
) -> None:
    figsize = (7.2, 3.2) if axes else (7.2, 2.4)
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    if not axes:
        ax.set_position([0, 0, 1, 1])
    if sd is not None:
        lower = np.clip(mean - sd, 0, None)
        upper = mean + sd
        ax.fill_between(x, lower, upper, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=2.4)
    ax.axvline(0, color="#444444", linewidth=0.9, alpha=0.7)
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(0, ymax)
    if axes:
        ax.set_xlabel("Plate-referenced horizontal scene-image displacement (pixels; − left, + right)")
        ax.set_ylabel("Probability density (pixel$^{-1}$)")
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=42)
        _side_labels(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
    else:
        ax.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, transparent=True, bbox_inches=None if not axes else "tight", pad_inches=0)
    plt.close(fig)


def _plot_density_preview(
    x: np.ndarray,
    older_mean: np.ndarray,
    older_sd: np.ndarray,
    patient_curves: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.fill_between(
        x,
        np.clip(older_mean - older_sd, 0, None),
        older_mean + older_sd,
        color=OLDER_COLOR,
        alpha=0.14,
        linewidth=0,
    )
    ax.plot(
        x,
        older_mean,
        color=OLDER_COLOR,
        linewidth=2.5,
        label="Available adult comparison mean +/- 1 SD",
    )
    for patient, density in patient_curves.items():
        ax.plot(x, density, linewidth=1.8, color=PATIENT_COLORS[patient], label=patient)
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_xlabel("Plate-referenced horizontal scene-image displacement (pixels; − left, + right)")
    ax.set_ylabel("Probability density (pixel$^{-1}$)")
    ax.set_title(
        "Horizontal gaze density in the available adult comparison sample and four patients",
        fontweight="bold",
        pad=42,
    )
    _side_labels(ax)
    ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- Plate photograph backdrop -------------------------------------------
# The photograph in assets/plate.png is a schematic reference for the table
# layout, not a per-frame registration. The limits of the central region
# (10 degrees = 170.36 scene pixels at the processing conversion of 0.0587
# degrees per pixel) correspond to the inner edge of the rim of the plate,
# so the photograph is scaled until that edge coincides with the limits.
#
# Two ellipses were fitted to the photograph, in image pixels:
#   inner edge of the rim   centre (163.2, 89.1), semi-axes 36.87 x 34.41
#   outer edge of the plate centre (164.1, 90.35), semi-axes 60.05 x 55.73
# The horizontal origin is the centre of the inner edge, so that both limits
# of the central region fall exactly on it. At this scale the outer edge of
# the plate lies about 16.3 degrees (277 scene pixels) from the centre.
PLATE_IMAGE_CENTER_XY = (163.2, 90.35)
PLATE_IMAGE_INNER_SEMI_AXIS_X = 36.87
PLATE_IMAGE_RIM_CENTER_X = 164.1
PLATE_IMAGE_SEMI_AXIS_X = 60.05
PLATE_IMAGE_SEMI_AXIS_Y = 55.73
CENTRAL_LIMIT_SCENE_PX = 170.36
PLATE_SCENE_RADIUS_PX = CENTRAL_LIMIT_SCENE_PX * PLATE_IMAGE_SEMI_AXIS_X / PLATE_IMAGE_INNER_SEMI_AXIS_X


def _plate_backdrop(
    asset_path: Path, view_limit_px: float
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Load the plate photograph and return RGBA plus its extent in displacement pixels.

    The photograph is shorter than the plotted vertical range, so it is extended
    by edge replication and the replicated margins are faded out. Only the region
    inside the original frame carries photographic content.
    """
    if not asset_path.exists():
        return None
    from matplotlib import image as mpimg

    photo = mpimg.imread(asset_path)
    if photo.dtype != np.float64 and photo.max() > 1.0:
        photo = photo.astype(float) / 255.0
    photo = photo[:, :, :3].astype(float)
    # Lighten so the overlaid colour map stays legible against the photograph.
    photo = 1.0 - 0.80 * (1.0 - photo)
    height, width = photo.shape[:2]
    scale = CENTRAL_LIMIT_SCENE_PX / PLATE_IMAGE_INNER_SEMI_AXIS_X
    cx, cy = PLATE_IMAGE_CENTER_XY

    pad_top = max(0, int(np.ceil(cy - (-view_limit_px) / scale)))
    pad_bottom = max(0, int(np.ceil((view_limit_px) / scale + cy - height)))
    padded = np.pad(photo, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode="edge")
    alpha = np.ones(padded.shape[:2], dtype=float)
    fade = max(1, int(round(45.0 / scale)))
    if pad_top:
        ramp = np.clip(np.arange(pad_top + fade) / (pad_top + fade), 0, 1)
        alpha[: pad_top + fade] = ramp[:, None]
    if pad_bottom:
        ramp = np.clip(np.arange(pad_bottom + fade)[::-1] / (pad_bottom + fade), 0, 1)
        alpha[padded.shape[0] - (pad_bottom + fade):] = ramp[:, None]
    rgba = np.dstack([padded, alpha])

    left = (0.0 - cx) * scale
    right = (width - cx) * scale
    top = (0.0 - pad_top - cy) * scale
    bottom = (height + pad_bottom - cy) * scale
    return rgba, (left, right, top, bottom)


def _heatmap_rgba(heatmap: np.ndarray, vmax: float, cmap_name: str = "jet") -> np.ndarray:
    """Colour-map a heatmap with an opacity ramp so low density stays transparent.

    Values below 8% of the shared colour-scale maximum are rendered fully
    transparent so the tray beneath remains visible; opacity then rises to 0.92.
    """
    norm = np.clip(heatmap / vmax, 0.0, 1.0)
    rgba = matplotlib.colormaps[cmap_name](norm)
    ramp = np.clip((norm - 0.08) / 0.35, 0.0, 1.0)
    rgba[..., 3] = ramp ** 0.75 * 0.92
    return rgba


def _plot_plate_overlay_figure(
    heatmaps: list[tuple[str, np.ndarray, str]],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    density_x: np.ndarray,
    older_density_mean: np.ndarray,
    older_density_sd: np.ndarray,
    patient_curves: dict[str, np.ndarray],
    *,
    output_path: Path,
    vmax: float,
    central_half_width_px: float,
    plate_asset: Path,
    view_limit_px: float = 400.0,
) -> None:
    """Combined figure: plate-referenced gaze maps over the tray, with densities below."""
    backdrop = _plate_backdrop(plate_asset, view_limit_px)
    fig = plt.figure(figsize=(14.4, 8.0))
    grid = fig.add_gridspec(2, len(heatmaps), height_ratios=[1.0, 0.70], hspace=0.30)

    for index, (label, heatmap, frame_color) in enumerate(heatmaps):
        ax = fig.add_subplot(grid[0, index])
        if backdrop is not None:
            photo, (left, right, top, bottom) = backdrop
            ax.imshow(photo, extent=(left, right, bottom, top), origin="upper",
                      interpolation="bilinear", zorder=0)
        ax.imshow(
            _heatmap_rgba(heatmap.T, vmax),
            extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
            origin="lower",
            interpolation="bilinear",
            zorder=1,
        )
        for xpos in (-central_half_width_px, central_half_width_px):
            ax.axvline(xpos, color="white", linewidth=0.8, alpha=0.75, zorder=2)
        ax.axvline(0, color="white", linewidth=1.1, alpha=0.95, zorder=2)
        ax.set_xlim(-view_limit_px, view_limit_px)
        # Positive vertical displacement is below the plate centre, so the axis
        # runs downwards to match the physical scene.
        ax.set_ylim(view_limit_px, -view_limit_px)
        ax.set_aspect("equal")
        ax.set_xticks([-400, -200, 0, 200, 400])
        ax.set_yticks([-400, -200, 0, 200, 400])
        ax.tick_params(labelsize=8)
        if index > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Vertical offset from\nplate centre (pixels; + below)", fontsize=9)
        ax.set_title(label, fontsize=10.5, fontweight="bold", color=frame_color, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(frame_color)
            spine.set_linewidth(2.6)
        ax.text(0.03, 0.02, "L", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9, fontweight="bold", color="#222222")
        ax.text(0.97, 0.02, "R", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, fontweight="bold", color="#222222")

    # Colour key drawn with the same opacity ramp as the maps, over white, so the
    # swatch shows the colours as they actually appear in the panels.
    bar_ax = fig.add_axes([0.748, 0.468, 0.218, 0.018])
    strip = np.linspace(0.0, vmax, 256)[None, :]
    bar_ax.imshow(np.ones((1, 256, 3)), extent=(0, vmax, 0, 1), aspect="auto")
    bar_ax.imshow(_heatmap_rgba(strip, vmax), extent=(0, vmax, 0, 1), aspect="auto")
    bar_ax.set_yticks([])
    bar_ax.set_xticks([0, vmax])
    bar_ax.set_xticklabels(["0", f"{vmax:.1e}"], fontsize=8)
    bar_ax.set_xlabel("Gaze probability per bin", fontsize=8.5, labelpad=2)
    for spine in bar_ax.spines.values():
        spine.set_linewidth(0.6)

    density_ax = fig.add_subplot(grid[1, :])
    density_ax.fill_between(
        density_x,
        np.clip(older_density_mean - older_density_sd, 0, None),
        older_density_mean + older_density_sd,
        color=OLDER_COLOR,
        alpha=0.14,
        linewidth=0,
        label="Comparison sample ±1 SD",
    )
    density_ax.plot(density_x, older_density_mean, color=OLDER_COLOR, linewidth=2.6,
                    solid_capstyle="round", label="Comparison sample mean")
    for patient, density in patient_curves.items():
        density_ax.plot(density_x, density, linewidth=2.2, color=PATIENT_COLORS[patient],
                        solid_capstyle="round", label=patient)
    for xpos in (-central_half_width_px, central_half_width_px):
        density_ax.axvline(xpos, color="#9A9A9A", linewidth=0.8, alpha=0.8)
    density_ax.axvline(0, color="#444444", linewidth=1.0)
    density_ax.set_xlim(-view_limit_px, view_limit_px)
    density_ax.set_ylim(0, None)
    density_ax.set_xticks([-400, -300, -200, -100, 0, 100, 200, 300, 400])
    density_ax.set_xlabel(
        "Plate-referenced horizontal scene-image displacement (pixels; − left, + right)",
        fontsize=10.5,
    )
    density_ax.set_ylabel("Probability density (pixel$^{-1}$)", fontsize=10)
    density_ax.spines["top"].set_visible(False)
    density_ax.spines["right"].set_visible(False)
    density_ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
    density_ax.tick_params(labelsize=9)

    fig.text(0.008, 0.975, "a", fontsize=15, fontweight="bold", va="top")
    fig.text(0.008, 0.415, "b", fontsize=15, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.09, top=0.94)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_heatmap_panel(
    heatmaps: list[tuple[str, np.ndarray]],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    output_path: Path,
    vmax: float,
    central_half_width_px: float,
) -> None:
    fig, axes = plt.subplots(1, len(heatmaps), figsize=(15.5, 4.6), sharex=True, sharey=True)
    cmap = matplotlib.colormaps["turbo"].copy()
    image = None
    for index, (label, heatmap) in enumerate(heatmaps):
        ax = axes[index]
        image = ax.imshow(
            heatmap.T,
            extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            interpolation="bilinear",
        )
        ax.set_box_aspect(1)
        ax.axvline(0, color="white", linewidth=0.8, alpha=0.9)
        ax.axvline(-central_half_width_px, color="white", linewidth=0.6, linestyle="--", alpha=0.72)
        ax.axvline(central_half_width_px, color="white", linewidth=0.6, linestyle="--", alpha=0.72)
        ax.axhline(0, color="white", linewidth=0.6, linestyle=":", alpha=0.8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        outer_tick = int(np.floor(min(abs(x_edges[0]), abs(x_edges[-1])) / 100.0) * 100)
        ax.set_xticks([-outer_tick, 0, outer_tick])
        ax.text(0.02, 0.98, "L", transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
        ax.text(0.98, 0.98, "R", transform=ax.transAxes, ha="right", va="top", fontsize=8, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].invert_yaxis()  # positive is below the plate centre; see _plot_heatmap
    axes[0].set_ylabel("Vertical offset from plate centre (pixels; + below)")
    fig.supxlabel(
        "Plate-referenced horizontal scene-image displacement (pixels; − left, + right)"
    )
    fig.suptitle(
        "Plate-referenced gaze heatmaps for the available adult comparison sample and four patients",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    colorbar_axis = fig.add_axes([0.925, 0.16, 0.014, 0.70])
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Gaze probability per bin")
    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.16, top=0.86, wspace=0.10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_spatial_visualizations(config: dict[str, Any]) -> dict[str, Path]:
    gaze = drop_stale_plate_samples(
        drop_excluded_controls(read_gaze(config["data_files"]["gaze"], config), config), config
    )
    required = {"participant", "group", "gaze_laterality_px", "gaze_vertical_px"}
    if not required.issubset(gaze.columns):
        raise ValueError(f"Missing 2D gaze columns: {sorted(required - set(gaze.columns))}")

    # The historical configuration stored horizontal bounds after multiplying
    # pixels by 0.0587. Reversing that bookkeeping conversion preserves the
    # exact operational window without presenting it as calibrated visual angle.
    legacy_scale = float(config["pixels_to_degrees"])
    x_limit = float(round(float(config["gaze_limit_degrees"]) / legacy_scale))
    central_half_width_px = float(
        round(float(config["gaze_central_half_width_degrees"]) / legacy_scale)
    )
    y_min = float(config["heatmap_y_min_pixels"])
    y_max = float(config["heatmap_y_max_pixels"])
    bins_x = int(config["heatmap_bins_x"])
    bins_y = int(config["heatmap_bins_y"])
    heat_sigma = float(config["heatmap_smoothing_sigma_bins"])
    density_bins = int(config["density_bins"])
    density_sigma = float(config["density_smoothing_sigma_bins"])

    participant_heatmaps: dict[str, np.ndarray] = {}
    participant_densities: dict[str, np.ndarray] = {}
    participant_counts: dict[str, int] = {}
    x_edges = y_edges = density_x = None

    for (participant, _group), sub in gaze.groupby(["participant", "group"]):
        heatmap, x_edges, y_edges, count = normalized_heatmap(
            sub["gaze_laterality_px"].to_numpy(),
            sub["gaze_vertical_px"].to_numpy(),
            x_limit_deg=x_limit,
            y_min_px=y_min,
            y_max_px=y_max,
            bins_x=bins_x,
            bins_y=bins_y,
            sigma_bins=heat_sigma,
        )
        density_x, density, density_count = smoothed_horizontal_density(
            sub["gaze_laterality_px"].to_numpy(),
            x_limit_deg=x_limit,
            bins=density_bins,
            sigma_bins=density_sigma,
        )
        participant_heatmaps[str(participant)] = heatmap
        participant_densities[str(participant)] = density
        participant_counts[str(participant)] = min(count, density_count)

    older_ids = sorted(
        gaze.loc[gaze["group"].eq(config["normative_group"]), "participant"]
        .astype(str)
        .unique()
    )
    expected_older = int(config.get("expected_normative_n", 19))
    if len(older_ids) != expected_older:
        raise ValueError(
            f"Expected {expected_older} comparison heatmaps, found {len(older_ids)}"
        )
    patient_ids = [patient for patient in config["patients"] if patient in participant_heatmaps]
    if patient_ids != config["patients"]:
        raise ValueError(f"Patient heatmap selection mismatch: {patient_ids}")

    older_heatmap_stack = np.stack([participant_heatmaps[p] for p in older_ids])
    older_heatmap = older_heatmap_stack.mean(axis=0)
    older_density_stack = np.stack([participant_densities[p] for p in older_ids])
    older_density_mean = older_density_stack.mean(axis=0)
    older_density_sd = older_density_stack.std(axis=0, ddof=1)
    patient_curves = {patient: participant_densities[patient] for patient in patient_ids}

    comparison_heatmaps = [older_heatmap, *[participant_heatmaps[p] for p in patient_ids]]
    positive = np.concatenate([array[array > 0] for array in comparison_heatmaps])
    shared_vmax = float(np.quantile(positive, 0.995))
    density_ymax = float(
        max(
            np.max(older_density_mean + older_density_sd),
            *[np.max(patient_curves[p]) for p in patient_ids],
        )
        * 1.06
    )

    figure_dir = config["results_dir"] / "figures" / "spatial_gaze"
    data_dir = config["results_dir"] / "visualization_data"
    overlay_dir = figure_dir / "transparent_overlays"
    annotation_free_heatmap_dir = figure_dir / "annotation_free_heatmaps"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    annotation_free_heatmap_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    heatmap_arrays = {
        "x_edges_px": x_edges,
        "y_edges_px": y_edges,
        "older_group_mean": older_heatmap,
        **{patient: participant_heatmaps[patient] for patient in patient_ids},
    }
    heatmap_data_path = data_dir / "meal_plate_relative_heatmaps.npz"
    np.savez_compressed(heatmap_data_path, **heatmap_arrays)
    paths["heatmap_data"] = heatmap_data_path

    older_heatmap_path = figure_dir / "older_group_gaze_heatmap.png"
    _plot_heatmap(
        older_heatmap,
        x_edges,
        y_edges,
        title=f"Available adult comparison-sample gaze heatmap (n={len(older_ids)})",
        output_path=older_heatmap_path,
        vmax=shared_vmax,
        central_half_width_px=central_half_width_px,
    )
    paths["older_group_heatmap"] = older_heatmap_path
    older_annotation_free_path = (
        annotation_free_heatmap_dir / "older_group_gaze_heatmap_annotation_free.png"
    )
    _plot_heatmap_annotation_free(
        older_heatmap,
        x_edges,
        y_edges,
        output_path=older_annotation_free_path,
        vmax=shared_vmax,
    )
    paths["older_group_heatmap_annotation_free"] = older_annotation_free_path
    for patient in patient_ids:
        patient_slug = _file_slug(patient)
        path = figure_dir / f"{patient_slug}_gaze_heatmap.png"
        _plot_heatmap(
            participant_heatmaps[patient],
            x_edges,
            y_edges,
            title=f"{patient} plate-referenced gaze heatmap",
            output_path=path,
            vmax=shared_vmax,
            central_half_width_px=central_half_width_px,
        )
        paths[f"{patient}_heatmap"] = path
        annotation_free_path = (
            annotation_free_heatmap_dir
            / f"{patient_slug}_gaze_heatmap_annotation_free.png"
        )
        _plot_heatmap_annotation_free(
            participant_heatmaps[patient],
            x_edges,
            y_edges,
            output_path=annotation_free_path,
            vmax=shared_vmax,
        )
        paths[f"{patient}_heatmap_annotation_free"] = annotation_free_path

    heatmap_panel_path = figure_dir / "heatmap_comparison_panel.png"
    _plot_heatmap_panel(
        [
            (f"Available adult comparison\n(n={len(older_ids)})", older_heatmap),
            *[(p, participant_heatmaps[p]) for p in patient_ids],
        ],
        x_edges,
        y_edges,
        output_path=heatmap_panel_path,
        vmax=shared_vmax,
        central_half_width_px=central_half_width_px,
    )
    paths["heatmap_panel"] = heatmap_panel_path

    plate_asset = Path(config.get("plate_asset", Path(__file__).resolve().parents[2] / "assets" / "plate.png"))
    plate_overlay_path = figure_dir / "plate_overlay_figure.png"
    _plot_plate_overlay_figure(
        [
            (f"Comparison sample (n={len(older_ids)})", older_heatmap, OLDER_COLOR),
            *[(p, participant_heatmaps[p], PATIENT_COLORS[p]) for p in patient_ids],
        ],
        x_edges,
        y_edges,
        density_x,
        older_density_mean,
        older_density_sd,
        patient_curves,
        output_path=plate_overlay_path,
        vmax=shared_vmax,
        central_half_width_px=central_half_width_px,
        plate_asset=plate_asset,
    )
    paths["plate_overlay_figure"] = plate_overlay_path

    older_density_df = pd.DataFrame(
        {
            "x_px": density_x,
            "density_mean": older_density_mean,
            "density_sd": older_density_sd,
            "density_lower": np.clip(older_density_mean - older_density_sd, 0, None),
            "density_upper": older_density_mean + older_density_sd,
            "n_participants": len(older_ids),
        }
    )
    older_density_data_path = data_dir / "older_group_horizontal_gaze_density.csv"
    older_density_df.to_csv(older_density_data_path, index=False)
    paths["older_density_data"] = older_density_data_path

    patient_density_rows = []
    for patient in patient_ids:
        patient_density_rows.extend(
            {
                "participant": patient,
                "x_px": float(x_value),
                "density": float(density_value),
            }
            for x_value, density_value in zip(density_x, patient_curves[patient])
        )
    patient_density_data_path = data_dir / "patient_horizontal_gaze_density.csv"
    pd.DataFrame(patient_density_rows).to_csv(patient_density_data_path, index=False)
    paths["patient_density_data"] = patient_density_data_path

    older_density_path = figure_dir / "older_group_x_density_transparent.png"
    _plot_density(
        density_x,
        older_density_mean,
        sd=older_density_sd,
        output_path=older_density_path,
        title=(
            "Available adult comparison-sample horizontal gaze density "
            f"(mean +/- 1 SD; n={len(older_ids)})"
        ),
        color=OLDER_COLOR,
        ymax=density_ymax,
    )
    paths["older_density"] = older_density_path
    older_line_only_path = figure_dir / "older_group_x_density_line_only_transparent.png"
    _plot_density(
        density_x,
        older_density_mean,
        output_path=older_line_only_path,
        title=(
            "Available adult comparison-sample horizontal gaze density "
            f"(mean; n={len(older_ids)})"
        ),
        color=OLDER_COLOR,
        ymax=density_ymax,
    )
    paths["older_density_line_only"] = older_line_only_path
    older_overlay_path = overlay_dir / "older_group_x_density_overlay.png"
    _plot_density(
        density_x,
        older_density_mean,
        sd=older_density_sd,
        output_path=older_overlay_path,
        title="",
        color=OLDER_COLOR,
        ymax=density_ymax,
        axes=False,
    )
    paths["older_density_overlay"] = older_overlay_path

    for patient in patient_ids:
        patient_slug = _file_slug(patient)
        path = figure_dir / f"{patient_slug}_x_density_transparent.png"
        _plot_density(
            density_x,
            patient_curves[patient],
            output_path=path,
            title=f"{patient} horizontal gaze density",
            color=PATIENT_COLORS[patient],
            ymax=density_ymax,
        )
        paths[f"{patient}_density"] = path
        overlay_path = overlay_dir / f"{patient_slug}_x_density_overlay.png"
        _plot_density(
            density_x,
            patient_curves[patient],
            output_path=overlay_path,
            title="",
            color=PATIENT_COLORS[patient],
            ymax=density_ymax,
            axes=False,
        )
        paths[f"{patient}_density_overlay"] = overlay_path

    preview_path = figure_dir / "older_and_cases_x_density_preview.png"
    _plot_density_preview(
        density_x, older_density_mean, older_density_sd, patient_curves, preview_path
    )
    paths["density_preview"] = preview_path

    manifest_rows = [
        {
            "participant": participant,
            "group": config["normative_group"] if participant in older_ids else config["patient_group"],
            "n_samples_in_window": participant_counts[participant],
            "x_min_px": -x_limit,
            "x_max_px": x_limit,
            "y_min_px": y_min,
            "y_max_px": y_max,
        }
        for participant in [*older_ids, *patient_ids]
    ]
    manifest_path = data_dir / "spatial_visualization_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    paths["manifest"] = manifest_path
    return paths
