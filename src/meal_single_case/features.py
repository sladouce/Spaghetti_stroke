"""Participant-level gaze laterality features (the measures compared in the manuscript)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import drop_stale_plate_samples, read_gaze


def _feature_row(
    participant: str,
    group: str,
    domain: str,
    family: str,
    feature: str,
    label: str,
    unit: str,
    value: float,
    description: str,
    primary: bool,
) -> dict[str, object]:
    return {
        "participant": participant,
        "group": group,
        "domain": domain,
        "family": family,
        "feature": feature,
        "label": label,
        "unit": unit,
        "value": value,
        "description": description,
        "primary": primary,
    }




def build_spatial_gaze_features(
    gaze: pd.DataFrame,
    limit_deg: float,
    central_half_width_deg: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []

    for (participant, group), sub in gaze.groupby(["participant", "group"]):
        values_all = pd.to_numeric(sub["gaze_laterality_deg"], errors="coerce").dropna()
        values = values_all[values_all.abs().le(limit_deg)]
        if values.empty:
            continue

        left = float((values < -central_half_width_deg).mean())
        center = float(
            ((values >= -central_half_width_deg) & (values <= central_half_width_deg)).mean()
        )
        right = float((values > central_half_width_deg).mean())
        summary = {
            "gaze_mean_deg": float(values.mean()),
            "gaze_sd_deg": float(values.std(ddof=1)),
            "gaze_prop_left": left,
            "gaze_prop_center": center,
            "gaze_prop_right": right,
            "gaze_left_minus_right": left - right,
            "gaze_median_deg": float(values.median()),
            "gaze_iqr_deg": float(values.quantile(0.75) - values.quantile(0.25)),
        }
        qc_rows.append(
            {
                "participant": participant,
                "group": group,
                "domain": "spatial_gaze",
                "n_samples_total": len(values_all),
                "n_samples_in_window": len(values),
                "proportion_in_window": len(values) / len(values_all),
            }
        )

        definitions = [
            (
                "spatial_gaze_primary",
                "gaze_mean_deg",
                "Mean gaze laterality",
                "degrees (− left, + right)",
                "Mean plate-relative horizontal gaze within the analysis window; negative values are leftward and positive values are rightward.",
                True,
            ),
            (
                "spatial_gaze_primary",
                "gaze_sd_deg",
                "SD of gaze laterality",
                "degrees",
                "Standard deviation of plate-relative horizontal gaze.",
                True,
            ),
            (
                "spatial_gaze_primary",
                "gaze_prop_left",
                "Left-region proportion",
                "proportion",
                "Proportion below the negative central-region boundary.",
                True,
            ),
            (
                "spatial_gaze_primary",
                "gaze_prop_center",
                "Central-region proportion",
                "proportion",
                "Proportion within the central horizontal region.",
                True,
            ),
            (
                "spatial_gaze_primary",
                "gaze_prop_right",
                "Right-region proportion",
                "proportion",
                "Proportion above the positive central-region boundary.",
                True,
            ),
            (
                "spatial_gaze_primary",
                "gaze_left_minus_right",
                "Laterality index (left - right)",
                "proportion (+ left, − right)",
                "Positive values indicate a leftward bias; negative values indicate a rightward bias.",
                True,
            ),
            (
                "spatial_gaze_robust_exploratory",
                "gaze_median_deg",
                "Median gaze laterality",
                "degrees (− left, + right)",
                "Median plate-relative horizontal gaze; negative values are leftward and positive values are rightward.",
                False,
            ),
            (
                "spatial_gaze_robust_exploratory",
                "gaze_iqr_deg",
                "Interquartile range of gaze laterality",
                "degrees",
                "Interquartile range of plate-relative horizontal gaze.",
                False,
            ),
        ]
        for family, feature, label, unit, description, primary in definitions:
            rows.append(
                _feature_row(
                    participant,
                    group,
                    "gaze",
                    family,
                    feature,
                    label,
                    unit,
                    summary[feature],
                    description,
                    primary,
                )
            )

    return pd.DataFrame(rows), pd.DataFrame(qc_rows)



DIRECTIONAL_CONVENTIONS = {
    "gaze_mean_deg": "Negative = leftward; positive = rightward.",
    "gaze_median_deg": "Negative = leftward; positive = rightward.",
    "gaze_left_minus_right": "Positive = leftward; negative = rightward.",
}


def build_all_features(config: dict[str, Any]) -> dict[str, Path]:
    """Compute the gaze laterality features for every participant and write them to disk."""
    gaze = drop_stale_plate_samples(read_gaze(config["data_files"]["gaze"], config), config)
    features, qc = build_spatial_gaze_features(
        gaze,
        float(config["gaze_limit_degrees"]),
        float(config["gaze_central_half_width_degrees"]),
    )
    features["directional_interpretation"] = (
        features["feature"].map(DIRECTIONAL_CONVENTIONS).fillna("Not a signed laterality measure.")
    )
    features = features.sort_values(
        ["domain", "family", "feature", "group", "participant"]
    ).reset_index(drop=True)
    dictionary = (
        features[
            [
                "domain",
                "family",
                "feature",
                "label",
                "unit",
                "description",
                "directional_interpretation",
                "primary",
            ]
        ]
        .drop_duplicates()
        .sort_values(["domain", "family", "feature"])
        .reset_index(drop=True)
    )
    wide = features.pivot_table(
        index=["participant", "group"], columns="feature", values="value"
    ).reset_index()
    wide.columns.name = None

    output_dir: Path = config["analysis_ready_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "features_long": output_dir / "meal_features_long.csv",
        "features_wide": output_dir / "meal_features_wide.csv",
        "data_dictionary": output_dir / "feature_dictionary.csv",
        "quality_summary": output_dir / "quality_summary.csv",
    }
    features.to_csv(paths["features_long"], index=False)
    wide.to_csv(paths["features_wide"], index=False)
    dictionary.to_csv(paths["data_dictionary"], index=False)
    qc.to_csv(paths["quality_summary"], index=False)
    return paths
