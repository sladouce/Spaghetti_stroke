"""Shared helpers for the supplementary analyses and for formatting values as printed.

Gaze laterality is analysed and reported in degrees of visual angle, converted from scene-image
pixels with the processing factor in config/analysis.json (0.0587 degrees per pixel).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import drop_excluded_controls, drop_stale_plate_samples
from .features import build_spatial_gaze_features
from .statistics import benjamini_hochberg, crawford_howell

MINUS = "−"
DEGREE_FEATURES = {"gaze_mean_deg", "gaze_sd_deg", "gaze_median_deg", "gaze_iqr_deg"}


def signed(value: float, decimals: int, plus: bool = False) -> str:
    """Typographic minus; values that round to zero are printed without a sign."""
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = f"{0:.{decimals}f}"
    text = text.replace("-", MINUS)
    return f"+{text}" if plus and float(value) > 0 and float(text) != 0 else text


def p_text(value: float) -> str:
    return "< .001" if value < 0.0005 else f"{value:.3f}".lstrip("0")


def analysed_gaze(gaze: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Gaze samples entering the analysis: excluded comparisons and unchanged-centre intervals removed."""
    return drop_stale_plate_samples(drop_excluded_controls(gaze, config), config)


def single_case_tests(gaze: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Gaze laterality features and Crawford-Howell tests for every patient.

    Benjamini-Hochberg correction is applied across the four patients within each family,
    as in the main analysis (statistics.run_single_case_statistics).
    """
    features, _ = build_spatial_gaze_features(
        gaze, float(config["gaze_limit_degrees"]), float(config["gaze_central_half_width_degrees"]))
    family = features.drop_duplicates("feature").set_index("feature")["family"]
    wide = features.pivot_table(index=["participant", "group"], columns="feature", values="value").reset_index()
    comparison = wide[wide["group"].eq(config["normative_group"])]
    rows = []
    for feature in family.index:
        reference = comparison[feature].dropna().to_numpy()
        for patient in config["patients"]:
            value = float(wide.loc[wide["participant"].eq(patient), feature].iloc[0])
            t_stat, p_value = crawford_howell(value, reference)
            rows.append({"participant": patient, "feature": feature, "family": family[feature],
                         "value": value, "comparison_mean": reference.mean(),
                         "comparison_sd": reference.std(ddof=1), "n_comparison": len(reference),
                         "z": (value - reference.mean()) / reference.std(ddof=1), "t": t_stat, "p": p_value})
    tests = pd.DataFrame(rows)
    tests["q"] = np.nan
    for _, index in tests.groupby("family").groups.items():
        tests.loc[index, "q"] = benjamini_hochberg(tests.loc[index, "p"]).to_numpy()
    tests["significant"] = tests["q"] < float(config["fdr_alpha"])
    return tests
