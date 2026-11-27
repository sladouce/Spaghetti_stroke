from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _case_laterality(feature: str, value: float) -> str:
    """Translate signed gaze/object contrasts into an explicit side label."""
    if not np.isfinite(value):
        return "not available"
    if feature in {
        "rate_grinder_minus_glass",
        "mean_duration_grinder_minus_glass",
        "proportion_grinder_minus_glass",
        "gaze_left_minus_right",
    }:
        if value > 0:
            return "leftward"
        if value < 0:
            return "rightward"
        return "balanced"
    if feature in {"gaze_mean_deg", "gaze_median_deg"}:
        if value < 0:
            return "leftward"
        if value > 0:
            return "rightward"
        return "centred"
    return "not a signed laterality measure"


def crawford_howell(case_value: float, controls: np.ndarray) -> tuple[float, float]:
    """Two-sided Crawford-Howell modified t-test."""
    controls = np.asarray(controls, dtype=float)
    controls = controls[np.isfinite(controls)]
    if len(controls) < 2 or not np.isfinite(case_value):
        return np.nan, np.nan
    mean_control = controls.mean()
    sd_control = controls.std(ddof=1)
    if not np.isfinite(sd_control) or sd_control == 0:
        return np.nan, np.nan
    n_control = len(controls)
    t_value = (case_value - mean_control) / (
        sd_control * np.sqrt((n_control + 1) / n_control)
    )
    p_value = 2 * stats.t.sf(abs(t_value), df=n_control - 1)
    return float(t_value), float(p_value)


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values preserving the original index."""
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().astype(float)
    if valid.empty:
        return adjusted
    order = np.argsort(valid.to_numpy())
    ranked = valid.to_numpy()[order]
    n = len(ranked)
    q_ranked = ranked * n / np.arange(1, n + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0, 1)
    original_positions = valid.index.to_numpy()[order]
    adjusted.loc[original_positions] = q_ranked
    return adjusted


def run_single_case_statistics(
    config: dict[str, Any], features_path: Path
) -> dict[str, Path]:
    features = pd.read_csv(features_path)
    controls = features[features["group"].eq(config["normative_group"])].copy()

    # Complete-case comparison sample: a comparison participant contributes to
    # every measure family or to none. Exclusions are equipment failures only
    # (a missing inertial unit), never behaviourally undefined values, so the
    # comparison sample is not selected on the outcome.
    excluded_controls = [str(p) for p in config.get("excluded_controls", [])]
    if excluded_controls:
        present = set(controls["participant"].astype(str))
        unknown = sorted(set(excluded_controls) - present)
        if unknown:
            raise ValueError(
                f"excluded_controls not present in the comparison group: {unknown}"
            )
        controls = controls[
            ~controls["participant"].astype(str).isin(excluded_controls)
        ].copy()
    cases = features[
        features["group"].eq(config["patient_group"])
        & features["participant"].isin(config["patients"])
    ].copy()

    control_summary_rows: list[dict[str, object]] = []
    result_rows: list[dict[str, object]] = []

    feature_metadata = features[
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
    ].drop_duplicates()

    for meta in feature_metadata.itertuples(index=False):
        control_values = controls.loc[
            controls["feature"].eq(meta.feature), "value"
        ].dropna().to_numpy(dtype=float)
        if len(control_values) < 2:
            continue

        control_summary_rows.append(
            {
                "domain": meta.domain,
                "family": meta.family,
                "feature": meta.feature,
                "label": meta.label,
                "unit": meta.unit,
                "primary": meta.primary,
                "directional_interpretation": meta.directional_interpretation,
                "n_control": len(control_values),
                "mean_control": control_values.mean(),
                "sd_control": control_values.std(ddof=1),
                "median_control": np.median(control_values),
                "q1_control": np.quantile(control_values, 0.25),
                "q3_control": np.quantile(control_values, 0.75),
                "min_control": control_values.min(),
                "max_control": control_values.max(),
            }
        )

        case_rows = cases[cases["feature"].eq(meta.feature)]
        for case in case_rows.itertuples(index=False):
            case_value = float(case.value)
            mean_control = float(control_values.mean())
            sd_control = float(control_values.std(ddof=1))
            t_value, p_value = crawford_howell(case_value, control_values)
            z_score = (
                (case_value - mean_control) / sd_control
                if sd_control > 0
                else np.nan
            )
            percentile = (
                (np.sum(control_values < case_value) + 0.5 * np.sum(control_values == case_value))
                / len(control_values)
                * 100
            )
            result_rows.append(
                {
                    "participant": case.participant,
                    "domain": meta.domain,
                    "family": meta.family,
                    "feature": meta.feature,
                    "label": meta.label,
                    "unit": meta.unit,
                    "description": meta.description,
                    "directional_interpretation": meta.directional_interpretation,
                    "primary": meta.primary,
                    "case_value": case_value,
                    "n_control": len(control_values),
                    "control_mean": mean_control,
                    "control_sd": sd_control,
                    "case_minus_control_mean": case_value - mean_control,
                    "descriptive_z": z_score,
                    "empirical_control_percentile": percentile,
                    "crawford_howell_t": t_value,
                    "crawford_howell_p": p_value,
                    "direction": "higher" if case_value > mean_control else "lower",
                    "case_laterality": _case_laterality(meta.feature, case_value),
                }
            )

    results = pd.DataFrame(result_rows)
    if results.empty:
        raise ValueError("No single-case results were generated")
    results["p_fdr"] = np.nan
    for family, index in results.groupby("family").groups.items():
        results.loc[index, "p_fdr"] = benjamini_hochberg(
            results.loc[index, "crawford_howell_p"]
        )
    results["significant_uncorrected"] = results["crawford_howell_p"].lt(0.05)
    results["significant_fdr"] = results["p_fdr"].lt(float(config["fdr_alpha"]))
    results["family_test_count"] = results.groupby("family")["feature"].transform("size")
    results = results.sort_values(
        ["domain", "family", "participant", "p_fdr", "feature"]
    ).reset_index(drop=True)

    control_summary = pd.DataFrame(control_summary_rows).sort_values(
        ["domain", "family", "feature"]
    )
    significant = results[results["significant_fdr"]].copy()

    results_dir: Path = config["results_dir"]
    table_dir = results_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "single_case_results": table_dir / "single_case_results_all.csv",
        "significant_results": table_dir / "single_case_results_fdr_significant.csv",
        "control_summary": table_dir / "older_normative_summary.csv",
        "analysis_counts": table_dir / "analysis_counts.csv",
    }
    results.to_csv(paths["single_case_results"], index=False)
    significant.to_csv(paths["significant_results"], index=False)
    control_summary.to_csv(paths["control_summary"], index=False)

    counts = (
        results.groupby(["domain", "family", "primary"], as_index=False)
        .agg(
            comparisons=("feature", "size"),
            features=("feature", "nunique"),
            patients=("participant", "nunique"),
            fdr_significant=("significant_fdr", "sum"),
            control_n_min=("n_control", "min"),
            control_n_max=("n_control", "max"),
        )
        .sort_values(["domain", "family"])
    )
    counts.to_csv(paths["analysis_counts"], index=False)
    return paths
