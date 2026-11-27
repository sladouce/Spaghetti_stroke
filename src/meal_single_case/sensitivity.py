from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import drop_excluded_controls, read_gaze
from .statistics import _case_laterality, benjamini_hochberg, crawford_howell


FEATURE_METADATA_COLUMNS = [
    "domain",
    "family",
    "feature",
    "label",
    "unit",
    "description",
    "directional_interpretation",
    "primary",
]

SPATIAL_GAZE_DEFINITIONS = [
    (
        "spatial_gaze_primary",
        "gaze_mean_deg",
        "Mean horizontal gaze position",
        "degrees (- left, + right)",
        "Mean plate-relative horizontal gaze within the analysis window; negative values are leftward and positive values are rightward.",
        True,
    ),
    (
        "spatial_gaze_primary",
        "gaze_sd_deg",
        "Horizontal gaze dispersion",
        "degrees",
        "Standard deviation of plate-relative horizontal gaze.",
        True,
    ),
    (
        "spatial_gaze_primary",
        "gaze_prop_left",
        "Gaze proportion: left region",
        "proportion",
        "Proportion in the left horizontal region.",
        True,
    ),
    (
        "spatial_gaze_primary",
        "gaze_prop_center",
        "Gaze proportion: central region",
        "proportion",
        "Proportion in the central horizontal region.",
        True,
    ),
    (
        "spatial_gaze_primary",
        "gaze_prop_right",
        "Gaze proportion: right region",
        "proportion",
        "Proportion in the right horizontal region.",
        True,
    ),
    (
        "spatial_gaze_primary",
        "gaze_left_minus_right",
        "Horizontal gaze asymmetry: left - right",
        "proportion (+ left, - right)",
        "Positive values indicate a leftward bias; negative values indicate a rightward bias.",
        True,
    ),
    (
        "spatial_gaze_robust_exploratory",
        "gaze_median_deg",
        "Median horizontal gaze position",
        "degrees (- left, + right)",
        "Median plate-relative horizontal gaze; negative values are leftward and positive values are rightward.",
        False,
    ),
    (
        "spatial_gaze_robust_exploratory",
        "gaze_iqr_deg",
        "Horizontal gaze interquartile range",
        "degrees",
        "Interquartile range of plate-relative horizontal gaze.",
        False,
    ),
]


def _validate_feature_table(features: pd.DataFrame) -> None:
    required = {"participant", "group", "value", *FEATURE_METADATA_COLUMNS}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Feature table is missing columns: {sorted(missing)}")
    duplicates = features.duplicated(["participant", "group", "feature"], keep=False)
    if duplicates.any():
        examples = features.loc[
            duplicates, ["participant", "group", "feature"]
        ].head()
        raise ValueError(
            "Feature table has duplicate participant-feature rows:\n"
            + examples.to_string(index=False)
        )


def _compute_patient_results(
    features: pd.DataFrame,
    normative_group: str,
    patient_group: str,
    patients: list[str],
    fdr_alpha: float,
    omitted_reference: str | None = None,
) -> pd.DataFrame:
    """Run the primary case pipeline, optionally omitting one reference case."""
    _validate_feature_table(features)
    controls = features[features["group"].eq(normative_group)].copy()
    if omitted_reference is not None:
        controls = controls[~controls["participant"].eq(omitted_reference)]
    cases = features[
        features["group"].eq(patient_group)
        & features["participant"].isin(patients)
    ].copy()
    metadata = features[FEATURE_METADATA_COLUMNS].drop_duplicates()

    rows: list[dict[str, object]] = []
    for meta in metadata.itertuples(index=False):
        control_values = controls.loc[
            controls["feature"].eq(meta.feature), "value"
        ].dropna().to_numpy(dtype=float)
        if len(control_values) < 2:
            continue
        reference_mean = float(control_values.mean())
        reference_sd = float(control_values.std(ddof=1))
        for case in cases[cases["feature"].eq(meta.feature)].itertuples(index=False):
            case_value = float(case.value)
            t_value, p_value = crawford_howell(case_value, control_values)
            rows.append(
                {
                    "participant": case.participant,
                    "domain": meta.domain,
                    "family": meta.family,
                    "feature": meta.feature,
                    "label": meta.label,
                    "unit": meta.unit,
                    "primary": bool(meta.primary),
                    "case_value": case_value,
                    "n_reference": len(control_values),
                    "reference_mean": reference_mean,
                    "reference_sd": reference_sd,
                    "case_minus_reference_mean": case_value - reference_mean,
                    "crawford_howell_t": t_value,
                    "crawford_howell_p": p_value,
                    "case_laterality": _case_laterality(meta.feature, case_value),
                }
            )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No patient sensitivity results were generated")
    results["p_fdr"] = np.nan
    for _, index in results.groupby("family").groups.items():
        results.loc[index, "p_fdr"] = benjamini_hochberg(
            results.loc[index, "crawford_howell_p"]
        )
    results["significant_nominal"] = results["crawford_howell_p"].lt(0.05)
    results["significant_fdr"] = results["p_fdr"].lt(float(fdr_alpha))
    results["family_test_count"] = results.groupby("family")["feature"].transform(
        "size"
    )
    if omitted_reference is not None:
        results.insert(0, "omitted_reference", omitted_reference)
    return results.sort_values(
        ["domain", "family", "participant", "feature"]
    ).reset_index(drop=True)


def reference_pseudocase_results(
    features: pd.DataFrame,
    normative_group: str,
    fdr_alpha: float,
) -> pd.DataFrame:
    """Treat each reference participant as a case against all remaining peers.

    The unadjusted p-value is the conventional leave-one-reference-out
    diagnostic requested for estimating how often a healthy reference
    participant would be labelled abnormal. The additional q-value corrects
    across features within a family for each pseudo-case; it is not identical
    to the manuscript correction, which pools four patient cases per family.
    """
    _validate_feature_table(features)
    controls = features[features["group"].eq(normative_group)].copy()
    metadata = features[FEATURE_METADATA_COLUMNS].drop_duplicates()
    rows: list[dict[str, object]] = []

    for meta in metadata.itertuples(index=False):
        feature_controls = controls[
            controls["feature"].eq(meta.feature)
        ].dropna(subset=["value"])
        if len(feature_controls) < 3:
            continue
        for pseudo_case in feature_controls.itertuples(index=False):
            remaining = feature_controls.loc[
                ~feature_controls["participant"].eq(pseudo_case.participant), "value"
            ].to_numpy(dtype=float)
            pseudo_value = float(pseudo_case.value)
            t_value, p_value = crawford_howell(pseudo_value, remaining)
            reference_mean = float(remaining.mean())
            rows.append(
                {
                    "pseudo_case": pseudo_case.participant,
                    "domain": meta.domain,
                    "family": meta.family,
                    "feature": meta.feature,
                    "label": meta.label,
                    "unit": meta.unit,
                    "primary": bool(meta.primary),
                    "pseudo_case_value": pseudo_value,
                    "n_reference_remaining": len(remaining),
                    "reference_mean": reference_mean,
                    "reference_sd": float(remaining.std(ddof=1)),
                    "case_minus_reference_mean": pseudo_value - reference_mean,
                    "crawford_howell_t": t_value,
                    "crawford_howell_p": p_value,
                }
            )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No reference pseudo-case results were generated")
    results["p_fdr_within_pseudocase_family"] = np.nan
    for _, index in results.groupby(["pseudo_case", "family"]).groups.items():
        results.loc[index, "p_fdr_within_pseudocase_family"] = benjamini_hochberg(
            results.loc[index, "crawford_howell_p"]
        )
    results["significant_nominal"] = results["crawford_howell_p"].lt(0.05)
    results["significant_fdr_within_pseudocase_family"] = results[
        "p_fdr_within_pseudocase_family"
    ].lt(float(fdr_alpha))
    results["pseudocase_family_test_count"] = results.groupby(
        ["pseudo_case", "family"]
    )["feature"].transform("size")
    return results.sort_values(
        ["domain", "family", "pseudo_case", "feature"]
    ).reset_index(drop=True)


def _reference_false_positive_summaries(
    pseudo_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_rows: list[dict[str, object]] = []
    for keys, sub in pseudo_results.groupby(
        ["domain", "family", "feature", "label", "primary"], sort=True
    ):
        domain, family, feature, label, primary = keys
        feature_rows.append(
            {
                "domain": domain,
                "family": family,
                "feature": feature,
                "label": label,
                "primary": primary,
                "n_pseudocases": len(sub),
                "nominal_abnormal_count": int(sub["significant_nominal"].sum()),
                "nominal_abnormal_rate": float(sub["significant_nominal"].mean()),
                "within_pseudocase_family_fdr_count": int(
                    sub["significant_fdr_within_pseudocase_family"].sum()
                ),
                "within_pseudocase_family_fdr_rate": float(
                    sub["significant_fdr_within_pseudocase_family"].mean()
                ),
                "minimum_p": float(sub["crawford_howell_p"].min()),
                "maximum_absolute_t": float(sub["crawford_howell_t"].abs().max()),
            }
        )
    feature_summary = pd.DataFrame(feature_rows)

    family_rows: list[dict[str, object]] = []
    for keys, sub in pseudo_results.groupby(["domain", "family", "primary"]):
        domain, family, primary = keys
        by_case = sub.groupby("pseudo_case").agg(
            any_nominal=("significant_nominal", "any"),
            any_fdr=("significant_fdr_within_pseudocase_family", "any"),
            nominal_count=("significant_nominal", "sum"),
        )
        family_rows.append(
            {
                "domain": domain,
                "family": family,
                "primary": primary,
                "n_pseudocases": len(by_case),
                "n_features": int(sub["feature"].nunique()),
                "n_tests": len(sub),
                "nominal_abnormal_count": int(sub["significant_nominal"].sum()),
                "nominal_abnormal_rate": float(sub["significant_nominal"].mean()),
                "pseudocases_with_any_nominal_abnormality": int(
                    by_case["any_nominal"].sum()
                ),
                "pseudocase_rate_with_any_nominal_abnormality": float(
                    by_case["any_nominal"].mean()
                ),
                "within_pseudocase_family_fdr_count": int(
                    sub["significant_fdr_within_pseudocase_family"].sum()
                ),
                "pseudocases_with_any_within_family_fdr_abnormality": int(
                    by_case["any_fdr"].sum()
                ),
            }
        )
    return feature_summary, pd.DataFrame(family_rows)


def patient_leave_one_reference_out_results(
    features: pd.DataFrame,
    normative_group: str,
    patient_group: str,
    patients: list[str],
    fdr_alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recompute every patient comparison after omitting each reference case."""
    baseline = _compute_patient_results(
        features,
        normative_group,
        patient_group,
        patients,
        fdr_alpha,
    )
    rows: list[pd.DataFrame] = []
    controls = features[features["group"].eq(normative_group)]
    for family in sorted(features["family"].unique()):
        family_features = features[features["family"].eq(family)].copy()
        family_controls = controls[controls["family"].eq(family)]
        reference_ids = sorted(family_controls["participant"].unique())
        for omitted in reference_ids:
            result = _compute_patient_results(
                family_features,
                normative_group,
                patient_group,
                patients,
                fdr_alpha,
                omitted_reference=omitted,
            )
            rows.append(result)
    leave_one_out = pd.concat(rows, ignore_index=True)

    summary_rows: list[dict[str, object]] = []
    key_columns = ["participant", "domain", "family", "feature"]
    for keys, sub in leave_one_out.groupby(key_columns, sort=True):
        participant, domain, family, feature = keys
        baseline_row = baseline[
            baseline["participant"].eq(participant)
            & baseline["domain"].eq(domain)
            & baseline["family"].eq(family)
            & baseline["feature"].eq(feature)
        ].iloc[0]
        nonzero_directions = np.sign(
            sub["case_minus_reference_mean"].to_numpy(dtype=float)
        )
        nonzero_directions = nonzero_directions[nonzero_directions != 0]
        summary_rows.append(
            {
                "participant": participant,
                "domain": domain,
                "family": family,
                "feature": feature,
                "label": baseline_row["label"],
                "primary": bool(baseline_row["primary"]),
                "baseline_case_value": float(baseline_row["case_value"]),
                "baseline_t": float(baseline_row["crawford_howell_t"]),
                "baseline_p": float(baseline_row["crawford_howell_p"]),
                "baseline_q": float(baseline_row["p_fdr"]),
                "baseline_significant_nominal": bool(
                    baseline_row["significant_nominal"]
                ),
                "baseline_significant_fdr": bool(baseline_row["significant_fdr"]),
                "n_reference_omissions": len(sub),
                "nominal_significant_omissions": int(
                    sub["significant_nominal"].sum()
                ),
                "nominal_significant_rate": float(
                    sub["significant_nominal"].mean()
                ),
                "fdr_significant_omissions": int(sub["significant_fdr"].sum()),
                "fdr_significant_rate": float(sub["significant_fdr"].mean()),
                "fdr_significant_in_every_omission": bool(
                    sub["significant_fdr"].all()
                ),
                "fdr_significant_in_any_omission": bool(
                    sub["significant_fdr"].any()
                ),
                "case_minus_reference_direction_stable": bool(
                    len(np.unique(nonzero_directions)) <= 1
                ),
                "minimum_t": float(sub["crawford_howell_t"].min()),
                "maximum_t": float(sub["crawford_howell_t"].max()),
                "minimum_p": float(sub["crawford_howell_p"].min()),
                "maximum_p": float(sub["crawford_howell_p"].max()),
                "minimum_q": float(sub["p_fdr"].min()),
                "maximum_q": float(sub["p_fdr"].max()),
                "minimum_reference_mean": float(sub["reference_mean"].min()),
                "maximum_reference_mean": float(sub["reference_mean"].max()),
                "minimum_reference_sd": float(sub["reference_sd"].min()),
                "maximum_reference_sd": float(sub["reference_sd"].max()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["robustness_classification"] = np.select(
        [
            summary["baseline_significant_fdr"]
            & summary["fdr_significant_in_every_omission"],
            summary["baseline_significant_fdr"],
            ~summary["baseline_significant_fdr"]
            & summary["fdr_significant_in_any_omission"],
        ],
        [
            "baseline FDR finding retained after every omission",
            "baseline FDR finding not retained after every omission",
            "not significant at baseline but significant after at least one omission",
        ],
        default="not FDR significant at baseline or after any omission",
    )
    return baseline, leave_one_out, summary


def build_spatial_gaze_features_for_scenario(
    gaze: pd.DataFrame,
    *,
    pixels_to_degrees: float,
    gaze_limit_degrees: float,
    central_half_width_degrees: float,
    include_outer_boundary: bool,
    include_central_boundary: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build spatial features under an explicit scale/boundary definition."""
    required = {"participant", "group", "gaze_laterality_px"}
    missing = required.difference(gaze.columns)
    if missing:
        raise ValueError(f"Gaze table is missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    for (participant, group), sub in gaze.groupby(["participant", "group"]):
        px = pd.to_numeric(sub["gaze_laterality_px"], errors="coerce").dropna()
        values_all = px * float(pixels_to_degrees)
        if include_outer_boundary:
            values = values_all[values_all.abs().le(gaze_limit_degrees)]
        else:
            values = values_all[values_all.abs().lt(gaze_limit_degrees)]
        if values.empty:
            continue

        if include_central_boundary:
            left_mask = values.lt(-central_half_width_degrees)
            center_mask = values.ge(-central_half_width_degrees) & values.le(
                central_half_width_degrees
            )
            right_mask = values.gt(central_half_width_degrees)
        else:
            left_mask = values.le(-central_half_width_degrees)
            center_mask = values.gt(-central_half_width_degrees) & values.lt(
                central_half_width_degrees
            )
            right_mask = values.ge(central_half_width_degrees)

        summary = {
            "gaze_mean_deg": float(values.mean()),
            "gaze_sd_deg": float(values.std(ddof=1)),
            "gaze_prop_left": float(left_mask.mean()),
            "gaze_prop_center": float(center_mask.mean()),
            "gaze_prop_right": float(right_mask.mean()),
            "gaze_left_minus_right": float(left_mask.mean() - right_mask.mean()),
            "gaze_median_deg": float(values.median()),
            "gaze_iqr_deg": float(values.quantile(0.75) - values.quantile(0.25)),
        }
        qc_rows.append(
            {
                "participant": participant,
                "group": group,
                "n_samples_total": len(values_all),
                "n_samples_in_window": len(values),
                "proportion_in_window": len(values) / len(values_all),
                "samples_exactly_on_outer_boundary": int(
                    np.isclose(
                        values_all.abs().to_numpy(dtype=float),
                        gaze_limit_degrees,
                        rtol=0,
                        atol=1e-12,
                    ).sum()
                ),
                "samples_exactly_on_central_boundary": int(
                    np.isclose(
                        values.abs().to_numpy(dtype=float),
                        central_half_width_degrees,
                        rtol=0,
                        atol=1e-12,
                    ).sum()
                ),
            }
        )
        for family, feature, label, unit, description, primary in SPATIAL_GAZE_DEFINITIONS:
            directional = {
                "gaze_mean_deg": "Negative = leftward; positive = rightward.",
                "gaze_left_minus_right": "Positive = leftward; negative = rightward.",
                "gaze_median_deg": "Negative = leftward; positive = rightward.",
            }.get(feature, "Not a signed laterality measure.")
            rows.append(
                {
                    "participant": participant,
                    "group": group,
                    "domain": "gaze",
                    "family": family,
                    "feature": feature,
                    "label": label,
                    "unit": unit,
                    "value": summary[feature],
                    "description": description,
                    "directional_interpretation": directional,
                    "primary": primary,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(qc_rows)


def spatial_gaze_boundary_sensitivity(
    gaze: pd.DataFrame,
    config: dict[str, Any],
    sensitivity_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenarios = sensitivity_config["spatial_gaze_scenarios"]
    baseline_scenario = sensitivity_config["baseline_scenario"]
    if sum(s["scenario"] == baseline_scenario for s in scenarios) != 1:
        raise ValueError("baseline_scenario must identify exactly one scenario")

    result_frames: list[pd.DataFrame] = []
    qc_frames: list[pd.DataFrame] = []
    definition_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        scale = scenario.get("pixels_to_degrees")
        if scale is None:
            scale = float(config["pixels_to_degrees"])
        outer = scenario.get("gaze_limit_degrees")
        if outer is None:
            outer = float(config["gaze_limit_degrees"])
        central = scenario.get("central_half_width_degrees")
        if central is None:
            central = float(config["gaze_central_half_width_degrees"])
        include_outer = bool(scenario.get("include_outer_boundary", True))
        include_central = bool(scenario.get("include_central_boundary", True))
        scenario_features, scenario_qc = build_spatial_gaze_features_for_scenario(
            gaze,
            pixels_to_degrees=float(scale),
            gaze_limit_degrees=float(outer),
            central_half_width_degrees=float(central),
            include_outer_boundary=include_outer,
            include_central_boundary=include_central,
        )
        scenario_results = _compute_patient_results(
            scenario_features,
            config["normative_group"],
            config["patient_group"],
            config["patients"],
            float(config["fdr_alpha"]),
        )
        scenario_results.insert(0, "scenario", scenario["scenario"])
        scenario_qc.insert(0, "scenario", scenario["scenario"])
        result_frames.append(scenario_results)
        qc_frames.append(scenario_qc)
        definition_rows.append(
            {
                "scenario": scenario["scenario"],
                "description": scenario["description"],
                "pixels_to_degrees": float(scale),
                "gaze_limit_degrees": float(outer),
                "central_half_width_degrees": float(central),
                "include_outer_boundary": include_outer,
                "include_central_boundary": include_central,
                "is_baseline": scenario["scenario"] == baseline_scenario,
            }
        )
    results = pd.concat(result_frames, ignore_index=True)
    qc = pd.concat(qc_frames, ignore_index=True)
    definitions = pd.DataFrame(definition_rows)

    baseline = results[results["scenario"].eq(baseline_scenario)][
        [
            "participant",
            "family",
            "feature",
            "case_value",
            "case_minus_reference_mean",
            "p_fdr",
            "significant_fdr",
        ]
    ].rename(
        columns={
            "case_value": "baseline_case_value",
            "case_minus_reference_mean": "baseline_case_minus_reference_mean",
            "p_fdr": "baseline_q",
            "significant_fdr": "baseline_significant_fdr",
        }
    )
    results = results.merge(
        baseline, on=["participant", "family", "feature"], how="left", validate="many_to_one"
    )
    results["fdr_classification_matches_baseline"] = results[
        "significant_fdr"
    ].eq(results["baseline_significant_fdr"])
    results["case_minus_reference_direction_matches_baseline"] = np.sign(
        results["case_minus_reference_mean"]
    ).eq(np.sign(results["baseline_case_minus_reference_mean"]))

    summary_rows: list[dict[str, object]] = []
    for keys, sub in results.groupby(
        ["participant", "domain", "family", "feature", "label", "primary"],
        sort=True,
    ):
        participant, domain, family, feature, label, primary = keys
        baseline_row = sub[sub["scenario"].eq(baseline_scenario)].iloc[0]
        summary_rows.append(
            {
                "participant": participant,
                "domain": domain,
                "family": family,
                "feature": feature,
                "label": label,
                "primary": primary,
                "baseline_case_value": baseline_row["case_value"],
                "baseline_q": baseline_row["p_fdr"],
                "baseline_significant_fdr": baseline_row["significant_fdr"],
                "n_scenarios": len(sub),
                "fdr_significant_scenarios": int(sub["significant_fdr"].sum()),
                "fdr_classification_consistent_across_scenarios": bool(
                    sub["fdr_classification_matches_baseline"].all()
                ),
                "case_minus_reference_direction_consistent_across_scenarios": bool(
                    sub["case_minus_reference_direction_matches_baseline"].all()
                ),
                "minimum_case_value": float(sub["case_value"].min()),
                "maximum_case_value": float(sub["case_value"].max()),
                "minimum_q": float(sub["p_fdr"].min()),
                "maximum_q": float(sub["p_fdr"].max()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    changes = results[
        ~results["scenario"].eq(baseline_scenario)
        & ~results["fdr_classification_matches_baseline"]
    ].copy()
    return definitions, qc, results, summary, changes


def run_sensitivity_analyses(
    config: dict[str, Any],
    sensitivity_config: dict[str, Any],
    features_path: Path,
    gaze_path: Path,
) -> dict[str, Path]:
    """Run sensitivity analyses from existing post-CV/analysis-ready tables."""
    features = drop_excluded_controls(pd.read_csv(features_path), config)
    gaze = drop_excluded_controls(read_gaze(gaze_path, config), config)
    output_dir = config["results_dir"] / "sensitivity"
    output_dir.mkdir(parents=True, exist_ok=True)

    pseudo = reference_pseudocase_results(
        features, config["normative_group"], float(config["fdr_alpha"])
    )
    pseudo_feature, pseudo_family = _reference_false_positive_summaries(pseudo)
    baseline, patient_loo, patient_summary = patient_leave_one_reference_out_results(
        features,
        config["normative_group"],
        config["patient_group"],
        config["patients"],
        float(config["fdr_alpha"]),
    )
    baseline_status = baseline[
        ["participant", "domain", "family", "feature", "significant_fdr"]
    ].rename(columns={"significant_fdr": "baseline_significant_fdr"})
    patient_status_changes = patient_loo.merge(
        baseline_status,
        on=["participant", "domain", "family", "feature"],
        how="left",
        validate="many_to_one",
    )
    patient_status_changes = patient_status_changes[
        patient_status_changes["significant_fdr"].ne(
            patient_status_changes["baseline_significant_fdr"]
        )
    ].copy()
    definitions, boundary_qc, boundary_results, boundary_summary, boundary_changes = (
        spatial_gaze_boundary_sensitivity(gaze, config, sensitivity_config)
    )

    paths = {
        "reference_pseudocases": output_dir / "reference_pseudocases_all.csv",
        "reference_pseudocase_feature_summary": output_dir
        / "reference_pseudocase_feature_summary.csv",
        "reference_pseudocase_family_summary": output_dir
        / "reference_pseudocase_family_summary.csv",
        "patient_baseline_recomputed": output_dir / "patient_baseline_recomputed.csv",
        "patient_leave_one_reference_out": output_dir
        / "patient_leave_one_reference_out_all.csv",
        "patient_leave_one_reference_out_summary": output_dir
        / "patient_leave_one_reference_out_summary.csv",
        "patient_leave_one_reference_out_changes": output_dir
        / "patient_leave_one_reference_out_significance_changes.csv",
        "spatial_scenario_definitions": output_dir
        / "spatial_gaze_scenario_definitions.csv",
        "spatial_boundary_qc": output_dir / "spatial_gaze_boundary_qc.csv",
        "spatial_boundary_results": output_dir
        / "spatial_gaze_boundary_results_all.csv",
        "spatial_boundary_summary": output_dir
        / "spatial_gaze_boundary_summary.csv",
        "spatial_boundary_changes": output_dir
        / "spatial_gaze_boundary_significance_changes.csv",
        "summary": output_dir / "sensitivity_summary.json",
    }
    pseudo.to_csv(paths["reference_pseudocases"], index=False)
    pseudo_feature.to_csv(paths["reference_pseudocase_feature_summary"], index=False)
    pseudo_family.to_csv(paths["reference_pseudocase_family_summary"], index=False)
    baseline.to_csv(paths["patient_baseline_recomputed"], index=False)
    patient_loo.to_csv(paths["patient_leave_one_reference_out"], index=False)
    patient_summary.to_csv(
        paths["patient_leave_one_reference_out_summary"], index=False
    )
    patient_status_changes.to_csv(
        paths["patient_leave_one_reference_out_changes"], index=False
    )
    definitions.to_csv(paths["spatial_scenario_definitions"], index=False)
    boundary_qc.to_csv(paths["spatial_boundary_qc"], index=False)
    boundary_results.to_csv(paths["spatial_boundary_results"], index=False)
    boundary_summary.to_csv(paths["spatial_boundary_summary"], index=False)
    boundary_changes.to_csv(paths["spatial_boundary_changes"], index=False)

    baseline_reported = baseline
    patient_summary_reported = patient_summary
    baseline_sig_reported = patient_summary_reported[
        patient_summary_reported["baseline_significant_fdr"]
    ]
    baseline_sig_primary = baseline_sig_reported[baseline_sig_reported["primary"]]
    baseline_sig_exploratory = baseline_sig_reported[
        ~baseline_sig_reported["primary"]
    ]
    pseudo_reported = pseudo
    pseudo_primary = pseudo_reported[pseudo_reported["primary"]]
    boundary_baseline = boundary_summary[boundary_summary["baseline_significant_fdr"]]
    boundary_baseline_primary = boundary_baseline[boundary_baseline["primary"]]
    baseline_reproduction: dict[str, object] = {
        "comparison_available": False,
        "row_count_matches": None,
        "maximum_absolute_t_difference": None,
        "maximum_absolute_p_difference": None,
        "maximum_absolute_q_difference": None,
        "fdr_classification_mismatches": None,
    }
    primary_results_path = (
        config["results_dir"] / "tables" / "single_case_results_all.csv"
    )
    if primary_results_path.exists():
        primary_results = pd.read_csv(primary_results_path)
        keys = ["participant", "domain", "family", "feature"]
        comparison = primary_results.merge(
            baseline,
            on=keys,
            suffixes=("_primary", "_recomputed"),
            how="inner",
            validate="one_to_one",
        )
        baseline_reproduction = {
            "comparison_available": True,
            "row_count_matches": bool(
                len(comparison) == len(primary_results) == len(baseline)
            ),
            "maximum_absolute_t_difference": float(
                (
                    comparison["crawford_howell_t_primary"]
                    - comparison["crawford_howell_t_recomputed"]
                ).abs().max()
            ),
            "maximum_absolute_p_difference": float(
                (
                    comparison["crawford_howell_p_primary"]
                    - comparison["crawford_howell_p_recomputed"]
                ).abs().max()
            ),
            "maximum_absolute_q_difference": float(
                (
                    comparison["p_fdr_primary"]
                    - comparison["p_fdr_recomputed"]
                ).abs().max()
            ),
            "fdr_classification_mismatches": int(
                comparison["significant_fdr_primary"].ne(
                    comparison["significant_fdr_recomputed"]
                ).sum()
            ),
        }
    summary_payload = {
        "inputs": {
            "analysis_ready_features": features_path.name,
            "gaze_data": gaze_path.name,
        },
        "reference_pseudocases": {
            "tests": int(len(pseudo)),
            "nominal_abnormal_count": int(pseudo["significant_nominal"].sum()),
            "nominal_abnormal_rate": float(pseudo["significant_nominal"].mean()),
            "within_pseudocase_family_fdr_count": int(
                pseudo["significant_fdr_within_pseudocase_family"].sum()
            ),
            "reported_scope": {
                "tests": int(len(pseudo_reported)),
                "nominal_abnormal_count": int(
                    pseudo_reported["significant_nominal"].sum()
                ),
                "nominal_abnormal_rate": float(
                    pseudo_reported["significant_nominal"].mean()
                ),
            },
            "primary_scope": {
                "tests": int(len(pseudo_primary)),
                "nominal_abnormal_count": int(
                    pseudo_primary["significant_nominal"].sum()
                ),
                "nominal_abnormal_rate": float(
                    pseudo_primary["significant_nominal"].mean()
                ),
            },
            "interpretation": "Descriptive internal calibration; pseudo-case tests are dependent and q-values are corrected within one pseudo-case rather than across four patients.",
        },
        "patient_leave_one_reference_out": {
            "baseline_fdr_findings_all_computed_families": int(
                baseline["significant_fdr"].sum()
            ),
            "baseline_fdr_findings_reported_scope": int(
                baseline_reported["significant_fdr"].sum()
            ),
            "reported_scope_findings_retained_after_every_omission": int(
                baseline_sig_reported["fdr_significant_in_every_omission"].sum()
            ),
            "reported_scope_findings_not_retained_after_every_omission": int(
                (~baseline_sig_reported["fdr_significant_in_every_omission"]).sum()
            ),
            "primary_findings_retained_after_every_omission": int(
                baseline_sig_primary["fdr_significant_in_every_omission"].sum()
            ),
            "primary_findings_total": int(len(baseline_sig_primary)),
            "exploratory_findings_retained_after_every_omission": int(
                baseline_sig_exploratory[
                    "fdr_significant_in_every_omission"
                ].sum()
            ),
            "exploratory_findings_total": int(len(baseline_sig_exploratory)),
            "reported_scope_nonbaseline_findings_emerging_after_any_omission": int(
                (
                    ~patient_summary_reported["baseline_significant_fdr"]
                    & patient_summary_reported["fdr_significant_in_any_omission"]
                ).sum()
            ),
            "significance_change_rows": int(len(patient_status_changes)),
        },
        "baseline_reproduction": baseline_reproduction,
        "spatial_gaze_scenarios": {
            "n_scenarios": int(definitions.shape[0]),
            "baseline_fdr_findings": int(boundary_baseline.shape[0]),
            "baseline_findings_significant_in_every_scenario": int(
                boundary_baseline["fdr_classification_consistent_across_scenarios"].sum()
            ),
            "baseline_primary_findings": int(len(boundary_baseline_primary)),
            "baseline_primary_findings_significant_in_every_scenario": int(
                boundary_baseline_primary[
                    "fdr_classification_consistent_across_scenarios"
                ].sum()
            ),
            "patient_feature_classification_changes": int(len(boundary_changes)),
            "exact_outer_boundary_samples_across_baseline": int(
                boundary_qc.loc[
                    boundary_qc["scenario"].eq(
                        sensitivity_config["baseline_scenario"]
                    ),
                    "samples_exactly_on_outer_boundary",
                ].sum()
            ),
            "exact_central_boundary_samples_across_baseline": int(
                boundary_qc.loc[
                    boundary_qc["scenario"].eq(
                        sensitivity_config["baseline_scenario"]
                    ),
                    "samples_exactly_on_central_boundary",
                ].sum()
            ),
        },
        "limitations": [
            "The shared gaze table does not contain framewise plate width, camera intrinsics, or undistorted coordinates; plate-width normalization and calibrated nonlinear angle conversion cannot be tested.",
            "Changing a constant pixel-to-degree coefficient is a numerical sensitivity check, not a substitute for camera calibration.",
            "The boundary scenarios assess robustness to reasonable analytic choices but were specified after the primary results and are not independent confirmatory tests.",
        ],
    }
    paths["summary"].write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return paths
