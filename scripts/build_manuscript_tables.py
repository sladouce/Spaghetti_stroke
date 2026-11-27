"""Tables 2, S3, S5, S6 and S7, formatted as printed in the manuscript.

Inputs (written by run_analysis.py, run_sensitivity.py and build_reporting_statistics.py)
    results/tables/single_case_results_reporting.csv
    results/features/meal_features_wide.csv
    results/complete_motion/tables/single_case_results_all.csv   (Table S6 only)
    results/sensitivity/spatial_gaze_boundary_results_all.csv     (Table S7 only)
Outputs
    results/manuscript_tables/table_2.csv, table_s3.csv, table_s5.csv, table_s6.csv, table_s7.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import shapiro, skew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.config import load_config  # noqa: E402

MINUS = "−"
# feature, Table 2 label, Table S3/S5 label, kind
MEASURES = [
    ("gaze_mean_deg", "Mean gaze laterality (°)", "Mean gaze laterality (°)", "deg"),
    ("gaze_sd_deg", "SD of gaze laterality (°)", "SD of gaze laterality (°)", "deg"),
    ("gaze_prop_left", "Left region (%)", "Left-region proportion", "prop"),
    ("gaze_prop_center", "Central region (%)", "Central-region proportion", "prop"),
    ("gaze_prop_right", "Right region (%)", "Right-region proportion", "prop"),
    ("gaze_left_minus_right", "Laterality index (left − right)", "Laterality index (left − right)", "index"),
    ("gaze_median_deg", None, "Median gaze laterality (°)", "deg"),
    ("gaze_iqr_deg", None, "Interquartile range (°)", "deg"),
]
TABLE_S3_ORDER = ["gaze_mean_deg", "gaze_median_deg", "gaze_sd_deg", "gaze_iqr_deg", "gaze_prop_left",
                  "gaze_prop_center", "gaze_prop_right", "gaze_left_minus_right"]
SHORT = {"gaze_mean_deg": "Mean gaze laterality", "gaze_median_deg": "Median gaze laterality",
         "gaze_prop_left": "Left-region proportion", "gaze_prop_center": "Central-region proportion",
         "gaze_prop_right": "Right-region proportion", "gaze_left_minus_right": "Laterality index",
         "gaze_sd_deg": "SD of gaze laterality", "gaze_iqr_deg": "Interquartile range"}
SCENARIOS = {  # scenario id -> printed definition and boundary handling
    "primary_definition": ("Primary definition", "Included"),
    "strict_boundary_assignment": ("Boundary gaze samples excluded or assigned laterally", "Excluded"),
    "central_7_5_degrees": ("Narrower central region", "Included"),
    "central_12_5_degrees": ("Wider central region", "Included"),
    "outer_40_degrees": ("Narrower analysis window", "Included"),
    "outer_45_degrees": ("Narrower analysis window", "Included"),
    "linear_95_degrees_over_1920_pixels": ("Alternative pixel-to-degree conversion", "Included"),
}


def signed(value: float, decimals: int) -> str:
    """Format with a typographic minus; values that round to zero are printed without a sign."""
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = f"{0:.{decimals}f}"
    return text.replace("-", MINUS)


def p_text(value: float) -> str:
    return "< .001" if value < 0.0005 else f"{value:.3f}".lstrip("0")


def percent_text(value: float) -> str:
    return "< .001" if value < 0.001 else f"{value:.3f}"


def value_text(value: float, kind: str) -> str:
    """Gaze laterality in degrees of visual angle, proportions as percentages."""
    if kind == "deg":
        return signed(value, 1)
    if kind == "prop":
        return signed(value * 100, 1)
    return signed(value, 3)


def table_2(results: pd.DataFrame, patients: list[str]) -> pd.DataFrame:
    rows = []
    for feature, label, _, kind in MEASURES:
        if label is None:
            continue
        block = results[results["feature"] == feature].set_index("participant")
        first = block.iloc[0]
        row = {"Measure": label, "Comparison M (SD)":
               f"{value_text(first['control_mean'], kind)} ({value_text(first['control_sd'], kind)})"}
        for patient in patients:
            r = block.loc[patient]
            star = "*" if r["p_fdr"] < 0.05 else ""
            row[patient] = (f"{value_text(r['case_value'], kind)}{star} "
                            f"(z = {signed(r['descriptive_z'], 2)}, q {'<' if r['p_fdr'] < 0.0005 else '='} "
                            f"{p_text(r['p_fdr']).replace('< ', '')})")
        rows.append(row)
    return pd.DataFrame(rows)


def table_s3(wide: pd.DataFrame, config: dict) -> pd.DataFrame:
    comparison = wide[(wide["group"] == config["normative_group"])
                      & ~wide["participant"].isin(config["excluded_controls"])]
    assert len(comparison) == config["expected_normative_n"]
    kinds = {feature: kind for feature, _, _, kind in MEASURES}
    labels = {feature: label for feature, _, label, _ in MEASURES}
    rows = []
    for feature in TABLE_S3_ORDER:
        values = comparison[feature].to_numpy()
        fmt = (lambda v: signed(v, 1)) if kinds[feature] == "deg" else (lambda v: signed(v, 3))
        label = labels[feature].replace("Laterality index (left − right)", "Laterality index")
        rows.append({"Measure": label, "Mean": fmt(values.mean()), "SD": fmt(values.std(ddof=1)),
                     "Range": f"{fmt(values.min())} to {fmt(values.max())}",
                     "Skewness": signed(float(skew(values, bias=False)), 2),
                     "Shapiro–Wilk p": p_text(float(shapiro(values).pvalue))})
    return pd.DataFrame(rows)


def table_s5(results: pd.DataFrame, patients: list[str]) -> pd.DataFrame:
    rows = []
    for patient in patients:
        block = results[results["participant"] == patient].set_index("feature")
        for feature, _, label, _ in MEASURES:
            r = block.loc[feature]
            rows.append({"Patient": patient, "Measure": label, "t": signed(r["crawford_howell_t"], 2),
                         "p": p_text(r["crawford_howell_p"]), "q": p_text(r["p_fdr"]),
                         "zcc [95% CI]": f"{signed(r['z_cc'], 2)} [{signed(r['z_cc_ci_lower'], 2)}, "
                                         f"{signed(r['z_cc_ci_upper'], 2)}]",
                         "Estimated tail % [95% CI]":
                             f"{percent_text(r['abnormality_percent'])} "
                             f"[{percent_text(r['abnormality_ci_lower_percent'])}, "
                             f"{percent_text(r['abnormality_ci_upper_percent'])}]"})
    return pd.DataFrame(rows)


def table_s6(results: pd.DataFrame, complete: pd.DataFrame) -> pd.DataFrame:
    significant = results[results["significant_fdr"]].copy()
    significant["measure"] = significant["feature"].map(SHORT)
    rows = []
    for record in significant.sort_values(["participant", "measure"]).itertuples(index=False):
        other = complete[(complete["participant"] == record.participant)
                         & (complete["feature"] == record.feature)].iloc[0]
        rows.append({"Measure": record.measure, "Patient": record.participant,
                     "t (21)": signed(record.crawford_howell_t, 2), "q (21)": p_text(record.p_fdr),
                     "z (21)": signed(record.descriptive_z, 2),
                     "t (19)": signed(other["crawford_howell_t"], 2), "q (19)": p_text(other["p_fdr"]),
                     "z (19)": signed(other["descriptive_z"], 2)})
    return pd.DataFrame(rows)


def table_s7(results: pd.DataFrame, scenarios: pd.DataFrame, config: dict) -> pd.DataFrame:
    sensitivity = json.loads((ROOT / "config" / "sensitivity.json").read_text(encoding="utf-8"))
    findings = results[results["significant_fdr"]][["participant", "feature"]]
    retained = scenarios.merge(findings, on=["participant", "feature"]).groupby("scenario")["significant_fdr"].sum()
    rows = []
    for spec in sensitivity["spatial_gaze_scenarios"]:
        name, boundary = SCENARIOS[spec["scenario"]]
        central = spec["central_half_width_degrees"] or config["gaze_central_half_width_degrees"]
        window = spec["gaze_limit_degrees"] or config["gaze_limit_degrees"]
        scale = spec["pixels_to_degrees"] or config["pixels_to_degrees"]
        rows.append({"Definition": name, "Central region": f"±{central:g}°",
                     "Analysis window": f"±{window:g}°",
                     "Scale (°/pixel)": f"{scale:.4f}",
                     "Boundary gaze samples": boundary,
                     "Corrected findings retained": f"{int(retained[spec['scenario']])} of {len(findings)}"})
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.json")
    complete_config = load_config(ROOT / "config" / "analysis_complete_motion.json")
    results = pd.read_csv(config["results_dir"] / "tables" / "single_case_results_reporting.csv")
    wide = pd.read_csv(config["analysis_ready_dir"] / "meal_features_wide.csv")
    complete = pd.read_csv(complete_config["results_dir"] / "tables" / "single_case_results_all.csv")
    scenarios = pd.read_csv(config["results_dir"] / "sensitivity" / "spatial_gaze_boundary_results_all.csv")

    out = config["results_dir"] / "manuscript_tables"
    out.mkdir(parents=True, exist_ok=True)
    tables = {"table_2": table_2(results, config["patients"]), "table_s3": table_s3(wide, config),
              "table_s5": table_s5(results, config["patients"]), "table_s6": table_s6(results, complete),
              "table_s7": table_s7(results, scenarios, config)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
        print(f"\n{name}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
