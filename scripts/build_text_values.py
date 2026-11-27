"""Table S8 and the numbers reported in the text that no table contains.

Run after every other analysis script (scripts/run_all.py gives the order).

Outputs
    results/manuscript_tables/table_s8.csv   gaze availability and gaps in the patient recordings
    results/manuscript_text_values.csv       one row per reported number: section, quantity, value
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.config import load_config, read_gaze  # noqa: E402
from meal_single_case.reporting import p_text, signed  # noqa: E402

EN_DASH = "–"


def value_range(values: pd.Series, decimals: int) -> str:
    return f"{values.min():.{decimals}f}{EN_DASH}{values.max():.{decimals}f}"


def r_text(value: float) -> str:
    """Correlation as printed: two decimals, no leading zero, typographic minus."""
    return signed(value, 2).replace("0.", ".")


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.json")
    files = config["data_files"]
    tables = config["results_dir"] / "tables"
    gaze = read_gaze(files["gaze"], config)
    quality = pd.read_csv(files["gaze_stream_quality"])
    sync = pd.read_csv(files["motion_synchronisation"])
    comparison_group, patient_group = config["normative_group"], config["patient_group"]
    rows = []

    def add(section: str, quantity: str, value: str) -> None:
        rows.append({"section": section, "quantity": quantity, "value": value})

    # 2.4: intervals of unchanged plate centre and the analysis window
    limit = config["stale_plate_threshold_s"]
    kept = gaze["plate_centre_unchanged_s"] <= limit
    retained = kept.groupby(gaze["participant"]).mean()
    add("2.4", "gaze samples removed by the 5-s rule (%)", f"{(1 - kept.mean()) * 100:.1f}")
    add("2.4", "recordings unaffected by the 5-s rule", f"{int((retained == 1).sum())} of {len(retained)}")
    add("2.4", "lowest share of gaze samples kept (%)", f"{retained.min() * 100:.1f}")
    beyond = gaze.loc[kept, "gaze_laterality_deg"].abs() > config["gaze_limit_degrees"]
    add("2.4", "gaze samples beyond ±47.5° (%)", f"{beyond.mean() * 100:.1f}")
    analysed = gaze[kept & (gaze["gaze_laterality_deg"].abs() <= config["gaze_limit_degrees"])]

    # 3.1 and Table S8: data quality
    quality["valid_percent"] = quality["valid_samples"] / quality["gaze_samples"] * 100
    quality["frames_percent"] = quality["participant"].map(gaze.groupby("participant").size()) \
        / quality["video_frames"] * 100
    quality["analysed_percent"] = quality["participant"].map(analysed.groupby("participant").size()) \
        / quality["video_frames"] * 100
    for group, name in ((comparison_group, "comparison"), (patient_group, "patients")):
        block = quality[quality["group"] == group]
        add("3.1", f"analysed interval, {name} (s)", value_range(block["analysed_duration_s"], 1))
        add("3.1", f"frames with gaze laterality, {name} (%)", value_range(block["frames_percent"], 1))
        add("3.1", f"frames analysed after the exclusions, {name} (%)", value_range(block["analysed_percent"], 1))
    valid = quality.loc[quality["group"] == comparison_group, "valid_percent"]
    add("Table S8", "valid gaze samples, comparison (%)", f"{valid.min():.1f} to {valid.max():.1f}")
    s8 = quality[quality["group"] == patient_group].set_index("participant").loc[config["patients"]]
    table_s8 = pd.DataFrame({
        "Patient": s8.index, "Valid gaze (%)": [f"{v:.1f}" for v in s8["valid_percent"]],
        "Gaps (n)": [f"{v:,}" for v in s8["gaps_n"]],
        "Median gap (s)": [f"{v:.3f}" for v in s8["gap_median_s"]],
        "95th percentile (s)": [f"{v:.2f}" for v in s8["gap_p95_s"]],
        "Longest gap (s)": [f"{v:.2f}" for v in s8["gap_longest_s"]],
        "Gaps > 1 s (n)": [str(v) for v in s8["gaps_over_1s_n"]]})
    out = config["results_dir"] / "manuscript_tables"
    out.mkdir(parents=True, exist_ok=True)
    table_s8.to_csv(out / "table_s8.csv", index=False, encoding="utf-8")

    # 3.2: spread of Patient 3's gaze
    results = pd.read_csv(tables / "single_case_results_all.csv")
    iqr = results[(results["participant"] == "Patient 3") & (results["feature"] == "gaze_iqr_deg")].iloc[0]
    add("3.2", "Patient 3: interquartile range (°)", f"{iqr['case_value']:.1f}")

    # 3.3: eye and head contributions
    components = pd.read_csv(tables / "eye_head_components_tests.csv")
    for label, name in (("Head direction relative to the plate", "head direction"),
                        ("Eye-in-head position", "eye-in-head position")):
        block = components[components["component"] == label]
        add("3.3", f"comparison {name}: M (SD) (°)",
            f"{signed(block['comparison_mean'].iloc[0], 1, plus=True)} ({block['comparison_sd'].iloc[0]:.1f})")
    gaze_difference = components[components["component"] == "Gaze laterality"].set_index("participant")["difference"]
    for patient in config["patients"]:
        for label, name in (("Head direction relative to the plate", "head direction"),
                            ("Eye-in-head position", "eye-in-head position")):
            r = components[(components["component"] == label) & (components["participant"] == patient)].iloc[0]
            add("3.3", f"{patient}, {name}: value (°); t; p",
                f"{signed(r['value'], 1, plus=True)}; {signed(r['t'], 2)}; {p_text(r['p'])}")
        head = components[(components["component"] == "Head direction relative to the plate")
                          & (components["participant"] == patient)].iloc[0]
        add("3.3", f"{patient}, head direction: q", p_text(head["q"]))
        add("3.3", f"{patient}, head direction: distance from the comparison mean (°)", f"{abs(head['difference']):.1f}")
        add("3.3", f"{patient}: share of the difference in gaze laterality due to head direction (%)",
            f"{head['difference'] / gaze_difference[patient] * 100:.0f}")

    # 3.4: leave-one-out, alternative region definitions, first 200 s and constant offset
    findings = results[results["significant_fdr"]][["participant", "feature"]]
    loo = pd.read_csv(config["results_dir"] / "sensitivity" / "patient_leave_one_reference_out_summary.csv")
    loo = loo.merge(findings, on=["participant", "feature"])
    add("3.4", "findings significant after every single omission; largest q",
        f"{int(loo['fdr_significant_in_every_omission'].sum())} of {len(findings)}; {p_text(loo['maximum_q'].max())}")
    scenarios = pd.read_csv(config["results_dir"] / "sensitivity" / "spatial_gaze_boundary_results_all.csv")
    central = scenarios[(scenarios["participant"] == "Patient 2") & (scenarios["feature"] == "gaze_prop_center")]
    central = central.set_index("scenario")["p_fdr"]
    add("3.4", "Patient 2 central region, central region ±12.5° (q)", p_text(central["central_12_5_degrees"]))
    add("3.4", "Patient 2 central region, alternative pixel-to-degree conversion (q)",
        p_text(central["linear_95_degrees_over_1920_pixels"]))
    early = pd.read_csv(tables / "first_200s_results.csv")
    add("3.4", "first 200 s: differences significant after correction (of the ten)",
        f"{int(early.merge(findings, on=['participant', 'feature'])['significant'].sum())} of {len(findings)}")
    for patient in ("Patient 2", "Patient 3"):
        r = early[(early["participant"] == patient) & (early["feature"] == "gaze_mean_deg")].iloc[0]
        add("3.4", f"{patient}, first 200 s: mean gaze laterality (°); t; q",
            f"{signed(r['value'], 1, plus=True)}; {signed(r['t'], 2)}; {p_text(r['q'])}")
    offsets = pd.read_csv(tables / "offset_sensitivity.csv")
    for patient in ("Patient 2", "Patient 3"):
        own = offsets[offsets["participant"] == patient]
        add("3.4", f"{patient}: difference in mean gaze laterality from the comparison mean (°)",
            f"{abs(own['difference_from_comparison_mean_deg'].iloc[0]):.1f}")

    # Supplementary Methods A
    longest = gaze.groupby("participant")["plate_centre_unchanged_s"].max()
    add("Supp. A", "longest interval of unchanged plate centre (s)", f"{longest.max():.2f}")
    add("Supp. A", "median of each recording's longest interval (s)", f"{longest.median():.2f}")
    on_plate = analysed[(analysed["object_under_gaze"] == "plate") & (analysed["group"] == comparison_group)]
    share = (on_plate["gaze_laterality_deg"].abs() <= config["gaze_central_half_width_degrees"]) \
        .groupby(on_plate["participant"]).mean() * 100
    add("Supp. A", "gaze samples within the plate bounding box that lie in the central region, "
        "comparison mean (range) (%)", f"{share.mean():.0f} ({share.min():.0f}{EN_DASH}{share.max():.0f})")

    # Supplementary Methods B
    add("Supp. B", "clock fit residual, median (max) (ms)",
        f"{sync['clock_fit_residual_ms'].median():.1f} ({sync['clock_fit_residual_ms'].max():.1f})")
    add("Supp. B", "largest difference between clock anchors (s)", f"{sync['clock_anchor_difference_s'].abs().max():.2f}")
    add("Supp. B", "motion coverage of the gaze interval, minimum and median (%)",
        f"{sync['gaze_interval_covered'].min() * 100:.0f}; {sync['gaze_interval_covered'].median() * 100:.0f}")
    standing = sync[sync["standing_posture_detected"]]
    add("Supp. B", "standing posture identified: patients; comparison participants",
        f"{(standing['group'] == patient_group).sum()}; {(standing['group'] == comparison_group).sum()}")
    planarity = sync["forward_axis_planarity"] * 100
    add("Supp. B", "forward axis: variance in trunk tilt, median (range) (%)",
        f"{planarity.median():.0f} ({planarity.min():.0f}{EN_DASH}{planarity.max():.0f})")
    axis = sync["forward_axis_split_half_difference_deg"]
    add("Supp. B", "forward axis: split-half difference, median (IQR) (degrees)",
        f"{axis.median():.0f} ({axis.quantile(0.25):.0f}{EN_DASH}{axis.quantile(0.75):.0f})")
    add("Supp. B", "forward axis: recordings with a split-half difference above 30 degrees; direction reversed",
        f"{int((axis > 30).sum())}; {int((~sync['forward_axis_direction_consistent']).sum())} of {len(sync)}")
    add("Supp. B", "forward axis: Patient 4 split-half difference (degrees)",
        f"{sync.set_index('participant').loc['Patient 4', 'forward_axis_split_half_difference_deg']:.0f}")
    movement = pd.read_csv(tables / "head_trunk_movement.csv")
    add("Supp. B", "Table S4: smallest q", p_text(movement["q"].min()))
    for record in movement[movement["p"] < 0.05].sort_values(["participant", "window"]).itertuples(index=False):
        add("Supp. B", f"{record.participant}, {record.angle} {record.estimator}, {record.window}: z; p; q",
            f"{signed(record.z, 2)}; {p_text(record.p)}; {p_text(record.q)}")
    check = pd.read_csv(tables / "imu_vs_camera_check.csv")
    check = check[check["group"] == comparison_group]
    pitch = check["abs_r_head_pitch_plate_vertical"]
    add("Supp. B", "|r| head pitch with vertical plate position, comparison median (range)",
        f"{r_text(pitch.median())} ({r_text(pitch.min())}{EN_DASH}{r_text(pitch.max())})")
    yaw = check["r_head_yaw_camera_head_direction"]
    add("Supp. B", "r head yaw with camera head direction, comparison median (range)",
        f"{r_text(yaw.median())} ({r_text(yaw.min())} to {r_text(yaw.max())})")
    add("Supp. B", "SD of inertial head yaw; SD of camera head direction, comparison medians (°)",
        f"{check['sd_inertial_head_yaw'].median():.1f}; {check['sd_camera_head_direction'].median():.1f}")
    add("Supp. B", "r head-on-trunk yaw with camera head direction, comparison median",
        r_text(check["r_head_on_trunk_yaw_camera_head_direction"].median()))

    # Supplementary Analysis C: drift
    drift = pd.read_csv(tables / "eye_head_drift_tests.csv")
    patient_2 = drift[drift["participant"] == "Patient 2"].set_index("component")
    r = patient_2.loc["Gaze laterality, first 200 s"]
    add("Supp. C", "Patient 2, first 200 s: drift (°/100 s); t; p",
        f"{signed(r['value'], 1)}; {signed(r['t'], 2)}; {p_text(r['p'])}")
    for label, name in (("Head direction relative to the plate", "head direction"),
                        ("Eye-in-head position", "eye-in-head position")):
        r = patient_2.loc[label]
        add("Supp. C", f"Patient 2, drift of {name} (°/100 s); comparison range; t; p",
            f"{signed(r['value'], 1)}; {signed(r['comparison_min'], 1)} to {signed(r['comparison_max'], 1, plus=True)}; "
            f"{signed(r['t'], 2)}; {p_text(r['p'])}")
    correlations = drift[drift["component"].str.startswith("Correlation")].set_index("component")["value"]
    add("Supp. C", "comparison participants: r of gaze laterality drift with head direction drift; "
        "with eye-in-head drift",
        f"{r_text(correlations.filter(like='head_direction').iloc[0])}; "
        f"{r_text(correlations.filter(like='eye_in_head').iloc[0])}")
    difference = pd.read_csv(tables / "plate_minus_grinder_drift.csv").set_index("participant")
    for patient in difference.index:
        r = difference.loc[patient]
        add("Supp. C", f"{patient}: plate minus grinder drift (°/100 s); t(df); p",
            f"{signed(r['difference'], 1)}; {signed(r['t'], 2)} ({int(r['n_comparison']) - 1}); {p_text(r['p'])}")
    first = difference.iloc[0]
    reference = pd.read_csv(tables / "within_meal_drift.csv").pivot_table(
        index=["participant", "group"], columns="scope", values="drift").reset_index()
    reference = reference[reference["group"] == comparison_group].dropna(subset=["plate", "grinder"])
    spread = reference["plate"] - reference["grinder"]
    assert len(spread) == int(first["n_comparison"])
    add("Supp. C", "plate minus grinder drift, comparison range (°/100 s)",
        f"{signed(spread.min(), 1)} to {signed(spread.max(), 1, plus=True)}")
    coverage = pd.read_csv(tables / "grinder_sample_coverage.csv").set_index("participant")
    r = coverage.loc["Patient 2"]
    add("Supp. C", "Patient 2 grinder samples: n; seconds; per third",
        f"{int(r['n'])}; {r['seconds']:.0f}; {int(r['n_third_1'])}, {int(r['n_third_2'])} and {int(r['n_third_3'])}")

    text = pd.DataFrame(rows)
    text.to_csv(config["results_dir"] / "manuscript_text_values.csv", index=False, encoding="utf-8")
    print(table_s8.to_string(index=False))
    print(text.to_string(index=False))


if __name__ == "__main__":
    main()
