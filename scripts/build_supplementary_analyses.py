"""Tables S9-S12: data flow, sensitivity to a constant gaze offset, leave-one-out and first 200 s.

Table S9   Data flow for every participant: validity of the 100-Hz gaze stream, frames with a new
           valid gaze sample, observations removed by the unchanged-centre rule and by the analysis
           window, and observations analysed.
Table S10  Sensitivity to an assumed constant horizontal offset of the recorded gaze. For each of the
           ten significant differences, every gaze sample of the patient is shifted towards the plate
           centre in steps of 1 pixel (0.0587°) and the analysis is repeated; the table gives the
           smallest offset at which the difference is no longer significant (q >= .05). This quantifies
           how much the findings depend on the assumption of no offset; it does not validate the
           recordings.
Table S11  Leave-one-out: the ten differences re-tested after omitting each comparison participant.
Table S12  All gaze laterality comparisons restricted to the first 200 s of every recording.

Run after run_analysis.py and run_sensitivity.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.config import load_config, read_gaze  # noqa: E402
from meal_single_case.features import build_spatial_gaze_features  # noqa: E402
from meal_single_case.reporting import (  # noqa: E402
    DEGREE_FEATURES, analysed_gaze, p_text, signed, single_case_tests)
from meal_single_case.statistics import benjamini_hochberg, crawford_howell  # noqa: E402

FIRST_WINDOW_S = 200.0
MAX_OFFSET_PX = 400
LABELS = {"gaze_mean_deg": "Mean gaze laterality (°)", "gaze_sd_deg": "SD of gaze laterality (°)",
          "gaze_prop_left": "Left region (%)", "gaze_prop_center": "Central region (%)",
          "gaze_prop_right": "Right region (%)", "gaze_left_minus_right": "Laterality index (left − right)",
          "gaze_median_deg": "Median gaze laterality (°)", "gaze_iqr_deg": "Interquartile range (°)"}
SHORT = {"gaze_mean_deg": "Mean gaze laterality", "gaze_median_deg": "Median gaze laterality",
         "gaze_prop_left": "Left region", "gaze_prop_center": "Central region",
         "gaze_prop_right": "Right region", "gaze_left_minus_right": "Laterality index"}


def value_text(feature: str, value: float, config: dict, unit: str = "") -> str:
    if feature in DEGREE_FEATURES:
        return signed(value, 1, plus=bool(unit)) + unit
    if feature.startswith("gaze_prop"):
        return f"{value * 100:.1f}" + ("%" if unit else "")
    return signed(value, 3)


def data_flow(config: dict, gaze: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in quality.itertuples(index=False):
        own = gaze[gaze["participant"] == record.participant]
        kept = own[own["plate_centre_unchanged_s"] <= config["stale_plate_threshold_s"]]
        inside = kept[kept["gaze_laterality_deg"].abs() <= config["gaze_limit_degrees"]]
        rows.append({
            "Participant": record.participant,
            "Valid gaze samples, 100 Hz (%)": f"{record.valid_samples / record.gaze_samples * 100:.1f}",
            "Scene frames (n)": f"{record.video_frames:,}",
            "Frames with a new valid gaze sample, n (%)":
                f"{record.frames_with_valid_gaze:,} ({record.frames_with_valid_gaze / record.video_frames * 100:.1f})",
            "Removed: unchanged plate centre > 5 s (n)": f"{len(own) - len(kept):,}",
            f"Removed: beyond ±{config['gaze_limit_degrees']:g}° (n)": f"{len(kept) - len(inside):,}",
            "Analysed, n (% of frames)": f"{len(inside):,} ({len(inside) / record.video_frames * 100:.1f})",
        })
        assert record.frames_with_valid_gaze == len(own), record.participant
    return pd.DataFrame(rows)


def offset_sensitivity(config: dict, gaze: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    scale = float(config["pixels_to_degrees"])
    findings = tests[tests["significant"]]
    reference = {}
    features, _ = build_spatial_gaze_features(gaze, config["gaze_limit_degrees"],
                                              config["gaze_central_half_width_degrees"])
    comparison = features[features["group"].eq(config["normative_group"])]
    for feature, block in comparison.groupby("feature"):
        reference[feature] = block["value"].to_numpy()
    rows = []
    for patient, own_findings in findings.groupby("participant"):
        own = gaze[gaze["participant"] == patient]
        shift = tests[(tests["participant"] == patient) & (tests["feature"] == "gaze_mean_deg")]["value"].iloc[0]
        direction = -np.sign(shift - reference["gaze_mean_deg"].mean())   # towards the comparison mean
        others = tests[tests["participant"] != patient]
        threshold = {feature: None for feature in own_findings["feature"]}
        for offset in range(0, MAX_OFFSET_PX + 1):
            moved = own.assign(gaze_laterality_deg=own["gaze_laterality_deg"] + direction * offset * scale)
            values, _ = build_spatial_gaze_features(moved, config["gaze_limit_degrees"],
                                                    config["gaze_central_half_width_degrees"])
            values = values.set_index("feature")
            for feature in threshold:
                if threshold[feature] is not None:
                    continue
                _, p_value = crawford_howell(float(values.loc[feature, "value"]), reference[feature])
                family = tests.loc[tests["feature"] == feature, "family"].iloc[0]
                family_p = pd.concat([others.loc[others["family"] == family, "p"], pd.Series([p_value])],
                                     ignore_index=True)
                q_value = float(benjamini_hochberg(family_p).iloc[-1])
                if q_value >= config["fdr_alpha"]:
                    threshold[feature] = offset
            if all(v is not None for v in threshold.values()):
                break
        mean_shift = shift - reference["gaze_mean_deg"].mean()
        for feature, offset in threshold.items():
            observed = own_findings[own_findings["feature"] == feature].iloc[0]
            rows.append({"participant": patient, "feature": feature, "observed": observed["value"],
                         "q": observed["q"], "offset_px": offset, "offset_deg": offset * scale,
                         "difference_from_comparison_mean_deg": mean_shift})
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.json")
    out = config["results_dir"] / "manuscript_tables"
    tables_dir = config["results_dir"] / "tables"
    out.mkdir(parents=True, exist_ok=True)
    gaze = read_gaze(config["data_files"]["gaze"], config)
    quality = pd.read_csv(config["data_files"]["gaze_stream_quality"])
    analysed = analysed_gaze(gaze, config)
    tests = single_case_tests(analysed, config)
    order = {patient: k for k, patient in enumerate(config["patients"])}
    feature_order = {feature: k for k, feature in enumerate(LABELS)}

    # Table S9: data flow
    data_flow(config, gaze, quality).to_csv(out / "table_s9.csv", index=False, encoding="utf-8")

    # Table S10: constant offset
    offsets = offset_sensitivity(config, analysed, tests)
    offsets = offsets.sort_values(["participant", "feature"], key=lambda s: s.map({**order, **feature_order}))
    offsets.to_csv(tables_dir / "offset_sensitivity.csv", index=False)
    printed = pd.DataFrame({
        "Patient": offsets["participant"], "Measure": offsets["feature"].map(SHORT),
        "Observed value": [value_text(f, v, config, unit="°") for f, v in zip(offsets["feature"], offsets["observed"])],
        "q": offsets["q"].map(p_text),
        "Offset at which q ≥ .05 (°)": offsets["offset_deg"].map(lambda v: f"{v:.1f}")})
    printed.to_csv(out / "table_s10.csv", index=False, encoding="utf-8")

    # Table S11: leave-one-out
    loo = pd.read_csv(config["results_dir"] / "sensitivity" / "patient_leave_one_reference_out_summary.csv")
    loo = loo.merge(tests[tests["significant"]][["participant", "feature"]], on=["participant", "feature"])
    loo = loo.sort_values(["participant", "feature"], key=lambda s: s.map({**order, **feature_order}))
    pd.DataFrame({
        "Patient": loo["participant"], "Measure": loo["feature"].map(SHORT),
        "t, all 21": loo["baseline_t"].map(lambda v: signed(v, 2)),
        "t, range over omissions": [f"{signed(a, 2)} to {signed(b, 2)}" for a, b in zip(loo["minimum_t"], loo["maximum_t"])],
        "Largest q": loo["maximum_q"].map(p_text),
        "Omissions with q < .05": [f"{a} of {b}" for a, b in zip(loo["fdr_significant_omissions"], loo["n_reference_omissions"])],
    }).to_csv(out / "table_s11.csv", index=False, encoding="utf-8")

    # Table S12: first 200 s
    early = single_case_tests(analysed[analysed["time_s"] <= FIRST_WINDOW_S], config)
    early.to_csv(tables_dir / "first_200s_results.csv", index=False)
    rows = []
    for feature, label in LABELS.items():
        block = early[early["feature"] == feature].set_index("participant")
        first = block.iloc[0]
        row = {"Measure": label, "Comparison M (SD)":
               f"{value_text(feature, first['comparison_mean'], config)} ({value_text(feature, first['comparison_sd'], config).replace(chr(0x2212), '')})"}
        for patient in config["patients"]:
            r = block.loc[patient]
            row[patient] = (f"{value_text(feature, r['value'], config)}{'*' if r['significant'] else ''} "
                            f"(t = {signed(r['t'], 2)}, q {'<' if r['q'] < 0.0005 else '='} {p_text(r['q']).replace('< ', '')})")
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "table_s12.csv", index=False, encoding="utf-8")
    for name in ("table_s9", "table_s10", "table_s11", "table_s12"):
        print(f"\n{name}\n" + pd.read_csv(out / f"{name}.csv").to_string(index=False))


if __name__ == "__main__":
    main()
