"""Eye and head contributions to gaze laterality, and the check of the inertial angles.

Because the scene camera turns with the head, the centre of the scene image lies straight ahead of the
head. Gaze laterality (gaze point minus plate centre) is therefore the sum of two components:

    eye-in-head position   horizontal gaze position relative to the image centre
    head direction         minus the horizontal plate-centre position relative to the image centre
                           (positive: the head was pointed to the right of the plate)

All three are converted to degrees with the processing factor (0.0587 degrees per pixel).

Analyses
    Section 3.3 and Figure 2e   mean of each component over the gaze samples used for mean gaze
                                laterality; each patient compared with the 21 comparison participants
                                (Crawford-Howell test), Benjamini-Hochberg correction across the four
                                patients for each component
    Supplementary Analysis C    drift (slope per 100 s) of gaze laterality and of each component, and
                                the drift of gaze laterality over the first 200 s
    Supplementary Methods B     agreement of the inertial angles with the plate's position in the scene
                                image, in 2-s bins on the clock of the scene video

Outputs (results/tables)
    eye_head_components.csv         participant means of the three quantities
    eye_head_components_tests.csv   single-case tests of the means
    eye_head_drift.csv              participant drift rates
    eye_head_drift_tests.csv        single-case tests of the drift rates
    imu_vs_camera_check.csv         per-recording correlations and standard deviations
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.config import load_config, read_gaze  # noqa: E402
from meal_single_case.reporting import analysed_gaze  # noqa: E402
from meal_single_case.statistics import benjamini_hochberg, crawford_howell  # noqa: E402

COMPONENTS = {"gaze_laterality_deg": "Gaze laterality", "eye_in_head_deg": "Eye-in-head position",
              "head_direction_deg": "Head direction relative to the plate"}
FIRST_WINDOW_S = 200.0
BIN_S = 2.0                 # bins for the check of the inertial angles
MIN_BIN_FILL = 0.3          # a bin needs gaze samples for at least 30% of its video frames
VIDEO_FPS = 25.0


def single_case(values: pd.DataFrame, columns: dict[str, str], config: dict, correct: bool = True) -> pd.DataFrame:
    """Crawford-Howell test of every patient against the comparison participants, for each column."""
    comparison = values[values["group"] == config["normative_group"]]
    rows = []
    for column, label in columns.items():
        reference = comparison[column].dropna().to_numpy()
        block = []
        for patient in config["patients"]:
            value = float(values.loc[values["participant"] == patient, column].iloc[0])
            t_stat, p_value = crawford_howell(value, reference)
            block.append({"component": label, "participant": patient, "value": value,
                          "comparison_mean": reference.mean(), "comparison_sd": reference.std(ddof=1),
                          "comparison_min": reference.min(), "comparison_max": reference.max(),
                          "difference": value - reference.mean(), "t": t_stat, "df": len(reference) - 1,
                          "p": p_value})
        block = pd.DataFrame(block)
        block["q"] = benjamini_hochberg(block["p"]).to_numpy() if correct else np.nan
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def slope_per_100s(time: pd.Series, values: pd.Series) -> float:
    return float(stats.linregress(time, values).slope * 100.0)


def imu_check(gaze: pd.DataFrame, orientation: pd.DataFrame, starts: pd.Series, config: dict) -> pd.DataFrame:
    """Agreement of the inertial angles with the plate's position in the scene image.

    Turning the head moves the plate horizontally in the scene image and nodding moves it vertically.
    If the inertial angles were valid, head yaw would track the camera-based head direction, and head
    pitch the vertical position of the plate (whose sign depends on the estimated forward axis, so the
    absolute correlation is used). Both signals are averaged in 2-s bins on the clock of the scene
    video and correlated within each recording.
    """
    scale = float(config["pixels_to_degrees"])
    g = gaze.assign(clock=gaze["time_s"] + gaze["participant"].map(starts),
                    plate_y_deg=gaze["plate_y_px"] * scale)
    g["bin"] = np.floor(g["clock"] / BIN_S)
    camera = g.groupby(["participant", "bin"]).agg(head_plate=("head_direction_deg", "mean"),
                                                   plate_y=("plate_y_deg", "mean"),
                                                   n=("time_s", "size")).reset_index()
    camera = camera[camera["n"] >= BIN_S * VIDEO_FPS * MIN_BIN_FILL]
    o = orientation.assign(clock=orientation["time_s"] + orientation["participant"].map(starts))
    o["bin"] = np.floor(o["clock"] / BIN_S)
    inertial = o.groupby(["participant", "group", "bin"])[["head_yaw", "head_on_trunk_yaw", "head_pitch"]] \
        .mean().reset_index()
    both = camera.merge(inertial, on=["participant", "bin"])
    rows = []
    for (participant, group), f in both.groupby(["participant", "group"]):
        rows.append({"participant": participant, "group": group, "bins": len(f),
                     "r_head_yaw_camera_head_direction": np.corrcoef(f["head_yaw"], f["head_plate"])[0, 1],
                     "slope_camera_per_inertial": np.polyfit(f["head_yaw"], f["head_plate"], 1)[0],
                     "r_head_on_trunk_yaw_camera_head_direction":
                         np.corrcoef(f["head_on_trunk_yaw"], f["head_plate"])[0, 1],
                     "abs_r_head_pitch_plate_vertical": abs(np.corrcoef(f["head_pitch"], f["plate_y"])[0, 1]),
                     "sd_camera_head_direction": f["head_plate"].std(ddof=1),
                     "sd_inertial_head_yaw": f["head_yaw"].std(ddof=1)})
    return pd.DataFrame(rows).round(2)


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.json")
    files = config["data_files"]
    gaze = read_gaze(files["gaze"], config)
    analysed = analysed_gaze(gaze, config)
    analysed = analysed[analysed["gaze_laterality_deg"].abs() <= config["gaze_limit_degrees"]]
    out = config["results_dir"] / "tables"
    out.mkdir(parents=True, exist_ok=True)

    # Section 3.3 and Figure 2e: mean components
    means = analysed.groupby(["participant", "group"])[list(COMPONENTS)].mean().reset_index()
    assert (means["group"] == config["normative_group"]).sum() == config["expected_normative_n"]
    assert np.allclose(means["eye_in_head_deg"] + means["head_direction_deg"], means["gaze_laterality_deg"],
                       atol=0.01)
    means.to_csv(out / "eye_head_components.csv", index=False)
    tests = single_case(means, COMPONENTS, config)
    tests.to_csv(out / "eye_head_components_tests.csv", index=False)

    # Supplementary Analysis C: drift of gaze laterality and of its components
    rows = []
    for (participant, group), f in analysed.groupby(["participant", "group"]):
        early = f[f["time_s"] <= FIRST_WINDOW_S]
        rows.append({"participant": participant, "group": group,
                     **{f"drift_{column}": slope_per_100s(f["time_s"], f[column]) for column in COMPONENTS},
                     "drift_gaze_laterality_first_200s": slope_per_100s(early["time_s"],
                                                                        early["gaze_laterality_deg"])})
    drift = pd.DataFrame(rows)
    drift.to_csv(out / "eye_head_drift.csv", index=False)
    drift_columns = {f"drift_{column}": label for column, label in COMPONENTS.items()}
    drift_columns["drift_gaze_laterality_first_200s"] = "Gaze laterality, first 200 s"
    drift_tests = single_case(drift, drift_columns, config)
    comparison = drift[drift["group"] == config["normative_group"]]
    for column in ("drift_head_direction_deg", "drift_eye_in_head_deg"):
        r, p = stats.pearsonr(comparison["drift_gaze_laterality_deg"], comparison[column])
        drift_tests = pd.concat([drift_tests, pd.DataFrame([{
            "component": f"Correlation across comparison participants: gaze laterality drift with {column}",
            "value": r, "p": p, "df": len(comparison) - 2}])], ignore_index=True)
    drift_tests.to_csv(out / "eye_head_drift_tests.csv", index=False)

    # Supplementary Methods B: inertial angles against the plate's position in the scene image
    quality = pd.read_csv(files["gaze_stream_quality"]).set_index("participant")
    orientation = pd.read_csv(files["orientation"])
    stale_free = analysed_gaze(gaze, config)
    check = imu_check(stale_free, orientation, quality["interval_start_s"], config)
    check.to_csv(out / "imu_vs_camera_check.csv", index=False)

    pd.set_option("display.width", 200)
    print(tests.round(3).to_string(index=False))
    print(drift_tests.round(3).to_string(index=False))
    print(check.groupby("group").median(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
