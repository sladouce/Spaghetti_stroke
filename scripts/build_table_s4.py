"""Table S4: head and trunk movement during the meal.

For each participant, the interquartile range (IQR) and the standard deviation (SD) of four
orientation angles are computed over the analysed interval and over its first 200 s. Angles are
relative to the participant's average seated posture, so these indices measure how much a person
moved, not the direction in which the head was held. Each patient is compared with the 19
comparison participants who had both motion sensors (Crawford-Howell test), and the
Benjamini-Hochberg correction is applied across the 16 comparisons (four angles x four patients)
for each index and window.

Outputs
    results/tables/head_trunk_movement.csv     unrounded values, z, t, p and q
    results/manuscript_tables/table_s4.csv     the table as printed in the supplement
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.config import load_config  # noqa: E402
from meal_single_case.statistics import benjamini_hochberg, crawford_howell  # noqa: E402

WINDOW_S = 200.0
ANGLES = {"Head pitch": "head_pitch", "Head yaw": "head_yaw", "Trunk roll": "trunk_roll",
          "Head-on-trunk yaw": "head_on_trunk_yaw"}
ESTIMATORS = {"IQR": lambda s: float(s.quantile(0.75) - s.quantile(0.25)),
              "SD": lambda s: float(s.std(ddof=1))}
WINDOWS = {"full": "Whole analysed interval", "first 200 s": "First 200 s"}
MINUS = "−"


def signed(value: float, decimals: int) -> str:
    """Format with a typographic minus; values that round to zero are printed without a sign."""
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = f"{0:.{decimals}f}"
    return text.replace("-", MINUS)


def p_text(value: float) -> str:
    return "< .001" if value < 0.0005 else f"{value:.3f}".lstrip("0")


def movement(config: dict) -> pd.DataFrame:
    series = pd.read_csv(config["data_files"]["orientation"])
    patients = config["patients"]
    comparison = sorted(set(series.loc[series["group"] == config["normative_group"], "participant"]))
    assert len(comparison) == 19, len(comparison)
    rows = []
    # the first 200 s of each motion recording (time_s shares the origin of gaze_frames.csv, and the
    # motion recording can start shortly after the first analysed video frame)
    elapsed = (series["time_s"] - series.groupby("participant")["time_s"].transform("min")).round(2)
    for window, frame in (("full", series), ("first 200 s", series[elapsed <= WINDOW_S])):
        for estimator, function in ESTIMATORS.items():
            for label, column in ANGLES.items():
                values = frame.groupby("participant")[column].apply(function)
                reference = values[comparison].to_numpy()
                for patient in patients:
                    t_stat, p_value = crawford_howell(values[patient], reference)
                    rows.append({"window": window, "estimator": estimator, "angle": label,
                                 "participant": patient, "value": values[patient],
                                 "comparison_mean": reference.mean(),
                                 "comparison_sd": reference.std(ddof=1), "n_comparison": len(reference),
                                 "z": (values[patient] - reference.mean()) / reference.std(ddof=1),
                                 "crawford_howell_t": t_stat, "p": p_value})
    table = pd.DataFrame(rows)
    table["q"] = np.nan
    for _, index in table.groupby(["window", "estimator"]).groups.items():
        table.loc[index, "q"] = benjamini_hochberg(table.loc[index, "p"]).to_numpy()
    return table


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.json")
    table = movement(config)
    (config["results_dir"] / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(config["results_dir"] / "tables" / "head_trunk_movement.csv", index=False)

    rows = []
    for window, title in WINDOWS.items():
        rows.append({"Angle and index": title})
        for estimator in ESTIMATORS:
            for angle in ANGLES:
                block = table[(table["window"] == window) & (table["estimator"] == estimator)
                              & (table["angle"] == angle)].set_index("participant")
                first = block.iloc[0]
                row = {"Angle and index": f"{angle}, {estimator}",
                       "Comparison M (SD)": f"{signed(first['comparison_mean'], 1)} ({first['comparison_sd']:.1f})"}
                for patient in config["patients"]:
                    record = block.loc[patient]
                    row[patient] = (f"{signed(record['value'], 1)} (z = {signed(record['z'], 2)}, "
                                    f"p = {p_text(record['p'])})")
                rows.append(row)
    printed = pd.DataFrame(rows)
    out = config["results_dir"] / "manuscript_tables"
    out.mkdir(parents=True, exist_ok=True)
    printed.to_csv(out / "table_s4.csv", index=False, encoding="utf-8")
    print(printed.to_string(index=False))
    print(f"\nSmallest q = {table['q'].min():.3f}")


if __name__ == "__main__":
    main()
