"""Table S1: sensitivity of the spatial gaze findings to stale plate coordinates.

The plate centroid is re-detected each frame; when the detector loses it, the
last estimate is carried forward and consecutive frames report identical
coordinates. Run length is the only discriminator between that and a genuinely
stationary plate. The analysis discards samples in runs longer than
``stale_plate_threshold_s``; this table walks that threshold from no limit down
to 0.2 s and reports what the findings do.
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
from meal_single_case.statistics import (  # noqa: E402
    benjamini_hochberg,
    crawford_howell,
)

THRESHOLDS = [np.inf, 5.0, 2.0, 1.0, 0.5, 0.2]


def _tests(gaze: pd.DataFrame, config: dict) -> pd.DataFrame:
    features, _ = build_spatial_gaze_features(
        gaze,
        config["gaze_limit_degrees"],
        config["gaze_central_half_width_degrees"],
    )
    wide = features.pivot_table(
        index=["participant", "group"], columns="feature", values="value"
    ).reset_index()
    controls = wide[
        wide["group"].eq(config["normative_group"])
        & ~wide["participant"].isin(config["excluded_controls"])
    ]
    patients = wide[wide["group"].ne(config["normative_group"])]
    rows = []
    for feature in sorted(c for c in wide.columns if c.startswith("gaze_")):
        reference = controls[feature].dropna().to_numpy()
        for _, patient in patients.iterrows():
            t, p = crawford_howell(patient[feature], reference)
            rows.append(
                {
                    "participant": patient["participant"],
                    "feature": feature,
                    "t": t,
                    "p": p,
                    "case": patient[feature],
                }
            )
    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"])
    out["significant"] = out["q"] < config["fdr_alpha"]
    return out.set_index(["participant", "feature"])


MINUS = "−"


def _signed(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}".replace("-", MINUS)


def _percent(value: float) -> str:
    return "100" if round(value, 1) == 100 else f"{value:.1f}"


def main() -> Path:
    config = load_config(ROOT / "config" / "analysis.json")
    gaze = read_gaze(config["data_files"]["gaze"], config)

    primary = _tests(gaze[gaze["plate_centre_unchanged_s"].le(config["stale_plate_threshold_s"])], config)
    n_primary = int(primary["significant"].sum())

    rows = []
    for threshold in THRESHOLDS:
        subset = gaze if not np.isfinite(threshold) else gaze[gaze["plate_centre_unchanged_s"].le(threshold)]
        retained = (
            subset.groupby("participant").size() / gaze.groupby("participant").size() * 100
        ).drop(index=config["excluded_controls"], errors="ignore")
        tests = _tests(subset, config)
        agreed = int((tests["significant"] & primary["significant"]).sum())
        row = {
            "Unchanged-centre threshold": "No limit" if not np.isfinite(threshold) else f"{threshold:g} s",
            "Observations retained (%)": "100" if not np.isfinite(threshold)
            else f"{_percent(retained.min())}–{_percent(retained.max())}",
            "Original corrected findings retained": f"{agreed} / {n_primary}",
        }
        for patient in ("Patient 2", "Patient 3"):
            test = tests.loc[(patient, "gaze_mean_deg")]
            row[f"{patient} mean (°); t"] = f"{_signed(test['case'], 1)}; {_signed(test['t'], 2)}"
        rows.append(row)

    table = pd.DataFrame(rows)
    destination = config["results_dir"] / "manuscript_tables" / "table_s1.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False, encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\nWritten to {destination}")
    return destination


if __name__ == "__main__":
    main()
