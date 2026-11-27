"""Table S2: change in gaze laterality across the recording.

(a) Drift is the ordinary least-squares slope of gaze laterality (degrees) on elapsed time within a
    recording, in degrees per 100 s. It is computed for all gaze samples and, as an exploratory
    analysis, separately for the gaze samples that fell inside the bounding box of the plate, the
    glass or the grinder in that frame, or outside all boxes (background). Object labels come from
    the frame-by-frame position of gaze relative to the detected bounding boxes; they do not depend
    on fixation detection. A scope is reported for a participant with at least 100 such samples.
    Each patient is compared with the comparison participants (Crawford-Howell test); the
    Benjamini-Hochberg correction across the four patients is applied to the drift of all gaze
    samples only.
(b) Mean gaze laterality and laterality index in each third of the analysed interval.

Also written (results/tables): drift for every participant and scope, the difference between plate
and grinder drift tested against the comparison sample, and how each patient's grinder samples are
distributed over the recording.

The object-specific slopes cannot rule out a change in calibration: the samples are assigned to
objects with the same gaze estimates whose accuracy is unknown, and samples on different objects may
come from different moments and head positions.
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
from meal_single_case.reporting import p_text, signed  # noqa: E402
from meal_single_case.statistics import benjamini_hochberg, crawford_howell  # noqa: E402

MIN_OBS = 100
SEGMENTS = 3
SCOPES = {"all": "All gaze samples", "plate": "Gaze within the bounding box of the plate",
          "glass": "Gaze within the bounding box of the glass",
          "grinder": "Gaze within the bounding box of the grinder",
          "background": "Gaze outside all bounding boxes"}


def slopes(gaze: pd.DataFrame) -> pd.DataFrame:
    counts = gaze.groupby("participant").size()
    usable = gaze[gaze["participant"].isin(counts[counts >= MIN_OBS].index)]
    out = usable.groupby(["participant", "group"]).apply(
        lambda f: stats.linregress(f["time_s"], f["gaze_laterality_deg"]).slope * 100.0,
        include_groups=False).rename("drift").reset_index()
    out["n_obs"] = out["participant"].map(counts)
    return out


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.json")
    comparison_group, patient_group = config["normative_group"], config["patient_group"]
    gaze = read_gaze(config["data_files"]["gaze"], config)
    gaze = gaze[~gaze["participant"].isin(config["excluded_controls"])]
    gaze = gaze[gaze["plate_centre_unchanged_s"] <= config["stale_plate_threshold_s"]]
    gaze = gaze[gaze["gaze_laterality_deg"].abs() <= config["gaze_limit_degrees"]].copy()
    tables = config["results_dir"] / "tables"
    out = config["results_dir"] / "manuscript_tables"
    tables.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    all_slopes, rows = [], []
    for scope, title in SCOPES.items():
        subset = gaze if scope == "all" else gaze[gaze["object_under_gaze"] == scope]
        drift = slopes(subset).assign(scope=scope)
        all_slopes.append(drift)
        reference = drift.loc[drift["group"] == comparison_group, "drift"].to_numpy()
        patients = drift[drift["group"] == patient_group].set_index("participant")
        if patients.empty:
            continue
        rows.append({"Participant": f"{title} (comparison sample, n = {len(reference)}: "
                                    f"M = {signed(reference.mean(), 2)}, SD = {reference.std(ddof=1):.2f}, "
                                    f"range {signed(reference.min(), 2)} to {signed(reference.max(), 2)})"})
        block = []
        for patient in config["patients"]:
            if patient in patients.index:
                record = patients.loc[patient]
                t_stat, p_value = crawford_howell(record["drift"], reference)
                block.append({"participant": patient, "n": int(record["n_obs"]), "drift": record["drift"],
                              "t": t_stat, "df": len(reference) - 1, "p": p_value})
        block = pd.DataFrame(block)
        block["q"] = benjamini_hochberg(block["p"]).to_numpy() if scope == "all" else np.nan
        for record in block.itertuples(index=False):
            rows.append({"Participant": record.participant, "Gaze samples (n)": f"{record.n:,}",
                         "Drift (°/100 s)": signed(record.drift, 2),
                         "t (df)": f"{signed(record.t, 2)} ({record.df})", "p": p_text(record.p),
                         "q": p_text(record.q) if np.isfinite(record.q) else "–"})
    pd.DataFrame(rows).to_csv(out / "table_s2a.csv", index=False, encoding="utf-8")
    all_slopes = pd.concat(all_slopes, ignore_index=True)
    all_slopes.to_csv(tables / "within_meal_drift.csv", index=False)

    # plate minus grinder drift, tested against the comparison participants with both
    wide = all_slopes.pivot_table(index=["participant", "group"], columns="scope", values="drift").reset_index()
    both = wide.dropna(subset=["plate", "grinder"]).assign(difference=lambda d: d["plate"] - d["grinder"])
    reference = both.loc[both["group"] == comparison_group, "difference"].to_numpy()
    differences = []
    for record in both[both["group"] == patient_group].itertuples(index=False):
        t_stat, p_value = crawford_howell(record.difference, reference)
        differences.append({"participant": record.participant, "plate_drift": record.plate,
                            "grinder_drift": record.grinder, "difference": record.difference,
                            "comparison_mean": reference.mean(), "comparison_sd": reference.std(ddof=1),
                            "n_comparison": len(reference), "t": t_stat, "p": p_value})
    pd.DataFrame(differences).to_csv(tables / "plate_minus_grinder_drift.csv", index=False)

    # temporal distribution of each patient's grinder samples
    coverage = []
    for patient in config["patients"]:
        own = gaze[gaze["participant"] == patient].sort_values("time_s").reset_index(drop=True)
        on = own["object_under_gaze"].eq("grinder").to_numpy()
        if on.sum() == 0:
            continue
        span = own["time_s"].max()
        third = np.minimum((own["time_s"] / (span + 1e-9) * SEGMENTS).astype(int), SEGMENTS - 1)
        visits = int(((on[1:]) & (~on[:-1])).sum() + on[0])
        coverage.append({"participant": patient, "n": int(on.sum()),
                         "seconds": float(on.sum() / 25.0),
                         **{f"n_third_{k + 1}": int((on & (third == k)).sum()) for k in range(SEGMENTS)},
                         "first_s": float(own.loc[on, "time_s"].min()), "last_s": float(own.loc[on, "time_s"].max()),
                         "interval_s": float(span), "visits": visits})
    pd.DataFrame(coverage).to_csv(tables / "grinder_sample_coverage.csv", index=False)

    # (b) thirds of the analysed interval
    gaze["third"] = gaze.groupby("participant")["time_s"].transform(
        lambda s: np.minimum((s / (s.max() + 1e-9) * SEGMENTS).astype(int), SEGMENTS - 1))
    central = config["gaze_central_half_width_degrees"]
    by_third = gaze.groupby(["group", "participant", "third"]).agg(
        mean=("gaze_laterality_deg", "mean"),
        index=("gaze_laterality_deg", lambda x: (x < -central).mean() - (x > central).mean())).reset_index()
    rows = []
    for measure, label, decimals in (("mean", "Mean gaze laterality (°)", 1), ("index", "Laterality index", 3)):
        wide = by_third.pivot_table(index=["group", "participant"], columns="third", values=measure)
        for patient in ("Patient 2", "Patient 3"):
            values = wide.loc[(patient_group, patient)]
            rows.append({"Measure / participant": f"{label}: {patient}",
                         **{name: signed(values[k], decimals) for k, name in
                            enumerate(("First third", "Middle third", "Final third"))}})
        reference = wide.loc[comparison_group]
        rows.append({"Measure / participant": f"{label}: comparison M (SD)",
                     **{name: f"{signed(reference[k].mean(), decimals)} ({reference[k].std(ddof=1):.{decimals}f})"
                        for k, name in enumerate(("First third", "Middle third", "Final third"))}})
    pd.DataFrame(rows).to_csv(out / "table_s2b.csv", index=False, encoding="utf-8")
    for name in ("table_s2a", "table_s2b"):
        print(pd.read_csv(out / f"{name}.csv").to_string(index=False))
    print(pd.DataFrame(differences).round(3).to_string(index=False))
    print(pd.DataFrame(coverage).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
