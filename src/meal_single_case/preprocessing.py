"""How the shared tables were derived from the computer-vision outputs (documentation).

These functions were applied to each recording's computer-vision outputs, which are not shared
because they were produced from the scene videos. They are kept here so that the derivation of
the shared tables can be read and tested. The object label of each frame (column
object_under_gaze) is the object whose bounding box contained the frame's gaze sample, with
priority glass > grinder > plate; no fixation detection is involved.

    plate_stale_run_seconds       time for which the recorded plate centre had not changed
                                  (column plate_centre_unchanged_s of gaze_frames.csv)
    object_laterality_audit_rows  checks that the objects lie on the expected side of the plate

The detector's label for the plate class is "food"; in the shared tables it is called "plate".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def plate_stale_run_seconds(gaze_2d: pd.DataFrame) -> pd.Series:
    """Duration of the run of identical plate-centre coordinates each sample sits in.

    The plate centroid is re-detected per frame. When the detector loses the
    plate it carries its last estimate forward, so consecutive frames report
    byte-identical coordinates. A genuinely stationary plate produces the same
    signature, so run length is the only available discriminator: short runs are
    plausibly real, long runs are almost certainly stale. During a stale run the
    participant's head and trunk keep moving, so plate-relative eccentricity
    drifts away from the true value even though the gaze sample itself is valid.
    """
    required = {"Food Center X", "Food Center Y", "Time"}
    if not required.issubset(gaze_2d.columns):
        raise ValueError(
            f"Plate-centre staleness needs {sorted(required - set(gaze_2d.columns))}"
        )
    time = pd.to_numeric(gaze_2d["Time"], errors="coerce")
    key = (
        gaze_2d["Food Center X"].astype(str) + "_" + gaze_2d["Food Center Y"].astype(str)
    )
    run_id = (key != key.shift()).cumsum()
    return time.groupby(run_id).transform(lambda s: s.max() - s.min())


def object_laterality_audit_rows(
    participant: str,
    group: str,
    timeline: pd.DataFrame,
    gaze_2d: pd.DataFrame,
    object_laterality: dict[str, str],
) -> list[dict[str, Any]]:
    """Summarise where existing AOI labels fall relative to the plate centre."""
    required_timeline = {"Frame", "Fixated Object"}
    required_gaze = {"Frame", "Relative X"}
    if not required_timeline.issubset(timeline.columns):
        raise ValueError(
            f"Laterality audit timeline is missing {sorted(required_timeline - set(timeline.columns))}"
        )
    if not required_gaze.issubset(gaze_2d.columns):
        raise ValueError(
            f"Laterality audit gaze table is missing {sorted(required_gaze - set(gaze_2d.columns))}"
        )

    joined = timeline[["Frame", "Fixated Object"]].merge(
        gaze_2d[["Frame", "Relative X"]], on="Frame", how="inner"
    )
    joined["object"] = joined["Fixated Object"].astype(str).str.strip().str.lower()
    joined["relative_x_px"] = pd.to_numeric(joined["Relative X"], errors="coerce")
    configured_side = {str(value): str(side) for side, value in object_laterality.items()}

    rows: list[dict[str, Any]] = []
    for object_name in sorted(configured_side):
        values = joined.loc[joined["object"].eq(object_name), "relative_x_px"].dropna()
        median_x = float(values.median()) if len(values) else np.nan
        empirical_side = (
            "left"
            if np.isfinite(median_x) and median_x < 0
            else "right"
            if np.isfinite(median_x) and median_x > 0
            else "unresolved"
        )
        rows.append(
            {
                "participant": participant,
                "group": group,
                "object": object_name,
                "configured_side": configured_side[object_name],
                "n_labelled_frames": int(len(values)),
                "mean_relative_x_px": float(values.mean()) if len(values) else np.nan,
                "median_relative_x_px": median_x,
                "proportion_negative_x": float((values < 0).mean()) if len(values) else np.nan,
                "empirical_side_from_median": empirical_side,
                "matches_configured_side": (
                    bool(empirical_side == configured_side[object_name])
                    if empirical_side != "unresolved"
                    else False
                ),
            }
        )
    return rows
