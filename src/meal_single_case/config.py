from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def drop_excluded_controls(frame, config: dict[str, Any], column: str = "participant"):
    """Remove comparison recordings excluded from the complete-case sample.

    Applied wherever comparison participants are summarised, so that tables,
    figures and inferential tests all describe the same set of recordings.
    """
    excluded = [str(participant) for participant in config.get("excluded_controls", [])]
    if not excluded:
        return frame
    return frame[~frame[column].astype(str).isin(excluded)].copy()


def drop_stale_plate_samples(frame, config: dict[str, Any]):
    """Remove gaze samples taken while the plate centroid was stale.

    Identical consecutive plate coordinates mean either a stationary plate or a
    detector that lost it and is carrying the last estimate forward. Runs beyond
    ``stale_plate_threshold_s`` are treated as the latter: over intervals that
    long the participant's head and trunk have moved enough that gaze laterality
    measured against a frozen plate centre no longer reflects where they looked.
    Samples resume as soon as the centroid updates again.
    """
    threshold = config.get("stale_plate_threshold_s")
    if threshold is None or "plate_centre_unchanged_s" not in getattr(frame, "columns", []):
        return frame
    return frame[frame["plate_centre_unchanged_s"].le(float(threshold))].copy()


DATA_FILES = {
    "gaze": "gaze_frames.csv",
    "gaze_stream_quality": "gaze_stream_quality.csv",
    "orientation": "head_trunk_orientation.csv",
    "motion_synchronisation": "motion_synchronisation.csv",
}


def read_gaze(path: str | Path, config: dict[str, Any]):
    """Read data/gaze_frames.csv and add the derived gaze columns used by the analyses.

    The file stores the gaze point and the plate centre in scene-image pixels relative to the image
    centre (x positive to the right, y positive downwards). Derived columns:

    gaze_laterality_px   gaze x minus plate-centre x (negative: left of the plate centre)
    gaze_vertical_px     gaze y minus plate-centre y (positive: below the plate centre)
    gaze_laterality_deg  gaze_laterality_px times the processing factor (degrees per pixel), rounded
                         to 0.0001 degrees as in processing
    eye_in_head_deg      horizontal gaze position relative to the image centre, in degrees
    head_direction_deg   minus the horizontal plate-centre position, in degrees (positive: the head
                         was pointed to the right of the plate)
    """
    import pandas as pd

    gaze = pd.read_csv(path)
    scale = float(config["pixels_to_degrees"])
    gaze["gaze_laterality_px"] = gaze["gaze_x_px"] - gaze["plate_x_px"]
    gaze["gaze_vertical_px"] = gaze["gaze_y_px"] - gaze["plate_y_px"]
    gaze["gaze_laterality_deg"] = (gaze["gaze_laterality_px"] * scale).round(4)
    gaze["eye_in_head_deg"] = gaze["gaze_x_px"] * scale
    gaze["head_direction_deg"] = -gaze["plate_x_px"] * scale
    return gaze


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a configuration and resolve its folders relative to the package root."""
    config_path = Path(config_path).resolve()
    project_root = config_path.parent.parent
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    config["config_path"] = config_path
    config["project_root"] = project_root
    for key in ("data_dir", "analysis_ready_dir", "results_dir"):
        config[key] = (project_root / config[key]).resolve()
    config["data_files"] = {name: config["data_dir"] / file for name, file in DATA_FILES.items()}
    return config
