from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.config import load_config  # noqa: E402
from meal_single_case.sensitivity import run_sensitivity_analyses  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run leave-one-reference-out and spatial-boundary sensitivity "
            "analyses from existing non-video tables."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "analysis.json",
        help="Path to the primary analysis configuration.",
    )
    parser.add_argument(
        "--sensitivity-config",
        type=Path,
        default=ROOT / "config" / "sensitivity.json",
        help="Path to the sensitivity-scenario configuration.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    with args.sensitivity_config.open("r", encoding="utf-8") as handle:
        sensitivity_config = json.load(handle)
    features_path = config["analysis_ready_dir"] / "meal_features_long.csv"
    gaze_path = config["data_files"]["gaze"]
    for path in (features_path, gaze_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required existing analysis input not found: {path}. "
                "Run scripts/run_analysis.py first."
            )

    print("[1/2] Running leave-one-reference-out analyses...")
    print("[2/2] Running spatial gaze boundary/scale scenarios...")
    paths = run_sensitivity_analyses(
        config, sensitivity_config, features_path, gaze_path
    )
    print(f"Sensitivity analyses complete. Summary: {paths['summary']}")


if __name__ == "__main__":
    main()
