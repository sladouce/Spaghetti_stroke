"""Run the main gaze analysis (features, single-case statistics, Figure 2 density data)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meal_single_case.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "analysis.json")
    parser.add_argument("--no-spatial", action="store_true",
                        help="Skip the density and heatmap data used only for Figure 2.")
    args = parser.parse_args()
    run_pipeline(args.config, spatial=not args.no_spatial)


if __name__ == "__main__":
    main()
