"""Main analysis: gaze laterality features, single-case statistics and density data for Figure 2."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path

import pandas as pd

from .config import load_config
from .features import build_all_features
from .spatial_visualizations import create_spatial_visualizations
from .statistics import run_single_case_statistics


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _write_run_summary(config: dict, feature_paths: dict[str, Path], stats_paths: dict[str, Path]) -> Path:
    features = pd.read_csv(feature_paths["features_long"])
    results = pd.read_csv(stats_paths["single_case_results"])
    summary = {
        "configuration": config["config_path"].name,
        "participants": {
            "comparison": int(features.loc[features["group"].eq(config["normative_group"]), "participant"].nunique()
                              - len(config.get("excluded_controls", []))),
            "patients": config["patients"],
        },
        "tests": {
            "total": int(len(results)),
            "fdr_significant": int(results["significant_fdr"].sum()),
            "families": {family: int(n) for family, n in results.groupby("family").size().items()},
            "correction": "Benjamini-Hochberg within each feature family, across the four patients",
            "fdr_alpha": float(config["fdr_alpha"]),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: _package_version(name) for name in ("numpy", "pandas", "scipy", "matplotlib")},
        },
    }
    results_dir: Path = config["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "run_summary.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return output_path


def run_pipeline(config_path: str | Path, spatial: bool = True) -> dict[str, object]:
    config = load_config(config_path)
    print("[1/3] Computing gaze laterality features...")
    feature_paths = build_all_features(config)
    print("[2/3] Running Crawford-Howell single-case statistics with FDR correction...")
    stats_paths = run_single_case_statistics(config, feature_paths["features_long"])
    spatial_paths = {}
    if spatial:
        print("[3/3] Computing plate-relative gaze densities for Figure 2...")
        spatial_paths = create_spatial_visualizations(config)
    summary_path = _write_run_summary(config, feature_paths, stats_paths)
    print(f"Analysis complete. Summary: {summary_path}")
    return {"config": config, "features": feature_paths, "statistics": stats_paths,
            "spatial_visualizations": spatial_paths, "summary": summary_path}
