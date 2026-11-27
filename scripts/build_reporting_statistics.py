"""Add interval estimates used for manuscript and supplementary reporting.

The analysis pipeline already computes the Crawford--Howell modified t test
and the standardized case--control difference (z_CC).  This script augments
those deterministic results with the interval estimates recommended by
Crawford and Garthwaite (2002) and Crawford, Garthwaite, and Porter (2010).
It reads analysis results only; it does not open video or rerun computer
vision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, nct, norm, t


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "tables" / "single_case_results_all.csv"
DEFAULT_OUTPUT = ROOT / "results" / "tables" / "single_case_results_reporting.csv"


def _ncp_for_cdf(observed: float, df: int, target: float) -> float:
    """Invert a noncentral-t CDF with respect to its noncentrality."""

    def stable_cdf(ncp: float) -> float:
        value = float(nct.cdf(observed, df, ncp))
        if np.isfinite(value):
            return value

        # SciPy's noncentral-t implementation can return NaN for large,
        # oppositely signed values.  The defining normal/chi-square mixture is
        # slower but stable and is used only for those numerical edge cases.
        integrand = lambda variance: (
            norm.cdf(observed * np.sqrt(variance / df) - ncp)
            * chi2.pdf(variance, df)
        )
        return float(quad(integrand, 0.0, np.inf, epsabs=1e-10, limit=200)[0])

    def objective(ncp: float) -> float:
        return stable_cdf(ncp) - target

    # The CDF is monotone decreasing in the noncentrality parameter.  The
    # bracket is centred on the observed statistic so even very large effects
    # remain in a numerically useful region.
    return float(brentq(objective, observed - 500.0, observed + 500.0, maxiter=1_000))


def interval_estimates(z_cc: float, n_reference: int, alpha: float = 0.05) -> dict[str, float]:
    """Return z_CC and one-tailed abnormality estimates with 95% intervals."""

    df = int(n_reference) - 1
    observed = float(z_cc) * np.sqrt(float(n_reference))
    ncp_at_upper_quantile = _ncp_for_cdf(observed, df, 1.0 - alpha / 2.0)
    ncp_at_lower_quantile = _ncp_for_cdf(observed, df, alpha / 2.0)

    z_lower = ncp_at_upper_quantile / np.sqrt(float(n_reference))
    z_upper = ncp_at_lower_quantile / np.sqrt(float(n_reference))
    if z_lower > z_upper:
        z_lower, z_upper = z_upper, z_lower

    modified_t = float(z_cc) / np.sqrt((n_reference + 1.0) / n_reference)
    if z_cc < 0:
        abnormality = float(t.cdf(modified_t, df))
        abnormality_lower = float(norm.cdf(z_lower))
        abnormality_upper = float(norm.cdf(z_upper))
        tail = "lower"
    else:
        abnormality = float(t.sf(modified_t, df))
        abnormality_lower = float(norm.sf(z_upper))
        abnormality_upper = float(norm.sf(z_lower))
        tail = "upper"

    return {
        "df": df,
        "z_cc": float(z_cc),
        "z_cc_ci_lower": z_lower,
        "z_cc_ci_upper": z_upper,
        "abnormality_tail": tail,
        "abnormality_percent": 100.0 * abnormality,
        "abnormality_ci_lower_percent": 100.0 * abnormality_lower,
        "abnormality_ci_upper_percent": 100.0 * abnormality_upper,
    }


def build(input_path: Path, output_path: Path) -> None:
    results = pd.read_csv(input_path)
    interval_rows = [
        interval_estimates(float(row.descriptive_z), int(row.n_control))
        for row in results.itertuples(index=False)
    ]
    intervals = pd.DataFrame(interval_rows)
    augmented = pd.concat([results.reset_index(drop=True), intervals], axis=1)

    # Numerical audit: the reported modified t must match the value implied by
    # z_CC and the reference sample size.
    max_t_difference = float(
        np.max(np.abs(augmented["crawford_howell_t"] - augmented["z_cc"] /
                      np.sqrt((augmented["n_control"] + 1.0) / augmented["n_control"])))
    )
    if max_t_difference > 1e-10:
        raise RuntimeError(f"Modified-t audit failed (max difference={max_t_difference:g})")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(output_path, index=False)
    print(output_path)
    print(f"rows={len(augmented)}; max_t_difference={max_t_difference:.3g}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.input, args.output)


if __name__ == "__main__":
    main()
