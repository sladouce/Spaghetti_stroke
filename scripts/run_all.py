"""Reproduce every analysis, table and figure of the manuscript from the shared data.

Usage:
    python scripts/run_all.py            # full run, ending with the check against the manuscript
    python scripts/run_all.py --skip-figures
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

STEPS = [
    ("Main gaze analysis (Table 2, Table S5, Figure 2 data)", ["run_analysis.py"]),
    ("Gaze analysis with the 19 comparison participants who have complete motion data (Table S6)",
     ["run_analysis.py", "--config", str(ROOT / "config" / "analysis_complete_motion.json"), "--no-spatial"]),
    ("Interval estimates for the single-case statistics (Table S5)", ["build_reporting_statistics.py"]),
    ("Leave-one-out and alternative region definitions (Tables S7 and S11)", ["run_sensitivity.py"]),
    ("Table S1: unchanged plate centres", ["build_table_s1.py"]),
    ("Table S2: change across the recording", ["build_table_s2.py"]),
    ("Table S4: head and trunk movement", ["build_table_s4.py"]),
    ("Eye and head contributions, their drift, and the check of the inertial angles",
     ["build_eye_head_analyses.py"]),
    ("Tables 2, S3, S5, S6 and S7", ["build_manuscript_tables.py"]),
    ("Tables S9-S12: data flow, constant offset, leave-one-out and first 200 s",
     ["build_supplementary_analyses.py"]),
    ("Table S8 and values reported in the text", ["build_text_values.py"]),
]
FIGURES = [
    ("Figure 1: set-up, reference frame and components of gaze laterality", ["build_figure1_setup.py"]),
    ("Figure 2 and Figure S1: gaze relative to the plate centre", ["build_figure2_gaze_composite.py"]),
]
CHECK = [("Comparison with the published values", ["check_manuscript_values.py"])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-figures", action="store_true")
    arguments = parser.parse_args()
    steps = STEPS + ([] if arguments.skip_figures else FIGURES) + CHECK
    start = time.time()
    for number, (title, command) in enumerate(steps, start=1):
        print(f"\n=== [{number}/{len(steps)}] {title}", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / command[0]), *command[1:]], cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL if command[0] != "check_manuscript_values.py" else None)
    print(f"\nAll steps completed in {time.time() - start:.0f} s. Outputs are in {ROOT / 'results'}.")


if __name__ == "__main__":
    main()
