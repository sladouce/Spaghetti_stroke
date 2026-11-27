"""Compare the regenerated tables and text values with the values published in the manuscript.

The published values are in manuscript_values/ (one CSV per table, plus text_values.csv).
Cells are compared as printed, ignoring white space. The script lists every difference and
exits with status 1 if there is any.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "manuscript_values"
GENERATED = ROOT / "results" / "manuscript_tables"


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def norm(value: str) -> str:
    return "".join(str(value).split())


def main() -> int:
    differences, compared = [], 0
    for published_path in sorted(PUBLISHED.glob("table_*.csv")):
        name = published_path.stem
        generated_path = GENERATED / published_path.name
        if not generated_path.exists():
            differences.append(f"{name}: not generated ({generated_path})")
            continue
        published, generated = read(published_path), read(generated_path)
        if published.shape != generated.shape:
            differences.append(f"{name}: shape {generated.shape}, published {published.shape}")
            continue
        for row in range(len(published)):
            for column in published.columns:
                compared += 1
                if norm(published.at[row, column]) != norm(generated.at[row, column]):
                    differences.append(f"{name}, row {row + 1} ({generated.iat[row, 0]}), {column}: "
                                       f"{generated.at[row, column]!r}, published {published.at[row, column]!r}")

    published = read(PUBLISHED / "text_values.csv")
    generated = read(ROOT / "results" / "manuscript_text_values.csv").set_index("quantity")["value"]
    for record in published.itertuples(index=False):
        compared += 1
        value = generated.get(record.quantity)
        if value is None or norm(value) != norm(record.value):
            differences.append(f"text, {record.section}, {record.quantity}: {value!r}, published {record.value!r}")

    if differences:
        print(f"{len(differences)} of {compared} values differ from the manuscript:")
        print("\n".join(f"  {line}" for line in differences))
        return 1
    print(f"All {compared} values match the manuscript.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
