#!/usr/bin/env python3
"""Copy the seven tables that the paper reports from benchmarks/tables/ to supplement/.

    python3 benchmarks/analysis/collect_tables.py

The scripts in this folder number their tables in the order in which they were written.
The paper reports seven of them as Tables S14 to S19; this step gives them those numbers
and writes the matching rows of the column dictionary to Table_S0_additions.csv.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "tables"
OUT = HERE.parents[1] / "supplement"
TABLES = {
    "Table_S14_substitution_matrix_baseline.csv": "Table_S14_substitution_matrix_baseline.csv",
    "Table_S19b_observed_minus_expected.csv": "Table_S15_observed_minus_expected.csv",
    "Table_S19_shuffle_power.csv": "Table_S15b_shuffle_power.csv",
    "Table_S22_other_proteins.csv": "Table_S16_card11_glucokinase.csv",
    "Table_S20_proteingym_models.csv": "Table_S17_proteingym_models.csv",
    "Table_S20b_proteingym_models_vs_matrix.csv": "Table_S18_proteingym_models_vs_matrix.csv",
    "Table_S21_proteingym_assays.csv": "Table_S19_proteingym_assays.csv",
}

OUT.mkdir(exist_ok=True)
for old, new in TABLES.items():
    shutil.copy(WORK / old, OUT / new)
with open(WORK / "Table_S0_additions.csv", newline="") as fh:
    rows = [r for r in csv.DictReader(fh) if r["table"] in TABLES]
assert {r["table"] for r in rows} == set(TABLES)
with open(OUT / "Table_S0_additions.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["table", "column", "description"])
    w.writerows((TABLES[r["table"]], r["column"], r["description"]) for r in rows)
print(f"{len(TABLES)} tables and {len(rows)} column descriptions written to {OUT.name}/")
