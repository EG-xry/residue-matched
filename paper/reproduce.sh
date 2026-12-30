#!/bin/sh
# Recompute every result, table and figure of the paper from the inputs.
#
#   sh reproduce.sh
#
# Needs the inputs that are not in the repository (python3 restore_inputs.py). The steps
# for CARD11, glucokinase and the per assay ProteinGym statistics run only when
# PROTEINGYM_DIR names a folder with the ProteinGym 1.3 files (README.md); without it
# the stored results in benchmarks/results/ are used.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results supplement figures logs benchmarks/tables
python3 restore_inputs.py --check
if [ -f external/panel/task6_mechanism_panel.csv ]; then
    PANEL=a3_panel
else
    PANEL=
    echo "Skipping the clinical panel (Note 1): its score tables are not here (README.md)"
fi

# Potassium channel assays
for step in a0_scores $PANEL a1_build_kcnq4_table a2_kcnq4_tests a5_kcnq4_followup a6_controls a7_kcnq1; do
    echo "Running $step"
    python3 "analysis/$step.py" > "logs/$step.log"
done
echo "Running the KCNH2 assay"
python3 replication/current/current.py > logs/kcnh2.log
python3 build/export_tables.py --analysis-inputs
echo "Running a8_permutation and a9_surface"
python3 analysis/a8_permutation.py > logs/a8_permutation.log
python3 analysis/a9_surface.py > logs/a9_surface.log
if [ -n "$PANEL" ]; then python3 build/export_tables.py --columns; fi

# Baseline, expectation from position, CARD11, glucokinase and ProteinGym
echo "Running the benchmarks"
python3 benchmarks/analysis/b1_channels.py > logs/b1_channels.log
python3 benchmarks/analysis/b5_expected.py > logs/b5_expected.log
if [ -n "${PROTEINGYM_DIR:-}" ]; then
    python3 benchmarks/analysis/b2_proteingym.py compute "$PROTEINGYM_DIR" > logs/b2_compute.log
    python3 benchmarks/analysis/b2_validate.py "$PROTEINGYM_DIR" > logs/b2_validate.log
    python3 benchmarks/analysis/b3_increase.py "$PROTEINGYM_DIR" > logs/b3_increase.log
fi
python3 benchmarks/analysis/b2_proteingym.py summary > logs/b2_summary.log
python3 benchmarks/analysis/b8_columns.py > logs/b8_columns.log
python3 benchmarks/analysis/collect_tables.py

# Figures
echo "Drawing the figures"
python3 analysis/make_figures.py > logs/make_figures.log
python3 benchmarks/analysis/fig6.py > logs/fig6.log

sh analysis/run_checks.sh
