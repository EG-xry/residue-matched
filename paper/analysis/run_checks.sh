#!/bin/sh
# Checks that read the outputs and write nothing. Run after reproduce.sh.
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
if [ -f supplement/Table_S1_panel_variants.csv ]; then python3 analysis/test_a3_panel.py; fi
python3 analysis/test_a6_controls.py
python3 analysis/clinvar_check.py
python3 replication/current/test_current.py
python3 analysis/verify_external.py
python3 analysis/test_a8_permutation.py
python3 analysis/a9_surface.py --check
echo "all checks passed"
