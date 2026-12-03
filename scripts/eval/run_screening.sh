#!/bin/bash
# Screening analyses on the held-out library and the analogue search, for all
# four variants. Run from the repository root after prediction on the held-out
# library (README step 2) and the retrieval step (README step 4) have finished.
#
#   bash scripts/eval/run_screening.sh
#   SEEDS="0" bash scripts/eval/run_screening.sh        # fewer than three seeds
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PY=${PY:-python}
SEEDS=${SEEDS:-0 1 2}
OUT=results/screening

"$PY" scripts/eval/screening_metrics.py --seeds $SEEDS --out-dir "$OUT"
"$PY" scripts/eval/screening_chemistry.py --results-dir "$OUT" > /dev/null
"$PY" scripts/eval/gap_error_by_range.py --seeds $SEEDS --out-dir "$OUT"
"$PY" scripts/eval/screening_figures.py --results-dir "$OUT" --out-dir "$OUT/figures"
"$PY" scripts/eval/analogue_search.py --seeds $SEEDS --out-dir results/analogue_search
