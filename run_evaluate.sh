#!/usr/bin/env bash
#
# run_evaluate.sh -- rebuild every table and figure from the stored run logs.
#
# This is a thin wrapper around `src/evaluate.py`: it finds a usable Python (the local .venv,
# or the system interpreter), checks that there is something to analyse, and prints where the
# results went. Arguments are passed through, e.g.
#
#   bash run_evaluate.sh                          # runs/  -> results/
#   bash run_evaluate.sh --runs runs/quick --out results_quick
#   bash run_evaluate.sh --min-seeds 3 --strict
#
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
if ! "$PY" -c "import torch, matplotlib, sklearn" 2>/dev/null; then
  echo "error: $PY cannot import the dependencies (torch, matplotlib, sklearn)." >&2
  echo "       Run:  bash install.sh" >&2
  exit 1
fi

# Default to the canonical runs/main. Scratch directories (demo/quick/smoke/tune) are
# one-seed plumbing runs and must never be mixed into the report tables by accident.
RUNS=runs/main
OUT=results
has_out=0
prev=""
for arg in "$@"; do
  if [ "$prev" = "--runs" ]; then RUNS="$arg"; fi
  if [ "$prev" = "--out" ];  then OUT="$arg"; has_out=1; fi
  case "$arg" in
    --runs=*) RUNS="${arg#--runs=}" ;;
    --out=*)  OUT="${arg#--out=}"; has_out=1 ;;
  esac
  prev="$arg"
done

# If the user explicitly points at a scratch directory, evaluate it -- but do not overwrite
# the report tables: use a separate output directory unless --out was given.
case "${RUNS##*/}" in
  demo|smoke|quick|tune)
    EXPLICIT_SCRATCH=1
    [ "$has_out" -eq 0 ] && OUT="results_${RUNS##*/}"
    ;;
  *) EXPLICIT_SCRATCH=0 ;;
esac
if [ ! -d "$RUNS" ]; then
  echo "error: directory $RUNS does not exist." >&2
  echo "       Train something first:  bash run_experiment.sh   (QUICK=1 for a small grid)" >&2
  exit 1
fi
if [ "$EXPLICIT_SCRATCH" -eq 1 ]; then
  real_runs=$(find "$RUNS" -name '*.json' -print -quit 2>/dev/null)
else
  real_runs=$(find "$RUNS" -name '*.json' 2>/dev/null \
              -not -path '*/demo/*' -not -path '*/smoke/*' -not -path '*/quick/*' -not -path '*/tune/*' \
              -print -quit)
fi
if [ -z "$real_runs" ]; then
  if find "$RUNS" -name '*.json' -print -quit 2>/dev/null | grep -q .; then
    first=$(find "$RUNS" -name '*.json' 2>/dev/null | head -n 1 | xargs -r dirname)
    echo "error: only demo/quick/smoke/tune runs found under $RUNS." >&2
    echo "       Those are excluded from the report tables by design (one-seed plumbing runs)." >&2
    echo "       Evaluate them explicitly:   bash run_evaluate.sh --runs $first" >&2
    echo "       Or produce real results:    bash run_experiment.sh   (QUICK=1 for a small grid)" >&2
  else
    echo "error: no run log files found under $RUNS -- nothing to evaluate yet." >&2
    echo "       Train something first:" >&2
    echo "           bash run_demo.sh                 # ~2 min, one small model" >&2
    echo "           bash run_experiment.sh           # the full grid (hours)" >&2
    echo "           QUICK=1 bash run_experiment.sh   # tiny grid into runs/quick" >&2
  fi
  exit 1
fi

echo "== evaluating $RUNS -> $OUT/ =="
"$PY" src/evaluate.py --runs "$RUNS" --out "$OUT" "$@"

echo
echo "Done."
echo "  Tables:  $OUT/results.md   $OUT/ablations.md   $OUT/stats.json"
echo "  Figures: $OUT/*.png  (and .pdf)"
