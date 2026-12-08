#!/usr/bin/env bash
#
# make_submission.sh -- build the archive that is uploaded to the faculty information system.
#
# The assignment fixes the name: n-login.zip, where n is the variant number and login is
# the school login. For variant 5 and login "xlogin00" that is 5-xlogin00.zip.
#
# The archive must contain source code, configuration files, install/run scripts, README and
# the technical report PDF. It must NOT contain the virtual environment, the dataset (~270 MB)
# or trained checkpoints (~20 MB), which can be regenerated. The per-run JSON logs of runs/main
# DO ship (~0.5 MB): they make `run_evaluate.sh` re-evaluable without training. Scratch
# directories (demo/quick/smoke/tune) do not ship.
#
# results/ IS included (1.9 MB): tables and figures are the evidence the report refers to, and
# they let the reader check the numbers without re-running a 6-hour grid.
#
# presentations/ is EXCLUDED on purpose: those are the course's own lecture PDFs (35 MB of
# third-party material), not the student's work. assignment.txt is excluded for the same
# reason. sentinel/ is a reference checkout of another project (used as the source of the
# FIT presentation template); the template files themselves are vendored under slides/.
# All three stay in the working directory, they just do not belong in the submission.
#
# Usage:
#   bash make_submission.sh xlogin00
#   VARIANT=5 bash make_submission.sh xlogin00
#
set -euo pipefail
cd "$(dirname "$0")"

LOGIN=${1:-}
VARIANT=${VARIANT:-5}

if [ -z "$LOGIN" ]; then
  echo "usage: bash make_submission.sh <login>    (e.g. bash make_submission.sh xlogin00)" >&2
  exit 2
fi
# Validate before the name is used in `rm -f`: an empty, absolute or path-like argument
# must never become a deletion target.
if ! printf '%s' "$LOGIN" | grep -Eq '^[a-z][a-z0-9]{4,}$'; then
  echo "error: login '$LOGIN' does not look like a school login (lowercase letters/digits)" >&2
  exit 2
fi
if ! printf '%s' "$VARIANT" | grep -Eq '^[0-9]+$'; then
  echo "error: VARIANT '$VARIANT' must be a number" >&2
  exit 2
fi

NAME="${VARIANT}-${LOGIN}.zip"

# Required deliverables. Fail BEFORE creating anything: an archive without the report is
# not a submission, and silently shipping one is worse than refusing.
REQUIRED_FILES=(
  README.md requirements.txt .gitattributes
  install.sh run_demo.sh run_evaluate.sh run_explain.sh run_experiment.sh make_submission.sh
  report/report.pdf report/report.tex slides/slides.pdf slides/slides.tex
  data/download.py
  src/attention.py src/data.py src/evaluate.py src/explain.py src/models.py
  src/train.py src/utils.py src/visualize.py
  tests/test_attention.py
  models/README.md models/har_causal_transformer.pt
)
missing=0
for f in "${REQUIRED_FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "error: required file is missing: $f" >&2
    missing=1
  fi
done
if ! find runs/main -name '*.json' -print -quit 2>/dev/null | grep -q .; then
  echo "error: no run logs under runs/main -- the archive would not be re-evaluable" >&2
  missing=1
fi

if [ "$missing" -ne 0 ]; then
  echo "refusing to build an incomplete archive" >&2
  echo "(any archive from a previous run, if present, was left untouched)" >&2
  exit 3
fi

rm -f "$NAME"
# -r = recursive, -9 = best compression.
# -x = exclude: generated/huge/regenerable things.
# `${LOGIN}-*.pdf` are files exported from the information system (automated grading
# feedback); they are useful locally but are not part of the submission.
# Per-run JSON logs of the canonical grid DO ship (~0.5 MB): they let a reader reproduce
# every table and figure with `bash run_evaluate.sh` without training. Checkpoints (20 MB)
# and scratch directories do not.
zip -r -9 "$NAME" . \
  -x ".venv/*" \
  -x "runs/*/ckpt/*" \
  -x "runs/demo/*" -x "runs/quick/*" -x "runs/smoke/*" -x "runs/tune/*" \
  -x "results_quick/*" \
  -x "results/demo/*" \
  -x "results_demo/*" \
  -x "results_tune/*" \
  -x "data/raw/*" \
  -x "presentations/*" \
  -x "sentinel/*" \
  -x "assignment.txt" \
  -x "**/__pycache__/*" \
  -x "*.pyc" \
  -x "*.aux" -x "*.log" -x "*.out" -x "*.nav" -x "*.snm" -x "*.toc" -x "*.vrb" \
  -x "*.fdb_latexmk" -x "*.fls" -x "*.synctex.gz" \
  -x "${LOGIN}-*.pdf" \
  -x "*.zip" \
  -x ".git/*" \
  > /dev/null

echo "created $NAME"
echo
unzip -l "$NAME" | tail -n +4 | sed -n '1,40p'   # sed reads all input (no SIGPIPE)
echo
echo "total size: $(du -h "$NAME" | cut -f1)"
