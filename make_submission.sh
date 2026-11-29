#!/usr/bin/env bash
#
# make_submission.sh -- build the archive that is uploaded to the faculty information system.
#
# The assignment fixes the name: n-login.zip, where n is the variant number and login is
# the school login. For variant 5 and login "xlogin00" that is 5-xlogin00.zip.
#
# The archive must contain source code, configuration files, install/run scripts, README and
# the technical report PDF. It must NOT contain the virtual environment, the dataset (20+ MB)
# or per-run logs (runs/, ~20 MB), which can be regenerated.
#
# results/ IS included (1.9 MB): tables and figures are the evidence the report refers to, and
# they let the reader check the numbers without re-running a 6-hour grid.
#
# presentations/ is EXCLUDED on purpose: those are the course's own lecture PDFs (35 MB of
# third-party material), not the student's work. assignment.txt is excluded for the same
# reason. Both stay in the working directory, they just do not belong in the submission.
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

if [ ! -f report/report.pdf ]; then
  echo "warning: report/report.pdf is missing. The assignment requires the report in the" >&2
  echo "         archive; build it first and put it at report/report.pdf." >&2
fi

rm -f "$NAME"
# -r = recursive, -9 = best compression.
# -x = exclude: generated/huge/regenerable things.
zip -r -9 "$NAME" . \
  -x ".venv/*" \
  -x "runs/*" \
  -x "results_quick/*" \
  -x "data/raw/*" \
  -x "presentations/*" \
  -x "assignment.txt" \
  -x "**/__pycache__/*" \
  -x "*.pyc" \
  -x "*.aux" -x "*.log" -x "*.out" -x "*.nav" -x "*.snm" -x "*.toc" -x "*.vrb" \
  -x "*.zip" \
  -x ".git/*" \
  > /dev/null

echo "created $NAME"
echo
unzip -l "$NAME" | tail -n +4 | head -40
echo
echo "total size: $(du -h "$NAME" | cut -f1)"
