#!/usr/bin/env bash
#
# install.sh -- one command to go from a fresh Ubuntu VM to a working project.
#
# The assignment requires the installation of dependencies to be automated and to work
# WITHOUT administrator rights. Everything therefore goes into a local virtual
# environment (./.venv) and nothing is installed system-wide.
#
# Usage:
#   bash install.sh              # CPU build (use this in the SFC VM)
#   bash install.sh --cuda       # CUDA build (only if you have an NVIDIA GPU)
#   bash install.sh --no-data    # skip the dataset download
#
set -euo pipefail

USE_CUDA=0
FETCH_DATA=1
for arg in "$@"; do
  case "$arg" in
    --cuda)    USE_CUDA=1 ;;
    --no-data) FETCH_DATA=0 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")"

echo "== 1/5  checking python =="
if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 not found. Install it with: sudo apt install python3 python3-venv" >&2
  exit 1
fi
python3 -c 'import sys; assert sys.version_info >= (3, 9), "need Python >= 3.9"'
python3 --version

echo "== 2/5  creating virtual environment (.venv) =="
if [ ! -d .venv ]; then
  python3 -m venv .venv
else
  echo "   .venv already exists, reusing it"
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip

echo "== 3/5  installing PyTorch =="
# PyTorch publishes separate wheels for CPU and CUDA. The CPU wheel is ~200 MB and is the
# one that matches the grading VM; the CUDA wheel is ~2.5 GB. The rest of the packages
# come from the normal PyPI index (that is why this is two commands and not one).
if [ "$USE_CUDA" -eq 1 ]; then
  pip install --quiet torch --index-url https://download.pytorch.org/whl/cu121
else
  pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "== 4/5  installing the remaining requirements =="
pip install --quiet -r requirements.txt

echo "== 5/5  data + verification =="
if [ "$FETCH_DATA" -eq 1 ]; then
  python data/download.py
fi
python tests/test_attention.py

cat <<'EOF'

Done.

  Activate the environment:   source .venv/bin/activate
  Quick demo (~2 min):        bash run_demo.sh
  Full experiment (hours):    bash run_experiment.sh
  Analyse the results:        python src/evaluate.py
EOF
