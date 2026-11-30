#!/usr/bin/env bash
#
# run_explain.sh -- step through ONE window of the trained model, stage by stage.
#
# Thin wrapper around `src/explain.py`: finds a usable Python, checks that the default
# checkpoint exists (unless you pass your own --ckpt), and forwards every argument.
#
# By default it uses the trained model bundled with the archive
# (models/har_causal_transformer.pt), so no training is needed.
#
#   bash run_explain.sh                                  # bundled model, first test window
#   bash run_explain.sh --timesteps                      # classify from every prefix
#   bash run_explain.sh --class SITTING --head 1
#   bash run_explain.sh --ckpt runs/main/ckpt/<file>.pt --index 3
#   bash run_explain.sh --allow-legacy-checkpoint        # only for old trusted checkpoints
#
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
if ! "$PY" -c "import torch, matplotlib" 2>/dev/null; then
  echo "error: $PY cannot import torch/matplotlib." >&2
  echo "       Run:  bash install.sh" >&2
  exit 1
fi

# The default checkpoint is shipped with the archive; explain.py reports a clear error if it
# is missing, but a hint here is friendlier when someone deleted it.
default_ckpt=models/har_causal_transformer.pt
has_ckpt_arg=0
for arg in "$@"; do
  case "$arg" in --ckpt|--ckpt=*) has_ckpt_arg=1 ;; esac
done
if [ "$has_ckpt_arg" -eq 0 ] && [ ! -f "$default_ckpt" ]; then
  echo "note: $default_ckpt not found; generate one with:  bash run_demo.sh" >&2
fi

"$PY" src/explain.py "$@"
