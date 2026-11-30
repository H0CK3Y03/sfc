#!/usr/bin/env bash
#
# run_demo.sh -- the short "does it work" run required by the assignment.
#
# It takes about two minutes on a CPU and does three things:
#   1. verifies the implementation (32 tests),
#   2. trains a small causal transformer for a few epochs on 20 % of the data,
#   3. draws the attention figures from the resulting checkpoint.
#
# Nothing here is meant to produce publishable numbers -- it proves the pipeline runs.
#
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  if [ "$PY" != ".venv/bin/python" ]; then
    echo "error: PY=$PY is not executable" >&2
    exit 1
  fi
  # No venv (e.g. python3-venv is missing on the VM): use the system interpreter if it can
  # already import the dependencies, so nothing has to be installed.
  if python3 -c "import torch, numpy, matplotlib, sklearn" 2>/dev/null; then
    echo "note: .venv not usable; using the system python3 (dependencies already present)"
    PY=python3
  else
    echo "error: no usable environment. Run:  bash install.sh" >&2
    exit 1
  fi
fi
# Whatever interpreter was chosen must actually have PyTorch; otherwise the failure would be
# a traceback from deep inside the tests.
if ! "$PY" -c "import torch" 2>/dev/null; then
  echo "error: $PY cannot import torch." >&2
  echo "       Run:  bash install.sh     (or  PY=/path/to/python3 bash run_demo.sh)" >&2
  exit 1
fi

echo "=============================================================="
echo " 1/4  correctness tests of the hand-written attention"
echo "=============================================================="
"$PY" tests/test_attention.py

echo
echo "=============================================================="
echo " 2/4  training: causal transformer, 3 epochs, 20 % of the data"
echo "=============================================================="
# --force: a demonstration must exercise the CURRENT preprocessing and training code, not
# reuse a checkpoint left over from an earlier version of the project.
"$PY" src/train.py \
  --model transformer --mask causal --anytime-loss \
  --epochs 3 --frac 0.2 --out runs/demo --force

echo
echo "=============================================================="
echo " 3/4  attention figures from the checkpoint"
echo "=============================================================="
CKPT=$(ls -t runs/demo/ckpt/*.pt | head -n 1)   # newest, in case old ones linger
"$PY" src/visualize.py --ckpt "$CKPT" --out results/demo

echo
echo "=============================================================="
echo " 4/4  step-by-step forward pass for one window"
echo "=============================================================="
"$PY" src/explain.py --ckpt "$CKPT" --class SITTING --out results/demo

echo
echo "Open results/demo/fig_attention_maps.png and fig_attention_lags.png."
echo "The output is a causal (lower-triangular) attention pattern: each timestep"
echo "looks only at itself and the past, which is what enables early classification."
