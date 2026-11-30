#!/usr/bin/env bash
#
# run_experiment.sh -- the full experiment grid from the report.
#
# Every run is independent and resumable: if a results file already exists, that run is
# skipped. If the machine crashes or you stop the script, run it again and it continues.
#
#   bash run_experiment.sh              # full grid (~5-8 h on CPU, ~30 min on a GPU)
#   QUICK=1 bash run_experiment.sh      # tiny version for checking the plumbing (~5 min)
#   DEVICE=cuda bash run_experiment.sh  # use a GPU
#   SEEDS="0 1 2" bash run_experiment.sh
#   PLAN=1 QUICK=1 bash run_experiment.sh  # print the resolved settings, train nothing
#
# The grid is deliberately small. The assignment says a well-executed comparison of two or
# three methods is worth more than a superficial test of many variants.
#
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PY:-}" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
DEVICE=${DEVICE:-auto}
DEV="--device $DEVICE"

if [ "${QUICK:-0}" = "1" ]; then
  # Quick runs use a DIFFERENT output directory. The run id does not contain the epoch count,
  # but the effective configuration (and therefore the reuse check) does, so a quick run would
  # otherwise land on the same path as a full run and the two would reject each other.
  OUT=${OUT:-runs/quick}
  # Quick runs must not overwrite the full experiment's tables and figures: one seed at four
  # epochs is a plumbing test, not a result.
  RES=${RES:-results_quick}
  SEEDS="${SEEDS:-0}"
  SEEDS3="${SEEDS3:-0}"
  EPOCHS="${EPOCHS:-4}"
  FRACS="${FRACS:-0.10 1.00}"
else
  OUT=${OUT:-runs/main}
  RES=${RES:-results}
  # 3 seeds by default: that is what the shipped results and the report use, so a fresh
  # run reproduces them rather than silently producing a different (5-seed) table.
  # NOTE: the headline comparison (E1) uses SEEDS; every other multi-seed group uses SEEDS3.
  # To extend ALL groups to five seeds you must set BOTH:
  #   SEEDS="0 1 2 3 4" SEEDS3="0 1 2 3 4" bash run_experiment.sh
  SEEDS="${SEEDS:-0 1 2}"
  SEEDS3="${SEEDS3:-0 1 2}"
  EPOCHS="${EPOCHS:-30}"
  FRACS="${FRACS:-0.05 0.10 0.25 0.50 1.00}"
fi

if [ "${PLAN:-0}" = "1" ]; then
  # Print the resolved plan instead of training. Useful to check what a QUICK or seeded run
  # would do, and to confirm that quick and full runs write to different directories.
  echo "OUT=$OUT"
  echo "RES=$RES"
  echo "EPOCHS=$EPOCHS"
  echo "SEEDS='$SEEDS'  SEEDS3='$SEEDS3'  FRACS='$FRACS'"
  echo "capacity experiment (E6, 60 epochs): $([ "${QUICK:-0}" = "1" ] && echo skipped || echo included)"
  exit 0
fi

run() {
  # one line per run; train.py skips it if the JSON already exists
  "$PY" src/train.py --out "$OUT" --epochs "$EPOCHS" $DEV "$@"
}

banner() { printf '\n==== %s ====\n' "$*"; }

# --------------------------------------------------------------------------------------
banner "E0  sanity floor: majority class and logistic regression"
# If the transformer cannot beat these, something is broken (or the task is trivial).
for s in 0; do
  run --model majority --seed "$s"
  run --model logreg   --seed "$s"
done

# --------------------------------------------------------------------------------------
banner "E1  headline comparison: 4 models x $(echo $SEEDS | wc -w) seeds"
# transformer (bidirectional, encoder), transformer (causal + anytime loss), CNN, GRU
for s in $SEEDS; do
  run --model transformer --mask none          --seed "$s"
  run --model transformer --mask causal --anytime-loss --seed "$s"
  run --model cnn --seed "$s"
  run --model gru --seed "$s"
done

# --------------------------------------------------------------------------------------
banner "E2  data efficiency: accuracy vs fraction of the training set"
# The 1.00 runs already exist from E1 and will be skipped.
for f in $FRACS; do
  for s in $SEEDS3; do
    run --model transformer --mask none          --frac "$f" --seed "$s"
    run --model transformer --mask causal --anytime-loss --frac "$f" --seed "$s"
    run --model cnn                              --frac "$f" --seed "$s"
    run --model gru                              --frac "$f" --seed "$s"
  done
  # logistic regression is deterministic: one run per fraction is enough
  run --model logreg --frac "$f" --seed 0
done

# --------------------------------------------------------------------------------------
banner "E3  leakage check: window-level validation split"
# val_mode=window puts overlapping windows from the same volunteer on both sides.
# Expect: validation accuracy clearly higher than test accuracy. Quantifies the leak.
for s in $SEEDS3; do
  run --model transformer --mask none --val-mode window --seed "$s"
done

# --------------------------------------------------------------------------------------
banner "E4  ablations: which part of the transformer matters?"
for s in $SEEDS3; do
  run --model transformer --mask none --pos-encoding none --seed "$s"   # no position info
  run --model transformer --mask none --n-heads 1        --seed "$s"   # one head
  run --model transformer --mask none --depth 1          --seed "$s"   # one layer
  run --model transformer --mask none --depth 3          --seed "$s"   # three layers
done

# --------------------------------------------------------------------------------------
banner "E8  lecture variants: ReLU vs GELU, and pre-LN vs post-LN"
# The SFC lecture presents the FFN with ReLU and notes both LayerNorm placements
# (pre-LN on slides 10/12, post-LN on slide 15). These two runs check that the choice
# does not change the conclusion.
for s in $SEEDS3; do
  run --model transformer --mask none --activation relu --seed "$s"
  run --model transformer --mask none --norm post       --seed "$s"
done

# --------------------------------------------------------------------------------------
banner "E9  cosine-only positional encoding (does the sin/cos quadrature matter?)"
for s in $SEEDS3; do
  run --model transformer --mask none --pos-encoding cos --seed "$s"
done

# --------------------------------------------------------------------------------------
banner "E7  mask vs objective: is the causal model's gain from the mask or the anytime loss?"
# Compare with E1's causal+anytime run: same mask, without the multi-position loss.
for s in $SEEDS3; do
  run --model transformer --mask causal --seed "$s"
done

# --------------------------------------------------------------------------------------
banner "E6  capacity (optional, slow): does a wider transformer close the gap?"
# 4x more parameters and 2-3x more training time. Included because a reviewer will ask
# whether the gap in E1 is a capacity artefact. Expect it to help, but to cost far more
# compute than the CNN; that trade-off is itself a result.
# E6 is the slowest group (60 epochs on a 4x wider model) and has no role in a plumbing test,
# so quick mode skips it instead of honouring its hard-coded 60 epochs.
if [ "${QUICK:-0}" != "1" ]; then
  for s in $SEEDS3; do
    run --model transformer --mask none --d-model 128 --n-heads 8 --d-ff 256 \
        --lr 5e-4 --epochs 60 --patience 15 --seed "$s"
  done
fi

# --------------------------------------------------------------------------------------
banner "Finish: aggregate results and draw figures (E5 needs no run of its own)"
"$PY" src/evaluate.py --runs "$OUT" --out "$RES" --min-seeds 1

cat <<EOF

Done. Numbers:  $RES/results.md
      Figures:  $RES/*.png  (also .pdf for the report)
      Attention examples:
        $PY src/visualize.py --ckpt $OUT/ckpt/<run_id>__seed0.pt
EOF
