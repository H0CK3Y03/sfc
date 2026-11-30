# Trained model

`har_causal_transformer.pt` — the causal transformer with the anytime objective, seed 0,
trained on the full training split.

## What produced it

```bash
python src/train.py --model transformer --mask causal --anytime-loss \
                    --epochs 30 --seed 0 --out runs/main
```

* data: UCI HAR, official train split minus 4 validation volunteers (5916 windows),
  standardised with training statistics only,
* model: `d_model=64`, 4 heads, 2 blocks, FFN width 128, dropout 0.1 — **67 718 parameters**,
* optimiser: AdamW, lr 1e-3, weight decay 1e-2, batch 64, early stopping on validation
  macro-F1 (patience 8, stopped after 13 epochs),
* hardware: 16-core CPU, CPU-only PyTorch, ~7 minutes,
* test macro-F1: **0.8768**, test accuracy **0.8772** (single seed, the 3-seed mean is
  reported in the README).

## How to use it

```bash
# this is the default checkpoint of the walkthrough
bash run_explain.sh --class SITTING
bash run_explain.sh --timesteps        # decision over time

# regenerate the attention figures from it
python src/visualize.py --ckpt models/har_causal_transformer.pt --out results

# or load it in Python
import sys; sys.path.insert(0, "src")
import models as M
from utils import load_checkpoint

ckpt = load_checkpoint("models/har_causal_transformer.pt")   # safe loader (weights_only=True)
model = M.build_model("transformer", ckpt["config"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
```
