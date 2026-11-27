# Trained model

`har_causal_transformer.pt` — the causal transformer with the anytime objective, seed 0,
trained on the full training split.

It is included because the assignment asks for the trained model when training takes long,
and because it lets a reviewer inspect the attention maps without training anything.

## What produced it

```bash
python src/train.py --model transformer --mask causal --anytime-loss \
                    --epochs 30 --seed 0 --out runs/main
```

* data: UCI HAR, official train split minus 4 validation volunteers (5916 windows),
  standardised with training statistics only;
* model: `d_model=64`, 4 heads, 2 blocks, FFN width 128, dropout 0.1 — **67 718 parameters**;
* optimiser: AdamW, lr 1e-3, weight decay 1e-2, batch 64, early stopping on validation
  macro-F1 (patience 8, stopped after 13 epochs);
* hardware: 16-core CPU, CPU-only PyTorch, ~7 minutes;
* test macro-F1: **0.8768**, test accuracy **0.8772** (single seed; the 3-seed mean is
  reported in the README).

## How to use it

```bash
# regenerate the attention figures from this checkpoint
python src/visualize.py --ckpt models/har_causal_transformer.pt --out results

# or load it in Python
import sys; sys.path.insert(0, "src")
import torch, models as M
ckpt = torch.load("models/har_causal_transformer.pt", weights_only=False)
model = M.build_model("transformer", ckpt["config"])
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

The checkpoint stores the full configuration and the standardisation statistics, so it is
self-contained: no other file is needed to run it.
