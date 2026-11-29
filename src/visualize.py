"""
visualize.py -- what did the transformer actually look at?

Attention is the rare mechanism whose internal decision can be read off directly: for
every pair of timesteps (i, j) there is a number saying how much position i used position
j. This file produces the two figures that make that visible:

  fig_attention_maps  one attention matrix per layer-1 head, per activity class
  fig_attention_lags  mean attention weight as a function of the time lag (t - j), per head

Interpretation guide (also for the report):
  * mass on the diagonal            -> "look at myself"
  * mass just above/below diagonal  -> "look at the previous/next timestep" (local smoothing)
  * mass concentrated at some lag L -> the head learned a periodic relation of period L
  * a nearly uniform row            -> the head is averaging, i.e. it learned little
  * a triangular pattern            -> correct behaviour for a causal mask

Usage:
    .venv/bin/python src/visualize.py --ckpt runs/main/ckpt/<run_id>__seed0.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Readability: these figures are shrunk to column width in the report.
matplotlib.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})
import numpy as np
import torch

import data as D
import models as M
from utils import CLASS_NAMES


def load_checkpoint(path: str | Path):
    """Rebuild the model from the config stored next to the weights."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = M.build_model("transformer", cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


def get_test_windows(data_dir: str, cfg: dict, ckpt: dict | None = None,
                     batch: int = 512):
    """Load the official test split, normalised exactly as the checkpoint was trained.

    The normalisation must match the training run, otherwise the attention maps show the
    effect of a distribution shift instead of the learned behaviour. The checkpoint stores
    the mean/std it was trained with, and those are the authoritative statistics: a model
    trained on 20 % of the data was standardised with that subset's statistics, not with the
    statistics of the full training split. Only if an old checkpoint has no stored statistics
    do we reproduce the run's data fraction and seed, which regenerates the same subset and
    therefore the same scaler.
    """
    if ckpt is not None and "mean" in ckpt and "std" in ckpt:
        x_te, y_te, _ = D.load_test(data_dir, ckpt["mean"], ckpt["std"])
    else:
        prep = D.prepare(data_dir, val_mode=cfg["val_mode"],
                         n_val_subjects=cfg.get("n_val_subjects", 4),
                         frac=cfg.get("frac", 1.0), seed=cfg.get("seed", 0))
        x_te, y_te, _ = prep["test"]
    return x_te, y_te, x_te[:batch]


def fig_attention_maps(model, x_te: np.ndarray, y_te: np.ndarray, cfg: dict,
                       out_dir: Path) -> None:
    """Grid: rows = activity classes, columns = heads. Layer 0 (closest to the input)."""
    # Two visually different activities are enough: three rows of four heads made every
    # panel too small to read when the figure is scaled to a report column.
    classes = (0, 3)                           # WALKING, SITTING
    picks = []
    for cls in classes:
        idx = int(np.flatnonzero(y_te == cls)[0])
        picks.append(idx)

    xb = torch.from_numpy(x_te[picks]).float()
    with torch.no_grad():
        _, attn_maps = model.forward_with_attention(xb)

    # attn_maps[layer] has shape (B, H, T, T); we plot the first layer
    attn = attn_maps[0].cpu().numpy()          # (B, H, T, T)
    n_heads = attn.shape[1]
    n_rows = len(picks)

    fig, axes = plt.subplots(n_rows, n_heads,
                             figsize=(3.0 * n_heads, 3.0 * n_rows + 0.8), squeeze=False)
    for r, (idx, cls) in enumerate(zip(picks, classes)):
        for h in range(n_heads):
            ax = axes[r, h]
            ax.imshow(attn[r, h], cmap="viridis", aspect="auto", vmin=0)
            if r == 0:
                ax.set_title(f"head {h + 1}")
            if h == 0:
                ax.set_ylabel(f"{CLASS_NAMES[cls]}\nquery timestep", fontsize=9)
            ax.set_xlabel("key timestep")
            ax.tick_params(labelsize=8)
    mode = cfg["mask"] + ", " + cfg["pos_encoding"] + " PE"
    fig.suptitle(f"Attention weights, layer 1 ({mode})", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_attention_maps.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] wrote {out_dir/'fig_attention_maps.png'}")


def fig_attention_lags(model, x_batch: np.ndarray, cfg: dict, out_dir: Path) -> None:
    """Average attention weight as a function of lag = query position - key position.

    Averaging over many windows and over query positions removes the noise of a single
    matrix, and leaves the *typical* behaviour of each head: does it look at neighbours
    (peak near lag 0), at a fixed period (peak at lag ~L), or everywhere (flat)?
    """
    xb = torch.from_numpy(x_batch).float()
    with torch.no_grad():
        _, attn_maps = model.forward_with_attention(xb)

    t = xb.shape[1]
    lags = np.arange(0, t)                     # 0 = self, k = k timesteps back
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for h, attn in enumerate(attn_maps[0].mean(dim=0)):   # (T, T) averaged over batch
        a = attn.numpy()
        # position i attends to j <= i (causal) or all j; tabulate by lag = i - j
        prof = np.array([np.mean([a[i, i - L] for i in range(L, t)]) for L in lags])
        # normalise so different heads are comparable
        ax.plot(lags, prof / prof.sum(), marker="", label=f"head {h + 1}")

    ax.set_xlabel("lag in timesteps (0 = same timestep)")
    ax.set_ylabel("share of attention mass")
    ax.set_title(f"Attention profile by lag ({cfg['mask']} mask)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_attention_lags.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] wrote {out_dir/'fig_attention_lags.png'}")


def attention_stats(model, x_batch: np.ndarray, cfg: dict, out_dir: Path) -> dict:
    """Quantify how selective each head is, and write it to JSON for the report.

    Three numbers per head:
      self_weight     mean weight a position puts on itself
      max_weight      largest single entry (1.0 = a hard lookup, 1/T = uniform)
      norm_entropy    entropy of a row divided by log(T): 1.0 = uniform attention,
                      0.0 = one-hot attention. This is the honest way to say "the head
                      learned something" instead of eyeballing a heatmap.
      top_lags        lags (i-j) that receive the most mass on average
    """
    xb = torch.from_numpy(x_batch).float()
    with torch.no_grad():
        _, attn_maps = model.forward_with_attention(xb)

    a = attn_maps[0].mean(dim=0).numpy()          # (H, T, T) averaged over the batch
    n_heads, t, _ = a.shape
    lags = np.arange(t)
    causal = cfg["mask"] == "causal"
    # With a causal mask, position 0 can only attend to itself, so its row is trivially
    # one-hot (weight 1.0, entropy 0). Including it would distort every average, so the
    # statistics are computed over rows 1..T-1.
    rows = slice(1, None) if causal else slice(None)
    out = {"mask": cfg["mask"], "layer": 0, "sequence_length": int(t), "heads": []}

    print(f"\n[attention] layer 1, averaged over {len(x_batch)} test windows")
    print(f"{'head':>4} {'self':>7} {'max':>7} {'entropy':>8}   top lags (mass)")
    for h in range(n_heads):
        row = a[h][rows]
        ent = float(-(row * np.log(row + 1e-12)).sum(1).mean() / np.log(t))
        prof = np.zeros(t)
        for L in lags:
            if causal:
                # lag L = "L timesteps back": valid whenever i >= L
                prof[L] = np.mean([a[h, i, i - L] for i in range(L, t)]) if L < t else 0.0
            else:
                # symmetric: average over both directions |i - j| = L
                vals = [a[h, i, i - L] for i in range(L, t)]
                if L > 0:
                    vals += [a[h, i, i + L] for i in range(0, t - L)]
                prof[L] = float(np.mean(vals)) if vals else 0.0
        top = np.argsort(prof)[::-1][:5]
        rec = {
            "head": h + 1,
            "self_weight": float(np.mean(np.diag(row))),
            "max_weight": float(row.max()),
            "norm_entropy": ent,
            "top_lags": [int(L) for L in top],
            "top_lag_mass": [float(prof[L]) for L in top],
        }
        out["heads"].append(rec)
        print(f"{h + 1:>4} {rec['self_weight']:7.3f} {rec['max_weight']:7.3f} "
              f"{ent:8.3f}   "
              + ", ".join(f"{int(L)}({prof[L]:.3f})" for L in top))

    (out_dir / "attention_stats.json").write_text(json.dumps(out, indent=2))
    print(f"[visualize] wrote {out_dir/'attention_stats.json'} "
          f"(entropy near 1.0 = uniform attention = the head learned little)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, cfg, ckpt = load_checkpoint(args.ckpt)
    x_te, y_te, x_batch = get_test_windows(args.data_dir, cfg, ckpt)

    print(f"[visualize] {Path(args.ckpt).name}")
    print(f"[visualize] mask={cfg['mask']}  heads={cfg['n_heads']}  depth={cfg['depth']}  "
          f"pe={cfg['pos_encoding']}")

    fig_attention_maps(model, x_te, y_te, cfg, out_dir)
    fig_attention_lags(model, x_batch, cfg, out_dir)
    attention_stats(model, x_batch, cfg, out_dir)

    if "mean" in ckpt:
        print("[visualize] inputs standardised with the checkpoint's own mean/std")
    else:
        print("[visualize] checkpoint has no stored statistics; reproduced its data fraction")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
