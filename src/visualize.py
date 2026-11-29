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
import math
import sys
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


def load_checkpoint_visual(path: str | Path, allow_legacy: bool = False):
    """Rebuild the model from the config stored next to the weights."""
    from utils import load_checkpoint as _safe_load
    ckpt = _safe_load(path, allow_legacy=allow_legacy)
    cfg = ckpt["config"]
    model = M.build_model("transformer", cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


def get_test_windows(data_dir: str, cfg: dict, ckpt: dict | None = None):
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
        x_te, y_te, s_te = D.load_test(data_dir, ckpt["mean"], ckpt["std"])
    else:
        prep = D.prepare(data_dir, val_mode=cfg["val_mode"],
                         n_val_subjects=cfg.get("n_val_subjects", 4),
                         frac=cfg.get("frac", 1.0), seed=cfg.get("seed", 0))
        x_te, y_te, s_te = prep["test"]
    return x_te, y_te, s_te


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

    # COLOUR SCALE: with a causal mask the first query can only attend to itself, so its
    # weight is exactly 1.0 in every head. Letting that single entry set vmax=1 washes out
    # everything else, so the colour limit is a high percentile of the NON-degenerate rows
    # (all rows for a bidirectional model), shared across panels so they are comparable.
    causal = cfg["mask"] == "causal"
    pool = np.concatenate([(attn[r, h][1:] if causal else attn[r, h]).ravel()
                           for r in range(n_rows) for h in range(n_heads)])
    pool = pool[pool > 0]
    vmax = float(np.percentile(pool, 99)) if pool.size else 1.0

    fig, axes = plt.subplots(n_rows, n_heads,
                             figsize=(3.0 * n_heads, 3.0 * n_rows + 0.8), squeeze=False)
    for r, (_, cls) in enumerate(zip(picks, classes)):
        for h in range(n_heads):
            ax = axes[r, h]
            im = ax.imshow(attn[r, h], cmap="viridis", aspect="auto", vmin=0, vmax=vmax)
            if r == 0:
                ax.set_title(f"head {h + 1}")
            if h == 0:
                ax.set_ylabel(f"{CLASS_NAMES[cls]}\nquery timestep", fontsize=9)
            ax.set_xlabel("key timestep")
            ax.tick_params(labelsize=8)
    mode = cfg["mask"] + ", " + cfg["pos_encoding"] + " PE"
    fig.suptitle(f"Attention weights, layer 1 ({mode})", fontsize=12)
    fig.tight_layout()
    # one shared colour bar, so the same colour means the same weight in every panel
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02,
                 label="attention weight")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_attention_maps.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] wrote {out_dir/'fig_attention_maps.png'}")


@torch.no_grad()
def attention_diagnostics(model, x_test: np.ndarray, batch: int = 256) -> dict:
    """Per-head attention statistics over the WHOLE test set.

    Three corrections, each of which changes the interpretation:

    * SAMPLING. The earlier version used x_test[:512], which turns out to be subjects 2
      and 4 only, out of nine held-out volunteers. Here the whole split is streamed.
    * LAG BASELINE. "Mean weight at lag L" is averaged over the queries that can see lag L.
      For a causal mask that average *declines with L even for perfectly uniform attention*,
      because early queries have fewer keys. The profile is therefore reported as a ratio to
      the exact uniform baseline; only the ratio can show learned structure.
    * ENTROPY. A causal query at position i sees i+1 keys, so its maximum entropy is
      log(i+1), not log(T). Normalising by log(T) makes uniform attention score ~0.8 and
      look "selective". Each row is normalised by its own maximum, so uniform = 1.0.

    Self-attention is read from the diagonal of the full matrix: the earlier version
    diagonalised the matrix *after* dropping row 0, which shifts the diagonal by one and
    measured lag 1 instead of lag 0.
    """
    causal = model.mask_mode == "causal"
    t = x_test.shape[1]
    h_count = model.blocks[0].attn.n_heads
    lag_mass = np.zeros((h_count, t))
    lag_pairs = np.zeros(t)
    diag_sum = np.zeros(h_count)
    diag_n = 0
    ent_sum = np.zeros(h_count)
    ent_n = 0

    for start in range(0, len(x_test), batch):
        xb = torch.from_numpy(x_test[start:start + batch]).float()
        _, maps = model.forward_with_attention(xb)
        a = maps[0]                                        # (B, H, T, T), first layer
        b = a.shape[0]
        diag = torch.diagonal(a, dim1=-2, dim2=-1)         # (B, H, T): a[i, i]

        # self weight: causal row 0 is degenerate (one visible key, weight 1.0)
        d = diag[:, :, 1:] if causal else diag
        diag_sum += d.double().sum(dim=(0, 2)).numpy()
        diag_n += b * d.shape[2]

        # entropy per row, normalised by that row's own maximum
        p = a.clamp_min(1e-12)
        ent = -(p * p.log()).sum(-1)                       # (B, H, T)
        if causal:
            keys = torch.arange(1, t + 1, dtype=torch.float32)
            ent = ent[:, :, 1:] / torch.log(keys[1:])
        else:
            ent = ent / math.log(t)
        ent_sum += ent.double().sum(dim=(0, 2)).numpy()
        ent_n += b * ent.shape[2]

        # mean attention weight per (query, key) pair at each lag
        for lag in range(t):
            if lag == 0:
                mass, pairs = diag, b * t
            elif causal:
                mass = torch.diagonal(a, offset=-lag, dim1=-2, dim2=-1)   # a[i, i-lag]
                pairs = b * (t - lag)
            else:
                up = torch.diagonal(a, offset=-lag, dim1=-2, dim2=-1)
                dn = torch.diagonal(a, offset=+lag, dim1=-2, dim2=-1)
                mass, pairs = up + dn, b * 2 * (t - lag)
            lag_mass[:, lag] += mass.double().sum(dim=(0, 2)).numpy()
            lag_pairs[lag] += pairs

    profile = lag_mass / lag_pairs[None, :]
    if causal:
        uniform = np.array([np.mean(1.0 / (np.arange(lag, t) + 1.0)) for lag in range(t)])
    else:
        uniform = np.full(t, 1.0 / t)
    ratio = profile / uniform[None, :]

    # self_weight averages rows i>=1 (causal row 0 is degenerate), so its chance baseline must
    # be the uniform self-weight over those same rows: mean 1/(i+1) for i>=1, not mean over
    # all rows (which is inflated by row 0's unavoidable weight of 1.0).
    if causal:
        self_uniform = float(np.mean(1.0 / (np.arange(1, t) + 1.0)))
    else:
        self_uniform = 1.0 / t

    out = {
        "mask": model.mask_mode,
        "layer": 1,
        "n_windows": int(len(x_test)),
        "sequence_length": int(t),
        "heads": [],
        "lag_profile": profile.tolist(),
        "uniform_profile": uniform.tolist(),
        "lag_ratio": ratio.tolist(),
    }
    for h in range(h_count):
        out["heads"].append({
            "head": h + 1,
            "self_weight": float(diag_sum[h] / diag_n),
            "self_weight_uniform": self_uniform,
            "norm_entropy": float(ent_sum[h] / ent_n),
            "lag_ratio_0_4": [float(v) for v in ratio[h, :5]],
            "lag_ratio_second_half": float(ratio[h, t // 2:].mean()),
        })
    return out


def print_diagnostics(diag: dict) -> None:
    print(f"\n[attention] layer {diag['layer']}, {diag['mask']} mask, "
          f"{diag['n_windows']} test windows")
    print(f"{'head':>4} {'self':>7} {'self/unif':>9} {'entropy':>8} "
          f"{'lag0-4 ratio':>18}")
    for h in diag["heads"]:
        r = ", ".join(f"{v:.2f}" for v in h["lag_ratio_0_4"])
        print(f"{h['head']:>4} {h['self_weight']:7.3f} "
              f"{h['self_weight'] / h['self_weight_uniform']:9.2f} "
              f"{h['norm_entropy']:8.3f} {r:>18}")
    print("  entropy 1.0 = uniform over the keys that row can see; "
          "ratio 1.0 = same weight as uniform attention")


def fig_attention_lags(diag: dict, out_dir: Path) -> None:
    """Attention weight by lag, relative to what uniform attention would give.

    Plotting the raw profile is misleading for a causal model: it declines with lag even
    when attention is perfectly uniform. The ratio is 1.0 for uniform attention, above 1
    where the head concentrates more mass than chance.
    """
    t = diag["sequence_length"]
    ratio = np.asarray(diag["lag_ratio"])
    lags = np.arange(t)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for h, r in enumerate(ratio):
        ax.plot(lags, r, linewidth=1.4, label=f"head {h + 1}")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0,
               label="uniform attention")
    ax.set_xlabel("lag in timesteps (0 = same timestep)")
    ax.set_ylabel("attention weight / uniform baseline")
    ax.set_title(f"Attention by lag relative to uniform ({diag['mask']} mask)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_attention_lags.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] wrote {out_dir/'fig_attention_lags.png'}")


def write_attention_stats(diag: dict, out_dir: Path) -> None:
    """One JSON per mask type: the report quotes both the causal and bidirectional model."""
    label = "causal" if diag["mask"] == "causal" else "bidirectional"
    name = f"attention_stats_{label}.json"
    (out_dir / name).write_text(json.dumps(diag, indent=2))
    print(f"[visualize] wrote {out_dir/name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--allow-legacy-checkpoint", action="store_true",
                    help="load a pre-list-format checkpoint that needs unsafe pickle loading")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        print(f"[visualize] checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, cfg, ckpt = load_checkpoint_visual(ckpt_path, args.allow_legacy_checkpoint)
    x_te, y_te, s_te = get_test_windows(args.data_dir, cfg, ckpt)

    print(f"[visualize] {Path(args.ckpt).name}")
    print(f"[visualize] mask={cfg['mask']}  heads={cfg['n_heads']}  depth={cfg['depth']}  "
          f"pe={cfg['pos_encoding']}")

    fig_attention_maps(model, x_te, y_te, cfg, out_dir)
    diag = attention_diagnostics(model, x_te)
    print(f"[visualize] {diag['n_windows']} windows, subjects "
          f"{sorted(set(int(v) for v in s_te.tolist()))}")
    print_diagnostics(diag)
    fig_attention_lags(diag, out_dir)
    write_attention_stats(diag, out_dir)

    if "mean" in ckpt:
        print("[visualize] inputs standardised with the checkpoint's own mean/std")
    else:
        print("[visualize] checkpoint has no stored statistics; reproduced its data fraction")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
