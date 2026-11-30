"""
explain.py -- walk ONE window through the trained network, step by step.

WHY THIS FILE EXISTS
--------------------
The assignment's demonstration variant asks for the algorithm to be inspectable ("krokování
algoritmu", "vizualizace vnitřního stavu"), and the oral defence may ask you to explain any
number the model produced. This script prints the key intermediate quantities for one real
test window -- in detail for the first block, summarised for the rest -- following the same
order as the lecture slides:

    input -> token embedding -> + positional encoding
          -> [ LayerNorm -> Q,K,V -> scores -> mask -> softmax -> weighted values -> W_O ]
          -> + residual -> [ LayerNorm -> FFN -> + residual ]
          -> final LayerNorm -> pooling/readout -> classifier -> probabilities

For every step it prints the shape and a few actual numbers, so the numbers on screen can be
traced back to the formula in the report.

Usage:
    .venv/bin/python src/explain.py                       # default checkpoint, first test window
    .venv/bin/python src/explain.py --class SITTING --head 1
    .venv/bin/python src/explain.py --ckpt runs/main/ckpt/<file>.pt --index 3
    .venv/bin/python src/explain.py --ckpt <legacy>.pt --allow-legacy-checkpoint
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import data as D
import models as M
from attention import build_mask
from utils import CLASS_NAMES


def pick_window(x: np.ndarray, y: np.ndarray, class_name: str | None, index: int):
    """Return one standardised test window and its true label.

    --class WALKING picks the `index`-th test window of that class; otherwise window `index`
    of the whole test set is used. Using a real test window (not a random tensor) keeps the
    numbers interpretable. Indices are validated: a negative index would silently select
    from the end, and an index past the end raised a bare IndexError.
    """
    if class_name:
        cls = CLASS_NAMES.index(class_name)
        matches = np.flatnonzero(y == cls)
        if len(matches) == 0:
            raise ValueError(f"no test window of class {class_name}")
        if not (0 <= index < len(matches)):
            raise ValueError(f"--index must be in [0, {len(matches) - 1}] for class "
                             f"{class_name} ({len(matches)} windows), got {index}")
        idx = int(matches[index])
    else:
        if not (0 <= index < len(x)):
            raise ValueError(f"--index must be in [0, {len(x) - 1}], got {index}")
        idx = index
    return x[idx], int(y[idx]), idx


def validate_head(head: int, n_heads: int) -> None:
    """Reject a head index outside the model instead of silently plotting nothing."""
    if not (0 <= head < n_heads):
        raise ValueError(f"--head must be in [0, {n_heads - 1}], got {head}")


def timestep_sweep(model, window: np.ndarray, stride: int = 8):
    """Classify from every prefix of the window: t = 0, stride, 2*stride, ..., T-1.

    This is the "step through the timesteps" view. With a causal mask, the readout at
    position t summarises exactly timesteps 0..t, so one forward pass gives the model's
    answer after 1, 9, 17 ... samples -- the decision forming over time.

    Returns (positions, predictions, confidence, top_keys):
        positions    list of 0-based readout positions (the last timestep is always included)
        predictions  predicted class at each position
        confidence   probability of the FINAL prediction at each position
        top_keys     key timestep that receives most attention at each position (heads averaged)
    """
    if model.mask_mode != "causal":
        raise ValueError("the timestep sweep needs a causal model: with a bidirectional mask "
                         "a position sees the whole window, so 'prefix' has no meaning")
    x = torch.from_numpy(window).float().unsqueeze(0)
    n = x.size(1)
    positions = sorted(set(range(0, n, stride)) | {n - 1})   # always end on the full window
    with torch.no_grad():
        logits = model.forward_positions(x, positions)[0]     # (K, n_classes)
        probs = torch.softmax(logits, dim=-1)
        _, maps = model.forward_with_attention(x)
    att = maps[0][0].mean(dim=0)                              # (T, T), averaged over heads
    predictions = probs.argmax(dim=-1)
    final = int(predictions[-1])
    confidence = probs[:, final]
    top_keys = [int(att[t].argmax()) for t in positions]
    return positions, predictions.tolist(), confidence.tolist(), top_keys


def print_timestep_sweep(model, positions, predictions, confidence, top_keys) -> None:
    print(f"\n{'t':>4} {'time':>7} {'predicted':<18} {'p(final)':>8}   {'top key':>7}")
    for t, p, c, k in zip(positions, predictions, confidence, top_keys):
        print(f"{t + 1:>4} {(t + 1) / 50:>6.2f}s {CLASS_NAMES[p]:<18} {c:>8.3f}   "
              f"{k:>7}   (lag {t - k})")


def save_timestep_figure(positions, predictions, confidence, final_label: str,
                         true_label: int, path: Path) -> None:
    """Two panels: confidence of the final answer, and the predicted class over time."""
    steps = [t + 1 for t in positions]                        # timesteps used
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)

    ax = axes[0]
    ax.plot(steps, confidence, marker="o", markersize=3, linewidth=1.4)
    ax.set_ylabel(f"P({final_label})")
    ax.set_ylim(0, 1)
    ax.set_title(f"Decision forming over time (true: {CLASS_NAMES[true_label]})")

    ax = axes[1]
    ax.step(steps, predictions, where="post", linewidth=1.4)
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_yticklabels([c.replace("WALKING_", "WALK_") for c in CLASS_NAMES], fontsize=8)
    ax.set_xlabel("timesteps used (50 Hz, so 50 steps = 1 s)")
    ax.set_ylabel("predicted class")

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=160, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def step_through(model, window: np.ndarray, head: int = 0) -> dict:
    """Run one window through the model manually, keeping the first block's intermediates.

    We deliberately do NOT call model(window): the point is to reproduce the forward pass
    so that each quantity can be printed and checked against the formulas.
    """
    x = torch.from_numpy(window).float().unsqueeze(0)      # (1, T, 9)
    T = x.size(1)
    out: dict = {"x": x}

    # ---------------------------------------------------------------- 1. embedding
    # Every timestep (9 sensor numbers) is projected to d_model numbers. For discrete
    # inputs the lecture describes this as choosing a row of the embedding matrix E; for
    # continuous sensor values it is the same idea implemented as a linear projection.
    h = model.input_proj(x)                                 # (1, T, D)
    out["embed"] = h

    # ---------------------------------------------------------------- 2. positions
    # Attention is order-blind, so a position-dependent vector is added.
    h_pe = model.pos_enc(h)
    out["pe_added"] = h_pe - h                              # exactly what was added
    h = model.drop(h_pe)                                    # dropout is identity in eval

    # ---------------------------------------------------------------- 3. attention
    block = model.blocks[0]
    # In pre-LN the sub-layer receives LayerNorm(x); in post-LN it receives x directly.
    z = block.ln1(h) if block.norm == "pre" else h
    out["normed"] = z

    att = block.attn
    q = att._split_heads(att.w_q(z))                        # (1, H, T, dk)
    k = att._split_heads(att.w_k(z))
    v = att._split_heads(att.w_v(z))
    dk = q.size(-1)
    out["q"], out["k"], out["v"] = q, k, v

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dk)   # (1, H, T, T)
    mask = build_mask(T, model.mask_mode, x.device)
    if mask is not None:
        # same rule as src/attention.py: dtype-safe fill, and never a fully masked row
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("attention mask leaves a query with no allowed key")
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    out["scores"], out["weights"] = scores, weights

    head_values = torch.matmul(weights, v)                  # (1, H, T, dk)
    merged = head_values.transpose(1, 2).reshape(1, T, -1)  # concatenate heads
    out["attn_out"] = att.out_proj(merged)                  # (1, T, D)

    # cross-check: the module's own implementation must give the same weights
    with torch.no_grad():
        _, w_module = att(z, mask=mask)
    out["weights_match_module"] = bool(torch.allclose(weights, w_module, atol=1e-6))

    # residual + (post-)normalisation, whichever the model uses
    if block.norm == "pre":
        h = h + block.drop1(out["attn_out"])
    else:
        h = block.ln1(h + block.drop1(out["attn_out"]))
    out["after_attn"] = h

    # ---------------------------------------------------------------- 4. feed-forward
    z2 = block.ln2(h) if block.norm == "pre" else h
    ff_hidden = block.ffn[0](z2)                            # (1, T, d_ff)
    out["ffn_hidden"] = ff_hidden
    ff_out = block.ffn[3](block.ffn[2](block.ffn[1](ff_hidden)))
    if block.norm == "pre":
        h = h + block.drop2(ff_out)
    else:
        h = block.ln2(h + block.drop2(ff_out))
    out["after_block0"] = h

    # the remaining blocks (no intermediates kept, but they are the same computation)
    with torch.no_grad():
        for b in model.blocks[1:]:
            h, _ = b(h, mask)

    # ---------------------------------------------------------------- 5. readout
    h = model.ln_final(h)
    out["final_hidden"] = h
    if model.mask_mode == "causal":
        pooled = h[:, -1]                                   # last position = whole window
        out["readout"] = "last position (causal mask)"
    else:
        pooled = h.mean(dim=1)                              # average over timesteps
        out["readout"] = "mean over timesteps (bidirectional)"
    out["pooled"] = pooled

    # ---------------------------------------------------------------- 6. classifier
    logits = model.head(pooled)                             # (1, 6)
    out["logits"] = logits
    out["probs"] = torch.softmax(logits, dim=-1)
    out["head"] = head
    return out


def show(values: torch.Tensor, n: int = 6) -> str:
    """Format the first n numbers of a tensor for printing."""
    flat = values.detach().reshape(-1)[:n].numpy()
    body = ", ".join(f"{v:+.3f}" for v in flat)
    return "[" + body + (", ...]" if values.numel() > n else "]")


def print_report(model, out: dict, true_label: int, head: int) -> None:
    print("=" * 78)
    print("STEP-BY-STEP FORWARD PASS  (one real test window)")
    print("=" * 78)
    print(f"model: mask={model.mask_mode}  norm={model.norm}  "
          f"depth={len(model.blocks)}  heads={model.blocks[0].attn.n_heads}")

    print("\n[1] INPUT                      (1, T=128, C=9)")
    print(f"    first timestep, all 9 channels: {show(out['x'][0, 0], 9)}")

    print("\n[2] TOKEN EMBEDDING            (1, 128, D)")
    print(f"    timestep 0 after Linear(9 -> D): {show(out['embed'][0, 0])}")
    print(f"    positional vector added        : {show(out['pe_added'][0, 0])}")

    print("\n[3] ATTENTION (layer 1)")
    q, k, weights = out["q"], out["k"], out["weights"]
    print(f"    Q, K, V per head: q{tuple(q.shape)} k{tuple(k.shape)} v{tuple(out['v'].shape)}")
    # Display heads from 1 (as the figure does) but keep the zero-based CLI index visible
    # once, so console and figure can be reconciled at a glance.
    print(f"    q for head {head + 1} (CLI index {head}), timestep 0: {show(q[0, head, 0])}")

    t_last = weights.size(-1) - 1
    row = weights[0, head, t_last]
    top = torch.topk(row, 5)
    print(f"    softmax row of the LAST query (head {head + 1}) sums to {row.sum():.6f}")
    print("      top-5 attended keys: " + ", ".join(
        f"t={int(i)} ({float(p):.3f})" for p, i in zip(top.values, top.indices)))
    if model.mask_mode == "causal":
        mid = t_last // 2
        print(f"      a middle query (t={mid}) can see {mid + 1} of {row.numel()} keys; "
              f"the other {row.numel() - mid - 1} weights are exactly 0 (masked future)")
    print(f"    weights reproduce the module's own attention: {out['weights_match_module']}")
    print(f"    head output -> W_O -> {tuple(out['attn_out'].shape)}; "
          f"residual added -> {tuple(out['after_attn'].shape)}")

    print("\n[4] FEED-FORWARD (position-wise MLP)")
    print(f"    hidden layer shape: {tuple(out['ffn_hidden'].shape)}")
    print(f"    timestep 0 hidden:  {show(out['ffn_hidden'][0, 0])}")
    print(f"    after residual     : {tuple(out['after_block0'].shape)}")

    print("\n[5] READOUT")
    print(f"    {out['readout']}")
    print(f"    pooled vector: {show(out['pooled'][0])}")

    print("\n[6] CLASSIFIER")
    probs = out["probs"][0]
    order = torch.argsort(probs, descending=True)
    for rank, cls in enumerate(order[:3].tolist(), start=1):
        print(f"    #{rank} {CLASS_NAMES[cls]:<18} p = {float(probs[cls]):.4f}")
    print(f"    predicted: {CLASS_NAMES[int(order[0])]}   true: {CLASS_NAMES[true_label]}")
    print(f"    logits: {show(out['logits'][0], 6)}")
    print()


def save_figure(out: dict, true_label: int, head: int, path: Path) -> None:
    """Four panels: the raw window, the attention matrix, one score row, the probabilities."""
    x = out["x"][0].numpy()
    w = out["weights"][0].numpy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))

    ax = axes[0, 0]
    for c in range(x.shape[1]):
        ax.plot(x[:, c] + 3 * c, lw=0.6)
    ax.set_title("input: 9 standardised sensor channels (offset for visibility)", fontsize=9)
    ax.set_xlabel("timestep")
    ax.set_yticks([])

    ax = axes[0, 1]
    # Same contrast rule as in visualize.py: the causal first row is degenerate (weight 1.0),
    # so it must not set the colour scale for everything else.
    # A causal model's first query attends only to itself, so its weight is 1.0; detect that
    # case instead of assuming it, because the same code also explains bidirectional models.
    pool = w[head][1:].ravel() if (w[head][0] == 1.0).any() else w[head].ravel()
    pool = pool[pool > 0]
    vmax = float(np.percentile(pool, 99)) if pool.size else 1.0
    im = ax.imshow(w[head], cmap="viridis", aspect="auto", vmin=0, vmax=vmax)
    ax.set_title(f"attention weights, head {head + 1}", fontsize=9)
    ax.set_xlabel("key timestep")
    ax.set_ylabel("query timestep")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 0]
    ax.plot(w[head, -1])
    ax.set_title("last query row: where it looks", fontsize=9)
    ax.set_xlabel("key timestep")
    ax.set_ylabel("weight")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    probs = out["probs"][0].numpy()
    ax.barh(range(len(CLASS_NAMES)), probs,
            color=["#2b6cb0" if i == int(probs.argmax()) else "#a0aec0"
                   for i in range(len(CLASS_NAMES))])
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_title(f"output probabilities (true: {CLASS_NAMES[true_label]})", fontsize=9)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="models/har_causal_transformer.pt")
    ap.add_argument("--class", dest="class_name", default=None, choices=CLASS_NAMES,
                    help="activity to inspect; with --index, the index-th window of that class")
    ap.add_argument("--index", type=int, default=0,
                    help="window index: within the chosen class, or within the whole test set "
                         "when --class is omitted")
    ap.add_argument("--head", type=int, default=0, help="attention head to print (0-based)")
    ap.add_argument("--timesteps", action="store_true",
                    help="also classify from every prefix (causal models): the decision over time")
    ap.add_argument("--stride", type=int, default=8,
                    help="step for --timesteps (default 8; the last timestep is always included)")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--allow-legacy-checkpoint", action="store_true",
                    help="load a pre-list-format checkpoint that needs unsafe pickle loading")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        print(f"[explain] checkpoint not found: {ckpt_path}\n"
              f"          train one with run_demo.sh, or pass --ckpt")
        return 1

    from utils import load_checkpoint
    ckpt = load_checkpoint(ckpt_path, allow_legacy=args.allow_legacy_checkpoint)
    cfg = ckpt["config"]
    try:
        model = M.build_model("transformer", cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        validate_head(args.head, model.blocks[0].attn.n_heads)
    except ValueError as exc:
        # E.g. a checkpoint with depth 0 or a --head outside the model: report it as a
        # command-line error instead of a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Standardise with the statistics the checkpoint was TRAINED with. Using the full
    # training split's statistics here would shift the inputs of a model trained on a
    # fraction of the data and make the walkthrough describe a different model.
    if "mean" in ckpt and "std" in ckpt:
        x_te, y_te, _ = D.load_test(args.data_dir, ckpt["mean"], ckpt["std"])
    else:
        prep = D.prepare(args.data_dir, val_mode=cfg["val_mode"],
                         n_val_subjects=cfg.get("n_val_subjects", 4),
                         frac=cfg.get("frac", 1.0), seed=cfg.get("seed", 0))
        x_te, y_te, _ = prep["test"]
    try:
        window, true_label, idx = pick_window(x_te, y_te, args.class_name, args.index)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"[explain] {ckpt_path.name}")
    print(f"[explain] test window #{idx}, true class {CLASS_NAMES[true_label]}")

    out = step_through(model, window, head=args.head)
    print_report(model, out, true_label, args.head)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"inspect_{CLASS_NAMES[true_label].lower()}"
    save_figure(out, true_label, args.head, out_dir / name)
    print(f"[explain] wrote {out_dir / (name + '.png')} (and .pdf)")

    if args.timesteps:
        if args.stride < 1:
            print("error: --stride must be >= 1", file=sys.stderr)
            return 2
        try:
            pos, pred, conf, keys = timestep_sweep(model, window, args.stride)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"\n[timesteps] classifying from every prefix, stride {args.stride}")
        print_timestep_sweep(model, pos, pred, conf, keys)
        final_label = CLASS_NAMES[pred[-1]]
        save_timestep_figure(pos, pred, conf, final_label, true_label,
                            out_dir / f"inspect_{CLASS_NAMES[true_label].lower()}_timesteps")
        print(f"[explain] wrote {out_dir}/inspect_{CLASS_NAMES[true_label].lower()}_timesteps.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
