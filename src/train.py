"""
train.py -- train ONE model with ONE seed and ONE configuration, then evaluate it.

Every run produces exactly two artefacts:
    runs/<run_id>__seed<seed>.json   full configuration + history + test metrics
    runs/ckpt/<run_id>__seed<seed>.pt  model weights (torch models only)

Design decisions that exist for experimental fairness (and are worth defending orally):

  * Standardisation statistics are computed from the TRAINING portion only, after the
    split -- never from validation or test data.
  * The validation split is by SUBJECT by default, so windows from the same volunteer do
    not appear on both sides (overlapping windows are a classic leak).
  * Model selection (early stopping) uses validation macro-F1 only. The TEST set is
    evaluated exactly once, at the end, and its number goes into the report.
  * Every run is reproducible from its recorded configuration and seed.
  * If the JSON for a (variant, seed) already exists, the run is skipped. That makes the
    big experiment grid resumable: crash, re-run the script, nothing is recomputed.

Usage examples:
    python src/train.py --model transformer --mask causal --anytime-loss --epochs 30
    python src/train.py --model cnn --seed 3 --frac 0.10
    python src/train.py --model logreg --seed 0
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import models as M
from utils import (Timer, compute_metrics, config_diff, config_signature,
                   load_json, pick_device, run_id_from, save_json, set_seed)

# Prefix lengths (number of timesteps) used by the early-classification sweep:
# "how accurate is the model if it may only look at the first 16 / 32 / ... samples?"
EARLY_PREFIXES = [16, 32, 48, 64, 80, 96, 112, 128]


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="transformer",
                   choices=["transformer", "cnn", "gru", "logreg", "majority"])
    p.add_argument("--seed", type=int, default=0, help="seed for ALL random generators")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8,
                   help="early stopping: stop after this many epochs without val improvement")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.1)

    # transformer-specific
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=2, help="number of encoder blocks")
    p.add_argument("--d-ff", type=int, default=None, help="FFN width (default 2*d_model)")
    p.add_argument("--mask", default="none", choices=["none", "causal"])
    p.add_argument("--pos-encoding", default="sin", choices=["sin", "cos", "learned", "none"])
    p.add_argument("--activation", default="gelu", choices=["gelu", "relu"],
                   help="FFN activation; the SFC lecture shows ReLU, BERT/GPT use GELU")
    p.add_argument("--norm", default="pre", choices=["pre", "post"],
                   help="LayerNorm placement: 'pre' (modern) or 'post' (original paper)")
    p.add_argument("--anytime-loss", action="store_true",
                   help="causal only: also compute the loss at intermediate readout positions")

    # gru-specific
    p.add_argument("--gru-hidden", type=int, default=128)

    # experiment-shape arguments
    p.add_argument("--frac", type=float, default=1.0,
                   help="fraction of training windows to use (data-efficiency experiment)")
    p.add_argument("--val-mode", default="subject", choices=["subject", "window"])
    p.add_argument("--n-val-subjects", type=int, default=4)

    # infrastructure
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true", help="re-run even if results exist")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--verbose", action="store_true",
                   help="print one line per epoch (convergence in the terminal)")

    args = p.parse_args(argv)
    # Cheap guards for values that would otherwise fail deep inside training (or, worse,
    # produce a model with no trained weights at all when epochs == 0).
    if args.epochs < 1:
        p.error("--epochs must be >= 1")
    if args.patience < 1:
        p.error("--patience must be >= 1")
    if args.batch_size < 1:
        p.error("--batch-size must be >= 1")
    if args.depth < 1:
        p.error("--depth must be >= 1")
    if not (0.0 < args.frac <= 1.0):
        p.error(f"--frac must be in (0, 1], got {args.frac}")
    return args


def build_config(args: argparse.Namespace) -> dict:
    """The single source of truth for a run. Written verbatim into the JSON file."""
    return {
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "depth": args.depth,
        "d_ff": args.d_ff,
        "mask": args.mask if args.model == "transformer" else "none",
        "pos_encoding": args.pos_encoding if args.model == "transformer" else "none",
        "activation": args.activation if args.model == "transformer" else "none",
        "norm": args.norm if args.model == "transformer" else "none",
        "anytime_loss": bool(args.anytime_loss and args.model == "transformer"
                             and args.mask == "causal"),
        "gru_hidden": args.gru_hidden,
        "frac": args.frac,
        "val_mode": args.val_mode,
        "n_val_subjects": args.n_val_subjects,
        "data_dir": args.data_dir,
        # "device" is filled in with the RESOLVED device in main(), because CPU and GPU
        # numerics differ and reusing a GPU result as if it were a CPU one would be wrong.
    }


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_torch(model, loader, device) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run the model over a DataLoader and return (predictions, labels, metrics)."""
    model.eval()
    preds, labels = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        preds.append(logits.argmax(dim=-1).cpu().numpy())
        labels.append(yb.numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return preds, labels, compute_metrics(labels, preds)


@torch.no_grad()
def predict_prefix_torch(model, x: np.ndarray, k: int, device,
                         batch_size: int = 512) -> np.ndarray:
    """Predictions when only the first k timesteps are available. Batched to save memory."""
    model.eval()
    out = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start:start + batch_size]).float().to(device)
        out.append(model.forward_prefix(xb, k).argmax(dim=-1).cpu().numpy())
    return np.concatenate(out)


def early_sweep(predict_fn, y_test: np.ndarray, max_len: int) -> dict:
    """Accuracy / macro-F1 as a function of how many timesteps the model is allowed to see.

    This is the "early classification" experiment: a model that must decide after 32 of
    128 samples (0.64 s of sensor data) can save battery and latency in a wearable.
    """
    out = {}
    for k in EARLY_PREFIXES:
        if k > max_len:
            continue
        preds = predict_fn(k)
        m = compute_metrics(y_test, preds)
        out[str(k)] = {"acc": m["acc"], "f1_macro": m["f1_macro"]}
    return out


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_torch(model, train_loader, val_loader, cfg: dict, device,
                verbose: bool = False) -> tuple[dict, int, list]:
    """Generic supervised training loop with early stopping.

    Loss: cross-entropy. For one window with true class c and logits z:
        loss = -log( softmax(z)[c] )
    It pushes the correct class's probability towards 1 and is the standard choice for
    single-label classification.

    Optimiser: AdamW = Adam with *decoupled* weight decay. Adam adapts the step size per
    parameter from running estimates of the gradient's first and second moments; the
    weight-decay term gently shrinks weights and reduces overfitting.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    history: list[dict] = []

    positions = M.readout_positions(train_loader.dataset.tensors[0].shape[1]) \
        if cfg["anytime_loss"] else None

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss, n_seen = 0.0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)

            if positions is not None:
                # ANYTIME OBJECTIVE: the classifier is asked to be correct at several
                # readout positions, not just at the end. With a causal mask, position t
                # summarises timesteps 0..t, so this trains one model to work at several
                # "speeds" (16, 32, ... 128 samples) at once.
                logits = model.forward_positions(xb, positions)      # (B, K, 6)
                k = len(positions)
                target = yb.unsqueeze(1).expand(-1, k).reshape(-1)   # (B*K,)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target)
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)

            loss.backward()
            # Gradient clipping: caps the norm at 1.0 so one unusually large batch cannot
            # blow up the weights. Cheap insurance, especially for recurrent models.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            total_loss += loss.item() * len(yb)
            n_seen += len(yb)

        _, _, val_metrics = evaluate_torch(model, val_loader, device)
        rec = {
            "epoch": epoch,
            "train_loss": total_loss / n_seen,
            "val_acc": val_metrics["acc"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        history.append(rec)

        # Model selection: keep the weights with the best VALIDATION macro-F1.
        improved = val_metrics["f1_macro"] > best_f1
        if verbose:
            print(f"  epoch {epoch:3d}  train loss {rec['train_loss']:.3f}  "
                  f"val acc {rec['val_acc']:.3f}  val F1 {rec['val_f1_macro']:.3f}"
                  f"{'  *best' if improved else ''}")
        if improved:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_f1": best_f1}, best_epoch, history


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    device = pick_device(args.device)
    cfg["device"] = str(device)          # resolved, not "auto"
    rid = run_id_from(cfg)

    if not (0.0 < cfg["frac"] <= 1.0):
        print(f"error: --frac must be in (0, 1], got {cfg['frac']}", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    result_path = out_dir / f"{rid}__seed{args.seed}.json"

    set_seed(args.seed)
    t_start = time.time()

    # ---------------- data ----------------
    # D.prepare() does, in order: load, subject-wise train/val split, select the stratified
    # training subset (the data-efficiency fraction), fit the scaler on THAT SUBSET only, then
    # apply it to train/validation/test. Fitting before subsampling would let the excluded
    # windows influence the normalisation of a small-data run.
    prep = D.prepare(args.data_dir, val_mode=args.val_mode,
                     n_val_subjects=args.n_val_subjects, frac=args.frac, seed=args.seed)
    (x_tr, y_tr, s_tr) = prep["train"]
    (x_va, y_va, _) = prep["val"]
    (x_te, y_te, _) = prep["test"]
    mean, std = prep["mean"], prep["std"]
    data_fp = prep["fingerprint"]

    # Reuse an existing result ONLY if it was produced by the same effective configuration
    # AND from the same data. The run id is a readable file name and omits settings such as
    # the learning rate, so without this check a re-run with a different optimiser (or a
    # different --data-dir) would be silently skipped and the table would mix two protocols.
    if result_path.exists() and not args.force:
        stored = load_json(result_path)
        stored_cfg = stored.get("config", {})
        stored_fp = stored.get("data_fingerprint")
        same_config = config_signature(stored_cfg) == config_signature(cfg)
        if not same_config:
            differing = config_diff(stored_cfg, cfg)
            print(
                f"error: {result_path.name} already exists with a DIFFERENT configuration.\n"
                f"       differing keys: {', '.join(differing) or '(unknown)'}\n"
                f"       stored:   {({k: stored_cfg.get(k) for k in differing})}\n"
                f"       current:  {({k: cfg.get(k) for k in differing})}\n"
                f"       Use --force to overwrite it, or a different --out.",
                file=sys.stderr,
            )
            return 3
        if stored_fp is not None and stored_fp != data_fp:
            print(
                f"error: {result_path.name} was produced from a DIFFERENT dataset "
                f"(stored {stored_fp}, current {data_fp}).\n"
                f"       Use --force to overwrite it, or a different --out.",
                file=sys.stderr,
            )
            return 3
        if stored_fp is None:
            print(f"[skip] {result_path.name}: identical configuration "
                  f"(stored before dataset fingerprinting, data assumed unchanged)")
            return 0
        print(f"[skip] {result_path.name}: identical configuration and dataset")
        return 0

    max_len = x_tr.shape[1]
    split_info = {
        "n_train": int(len(x_tr)),
        "n_val": int(len(x_va)),
        "n_test": int(len(x_te)),
        "val_mode": args.val_mode,
        "test_is_official_split": True,
        "n_test_subjects": prep["n_test_subjects"],
    }
    if not args.quiet:
        print(D.describe(x_tr, y_tr, s_tr, "train"))
        print(f"        val={len(x_va)}  test={len(x_te)}  frac={args.frac}  "
              f"val_mode={args.val_mode}  device={device}")

    history: list = []

    # ---------------- classical models ----------------
    if args.model in ("logreg", "majority"):
        model = M.build_model(args.model, cfg)
        with Timer() as t_fit:
            model.fit(x_tr, y_tr)
        val_pred = model.predict(x_va)
        val_metrics = compute_metrics(y_va, val_pred)
        test_pred = model.predict(x_te)
        test_metrics = compute_metrics(y_te, test_pred)
        early = early_sweep(lambda k: model.predict(x_te, k), y_te, max_len)

    # ---------------- torch models ----------------
    else:
        model = M.build_model(args.model, cfg).to(device)
        train_loader = D.make_loader(x_tr, y_tr, args.batch_size, True, seed=args.seed)
        val_loader = D.make_loader(x_va, y_va, 256, False)
        test_loader = D.make_loader(x_te, y_te, 256, False)

        with Timer() as t_fit:
            _, _, history = train_torch(model, train_loader, val_loader, cfg, device,
                                       verbose=args.verbose)

        _, _, val_metrics = evaluate_torch(model, val_loader, device)
        _, _, test_metrics = evaluate_torch(model, test_loader, device)
        early = early_sweep(
            lambda k: predict_prefix_torch(model, x_te, k, device), y_te, max_len
        )

        # keep the trained weights: required by the assignment when training takes long
        ckpt_path = out_dir / "ckpt" / f"{rid}__seed{args.seed}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        # mean/std as plain lists: keeps the checkpoint loadable with torch's safe
        # weights_only=True path (numpy arrays are rejected there).
        torch.save({"state_dict": model.state_dict(), "config": cfg,
                    "mean": mean.tolist(), "std": std.tolist()}, ckpt_path)

    n_params = M.count_params(model)
    total_seconds = time.time() - t_start

    # ---------------- log ----------------
    result = {
        "run_id": rid,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "split": split_info,
        "device": str(device),
        "data_fingerprint": data_fp,
        "n_params": int(n_params),
        "train_seconds": round(t_fit.seconds, 2),
        "total_seconds": round(total_seconds, 2),
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
        "early": early,
    }
    save_json(result_path, result)

    print(f"[done] {result_path.name}  params={n_params}  "
          f"test_acc={test_metrics['acc']:.4f}  test_f1={test_metrics['f1_macro']:.4f}  "
          f"time={total_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
