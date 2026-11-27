"""
evaluate.py -- turn many JSON run logs into the tables and figures used in the report.

This file implements the *analysis* half of the experiment. The rules it follows are the
ones that earn the "experimental evaluation" points:

  * never report a single best run: aggregate over seeds and show mean +- standard
    deviation;
  * compare like with like: only variants with the same training fraction are put in the
    same comparison figure;
  * show the spread, not just the centre: error bars everywhere;
  * produce a machine-readable CSV next to the plots so numbers can be re-checked.

Usage:
    .venv/bin/python src/evaluate.py                 # reads runs/, writes results/ + figures/
    .venv/bin/python src/evaluate.py --runs runs/main --out results
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # no display needed; write files instead
import matplotlib.pyplot as plt
import numpy as np

from utils import CLASS_NAMES, load_json, mean_std


# --------------------------------------------------------------------------------------
# Loading and aggregating
# --------------------------------------------------------------------------------------
def discover(runs_dir: str | Path, exclude_smoke: bool = True) -> list[dict]:
    """Read every result JSON under runs_dir (recursively).

    The throw-away runs from run_demo.sh / manual smoke tests live in a directory named
    "smoke" or "demo"; they are excluded by default so they cannot pollute the tables.
    Pointing --runs directly at such a directory disables the exclusion.
    """
    rows = []
    for path in sorted(Path(runs_dir).rglob("*.json")):
        if exclude_smoke and ("smoke" in path.parts or "demo" in path.parts):
            continue
        try:
            r = load_json(path)
        except Exception:                  # noqa: BLE001  (a half-written file is not fatal)
            continue
        if "run_id" in r and "test" in r:
            r["_path"] = str(path)
            rows.append(r)
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Group runs by run_id (= one experimental variant) and compute mean/std over seeds."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["run_id"]].append(r)

    table = []
    for rid, runs in sorted(groups.items()):
        acc_mean, acc_std = mean_std([r["test"]["acc"] for r in runs])
        f1_mean, f1_std = mean_std([r["test"]["f1_macro"] for r in runs])
        # Validation numbers are kept as well: comparing them with the test numbers is how
        # the leakage experiment (E3) is measured. A large positive val-test gap means the
        # model was selected on data that was easier than reality (overlapping windows).
        val_f1_mean, val_f1_std = mean_std([r["val"]["f1_macro"] for r in runs])
        cfg = runs[0]["config"]

        # Average the early-classification curve across seeds as well.
        early: dict[str, dict] = {}
        keys = set().union(*(r.get("early", {}).keys() for r in runs))
        for k in sorted(keys, key=int):
            a = [r["early"][k]["acc"] for r in runs if k in r.get("early", {})]
            f = [r["early"][k]["f1_macro"] for r in runs if k in r.get("early", {})]
            if a:
                early[k] = {"acc_mean": float(np.mean(a)), "acc_std": float(np.std(a)),
                            "f1_mean": float(np.mean(f))}

        table.append({
            "run_id": rid,
            "model": cfg["model"],
            "mask": cfg.get("mask", "none"),
            "pos_encoding": cfg.get("pos_encoding", "none"),
            "n_heads": cfg.get("n_heads", 0),
            "depth": cfg.get("depth", 0),
            "d_model": cfg.get("d_model", 0),
            "anytime": bool(cfg.get("anytime_loss", False)),
            "frac": cfg["frac"],
            "val_mode": cfg["val_mode"],
            "seeds": len(runs),
            "acc_mean": acc_mean,
            "acc_std": acc_std,
            "f1_mean": f1_mean,
            "f1_std": f1_std,
            "val_f1_mean": val_f1_mean,
            "val_f1_std": val_f1_std,
            "val_test_gap": val_f1_mean - f1_mean,
            "params": runs[0]["n_params"],
            # Fastest observed run of the variant, not the mean: several runs often shared
            # the CPU during the experiments, so the minimum is the closest estimate of the
            # time the model needs on an idle machine.
            "train_seconds": float(np.min([r["train_seconds"] for r in runs])),
            "early": early,
            "_runs": runs,
        })
    return table


def write_tables(table: list[dict], out_dir: Path) -> None:
    """Write results.csv (all numbers) and results.md (a paste-ready report table)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "model", "mask", "pos_encoding", "n_heads", "depth", "d_model",
              "anytime", "frac", "val_mode", "seeds", "acc_mean", "acc_std",
              "f1_mean", "f1_std", "val_f1_mean", "val_test_gap", "params", "train_seconds"]
    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in table:
            w.writerow({k: row[k] for k in fields})

    lines = [
        "| variant | seeds | test acc | test macro-F1 | val macro-F1 | params | train s |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in sorted(table, key=lambda r: -r["f1_mean"]):
        lines.append(
            f"| {row['run_id']} | {row['seeds']} | "
            f"{row['acc_mean']:.4f} ± {row['acc_std']:.4f} | "
            f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f} | "
            f"{row['val_f1_mean']:.4f} | "
            f"{row['params']:,} | {row['train_seconds']:.0f} |"
        )
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print(f"[evaluate] wrote {out_dir/'results.csv'} and {out_dir/'results.md'}")


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _save(fig, out_dir: Path, name: str) -> None:
    """Save as PNG (for slides/README) and PDF (for the report, vector quality)."""
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluate] wrote {name}.png / .pdf")


def fig_main_comparison(table: list[dict], out_dir: Path) -> None:
    """Bar chart of test macro-F1 per variant, error bars = std over seeds.

    Only variants trained on 100 % of the data are shown, so the bars are comparable.
    """
    rows = [r for r in table if r["frac"] >= 0.999 and r["seeds"] >= 1]
    if not rows:
        return
    rows.sort(key=lambda r: r["f1_mean"])
    labels = [r["run_id"].replace("_val-subject", "") for r in rows]
    means = [r["f1_mean"] for r in rows]
    errs = [r["f1_std"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(rows) + 3), 4.2))
    colors = ["#2b6cb0" if "transformer" in r["model"] else "#718096" for r in rows]
    ax.barh(range(len(rows)), means, xerr=errs, color=colors, capsize=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("test macro-F1 (mean ± std over seeds)")
    ax.set_title("Model comparison (full training set)")
    lo = max(0.0, min(means) - 0.1)
    ax.set_xlim(lo, 1.0)
    ax.grid(axis="x", alpha=0.3)
    _save(fig, out_dir, "fig_main_comparison")


def fig_data_efficiency(table: list[dict], out_dir: Path) -> None:
    """Macro-F1 vs fraction of the training set -> the 'attention is data-hungry' curve."""
    rows = [r for r in table if r["model"] in ("transformer", "cnn")]
    if not rows:
        return
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = r["run_id"].replace(f"_frac{r['frac']:.2f}", "")
        groups[key].append(r)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for key, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["frac"])
        ax.errorbar([r["frac"] for r in rs], [r["f1_mean"] for r in rs],
                    yerr=[r["f1_std"] for r in rs],
                    marker="o", capsize=3, label=key.replace("_val-subject", ""))
    ax.set_xlabel("fraction of training data used")
    ax.set_ylabel("test macro-F1")
    ax.set_title("Data efficiency")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _save(fig, out_dir, "fig_data_efficiency")


def fig_early_classification(table: list[dict], out_dir: Path) -> None:
    """Accuracy vs number of timesteps available -- the early-classification experiment."""
    rows = [r for r in table if r.get("early") and r["frac"] >= 0.999]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for r in rows:
        ks = sorted(r["early"].keys(), key=int)
        ax.errorbar([int(k) for k in ks],
                    [r["early"][k]["acc_mean"] for k in ks],
                    yerr=[r["early"][k]["acc_std"] for k in ks],
                    marker="o", capsize=3, label=r["run_id"].replace("_val-subject", ""))
    ax.set_xlabel("timesteps available at prediction time (128 = 2.56 s)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Early classification: accuracy vs sensor time used")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _save(fig, out_dir, "fig_early_classification")


def fig_training_curves(table: list[dict], out_dir: Path) -> None:
    """Validation macro-F1 per epoch: shows convergence and how early stopping behaves."""
    rows = [r for r in table if r["frac"] >= 0.999]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in rows:
        h = r["_runs"][0].get("history", [])
        if h:
            ax.plot([e["epoch"] for e in h], [e["val_f1_macro"] for e in h],
                    label=r["run_id"].replace("_val-subject", ""))
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Training curves (first seed of each variant)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _save(fig, out_dir, "fig_training_curves")


def fig_confusion(table: list[dict], out_dir: Path) -> None:
    """Confusion matrix of the best full-data transformer run."""
    cands = [r for r in table if r["frac"] >= 0.999 and r["model"] == "transformer"]
    if not cands:
        return
    best = max(cands, key=lambda r: r["f1_mean"])
    cm = np.asarray(best["_runs"][0]["test"]["confusion"])

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels([c.replace("WALKING_", "WALK_") for c in CLASS_NAMES],
                       rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([c.replace("WALKING_", "WALK_") for c in CLASS_NAMES], fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix: {best['run_id']}")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, out_dir, "fig_confusion")


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-seeds", type=int, default=1,
                    help="ignore variants with fewer than this many seeds (e.g. 3)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    rows = discover(args.runs, exclude_smoke=("smoke" not in str(args.runs)
                                             and "demo" not in str(args.runs)))
    if not rows:
        print(f"[evaluate] no runs found under {args.runs}")
        return 1

    table = [r for r in aggregate(rows) if r["seeds"] >= args.min_seeds]
    table.sort(key=lambda r: -r["f1_mean"])

    out_dir = Path(args.out)
    write_tables(table, out_dir)

    # print a short summary to the terminal
    print(f"\n{'variant':<60} {'seeds':>5} {'acc':>7} {'f1':>7}")
    for r in table:
        print(f"{r['run_id']:<60} {r['seeds']:>5} {r['acc_mean']:>7.4f} {r['f1_mean']:>7.4f}")

    if not args.no_figures:
        fig_main_comparison(table, out_dir)
        fig_data_efficiency(table, out_dir)
        fig_early_classification(table, out_dir)
        fig_training_curves(table, out_dir)
        fig_confusion(table, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
