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
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # no display needed; write files instead
import matplotlib.pyplot as plt
import numpy as np

from utils import CLASS_NAMES, load_json, mean_std, paired_stats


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
            "activation": cfg.get("activation", "n/a"),
            "norm": cfg.get("norm", "n/a"),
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


def attach_cnn_comparisons(table: list[dict]) -> None:
    """Attach a paired CNN comparison to every transformer variant.

    WHY PAIRED: the two models were trained on exactly the same seeds and the same windows,
    so pairing run 0 of A with run 0 of B removes the "this seed was a lucky one" part of
    the variance. Comparing two independent means instead would almost double the noise.

    The reference is the CNN trained on the SAME fraction of data, so the data-efficiency
    rows are compared fairly too (transformer at 5 % vs CNN at 5 %).
    """
    cnn_by_frac = {r["frac"]: r for r in table if r["model"] == "cnn"}
    for row in table:
        row["vs_cnn"] = {}
        if row["model"] != "transformer":
            continue
        ref = cnn_by_frac.get(row["frac"])
        if ref is None:
            continue
        a = {r["config"]["seed"]: r["test"]["f1_macro"] for r in row["_runs"]}
        b = {r["config"]["seed"]: r["test"]["f1_macro"] for r in ref["_runs"]}
        seeds = sorted(set(a) & set(b))
        if len(seeds) < 2:
            continue
        row["vs_cnn"] = paired_stats([a[s] for s in seeds], [b[s] for s in seeds])
        row["vs_cnn"]["reference"] = ref["run_id"]


def _delta_cell(row: dict) -> str:
    """Format the paired difference and its 95 % bootstrap interval."""
    s = row.get("vs_cnn") or {}
    if not s:
        return "—"
    return (f"{s['mean_diff']:+.4f} "
            f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]")


def _win_cell(row: dict) -> str:
    s = row.get("vs_cnn") or {}
    return f"{s['n_better']}/{s['n']}" if s else "—"


def write_tables(table: list[dict], out_dir: Path) -> None:
    """Write results.csv (all numbers), results.md (paste-ready) and stats.json.

    results.md now carries the paired comparison with the CNN: the mean difference, the
    95 % bootstrap interval, and on how many seeds the transformer was ahead. An interval
    that spans zero means "not distinguishable with this many seeds", which is the honest
    way to report most of our ablations.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "model", "mask", "pos_encoding", "activation", "norm",
              "n_heads", "depth", "d_model", "anytime", "frac", "val_mode", "seeds",
              "acc_mean", "acc_std", "f1_mean", "f1_std", "val_f1_mean", "val_test_gap",
              "params", "train_seconds",
              "vs_cnn_mean_diff", "vs_cnn_ci_low", "vs_cnn_ci_high",
              "vs_cnn_n_better", "vs_cnn_p_signflip"]
    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in table:
            s = row.get("vs_cnn") or {}
            flat = {k: row[k] for k in fields if k in row}
            flat.update({
                "vs_cnn_mean_diff": s.get("mean_diff", ""),
                "vs_cnn_ci_low": s.get("ci_low", ""),
                "vs_cnn_ci_high": s.get("ci_high", ""),
                "vs_cnn_n_better": s.get("n_better", ""),
                "vs_cnn_p_signflip": s.get("p_signflip", ""),
            })
            w.writerow({k: flat.get(k, "") for k in fields})

    lines = [
        "| variant | seeds | test macro-F1 | val macro-F1 | Δ vs CNN [95% CI] | win | "
        "params | train s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(table, key=lambda r: -r["f1_mean"]):
        lines.append(
            f"| {row['run_id']} | {row['seeds']} | "
            f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f} | {row['val_f1_mean']:.4f} | "
            f"{_delta_cell(row)} | {_win_cell(row)} | "
            f"{row['params']:,} | {row['train_seconds']:.0f} |"
        )
    lines.append("")
    lines.append("*Δ vs CNN = paired difference in test macro-F1 against the CNN trained on "
                 "the same data fraction; the interval is a 95 % bootstrap CI over seeds.*")
    lines.append("*win = number of seeds on which the transformer beat the CNN.*")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")

    stats = {r["run_id"]: r["vs_cnn"] for r in table if r.get("vs_cnn")}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[evaluate] wrote {out_dir/'results.csv'}, {out_dir/'results.md'} "
          f"and {out_dir/'stats.json'}")


def write_ablation_table(table: list[dict], out_dir: Path) -> None:
    """Compare every architectural variant with the DEFAULT transformer, paired by seed.

    The CNN comparison in results.md answers "does attention beat convolution?". This table
    answers the different question "which part of the transformer matters?" — so the
    reference here is the default encoder (bidirectional, GELU, pre-LN, 4 heads, depth 2,
    d_model 64, sinusoidal positions, trained on all the data), not the CNN.

    Only full-data, subject-split runs are included: mixing training fractions would
    confound capacity with data.
    """
    baseline_id = "transformer_none_pe-sin_h4_d2_dm64_frac1.00_val-subject"
    baseline = next((r for r in table if r["run_id"] == baseline_id), None)
    if baseline is None:
        return
    base = {r["config"]["seed"]: r["test"]["f1_macro"] for r in baseline["_runs"]}

    rows = []
    for r in table:
        if r["model"] != "transformer" or r["frac"] < 0.999 or r["val_mode"] != "subject":
            continue
        if r["run_id"] == baseline_id:
            continue
        seeds = sorted(set(base) & {x["config"]["seed"] for x in r["_runs"]})
        cur = {x["config"]["seed"]: x["test"]["f1_macro"] for x in r["_runs"]}
        s = paired_stats([cur[k] for k in seeds], [base[k] for k in seeds])
        rows.append((r, s))

    if not rows:
        return

    lines = [
        "| variation | test macro-F1 | Δ vs default transformer [95% CI] | win |",
        "|---|---|---|---|",
        f"| **default** (bidirectional, GELU, pre-LN, h4, d2, 64) | "
        f"{baseline['f1_mean']:.4f} ± {baseline['f1_std']:.4f} | — | — |",
    ]
    for r, s in sorted(rows, key=lambda x: -x[0]["f1_mean"]):
        label = r["run_id"].replace("transformer_", "").replace("_frac1.00_val-subject", "")
        lines.append(
            f"| {label} | {r['f1_mean']:.4f} ± {r['f1_std']:.4f} | "
            f"{s['mean_diff']:+.4f} [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] | "
            f"{s['n_better']}/{s['n']} |"
        )
    lines += ["", "*Interval crossing zero = not distinguishable from the default with 3 seeds.*"]
    (out_dir / "ablations.md").write_text("\n".join(lines) + "\n")
    print(f"[evaluate] wrote {out_dir/'ablations.md'}")
    for r, s in sorted(rows, key=lambda x: -x[0]["f1_mean"]):
        flag = "" if (s["ci_low"] > 0 or s["ci_high"] < 0) else "  (n.s.)"
        print(f"           {r['run_id'][:58]:<58} {s['mean_diff']:+.4f}"
              f" [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]{flag}")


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
    attach_cnn_comparisons(table)
    table.sort(key=lambda r: -r["f1_mean"])

    out_dir = Path(args.out)
    write_tables(table, out_dir)
    write_ablation_table(table, out_dir)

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
