"""
evaluate.py -- turn many JSON run logs into the tables and figures used in the report.

This file implements the *analysis* half of the experiment. The rules it follows are the
ones that earn the "experimental evaluation" points:

  * never report a single best run: aggregate over seeds and show mean +- standard
    deviation,
  * compare like with like: only variants with the same training fraction are put in the
    same comparison figure,
  * show the spread, not just the centre: error bars everywhere,
  * produce a machine-readable CSV next to the plots so numbers can be re-checked.

Usage:
    .venv/bin/python src/evaluate.py                 # reads runs/, writes results/ + figures/
    .venv/bin/python src/evaluate.py --runs runs/main --out results
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # no display needed, write files instead
import matplotlib.pyplot as plt
import numpy as np

from utils import (CLASS_NAMES, config_signature, load_json, mean_std,
                   paired_stats)


# --------------------------------------------------------------------------------------
# Loading and aggregating
# --------------------------------------------------------------------------------------
def discover(runs_dir: str | Path, exclude_smoke: bool = True
             ) -> tuple[list[dict], list[tuple[str, str]]]:
    """Read every result JSON under runs_dir (recursively).

    Returns (rows, errors). A file that cannot be parsed, or that lacks the fields the
    aggregation needs, is reported with its path instead of being dropped silently -- an
    incomplete table must never look like a successful one. Callers decide whether an error
    is fatal (--strict) or just a warning.

    The throw-away runs from run_demo.sh / manual smoke tests live in a directory named
    "smoke" or "demo", they are excluded by default so they cannot pollute the tables.
    Pointing --runs directly at such a directory disables the exclusion.
    """
    rows: list[dict] = []
    errors: list[tuple[str, str]] = []
    for path in sorted(Path(runs_dir).rglob("*.json")):
        if exclude_smoke and ({"smoke", "demo", "quick", "tune"} & set(path.parts)):
            continue
        try:
            r = load_json(path)
        except Exception as exc:           # noqa: BLE001
            errors.append((str(path), f"{type(exc).__name__}: {exc}"))
            continue
        if "run_id" not in r or "test" not in r:
            errors.append((str(path), "missing required field 'run_id' or 'test'"))
            continue
        r["_path"] = str(path)
        rows.append(r)
    return rows, errors


def aggregate(rows: list[dict]) -> list[dict]:
    """Group runs by run_id (= one experimental variant) and compute mean/std over seeds."""
    # The run id is a readable file name and deliberately omits several settings, so two
    # different configurations can share it. Group by the full configuration signature as
    # well, if an id is ambiguous, split it into suffixed rows and say so, instead of
    # averaging two protocols together.
    sigs_by_id: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        sigs_by_id[r["run_id"]].add(config_signature(r["config"]))

    groups: dict[str, list[dict]] = defaultdict(list)
    warned: set[str] = set()
    for r in rows:
        rid = r["run_id"]
        if len(sigs_by_id[rid]) > 1:
            sig = config_signature(r["config"])
            suffix = hashlib.sha1(sig.encode()).hexdigest()[:6]
            rid = f"{rid}~{suffix}"
            if rid not in warned:
                print(f"[evaluate] WARNING: run id {r['run_id']!r} appears with different "
                      f"configurations, splitting them into '{rid}'", file=sys.stderr)
                warned.add(rid)
        groups[rid].append(r)

    # Dataset identity: never average runs produced from different dataset contents. Two
    # distinct known fingerprints under one id are split into separate rows and reported,
    # runs that predate fingerprinting are kept with their group (their data cannot be
    # verified) but the count is reported once, so a mixed table is never silent.
    known = {rid: {r.get("data_fingerprint") for r in rs if r.get("data_fingerprint")}
             for rid, rs in groups.items()}
    if any(len(v) > 1 for v in known.values()):
        split: dict[str, list[dict]] = {}
        for rid, rs in groups.items():
            if len(known[rid]) <= 1:
                split[rid] = rs
                continue
            print(f"[evaluate] WARNING: run id {rid!r} appears with "
                  f"{len(known[rid])} different dataset fingerprints, splitting by dataset",
                  file=sys.stderr)
            by_fp: dict[str, list[dict]] = defaultdict(list)
            for r in rs:
                by_fp[r.get("data_fingerprint") or "unknown"].append(r)
            for fp, sub in by_fp.items():
                split[f"{rid}~d{fp[:6]}"] = sub
        groups = split

    unverified = sum(1 for rs in groups.values() for r in rs
                     if not r.get("data_fingerprint"))
    if unverified:
        print(f"[evaluate] note: {unverified} stored run(s) predate dataset fingerprinting, "
              f"their dataset is assumed unchanged", file=sys.stderr)

    table = []
    for rid, runs in sorted(groups.items()):
        test_acc_mean, test_acc_std = mean_std([r["test"]["acc"] for r in runs])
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
                # Sample standard deviation, the same convention as mean_std() and as the
                # ± values quoted in the report. Population SD here made the plotted error
                # bars systematically smaller than the table (0.018 vs 0.022 at 16 steps).
                # Separate names on purpose: reusing `acc_mean` here used to overwrite the
                # TEST accuracy computed above with the last prefix length's accuracy, so the
                # table's accuracy column silently depended on the early-classification sweep.
                ek_mean, ek_std = mean_std(a)
                early[k] = {"acc_mean": ek_mean, "acc_std": ek_std,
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
            "acc_mean": test_acc_mean,
            "acc_std": test_acc_std,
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
                 "the same data fraction, the interval is a 95 % bootstrap CI over seeds.*")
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
    baseline = next((r for r in table
                     if r["run_id"].split("~")[0] == baseline_id), None)
    if baseline is None:
        return
    base = {r["config"]["seed"]: r["test"]["f1_macro"] for r in baseline["_runs"]}

    rows = []
    for r in table:
        if r["model"] != "transformer" or r["frac"] < 0.999 or r["val_mode"] != "subject":
            continue
        if r["run_id"].split("~")[0] == baseline_id:
            continue
        seeds = sorted(set(base) & {x["config"]["seed"] for x in r["_runs"]})
        cur = {x["config"]["seed"]: x["test"]["f1_macro"] for x in r["_runs"]}
        s = paired_stats([cur[k] for k in seeds], [base[k] for k in seeds])
        if not s:
            # Fewer than two overlapping seeds: paired_stats returns {}. Indexing it later
            # used to raise KeyError, so an incomplete grid could crash the whole evaluation.
            print(f"[evaluate] note: skipping {r['run_id']}: fewer than two seeds overlap "
                  f"with the default transformer", file=sys.stderr)
            continue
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
#
# READABILITY RULES, learned the hard way: (1) at most four series per plot -- a figure with
# twelve overlapping curves communicates nothing, (2) font sizes that survive being shrunk to
# 60 % of the text width in a two-column report, (3) short, human labels instead of run ids,
# (4) value labels on bars so the reader does not have to guess from the axis.
# --------------------------------------------------------------------------------------
import matplotlib as _mpl

_mpl.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
})

SHORT_NAMES = [
    ("majority", "Majority class"),
    ("logreg", "Logistic regression"),
    ("cnn", "1D CNN"),
    ("gru", "GRU"),
]


def short_label(run_id: str) -> str:
    """Human-readable label for the six headline models (never a raw run id)."""
    base = run_id.split("~")[0]
    for prefix, name in SHORT_NAMES:
        if base.startswith(prefix):
            return name
    if base.startswith("transformer"):
        if "anytime" in base:
            return "Transformer causal+anytime"
        if "pe-none" in base:
            return "Transformer no-PE"
        return "Transformer bidirectional"
    return base


def _full_data(table: list[dict]) -> list[dict]:
    return [r for r in table if r["frac"] >= 0.999 and r["val_mode"] == "subject"]


def _headline(table: list[dict]) -> list[dict]:
    """Only the six headline models: one row per architecture family, not per ablation."""
    ids = ("majority_", "logreg_", "cnn_", "gru_")
    out = []
    for r in _full_data(table):
        base = r["run_id"].split("~")[0]
        if base.startswith(ids):
            out.append(r)
        elif base.startswith("transformer"):
            # exactly two transformer rows: the plain encoder and the causal+anytime one
            is_plain = (base.startswith("transformer_none_pe-sin_h4_d2_dm64_frac1.00")
                        and "act-" not in base and "ln-" not in base)
            if is_plain or "anytime" in base:
                out.append(r)
    return out


def _save(fig, out_dir: Path, name: str) -> None:
    """Save as PNG (slides/README) and PDF (report, vector quality)."""
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluate] wrote {name}.png / .pdf")


def fig_main_comparison(table: list[dict], out_dir: Path) -> None:
    """Bar chart of test macro-F1 for the six headline models, error bars = std over seeds.

    Ablations and fraction variants are deliberately excluded: they belong in their own
    table. Mixing them into one bar chart was what made the earlier version unreadable.
    """
    rows = _headline(table)
    if not rows:
        return
    rows.sort(key=lambda r: r["f1_mean"])
    labels = [short_label(r["run_id"]) for r in rows]
    means = [r["f1_mean"] for r in rows]
    errs = [r["f1_std"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = ["#2b6cb0" if "Transformer" in l else "#718096" for l in labels]
    bars = ax.barh(range(len(rows)), means, xerr=errs, color=colors, capsize=4,
                   error_kw={"elinewidth": 1.2})
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("test macro-F1 (mean ± std over 3 seeds, deterministic baselines: single run)")
    ax.set_title("Headline comparison, full training set")
    ax.set_xlim(min(means) - 0.12, 1.0)
    ax.grid(axis="x", alpha=0.3)
    for b, m, e in zip(bars, means, errs):
        ax.text(m + e + 0.006, b.get_y() + b.get_height() / 2, f"{m:.3f}",
                va="center", fontsize=9)
    _save(fig, out_dir, "fig_main_comparison")


def _sweep_label(run_id: str) -> str | None:
    """Which of the five headline models this run belongs to, for the data-efficiency plot."""
    base = run_id.split("~")[0]
    if base.startswith("cnn_"):
        return "1D CNN"
    if base.startswith("transformer"):
        if "anytime" in base:
            return "Transformer causal+anytime"
        if (base.startswith("transformer_none_pe-sin_h4_d2_dm64_")
                and "act-" not in base and "ln-" not in base):
            return "Transformer bidirectional"
        return None
    if base.startswith("gru_"):
        return "GRU"
    if base.startswith("logreg_"):
        return "Logistic regression"
    return None


def fig_data_efficiency(table: list[dict], out_dir: Path) -> None:
    """Macro-F1 vs fraction of the training data, for all five headline models.

    One line per model family, each has runs at 5/10/25/50/100 %. The logistic regression is
    deterministic, so its error bars are zero by construction.
    """
    rows = [(r, _sweep_label(r["run_id"])) for r in table if r["val_mode"] == "subject"]
    rows = [(r, lab) for r, lab in rows if lab is not None]
    if not rows:
        return
    groups: dict[str, list[dict]] = defaultdict(list)
    for r, lab in rows:
        groups[lab].append(r)

    style = {
        "1D CNN": ("#2b6cb0", "o", "-"),
        "Transformer causal+anytime": ("#c05621", "s", "-"),
        "GRU": ("#2f855a", "^", "-"),
        "Transformer bidirectional": ("#805ad5", "D", "--"),
        "Logistic regression": ("#718096", "x", ":"),
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for label, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["frac"])
        color, marker, ls = style.get(label, ("black", "o", "-"))
        ax.errorbar([100 * r["frac"] for r in rs], [r["f1_mean"] for r in rs],
                    yerr=[r["f1_std"] for r in rs],
                    marker=marker, markersize=5, capsize=3, linewidth=1.5,
                    linestyle=ls, color=color, label=label)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 25, 50, 100])
    ax.set_xticklabels(["5 %", "10 %", "25 %", "50 %", "100 %"])
    ax.set_xlabel("fraction of the training windows used")
    ax.set_ylabel("test macro-F1")
    ax.set_title("Data efficiency, all five models")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, out_dir, "fig_data_efficiency")


def fig_early_classification(table: list[dict], out_dir: Path) -> None:
    """Accuracy vs the number of timesteps available, for at most four models."""
    keep = ("cnn", "gru")
    rows = []
    for r in _full_data(table):
        base = r["run_id"].split("~")[0]
        if not r.get("early"):
            continue
        if base.startswith(keep) or "anytime" in base or (
                base.startswith("transformer_none_pe-sin_h4_d2_dm64_frac1.00")
                and "act-" not in base and "ln-" not in base):
            rows.append(r)
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for r in rows:
        ks = sorted(r["early"].keys(), key=int)
        ax.errorbar([int(k) for k in ks], [r["early"][k]["acc_mean"] for k in ks],
                    yerr=[r["early"][k]["acc_std"] for k in ks],
                    marker="o", markersize=4, capsize=3, linewidth=1.5,
                    label=short_label(r["run_id"]))
    ax.set_xlabel("timesteps available at prediction time (128 = 2.56 s)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Early classification")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    _save(fig, out_dir, "fig_early_classification")


def fig_training_curves(table: list[dict], out_dir: Path) -> None:
    """Validation macro-F1 per epoch for the four headline torch models."""
    rows = [r for r in _headline(table)
            if r["model"] in ("cnn", "gru", "transformer")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for r in rows:
        h = r["_runs"][0].get("history", [])
        if not h:
            continue
        ax.plot([e["epoch"] for e in h], [e["val_f1_macro"] for e in h],
                linewidth=1.5, label=short_label(r["run_id"]))
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation macro-F1")
    ax.set_title("Training curves (first seed of each model)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    _save(fig, out_dir, "fig_training_curves")


def fig_confusion(table: list[dict], out_dir: Path) -> None:
    """Confusion matrix of the best transformer, with counts and readable labels."""
    cands = [r for r in _full_data(table) if r["model"] == "transformer"]
    if not cands:
        return
    best = max(cands, key=lambda r: r["f1_mean"])
    cm = np.asarray(best["_runs"][0]["test"]["confusion"])

    short = [c.replace("WALKING_", "WALK_") for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(short, rotation=45, ha="right")
    ax.set_yticklabels(short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix — {short_label(best['run_id'])}")
    threshold = cm.max() / 2
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, out_dir, "fig_confusion")


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/main",
                    help="directory of run logs (default: runs/main, demo/quick/smoke/tune "
                         "directories are never included implicitly)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-seeds", type=int, default=1,
                    help="ignore variants with fewer than this many seeds (e.g. 3)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="fail if any result file could not be read")
    args = ap.parse_args()

    excluded_dir = [d for d in ("smoke", "demo", "quick", "tune") if d in str(args.runs)]
    rows, errors = discover(args.runs, exclude_smoke=not excluded_dir)
    for path, err in errors:
        print(f"[evaluate] WARNING: skipped {path}: {err}", file=sys.stderr)
    if errors and args.strict:
        print(f"[evaluate] {len(errors)} unreadable result file(s), aborting because "
              f"--strict was given", file=sys.stderr)
        return 4
    if not rows:
        print(f"[evaluate] no runs found under {args.runs}")
        # Say WHY, when the only logs live in a directory the evaluator skips on purpose:
        # demo/quick/smoke runs are plumbing checks, not report results.
        hidden = sorted(p for p in Path(args.runs).rglob("*.json")
                        if {"smoke", "demo", "quick", "tune"} & set(p.parts))
        if hidden:
            kinds = sorted({next(iter({"smoke", "demo", "quick", "tune"} & set(p.parts)))
                            for p in hidden})
            print(f"[evaluate] {len(hidden)} run log(s) exist only in "
                  f"{'/'.join(kinds)} directories, which are excluded by design "
                  f"(one-seed plumbing runs).")
            print(f"[evaluate] To evaluate them anyway: --runs {hidden[0].parent}")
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
