"""
utils.py -- small shared helpers: seeding, metrics, logging.

Kept boring on purpose. Reproducibility is worth 6 of the 30 points, and most of it comes
from three habits that this file enforces:

  1. every random number generator is seeded from ONE number written into the results;
  2. every run writes a JSON file containing its full configuration;
  3. metrics are computed by ONE function for every model, so comparisons are apples to
     apples.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch with the same number.

    Note for the report: full bit-exact determinism on GPU is not guaranteed by cuDNN, but
    on CPU (the SFC VM) the same seed does reproduce the same numbers. We therefore log the
    seed with every run, and every experiment is run several times so that the *spread*
    across seeds is reported instead of pretending one run is the truth.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(preference: str = "auto") -> torch.device:
    """'auto' -> CUDA if available, else CPU. Can be forced with --device cpu/cuda."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, macro-F1, per-class recall and the confusion matrix.

    WHY THESE THREE
      accuracy       easy to read, but hides class imbalance.
      macro-F1       averages F1 over the six classes with equal weight, so a model that
                     ignores a rare activity is punished. This is the metric we use for
                     early stopping and for ranking models.
      per-class recall  "of all real SITTING windows, how many were found?" -- tells you
                     WHERE a model fails, which a single number cannot.
      confusion matrix  the full picture; one figure for the report.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

    labels = list(range(len(CLASS_NAMES)))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels,
                                  zero_division=0)),
        "recall_per_class": recall_score(
            y_true, y_pred, average=None, labels=labels, zero_division=0
        ).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation; used by evaluate.py when aggregating seeds."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------
def run_id_from(cfg: dict) -> str:
    """Build a human-readable, filesystem-safe id that encodes the experimental variant.

    Grouping runs by this id is what lets evaluate.py compute "mean over 5 seeds of the
    same configuration". Example:
        transformer_causal_sin_h4_d2_frac1.00_val_subject_anytime
    """
    parts = [cfg["model"]]
    if cfg["model"] == "transformer":
        parts += [
            cfg["mask"],
            f"pe-{cfg['pos_encoding']}",
            f"h{cfg['n_heads']}",
            f"d{cfg['depth']}",
            f"dm{cfg['d_model']}",
        ]
        # Non-default architecture variants get a tag, so that old result files (created
        # before these options existed) keep their original names and stay comparable.
        if cfg.get("activation", "gelu") != "gelu":
            parts.append(f"act-{cfg['activation']}")
        if cfg.get("norm", "pre") != "pre":
            parts.append(f"ln-{cfg['norm']}")
        if cfg.get("anytime_loss"):
            parts.append("anytime")
    elif cfg["model"] == "gru":
        parts.append(f"h{cfg.get('gru_hidden', 64)}")
    parts += [f"frac{cfg['frac']:.2f}", f"val-{cfg['val_mode']}"]
    return "_".join(parts)


def save_json(path: str | Path, obj: dict) -> None:
    """Write JSON atomically (via a temp file) so an interrupted run cannot corrupt it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def paired_stats(a: list[float], b: list[float], n_boot: int = 10000,
                 seed: int = 0) -> dict:
    """Paired comparison of two variants, matched seed by seed.

    a, b: the same metric for the same seeds, e.g. macro-F1 of variant A and B on seeds
    0,1,2. Returns:

        mean_diff   mean(a - b)
        ci_low/high 95 % bootstrap interval of the mean difference
        n_better    how many seeds favour a
        p_signflip  exact two-sided sign-flip (permutation) p-value

    WHY THIS AND NOT A t-TEST: with 3 seeds the normal approximation behind a t-test is
    meaningless. The sign-flip test enumerates all 2^n ways of assigning the signs of the
    differences; it is exact for any n. With n = 3 its smallest attainable two-sided
    p-value is 0.25, i.e. three seeds *cannot* establish a small effect. We report the
    number so that the word "significant" is only used when it is justified.
    """
    import itertools

    if len(a) != len(b) or len(a) < 2:
        return {}
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diffs)
    mean_diff = float(diffs.mean())

    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(diffs, size=n, replace=True).mean()
                     for _ in range(n_boot)])
    ci_low, ci_high = (float(np.percentile(boot, 2.5)),
                       float(np.percentile(boot, 97.5)))

    # exact sign-flip test
    observed = abs(mean_diff)
    extreme = 0
    for signs in itertools.product((1, -1), repeat=n):
        if abs(np.mean(np.asarray(signs) * diffs)) >= observed - 1e-12:
            extreme += 1
    p = extreme / (2 ** n)

    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_better": int((diffs > 0).sum()),
        "n": n,
        "p_signflip": float(p),
    }


class Timer:
    """Context manager:  with Timer() as t: ...  then t.seconds.
    Used to report training time, which is part of a fair comparison."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        return False
