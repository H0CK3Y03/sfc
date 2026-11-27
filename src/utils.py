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


class Timer:
    """Context manager:  with Timer() as t: ...  then t.seconds.
    Used to report training time, which is part of a fair comparison."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        return False
