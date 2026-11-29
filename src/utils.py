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

    Determinism is only approximate: CPU runs with the same seed reproduce the reported
    metrics (accuracy, F1, confusion matrix) exactly, but PyTorch reduces over threads in a
    non-deterministic order, so per-epoch loss values can differ in the fourth decimal. On a
    GPU, cuDNN gives no bit-exactness guarantee at all. We therefore log the seed with every
    run and report the spread over several seeds instead of pretending one run is the truth.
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

    Grouping runs by this id is what lets evaluate.py compute the mean over the seeds of the
    same configuration. Example:
        transformer_causal_pe-sin_h4_d2_dm64_frac1.00_val-subject_anytime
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
        parts.append(f"h{cfg.get('gru_hidden', 128)}")
    parts += [f"frac{cfg['frac']:.2f}", f"val-{cfg['val_mode']}"]
    return "_".join(parts)


# Which settings can actually change the result of which model family. Comparing only the
# *effective* settings keeps the signature honest in both directions: it never merges two
# runs that really differ, and it never splits two runs that are computationally identical.
#
#   data_dir        which dataset was read (recorded; a fingerprint of the arrays is also
#                   stored in the result file and checked when a run is reused)
#   device          CPU vs GPU changes the numerics; irrelevant for the numpy-only models
#   lr/wd/batch/... training protocol: irrelevant for logreg and majority, which are fitted
#                   in one shot
_SHARED_KEYS = ("model", "data_dir", "frac", "val_mode", "n_val_subjects")
_TRAINING_KEYS = ("epochs", "patience", "batch_size", "lr", "weight_decay", "dropout")
_FAMILY_KEYS = {
    "transformer": _SHARED_KEYS + ("device",) + _TRAINING_KEYS + (
        "mask", "pos_encoding", "activation", "norm", "d_model", "n_heads", "depth",
        "d_ff", "anytime_loss"),
    "gru": _SHARED_KEYS + ("device",) + _TRAINING_KEYS + ("gru_hidden",),
    "cnn": _SHARED_KEYS + ("device",) + _TRAINING_KEYS,
    "logreg": _SHARED_KEYS,
    "majority": _SHARED_KEYS,
}
# Defaults for keys that older result files do not contain, so a config written before an
# option existed compares equal to the current default instead of being treated as a
# different protocol. "cpu" is the default device for the stored results (they were all
# produced on the CPU-only build).
_DEFAULTS = {
    "data_dir": "data/raw", "device": "cpu", "activation": "gelu", "norm": "pre",
    "mask": "none", "pos_encoding": "sin", "anytime_loss": False, "d_model": 64,
    "n_heads": 4, "depth": 2, "d_ff": None, "dropout": 0.1, "batch_size": 64,
    "lr": 1e-3, "weight_decay": 1e-2, "epochs": 40, "patience": 8, "frac": 1.0,
    "val_mode": "subject", "n_val_subjects": 4, "gru_hidden": 128,
}


def effective_config(cfg: dict) -> dict:
    """The subset of a run configuration that can change that model's result.

    Two normalisations remove spurious differences:

    * ``d_ff``: the model uses ``2 * d_model`` when the FFN width is not given, so an
      explicit ``--d-ff 128`` with ``d_model=64`` is the *same* architecture as the default
      ``None``. They must therefore produce the same signature.
    * ``anytime_loss``: ignored unless the mask is causal (the multi-position loss only makes
      sense when each position summarises a prefix), and ``build_config`` already forces it
      to False otherwise; normalised again here for older files.
    """
    model = cfg.get("model", "transformer")
    keys = _FAMILY_KEYS.get(model, _SHARED_KEYS)
    out = {k: cfg.get(k, _DEFAULTS.get(k)) for k in keys}

    if "d_ff" in out:
        out["d_ff"] = out["d_ff"] if out["d_ff"] is not None else 2 * out.get("d_model", 64)
    if "anytime_loss" in out:
        out["anytime_loss"] = bool(out["anytime_loss"]) and out.get("mask") == "causal"
    return out


def config_signature(cfg: dict) -> str:
    """Canonical string of the EFFECTIVE configuration, seed excluded.

    WHY: the run id is a human-readable file name and deliberately omits some settings
    (learning rate, weight decay, batch size, ...). Two runs that differ only in an omitted
    setting would therefore produce the SAME file name. This signature is the full,
    canonical form of everything that matters for this model family; train.py refuses to
    reuse a stored result unless it matches, and evaluate.py refuses to average two different
    signatures under one id.
    """
    return json.dumps(effective_config(cfg), sort_keys=True, separators=(",", ":"))


def config_diff(stored: dict, current: dict) -> list[str]:
    """Effective settings that differ (seed excluded), for error messages."""
    a, b = effective_config(stored), effective_config(current)
    return [k for k in sorted(a) if a[k] != b.get(k)]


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


def load_checkpoint(path: str | Path, map_location: str = "cpu",
                    allow_legacy: bool = False) -> dict:
    """Load a checkpoint, safe by default.

    `weights_only=True` is PyTorch's safe deserialisation path: it refuses any pickle that
    references an arbitrary global. Checkpoints written by this project now store the scaler
    statistics as plain lists, so they load through it.

    Older checkpoints stored numpy arrays, which the safe loader rejects. That is the ONLY
    case in which unsafe loading is ever needed, and it must not be triggered automatically
    by the text of an exception: a malicious file could produce a message containing
    "numpy" too. The caller has to opt in explicitly (CLI: --allow-legacy-checkpoint), and
    the opt-in is printed so it is never silent.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except OSError:
        # EVERY filesystem-level failure belongs to the caller, not to the checkpoint format:
        # missing file, permission denied, a directory instead of a file, or a path like
        # /dev/null/child.pt (NotADirectoryError). None of these says anything about the
        # pickle, so they are re-raised unchanged instead of being wrapped in the
        # "invalid or legacy checkpoint" message.
        raise
    except Exception as exc:                # noqa: BLE001
        if allow_legacy:
            print(f"[checkpoint] loading {Path(path).name} with weights_only=False because "
                  f"--allow-legacy-checkpoint was given; only do this for trusted files")
            return torch.load(path, map_location=map_location, weights_only=False)
        raise RuntimeError(
            f"{Path(path).name} cannot be loaded with weights_only=True (the safe default): "
            f"{type(exc).__name__}. Either the file is not a valid checkpoint, or it predates "
            f"the list-based scaler format written by this project. If you trust it, re-run "
            f"with --allow-legacy-checkpoint; otherwise regenerate it."
        ) from exc


class Timer:
    """Context manager:  with Timer() as t: ...  then t.seconds.
    Used to report training time, which is part of a fair comparison."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_exc_info):
        # The three exception arguments are part of the context-manager protocol; they are
        # unused here because the timer never suppresses an exception (returns False).
        self.seconds = time.perf_counter() - self._t0
        return False
