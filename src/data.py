"""
data.py -- loading, normalising and splitting the UCI HAR dataset.

DATASET
-------
"Human Activity Recognition Using Smartphones" (Anguita et al., 2013), UCI ML Repository
ID 240. 30 volunteers wore a Samsung Galaxy S II on the waist while performing six
activities. Signals were recorded at 50 Hz and split into sliding windows of
2.56 s = 128 samples.

    input  x  : (N, 128, 9)  float32
                  N    = number of windows
                  128  = timesteps per window (the "sequence length")
                  9    = channels: 3 axes each of
                           body_acc   (body acceleration, gravity removed)
                           body_gyro  (angular velocity from the gyroscope)
                           total_acc  (total acceleration, gravity included)
    label  y  : (N,) int64, values 0..5 = the six activities
    subject s : (N,) int, volunteer id 1..30 (used to build leakage-free splits)

The official train/test split is BY SUBJECT: 21 volunteers in train, 9 in test.
We keep that official test set completely untouched until the very end. To get a
validation set we therefore hold out whole *subjects* from the official train split
instead of random windows. See `split_train_val` for why that matters.

Abbreviations used below:
    X  input tensor of windows          y  integer class labels
    N  number of windows                C  number of channels (9)
    T  number of timesteps (128)        D  model width
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# The nine inertial-signal files present for both the train and test split.
# Order matters: the model sees channels in exactly this order, and normalisation
# statistics are stored per channel in the same order.
CHANNEL_FILES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

# Official class names, in the order used by y = 1..6 in the dataset files.
ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

N_CLASSES = len(ACTIVITIES)
N_CHANNELS = len(CHANNEL_FILES)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_raw(data_dir: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read the raw text files into numpy arrays.

    Returns {"train": (x, y, subject), "test": (...)} with
        x : (N, 128, 9) float32
        y : (N,) int64 in 0..5    (the files store 1..6, so we subtract 1)
        s : (N,) int64            subject id

    Why np.loadtxt: the files are plain space-separated text, and writing our own parser
    would add a failure point without teaching anything.
    """
    data_dir = Path(data_dir)
    if not (data_dir / "UCI HAR Dataset").is_dir():
        raise FileNotFoundError(
            f"{data_dir}/UCI HAR Dataset not found -- run:  python data/download.py"
        )
    root = data_dir / "UCI HAR Dataset"

    splits = {}
    for split in ("train", "test"):
        # One file per channel, each of shape (N, 128). We stack along a NEW last axis so
        # that the result is (N, 128, 9) = (windows, timesteps, channels).
        channels = []
        for name in CHANNEL_FILES:
            path = root / split / "Inertial Signals" / f"{name}_{split}.txt"
            channels.append(np.loadtxt(path, dtype=np.float32))     # (N, 128)
        x = np.stack(channels, axis=-1)                             # (N, 128, 9)

        y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1   # (N,)
        s = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64) # (N,)
        splits[split] = (x, y, s)

    return splits


# --------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------
def fit_standardizer(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and standard deviation from the TRAINING data only.

    This is a hard rule of experimental hygiene: statistics used for preprocessing are
    part of the model, so they may only be estimated from data the model is allowed to
    learn from. Using the whole dataset here is a classic (and silent) form of leakage.

    x_train: (N, T, C) -> mean (C,), std (C,)
    We average over both windows and timesteps, because a channel's scale should be the
    same at every timestep; only 9 numbers come out.
    """
    mean = x_train.mean(axis=(0, 1))                       # (C,)
    std = x_train.std(axis=(0, 1))                         # (C,)
    # Guard against division by zero for a constant channel.
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """z = (x - mean) / std, broadcast over windows and timesteps."""
    return (x - mean) / std


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------
def load_test(data_dir: str | Path, mean: np.ndarray, std: np.ndarray):
    """Load the official test split and standardise it with the GIVEN statistics.

    WHY THIS EXISTS: a checkpoint trained on 20 % of the data was standardised with the
    statistics of that 20 % subset. Evaluating it with statistics recomputed from the full
    training split (or with a different fraction) would shift every input, and the resulting
    accuracy, attention maps and explanations would describe a model that was never trained.
    Every checkpoint stores the mean/std it was trained with; pass them in here.
    """
    raw = load_raw(data_dir)
    x_te, y_te, s_te = raw["test"]
    return standardize(x_te, mean, std), y_te, s_te


def split_train_val(
    x: np.ndarray,
    y: np.ndarray,
    subject: np.ndarray,
    val_mode: str = "subject",
    n_val_subjects: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split the official TRAIN part into train/validation. The official TEST part is
    never touched here.

    val_mode = "subject"  (default, honest):
        Whole volunteers are held out. Windows overlap in time (sliding window with
        50 % overlap), so two windows from the same person share most of their samples.
        If one of them is in train and the other in validation, the validation score is
        inflated -- the model has effectively seen the answer. Holding out subjects
        removes that, and gives an estimate that says something about *unseen people*,
        which is what a real deployment needs.
        The held-out subjects are spread evenly across the sorted subject ids (not simply
        "the last four"), because neighbouring ids in this dataset belong to similar
        volunteers (mostly young men); a clustered validation set would make early
        stopping pick weights that suit that group. The choice is deterministic, so every
        run and every model uses exactly the same split.

    val_mode = "window"   (deliberately leaky):
        Random 15 % of windows, regardless of subject. Kept as an option because it is
        a good teaching experiment: compare validation accuracy under both modes and
        you can measure how much overlap inflates the score.
    """
    subjects = np.unique(subject)

    if val_mode == "subject":
        if n_val_subjects < 1:
            raise ValueError(f"n_val_subjects must be >= 1, got {n_val_subjects}")
        # linspace needs n_val+2 points (both endpoints are dropped), so n_val+2 subjects
        # is exactly enough -- requiring strictly more would reject a valid split.
        if len(subjects) < n_val_subjects + 2:
            raise ValueError(
                f"not enough subjects for a subject-wise split: "
                f"{len(subjects)} subjects, {n_val_subjects} requested"
            )
        # Evenly spaced positions in the sorted subject list, endpoints excluded:
        # e.g. 21 subjects / 4 validation subjects -> indices 4, 8, 12, 16.
        positions = np.linspace(0, len(subjects) - 1, n_val_subjects + 2)[1:-1]
        val_subjects = subjects[np.round(positions).astype(int)]
        is_val = np.isin(subject, val_subjects)
    elif val_mode == "window":
        # Deterministic pseudo-random choice (fixed seed) of 15 % of the windows.
        rng = np.random.default_rng(12345)
        is_val = rng.random(len(x)) < 0.15
    else:
        raise ValueError(f"unknown val_mode: {val_mode!r}")

    return (
        x[~is_val], y[~is_val], subject[~is_val],
        x[is_val], y[is_val], subject[is_val],
    )


def stratified_subsample_indices(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Return the indices of a class-stratified subsample of the training windows.

    Why stratify: if a random 5 % sample happened to contain almost no SITTING windows,
    the comparison between models would measure luck instead of learning. Sampling the
    same proportion from every class removes that source of noise.

    This powers the "data efficiency" experiment: how much accuracy does each model get
    from 5 %, 10 %, 25 %, 50 % and 100 % of the training set?
    """
    if fraction >= 1.0:
        return np.arange(len(y))

    rng = np.random.default_rng(seed)
    keep = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        n_keep = max(1, int(round(len(idx) * fraction)))
        keep.append(rng.choice(idx, size=n_keep, replace=False))
    return np.sort(np.concatenate(keep))


# --------------------------------------------------------------------------------------
# Torch wrappers
# --------------------------------------------------------------------------------------
def to_tensors(x: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """numpy -> torch. float32 for inputs, int64 for class indices (required by
    cross_entropy, which needs integer class ids, not one-hot vectors)."""
    return torch.from_numpy(x).float(), torch.from_numpy(y).long()


def make_loader(
    x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0
) -> DataLoader:
    """Wrap arrays in a DataLoader, which yields mini-batches and (optionally) shuffles."""
    xt, yt = to_tensors(x, y)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(xt, yt),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        drop_last=False,
    )


def prepare(
    data_dir: str | Path = "data/raw",
    val_mode: str = "subject",
    n_val_subjects: int = 4,
    frac: float = 1.0,
    seed: int = 0,
) -> dict:
    """The full data preparation, in the ONE order that avoids leakage.

    Steps, in this exact sequence (each line is a place where a mistake is easy):
        1. load raw arrays,
        2. split the official train part into train/validation  (test stays untouched),
        3. select the stratified training subsample (data-efficiency experiment),
        4. compute mean/std from the SELECTED TRAINING SUBSET of step 3,
        5. apply that transform to train, validation and test.

    Two ordering rules, both easy to get wrong:

    * (4) must come after (2). Otherwise validation statistics are baked into the scaler.
    * (4) must come after (3). If the standardiser is fitted on all 5916 training windows and
      the model then trains on 296 of them (5 %), the 296 windows are normalised with
      statistics computed from data the model never sees. It is not test leakage, but it
      makes the data-efficiency experiment unfair and not reproducible: the 5 % run would
      depend on the other 95 %.
      With frac = 1.0 step (3) selects everything, so the 100 % runs are bit-identical
      whether or not this rule is followed -- which is why only the frac < 1 rows changed
      when this was fixed.
    """
    # Validate cheap arguments before the (multi-second) dataset load.
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"frac must be in (0, 1], got {frac!r}")

    raw = load_raw(data_dir)
    x_tr_all, y_tr_all, s_tr_all = raw["train"]
    x_te, y_te, s_te = raw["test"]

    x_tr, y_tr, s_tr, x_va, y_va, s_va = split_train_val(
        x_tr_all, y_tr_all, s_tr_all,
        val_mode=val_mode, n_val_subjects=n_val_subjects,
    )

    # Identity of the DATA, not just of its path: two different copies under the same
    # directory name would otherwise be indistinguishable. Hashed from the raw arrays
    # (about 45 MB, a few tens of milliseconds), stored in every result file, and compared
    # when a run is about to be reused.
    fingerprint = hashlib.blake2b(digest_size=8)
    for arr in (x_tr_all, y_tr_all, s_tr_all, x_te, y_te, s_te):
        fingerprint.update(np.ascontiguousarray(arr).tobytes())

    # (3) select the training subset FIRST ...
    idx = stratified_subsample_indices(y_tr, frac, seed)
    x_tr, y_tr, s_tr = x_tr[idx], y_tr[idx], s_tr[idx]

    # ... (4) then fit the scaler on exactly that subset ...
    mean, std = fit_standardizer(x_tr)
    x_tr = standardize(x_tr, mean, std)
    x_va = standardize(x_va, mean, std)
    x_te = standardize(x_te, mean, std)

    return {
        "train": (x_tr, y_tr, s_tr),
        "val": (x_va, y_va, s_va),
        "test": (x_te, y_te, s_te),
        "mean": mean,
        "std": std,
        "n_test_subjects": int(len(np.unique(s_te))),
        "fingerprint": fingerprint.hexdigest(),
    }


def describe(x: np.ndarray, y: np.ndarray, subject: np.ndarray, name: str) -> str:
    """One-line summary used in logs and in the report."""
    counts = np.bincount(y, minlength=N_CLASSES)
    return (
        f"{name:<12} windows={len(x):5d}  subjects={len(np.unique(subject)):2d}  "
        f"shape={tuple(x.shape)}  class counts={counts.tolist()}"
    )


if __name__ == "__main__":
    # Quick sanity run:  python src/data.py
    raw = load_raw("data/raw")
    xtr, ytr, str_ = raw["train"]
    xte, yte, ste = raw["test"]
    print(describe(xtr, ytr, str_, "train"))
    print(describe(xte, yte, ste, "test"))
    print("classes:", ACTIVITIES)
    print("official split subjects - train:",
          np.unique(str_).tolist(), "\n                        test :", np.unique(ste).tolist())

    mean, std = fit_standardizer(xtr)
    print("per-channel mean:", np.round(mean, 3).tolist())
    print("per-channel std :", np.round(std, 3).tolist())
