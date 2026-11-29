"""
download.py -- fetch and unpack the UCI HAR dataset, reproducibly.

The assignment requires that extra data be downloaded automatically by an install script
rather than shipped inside the archive ("Je-li pro projekt nutný větší externí soubor ...
připravte jeho automatické stažení a uveďte zdroj v dokumentaci").

Source:
    Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. (2013).
    A Public Domain Dataset for Human Activity Recognition Using Smartphones.
    21st European Symposium on Artificial Neural Networks (ESANN).
    UCI Machine Learning Repository, dataset ID 240.
    https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

The archive is a zip that contains a second zip, so we unpack twice. Afterwards the tree
looks like:

    data/raw/UCI HAR Dataset/
        activity_labels.txt
        train/{X_train.txt, y_train.txt, subject_train.txt, Inertial Signals/*}
        test/{...}

Usage:
    python data/download.py                   # download if needed
    python data/download.py --dest data/raw   # explicit destination
    python data/download.py --verify-only     # only check an existing copy
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")

# Files we require before declaring the dataset usable. Their absence almost always means
# a corrupted or partial download.
REQUIRED = [
    "activity_labels.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
    "train/Inertial Signals/body_acc_x_train.txt",
    "train/Inertial Signals/total_acc_z_train.txt",
    "test/Inertial Signals/body_acc_x_test.txt",
    "test/Inertial Signals/total_acc_z_test.txt",
]


def _progress(blocks: int, block_size: int, total: int) -> None:
    """Print a simple download progress line (no dependency on tqdm)."""
    if total <= 0:
        return
    done = min(blocks * block_size, total)
    pct = 100 * done / total
    sys.stdout.write(f"\r  downloading: {done / 1e6:6.1f} / {total / 1e6:.1f} MB "
                     f"({pct:5.1f} %)")
    sys.stdout.flush()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a zip, skipping macOS metadata and refusing paths that escape `dest`
    (a "zip-slip" attack: an entry named ../../etc/passwd)."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.filename.startswith("__MACOSX"):
                continue
            target = (dest / member.filename).resolve()
            # Path-component-aware containment: a plain string-prefix test would accept
            # "/data/raw_evil" when the destination is "/data/raw". relative_to() raises
            # unless target really is inside dest.
            try:
                target.relative_to(dest)
            except ValueError:
                print(f"  [warn] skipping path outside the destination: {member.filename}")
                continue
            zf.extract(member, dest)


def verify(dest: Path) -> bool:
    """Return True if every required file is present."""
    root = dest / "UCI HAR Dataset"
    missing = [f for f in REQUIRED if not (root / f).is_file()]
    if missing:
        print(f"[verify] {len(missing)} required file(s) missing under {root}:")
        for f in missing[:5]:
            print(f"         - {f}")
        return False
    n = sum(1 for _ in root.rglob("*.txt"))
    print(f"[verify] OK -- {n} text files found in {root}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw", help="where to unpack 'UCI HAR Dataset'")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded archive")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        return 0 if verify(dest) else 1

    if verify(dest):
        print("[download] dataset already present, nothing to do")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        outer = dest / "_download" / "har.zip"
        outer.parent.mkdir(parents=True, exist_ok=True)

        if not outer.exists():
            print(f"[download] {URL}")
            urllib.request.urlretrieve(URL, outer, reporthook=_progress)
            print()  # newline after the progress line
        else:
            print(f"[download] reusing cached archive {outer}")

        size = outer.stat().st_size
        digest = _sha256(outer)
        print(f"[download] size={size / 1e6:.1f} MB  sha256={digest}")

        # First unpack: yields "UCI HAR Dataset.zip".
        print("[download] unpacking outer archive")
        _safe_extract(outer, tmp)
        inner = next(tmp.rglob("*.zip"), None)
        if inner is None:
            print("[error] no inner zip found -- the archive layout has changed")
            return 1

        # Second unpack: yields "UCI HAR Dataset/".
        print("[download] unpacking inner archive")
        _safe_extract(inner, dest)

    # Record provenance: which URL, which bytes, which hash. Reproducibility detail that
    # the report can cite ("we used the file with this checksum").
    (dest / "PROVENANCE.txt").write_text(
        "UCI HAR dataset\n"
        f"source: {URL}\n"
        f"sha256: {digest}\n"
        f"bytes:  {size}\n"
        "citation: Anguita et al., ESANN 2013, UCI ML Repository ID 240\n"
    )

    if not args.keep_zip:
        shutil.rmtree(dest / "_download", ignore_errors=True)

    return 0 if verify(dest) else 1


if __name__ == "__main__":
    sys.exit(main())
