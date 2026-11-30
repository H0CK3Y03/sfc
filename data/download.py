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
# a corrupted or partial download. All NINE inertial channels are listed for both splits:
# checking only a sample let a partial extraction pass, then fail later in data loading.
CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
REQUIRED = (
    ["activity_labels.txt"]
    + [f"{split}/{f}_{split}.txt" for split in ("train", "test")
       for f in ("y", "subject")]
    + [f"{split}/Inertial Signals/{ch}_{split}.txt"
       for split in ("train", "test") for ch in CHANNELS]
)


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


def _archive_ok(path: Path) -> bool:
    """True if `path` is a readable zip file.

    An interrupted download leaves a truncated archive. Without this check the file would
    be reused on the next run (because it exists) and every extraction would fail with a
    cryptic BadZipFile; instead we detect it and fetch again.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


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
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"error: cannot create {dest}: {exc}", file=sys.stderr)
        print("       If the installer was run as root earlier, the project directory may be",
              file=sys.stderr)
        print("       owned by root. Fix the ownership once, as your normal user:", file=sys.stderr)
        print('           sudo chown -R "$USER:$USER" .', file=sys.stderr)
        return 1

    if args.verify_only:
        return 0 if verify(dest) else 1

    if verify(dest):
        print("[download] dataset already present, nothing to do")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        outer = dest / "_download" / "har.zip"
        outer.parent.mkdir(parents=True, exist_ok=True)

        if outer.exists() and not _archive_ok(outer):
            print("[download] cached archive is unreadable (interrupted download?); "
                  "fetching it again")
            outer.unlink()
        if not outer.exists():
            print(f"[download] {URL}")
            part = outer.with_suffix(".part")
            try:
                urllib.request.urlretrieve(URL, part, reporthook=_progress)
            except Exception as exc:                   # noqa: BLE001 -- URLError, HTTPError, OSError
                print(f"\nerror: download failed: {exc}", file=sys.stderr)
                print("       Is this machine online? If not, copy an existing data/raw directory",
                      file=sys.stderr)
                print("       (or the archive) next to this project and re-run.", file=sys.stderr)
                part.unlink(missing_ok=True)
                return 1
            part.replace(outer)      # only a COMPLETE archive gets the final name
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
