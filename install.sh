#!/usr/bin/env bash
#
# install.sh -- one command to go from a fresh Ubuntu VM to a working project.
#
# The assignment requires the installation of dependencies to be automated and to work
# WITHOUT administrator rights "if possible". Everything therefore goes into a local virtual
# environment (./.venv), and nothing is installed system-wide by default. Exception: images
# whose Python ships without pip/ensurepip need two system packages before a venv can work;
# the script installs them automatically (using sudo when not root) unless --no-apt is given.
#
# Usage:
#   bash install.sh              # CPU build (use this in the SFC VM)
#   bash install.sh --cuda       # CUDA build (only if you have an NVIDIA GPU)
#   bash install.sh --no-data    # skip the dataset download
#   bash install.sh --no-apt     # never touch the system packages (fails if pip is missing)
#
set -euo pipefail

USE_CUDA=0
FETCH_DATA=1
AUTO_APT=1
for arg in "$@"; do
  case "$arg" in
    --cuda)    USE_CUDA=1 ;;
    --no-data) FETCH_DATA=0 ;;
    --apt)     AUTO_APT=1 ;;
    --no-apt)  AUTO_APT=0 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")"

# A previous root run can leave root-owned directories behind; detect that immediately
# instead of failing later while writing data/ or .venv.
for d in . data .venv; do
  if [ -e "$d" ] && [ ! -w "$d" ]; then
    echo "error: '$d' is not writable by $(id -un)." >&2
    echo "       It was probably created by a root run. Fix the ownership once:" >&2
    echo "           sudo chown -R \"\$USER:\$USER\" \"$(pwd)\"" >&2
    exit 1
  fi
done

echo "== 1/5  checking python =="
if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 not found. Install it with: sudo apt install python3 python3-venv" >&2
  exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
  echo "error: Python 3.9 or newer is required, found $(python3 -V 2>&1)." >&2
  exit 1
fi
python3 --version
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')

# Install the two system packages a venv needs when ensurepip is absent. Returns non-zero if
# apt or sudo is unavailable, in which case the caller falls back to a pip-less venv.
apt_install_pip() {
  command -v apt-get >/dev/null 2>&1 || return 1
  local apt="apt-get"
  if [ "$(id -u)" -ne 0 ]; then
    command -v sudo >/dev/null 2>&1 || return 1
    apt="sudo apt-get"
  fi
  echo "   installing python3-pip and python3${PYVER}-venv (one-off, needs administrator rights)"
  $apt update || return 1
  $apt install -y python3-pip "python3${PYVER}-venv" || $apt install -y python3-pip python3-venv
}

echo "== 2/5  creating virtual environment (.venv) =="
# An existing venv is only reused if it can install or already import PyTorch; an empty
# pip-less venv left over from a failed run is recreated.
if [ -d .venv ]; then
  if .venv/bin/python -m pip --version >/dev/null 2>&1 \
     || .venv/bin/python -c "import torch" >/dev/null 2>&1; then
    echo "   .venv already exists, reusing it"
  else
    echo "   existing .venv has neither pip nor torch; recreating it"
    rm -rf .venv
  fi
fi

if [ ! -d .venv ]; then
  # `python3 -m venv` needs ensurepip; if it is missing, two system packages provide it.
  if ! python3 -m ensurepip --version >/dev/null 2>&1 \
     && ! python3 -m pip --version >/dev/null 2>&1; then
    echo "   this python has no pip/ensurepip"
    if [ "$AUTO_APT" -eq 1 ]; then
      apt_install_pip || echo "   note: could not install them automatically; trying without pip"
    fi
  fi
  if python3 -m venv .venv 2>/dev/null; then
    echo "   created .venv"
  else
    echo "   ensurepip still unavailable; falling back to a pip-less venv with system packages"
    rm -rf .venv
    python3 -m venv --without-pip --system-site-packages .venv || {
      echo "error: cannot create a virtual environment with this interpreter." >&2
      echo "       Install the venv package for this Python, e.g.:" >&2
      echo "           sudo apt install python3-pip python3${PYVER}-venv" >&2
      echo "       or run the project with an interpreter that already has PyTorch," >&2
      echo "       see 'PY=<path> bash run_demo.sh'." >&2
      exit 1
    }
  fi
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# Nothing to download if the packages are already importable (normal install, or inherited
# from the system through --system-site-packages).
deps_present() { python -c "import torch, numpy, matplotlib, sklearn" 2>/dev/null; }
pip_usable()   { python -m pip --version >/dev/null 2>&1; }

if deps_present; then
  echo "== 3/5  PyTorch and the other packages are already available -- nothing to install =="
  NEED_INSTALL=0
else
  echo "== 3/5  installing PyTorch =="
  if ! pip_usable; then
    echo "error: torch is not importable and there is no pip in this environment." >&2
    echo >&2
    echo "       Interpreter(s) found:" >&2
    for p in /usr/bin/python3 /usr/bin/python3.* /usr/local/bin/python3*; do
      [ -x "$p" ] || continue
      ver=$("$p" -c 'import sys; print(".".join(map(str, sys.version_info[:2])))' 2>/dev/null)
      if "$p" -c "import torch" 2>/dev/null; then
        tv=$("$p" -c "import torch; print(torch.__version__)" 2>/dev/null)
        echo "         $p  (Python $ver, torch $tv)  <- usable: PY=$p bash run_demo.sh" >&2
      else
        echo "         $p  (Python $ver, no torch)" >&2
      fi
    done
    echo >&2
    if [ "$(id -u)" -eq 0 ]; then apt_hint="apt-get"; else apt_hint="sudo apt-get"; fi
    echo "       (a) $apt_hint install -y python3-pip python3${PYVER}-venv   then re-run" >&2
    echo "       (b) PY=<interpreter> bash run_demo.sh   (one that already has torch)" >&2
    echo "       (c) offline wheels, if this machine has no network" >&2
    exit 1
  fi
  NEED_INSTALL=1
  # PyTorch publishes separate wheels for CPU and CUDA; the CPU wheel matches the grading VM
  # and is much smaller. Only torch comes from the PyTorch index, the rest from PyPI.
  if [ "$USE_CUDA" -eq 1 ]; then
    python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cu121
  else
    python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
  fi
fi

if [ "$NEED_INSTALL" -eq 1 ]; then
  echo "== 4/5  installing the remaining requirements =="
  python -m pip install --quiet -r requirements.txt
else
  echo "== 4/5  requirements already satisfied =="
fi

echo "== 5/5  data + verification =="
if [ "$FETCH_DATA" -eq 1 ]; then
  python data/download.py
fi
python tests/test_attention.py

cat <<'EOF'

Done.

  Activate the environment:   source .venv/bin/activate   (optional -- see note below)
  Quick demo (~2 min):        bash run_demo.sh
  Step through one window:    bash run_explain.sh
  Full experiment (hours):    bash run_experiment.sh
  Analyse the results:        bash run_evaluate.sh

  The scripts find .venv/bin/python by themselves, so activation is only needed if you want
  to call python/pip directly in this shell. "source" changes only the current shell; no
  script can activate an environment in the shell that started it.
EOF
