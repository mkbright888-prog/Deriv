#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
#  setup-termux.sh  —  one-command dependency setup for Android / Termux
#
#  Run it from inside the project folder:
#      bash setup-termux.sh
#
#  It installs Python, Git, the GitHub CLI, and every library the swarm needs
#  (using Termux's prebuilt numpy/pandas to avoid a slow, failure-prone compile),
#  then verifies everything imports. Safe to re-run.
# ──────────────────────────────────────────────────────────────────────────────
set -u

echo "======================================================"
echo "  Deriv Swarm — Termux setup"
echo "======================================================"

# This script is Termux-specific (it uses the `pkg` package manager).
if ! command -v pkg >/dev/null 2>&1; then
  echo "✗ This script is for Termux on Android (no 'pkg' command found here)."
  echo "  On a computer, use:  pip install -r requirements.txt"
  exit 1
fi

echo
echo "[1/3] Updating Termux and installing system packages…"
pkg update -y && pkg upgrade -y
# python-numpy / python-pandas are prebuilt — far more reliable than pip-building.
if ! pkg install -y python git gh python-numpy python-pandas; then
  echo "✗ System package install failed. Check your internet and re-run."
  exit 1
fi

echo
echo "[2/3] Installing Python libraries…"
python -m pip install --upgrade pip >/dev/null 2>&1 || true
if ! pip install websockets httpx python-dotenv rich; then
  echo "✗ pip install failed. Check your internet and re-run."
  exit 1
fi

echo
echo "[3/3] Verifying everything imports…"
if ! python - <<'PY'
import importlib.util, sys
required = ("numpy", "pandas", "websockets", "httpx", "dotenv", "rich")
missing = [m for m in required if importlib.util.find_spec(m) is None]
if missing:
    print("   ✗ Missing:", ", ".join(missing))
    sys.exit(1)
print("   ✓ numpy, pandas, websockets, httpx, python-dotenv, rich all OK")
PY
then
  echo "✗ Some libraries did not install. Try re-running this script."
  exit 1
fi

echo
echo "======================================================"
echo "  ✓ Setup complete!"
echo "======================================================"
echo
echo "Next steps:"
echo "  1) python configure.py        # add your Groq key + Deriv demo token"
echo "  2) python configure.py status # confirm it says: LLM ≥1, Deriv token set"
echo "  3) python main.py --symbol R_75 --cycles 5 --no-dashboard"
echo
echo "Everything runs in PAPER mode by default — no real orders are placed."
