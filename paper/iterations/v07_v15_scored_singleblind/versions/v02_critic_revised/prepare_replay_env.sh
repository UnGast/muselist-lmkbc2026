#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BOOTSTRAP="${PYTHON_BOOTSTRAP:-python3.12}"
VENV="${REPLAY_VENV:-$HERE/.replay-venv}"

"$PYTHON_BOOTSTRAP" -m venv "$VENV"
"$VENV/bin/python" -m pip install --disable-pip-version-check \
  -r "$HERE/requirements-replay.txt"
"$VENV/bin/python" - <<'PY'
import pandas
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"Expected Python 3.12.x, found {sys.version}")
print(f"Replay environment ready: Python {sys.version.split()[0]}, pandas {pandas.__version__}")
PY
