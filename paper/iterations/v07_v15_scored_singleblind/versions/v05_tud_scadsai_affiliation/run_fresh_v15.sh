#!/usr/bin/env bash
set -euo pipefail

# Procedural replication with new hosted-model calls. This does not promise
# byte-identical responses because the provider endpoint is mutable.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-$HERE/.replay-venv/bin/python}"
OUT="${1:-$ROOT/dataset2026/runs/fresh_v15_procedural_replication}"

if [[ ! -x "$PY" ]]; then
  "$HERE/prepare_replay_env.sh"
fi

exec "$PY" "$HERE/run_fresh_muse_v15.py" \
  --split both \
  --mode fresh \
  --confirm-model-calls \
  --output-dir "$OUT"
