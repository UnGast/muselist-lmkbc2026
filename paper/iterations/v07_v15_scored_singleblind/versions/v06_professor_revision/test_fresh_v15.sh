#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-$HERE/.replay-venv/bin/python}"
OUT="${1:-/tmp/muselist-fresh-v15-contract}"

if [[ ! -x "$PY" ]] || ! "$PY" -c 'import pandas,sys; assert sys.version_info[:2] == (3,12)' 2>/dev/null; then
  "$HERE/prepare_replay_env.sh"
fi
if ! "$PY" -c 'import pandas,sys; assert sys.version_info[:2] == (3,12)' 2>/dev/null; then
  echo "Contract test requires Python 3.12.x and requirements-replay.txt." >&2
  echo "Run $HERE/prepare_replay_env.sh or set PYTHON to a compatible interpreter." >&2
  exit 1
fi

"$PY" "$HERE/test_fresh_v15_contract.py"
"$PY" "$HERE/run_fresh_muse_v15.py" --split both --mode archived-smoke --output-dir "$OUT"

"$PY" - "$OUT/fresh_run_summary.json" <<'PY'
import json
import sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
expected = {
    "validation": "24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5",
    "test": "c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182",
}
for split, identity in expected.items():
    actual = report["splits"][split]["predictions_sha256"]
    if actual != identity:
        raise SystemExit(f"{split} mismatch: expected {identity}, got {actual}")
test_zip = report["splits"]["test"]["submission_zip_sha256"]
expected_zip = "ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61"
if test_zip != expected_zip:
    raise SystemExit(f"test ZIP mismatch: expected {expected_zip}, got {test_zip}")
print("Fresh-driver contract and archived regression: PASS")
PY
