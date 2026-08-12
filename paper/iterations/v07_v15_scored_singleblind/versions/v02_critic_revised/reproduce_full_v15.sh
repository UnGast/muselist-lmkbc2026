#!/usr/bin/env bash
set -euo pipefail

# Byte-exact, offline reconstruction from archived model responses.  An
# optional first argument selects the output directory.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
DATA="$ROOT/dataset2026"
PY="${PYTHON:-$HERE/.replay-venv/bin/python}"
OUT="${1:-$DATA/runs/reproduce_v15_full_lineage}"

if [[ "$OUT" != /* ]]; then
  OUT="$ROOT/$OUT"
fi

if [[ ! -x "$PY" ]]; then
  "$HERE/prepare_replay_env.sh"
fi
if ! "$PY" -c 'import pandas,sys; assert sys.version_info[:2] == (3,12)' 2>/dev/null; then
  echo "Replay requires Python 3.12.x and requirements-replay.txt." >&2
  echo "Run $HERE/prepare_replay_env.sh or set PYTHON to a compatible interpreter." >&2
  exit 1
fi

mkdir -p "$OUT/v8_validation" "$OUT/v8_test" "$OUT/lineage"
cd "$DATA"

"$PY" scripts/run_fresh_muse_v8_pipeline.py \
  --split validation \
  --responses-dir reproduction/muse_glimmer30b_august_v8/archived/validation/responses \
  --output-dir "$OUT/v8_validation"

"$PY" scripts/run_fresh_muse_v8_pipeline.py \
  --split test \
  --responses-dir reproduction/muse_glimmer30b_august_v8/archived/test/responses \
  --output-dir "$OUT/v8_test"

PYTHONPATH=scripts "$PY" "$HERE/reconstruct_v15_from_archives.py" \
  --validation-v8 "$OUT/v8_validation/predictions.jsonl" \
  --test-v8 "$OUT/v8_test/predictions.jsonl" \
  --output-dir "$OUT/lineage"

"$PY" scripts/create_submission_zip.py \
  "$OUT/lineage/test/v15.jsonl" \
  --output "$OUT/submission.zip"

expected_zip=ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61
actual_zip="$("$PY" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$OUT/submission.zip")"
if [[ "$actual_zip" != "$expected_zip" ]]; then
  echo "ZIP hash mismatch: expected $expected_zip, got $actual_zip" >&2
  exit 1
fi

"$PY" - "$OUT/lineage/validation/v15.jsonl" "$OUT/lineage/test/v15.jsonl" "$OUT/submission.zip" <<'PY'
import hashlib
import sys
for path in sys.argv[1:]:
    with open(path, "rb") as handle:
        print(hashlib.sha256(handle.read()).hexdigest(), path)
PY
echo "Complete v8 -> v15 archived-response reconstruction: PASS"
