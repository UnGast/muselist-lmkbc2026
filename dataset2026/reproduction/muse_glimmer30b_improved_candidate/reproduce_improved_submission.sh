#!/usr/bin/env bash
set -euo pipefail

# Byte-exact offline reconstruction of the improved candidate. The optional
# first argument selects an output directory. All model responses are archived;
# this script does not require network access or credentials.
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$(cd "$HERE/../.." && pwd)"
ROOT="$(cd "$DATA/.." && pwd)"
DEFAULT_PY="$ROOT/paper/iterations/v07_v15_scored_singleblind/.replay-venv/bin/python"
PY="${PYTHON:-$DEFAULT_PY}"
OUT="${1:-$DATA/runs/reproduce_improved_candidate}"
ARCHIVE="$HERE/archived_runs"

if [[ "$OUT" != /* ]]; then
  OUT="$ROOT/$OUT"
fi
if [[ -e "$OUT" ]]; then
  echo "Output directory already exists: $OUT" >&2
  exit 1
fi

if ! "$PY" -c 'import pandas,sys; assert sys.version_info[:2] == (3,12)' 2>/dev/null; then
  if [[ "$PY" == "$DEFAULT_PY" ]]; then
    bash "$ROOT/paper/iterations/v07_v15_scored_singleblind/prepare_replay_env.sh"
  else
    echo "PYTHON must point to Python 3.12 with the pinned replay requirements installed." >&2
    exit 1
  fi
fi

mkdir -p "$OUT"

# Reconstruct the scored ancestor from its archived model responses first.
PYTHON="$PY" bash "$ROOT/reproduce_scored_submission.sh" "$OUT/scored_ancestor"
BASE="$OUT/scored_ancestor/lineage/test/v15.jsonl"

run_py() {
  PYTHONPATH="$DATA/scripts" "$PY" "$@"
}

# Secondary-listing consensus and award-identity pruning.
run_py "$DATA/scripts/replace_prediction_component.py" \
  --baseline "$BASE" \
  --component "$ARCHIVE/openrouter_muse_stock_secondary_listings_test_20260812/frozen_support2_evaluation/union_min2.predictions.jsonl" \
  --relation companyTradesAtStockExchange \
  --output "$OUT/01_stock.jsonl"
run_py "$DATA/scripts/replace_prediction_component.py" \
  --baseline "$OUT/01_stock.jsonl" \
  --component "$ARCHIVE/openrouter_muse_award_within_row_identity_test_20260812/evaluation/predictions.jsonl" \
  --relation awardWonBy \
  --output "$OUT/01_secondary_listing_and_identity.jsonl"

# Geographic award expansion.
run_py "$DATA/scripts/apply_frozen_relation_union.py" \
  --base "$OUT/01_secondary_listing_and_identity.jsonl" \
  --alternate "$ARCHIVE/openrouter_muse_award_geographic_partition_test_frozen_20260812/import_min1_retry_clean/geographic.responses.retry_clean/predictions.jsonl" \
  --relation awardWonBy \
  --output-dir "$OUT/02_geographic_award_shards"

# Coordinate-conditioned capacity surfaces.
run_py "$DATA/scripts/evaluate_muse_capacity_coordinate_surfaces.py" \
  --original "$ARCHIVE/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813/original_capacity.responses.jsonl" \
  --surfaces "$ARCHIVE/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813/surfaces.responses.jsonl" \
  --base "$OUT/02_geographic_award_shards/predictions.jsonl" \
  --output-dir "$OUT/03_coordinate_capacity_surfaces"

# Source-semantic award consensus across three providers of the same model.
run_py "$DATA/scripts/apply_award_source_semantic_provider_consensus.py" \
  --responses "$ARCHIVE/openrouter_muse_award_source_semantic_roundtrip_test_20260813/test.deepinfra.responses.jsonl" \
  --responses "$ARCHIVE/openrouter_muse_award_source_semantic_roundtrip_test_20260813/test.together.responses.jsonl" \
  --responses "$ARCHIVE/openrouter_muse_award_source_semantic_roundtrip_test_20260813/test.fireworks.responses.jsonl" \
  --base "$OUT/03_coordinate_capacity_surfaces/support1_union.predictions.jsonl" \
  --minimum-support 2 \
  --output-dir "$OUT/04_source_semantic_component"
run_py "$DATA/scripts/merge_predictions.py" \
  --default "$OUT/03_coordinate_capacity_surfaces/support1_union.predictions.jsonl" \
  --relation "awardWonBy=$OUT/04_source_semantic_component/predictions.jsonl" \
  --input "$DATA/official_release_20260808/test.jsonl" \
  --output "$OUT/04_source_semantic_award_consensus.jsonl"

# Independent edition and reverse-award witnesses.
run_py "$DATA/scripts/apply_award_dual_witness_full_pool.py" \
  --edition-responses "$ARCHIVE/openrouter_muse_award_dual_witness_fullpool_test131_20260813/edition.consolidated.responses.jsonl" \
  --reverse-responses "$ARCHIVE/openrouter_muse_award_dual_witness_fullpool_test131_20260813/reverse.consolidated.responses.jsonl" \
  --base "$OUT/04_source_semantic_award_consensus.jsonl" \
  --output-dir "$OUT/05_dual_witness_component"
run_py "$DATA/scripts/merge_predictions.py" \
  --default "$OUT/04_source_semantic_award_consensus.jsonl" \
  --relation "awardWonBy=$OUT/05_dual_witness_component/predictions.jsonl" \
  --input "$DATA/official_release_20260808/test.jsonl" \
  --output "$OUT/05_dual_witness_award_gate.jsonl"

# Given-name shard consensus (a documented no-op on test).
run_py "$DATA/scripts/replace_relation_component.py" \
  --base "$OUT/05_dual_witness_award_gate.jsonl" \
  --component "$ARCHIVE/openrouter_muse_award_given_name_partition_provider_consensus_test_20260813/final_v20_component/predictions.jsonl" \
  --relation awardWonBy \
  --output "$OUT/06_given_name_award_consensus.jsonl"

# Capacity answer-token confidence.
run_py "$DATA/scripts/apply_capacity_choice_logprob_gate.py" \
  --base "$OUT/06_given_name_award_consensus.jsonl" \
  --responses "$ARCHIVE/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/choice/responses.jsonl" \
  --threshold -0.0001 \
  --output-dir "$OUT/07_capacity_confidence_gate"

# Twelve-surface area selector.
run_py "$DATA/scripts/apply_area_choice_logprob_feature_gate.py" \
  --baseline "$OUT/07_capacity_confidence_gate/predictions.jsonl" \
  --responses "$ARCHIVE/openrouter_muse_area_twelvesource_nodemo_test_20260813/responses/choice.responses.jsonl" \
  --feature answer_mean_margin \
  --threshold 20.77343735098843 \
  --output "$OUT/08_twelve_surface_area_choice.jsonl"

# Order-robust capacity selector.
run_py "$DATA/scripts/apply_rotated_choice_margin_gate.py" \
  --baseline "$OUT/08_twelve_surface_area_choice.jsonl" \
  --responses "$ARCHIVE/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/choice/responses.jsonl" \
              "$ARCHIVE/openrouter_muse_capacity_coordinate_choice_rotated_margin_test_20260814/responses/rotated.responses.jsonl" \
  --relation hasCapacity \
  --feature answer_mean_margin \
  --support 1 \
  --threshold 22.4921875 \
  --output "$OUT/09_order_robust_capacity_choice.jsonl"

# Reciprocal-border verification.
run_py "$DATA/scripts/apply_unanimous_border_pair_gate.py" \
  --baseline "$OUT/09_order_robust_capacity_choice.jsonl" \
  --responses "$ARCHIVE/openrouter_muse_border_pair_verifier_test_20260814/pairs.responses.jsonl" \
  --output-dir "$OUT/10_reciprocal_border_verification"

FINAL="$OUT/10_reciprocal_border_verification/predictions.jsonl"
ZIP="$OUT/submission.zip"
run_py "$DATA/scripts/create_submission_zip.py" "$FINAL" --output "$ZIP"
run_py "$DATA/scripts/validate_final_candidate.py" "$FINAL" \
  --input "$DATA/official_release_20260808/test.jsonl" \
  --zip "$ZIP" \
  --report "$OUT/validation_report.json"

EXPECTED_PREDICTIONS=325c296a92d57264c2cd7fd4db8816a8d116c0a6b4a51ffef8abef644a2d4e3c
EXPECTED_ZIP=1af613c7b50a71b8fef76a3d551f4db73e75ee7802c53705a4060876d1d94adf
ACTUAL_PREDICTIONS="$($PY -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$FINAL")"
ACTUAL_ZIP="$($PY -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ZIP")"
[[ "$ACTUAL_PREDICTIONS" == "$EXPECTED_PREDICTIONS" ]] || { echo "Prediction hash mismatch" >&2; exit 1; }
[[ "$ACTUAL_ZIP" == "$EXPECTED_ZIP" ]] || { echo "ZIP hash mismatch" >&2; exit 1; }

echo "$ACTUAL_PREDICTIONS  $FINAL"
echo "$ACTUAL_ZIP  $ZIP"
echo "Complete archived-response reconstruction: PASS"
