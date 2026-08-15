#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$ROOT_DIR/paper/iterations/v07_v15_scored_singleblind/test_reproduction_contract.sh" "$@"
IMPROVED_TEST_DIR="$(mktemp -d /tmp/muselist-improved-contract.XXXXXX)"
IMPROVED_OUTPUT_DIR="$IMPROVED_TEST_DIR/replay"
bash "$ROOT_DIR/reproduce_improved_submission.sh" "$IMPROVED_OUTPUT_DIR"
echo "Improved replay contract: PASS ($IMPROVED_OUTPUT_DIR)"
