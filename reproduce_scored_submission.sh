#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT_DIR/paper/iterations/v07_v15_scored_singleblind/reproduce_scored_submission.sh" "$@"
