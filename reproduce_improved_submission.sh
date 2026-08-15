#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT_DIR/dataset2026/reproduction/muse_glimmer30b_improved_candidate/reproduce_improved_submission.sh" "$@"
