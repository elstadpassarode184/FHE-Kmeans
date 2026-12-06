#!/usr/bin/env bash
# Modified: 2026-10-03 Asia/Shanghai - validate without overwriting historical result files.
set -euo pipefail
cd "$(dirname "$0")"
python3 run_matrix.py --smoke "$@"
