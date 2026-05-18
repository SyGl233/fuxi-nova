#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage:
  tools/upload_stage9_c_assets.sh [remote] [remote_root]

Stage9-C reuses exactly the Stage9-B minimal assets:
  dump/stage9_b/py_ref/latest[/rank000] final_h and pred_output
  upper/lower SmoothDeconv bf16 weights and bias

This wrapper exists so each benchmark stage has an explicit upload command.
It delegates to tools/upload_stage9_b_assets.sh.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

"${SCRIPT_DIR}/upload_stage9_b_assets.sh" "$@"
