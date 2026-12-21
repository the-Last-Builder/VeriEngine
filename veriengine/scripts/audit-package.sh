#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $(basename "$0") <model-package-dir>" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
TARGET_DIR="$1"

if [[ ! -d /opt/veriengine/verus ]]; then
  echo "error: run package redline audits inside the pinned development container (script/dev exec ...)" >&2
  exit 1
fi

python3 -B "$ROOT/scripts/test_audit_core.py"
exec python3 "$ROOT/scripts/audit_core.py" package "$REPO_ROOT" "$TARGET_DIR"
