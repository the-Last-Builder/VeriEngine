#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"

if [[ ! -d /opt/veriengine/verus ]]; then
  echo "error: run veriengine redline audits inside the pinned development container (script/dev exec ./veriengine/scripts/audit-redlines.sh or just audit veriengine)" >&2
  exit 1
fi

python3 -B "$ROOT/scripts/test_audit_core.py"
exec python3 "$ROOT/scripts/audit_core.py" workspace "$REPO_ROOT"
