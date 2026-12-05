#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"

if [[ ! -d /opt/vericache/verus ]]; then
  echo "error: run makos redline audits inside the pinned development container (script/dev exec ./makos/scripts/audit-redlines.sh or just makos-audit)" >&2
  exit 1
fi

exec python3 "$ROOT/scripts/audit_core.py" workspace "$REPO_ROOT"
