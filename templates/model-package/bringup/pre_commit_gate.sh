#!/usr/bin/env bash
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERIENGINE_REPO_ROOT="${VERIENGINE_REPO_ROOT:-$(cd "$PKG_ROOT/../.." && pwd)}"
cd "$PKG_ROOT"

echo "[1/5] Checking Rust formatting..."
cargo fmt --check

echo "[2/5] Running clippy across all targets..."
cargo clippy --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods

echo "[3/5] Running model-package architectural redline audit..."
"$VERIENGINE_REPO_ROOT/veriengine/scripts/audit-package.sh" "$PKG_ROOT"

echo "[4/5] Running pure-CPU unit and VeriCache CPU integration gates..."
cargo test --lib
cargo test --test cpu_gate

if [[ "${VERIENGINE_RUN_GPU_GATE:-0}" == "1" ]]; then
  echo "[5/5] Running explicit GPU verification gate (eager == CUDA Graph, swap_graph, VeriCache 1-hop H2D)..."
  cargo test --test gpu_toy -- --nocapture
else
  echo "[5/5] GPU gate skipped (set VERIENGINE_RUN_GPU_GATE=1 on an allocated GPU host to run GPU tests)."
fi
