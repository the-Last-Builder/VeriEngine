#!/usr/bin/env bash
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PKG_ROOT"

echo "[1/2] Running pure-CPU static verification, Pool, Contract, and oracle tests..."
cargo test --lib

if [[ "${MAKOS_RUN_GPU_GATE:-0}" == "1" ]]; then
  echo "[2/2] Running explicit GPU verification gate (eager == CUDA Graph, load_over, VeriCache 1-hop H2D)..."
  cargo test --test gpu_toy -- --nocapture
else
  echo "[2/2] GPU gate skipped (set MAKOS_RUN_GPU_GATE=1 on an allocated GPU host to run GPU tests)."
fi
