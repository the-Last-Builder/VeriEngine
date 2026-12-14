#!/usr/bin/env bash
set -euo pipefail

TARGET_SM="${1:-sm_90}"
OUT_DIR="${2:-$(dirname "$0")/out}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_DIR"
nvcc -arch="$TARGET_SM" -cubin -O3 \
    -o "$OUT_DIR/topology_kernels.cubin" \
    "$SCRIPT_DIR/topology_kernels.cu"
