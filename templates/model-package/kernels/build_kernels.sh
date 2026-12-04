#!/usr/bin/env bash
set -euo pipefail

TARGET_SM="${1:-sm_120}"
OUT_DIR="${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/build/${TARGET_SM}}"
KERNEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$OUT_DIR"

nvcc -cubin -arch="$TARGET_SM" -o "$OUT_DIR/toy_init_kernels.cubin" "$KERNEL_DIR/toy_init_kernels.cu"
nvcc -cubin -arch="$TARGET_SM" -o "$OUT_DIR/toy_kernels.cubin" "$KERNEL_DIR/toy_kernels.cu"
nvcc -cubin -arch="$TARGET_SM" -o "$OUT_DIR/toy_kernels_alt.cubin" "$KERNEL_DIR/toy_kernels_alt.cu"
nvcc -shared -Xcompiler -fPIC -arch="$TARGET_SM" -o "$OUT_DIR/libtoy_kernels.so" "$KERNEL_DIR/toy_kernels.cu"

sha_init="$(sha256sum "$OUT_DIR/toy_init_kernels.cubin" | awk '{print $1}')"
sha_cubin="$(sha256sum "$OUT_DIR/toy_kernels.cubin" | awk '{print $1}')"
sha_alt="$(sha256sum "$OUT_DIR/toy_kernels_alt.cubin" | awk '{print $1}')"
sha_so="$(sha256sum "$OUT_DIR/libtoy_kernels.so" | awk '{print $1}')"

cat >"$OUT_DIR/manifest.json" <<JSON
{
  "target_sm": "$TARGET_SM",
  "toy_init_kernels.cubin": "$sha_init",
  "toy_kernels.cubin": "$sha_cubin",
  "toy_kernels_alt.cubin": "$sha_alt",
  "libtoy_kernels.so": "$sha_so"
}
JSON

echo "Built Toy kernels for $TARGET_SM in $OUT_DIR"
cat "$OUT_DIR/manifest.json"
