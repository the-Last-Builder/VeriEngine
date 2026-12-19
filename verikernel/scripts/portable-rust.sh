#!/usr/bin/env bash
# Build a downstream crate, not a workspace example or a verifier invocation.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT
cd "$tmp"
mkdir src
cat >Cargo.toml <<TOML
[package]
name = "ptx-consumer"
version = "0.1.0"
edition = "2024"

[workspace]

[lib]
name = "attention"

[dependencies]
verimath = { path = "$root/verimath/api" }
verikernel = { path = "$root/verikernel/dsl" }
verimath-model = { path = "$root/verimath/model" }
verimath-check = { path = "$root/verimath/check" }
verikernel-model = { path = "$root/verikernel/model" }
verikernel-format = { path = "$root/verikernel/format" }
verikernel-check = { path = "$root/verikernel/check" }

# Keep dev debug-assertions and overflow-checks enabled while avoiding
# unoptimized checker codegen and throwaway incremental/debuginfo overhead.
[profile.dev]
opt-level = 1
debug = false
incremental = false
TOML
cp "$root"/verikernel/scripts/consumer/{main,causal,transfer,warpgroup}.rs src/
cp "$root/verimath/api/tests/attention/mod.rs" src/lib.rs

# Cargo must add the external root and prune unrelated workspace packages.
# Seed resolution with the reviewed graph, then build from the private lock.
cp "$root/Cargo.lock" .
cargo metadata --offline --format-version=1 >/dev/null
case ${1-} in
    '') cargo run --offline --locked --target-dir "$tmp/target" ;;
    --measure) cargo run --release --offline --locked --target-dir "$tmp/target" -- --measure ;;
    --assemble)
        mkdir panels unverified-transfer unverified-causal
        cargo run --offline --locked --target-dir "$tmp/target" -- --assemble
        # Require every expected artifact. A missing target must fail, not
        # disappear from a glob or be assembled for a fallback architecture.
        logs=()
        for storage in F32 Bf16; do
            for kernel in mma.sm_90 mma.sm_90a mma.sm_120 mma.sm_120a wgmma.sm_90a wgmma-split.sm_90a; do
                arch=${kernel#*.}
                file=panels/${kernel%%.*}.$storage.$arch.ptx
                out="$file.out"
                logs+=("$out")
                (
                    grep -Fqx ".target $arch" "$file"
                    echo "Assembling $file"
                    rc=0
                    ptxas -arch="$arch" --warn-on-spills --warn-on-local-memory-usage \
                        --warning-as-error -v -o /dev/null "$file" >"$file.log" 2>&1 || rc=$?
                    cat "$file.log"
                    if [[ $rc -ne 0 ]]; then
                        exit "$rc"
                    fi
                    if [[ $kernel == wgmma-split.sm_90a ]]; then
                        if grep -Fq C7520 "$file.log"; then
                            echo "Unexpected WGMMA serialization in $file" >&2
                            exit 1
                        fi
                        grep -Eq '^[[:space:]]*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$file.log"
                    fi
                ) >"$out" 2>&1 &
                pids+=($!)
            done
        done
        # Structural controls only, including deliberately unsafe twins.
        for arch in sm_90 sm_90a sm_120 sm_120a; do
            for file in unverified-transfer/{product,no-wait,wrong-bytes}."$arch".ptx \
                        unverified-causal/s{128,384}_kv{1,2}."$arch".ptx; do
                out="$file.out"
                logs+=("$out")
                (
                    grep -Fqx ".target $arch" "$file"
                    echo "Assembling $file (unverified; not for execution)"
                    rc=0
                    ptxas -arch="$arch" --warn-on-spills --warn-on-local-memory-usage \
                        --warning-as-error -v -o /dev/null "$file" >"$file.log" 2>&1 || rc=$?
                    cat "$file.log"
                    if [[ $rc -ne 0 ]]; then
                        exit "$rc"
                    fi
                    grep -Eq '^[[:space:]]*0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$file.log"
                ) >"$out" 2>&1 &
                pids+=($!)
            done
        done
        failed=0
        for i in "${!pids[@]}"; do
            if ! wait "${pids[$i]}"; then
                cat "${logs[$i]}" >&2
                failed=1
            else
                cat "${logs[$i]}"
            fi
        done
        pids=()
        if [[ $failed -ne 0 ]]; then
            exit 1
        fi
        ;;
    *) echo 'usage: portable-rust.sh [--measure|--assemble]' >&2; exit 2 ;;
esac
