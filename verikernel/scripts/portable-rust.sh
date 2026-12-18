#!/usr/bin/env bash
# Build a downstream crate, not a workspace example or a verifier invocation.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir src
cat >Cargo.toml <<TOML
[package]
name = "ptx-consumer"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
verimath = { path = "$root/verimath/api" }
verikernel = { path = "$root/verikernel/dsl" }
verimath-model = { path = "$root/verimath/model" }
verimath-check = { path = "$root/verimath/check" }
verikernel-model = { path = "$root/verikernel/model" }
verikernel-format = { path = "$root/verikernel/format" }
verikernel-check = { path = "$root/verikernel/check" }
TOML
cp "$root"/verikernel/scripts/consumer/{main,warpgroup}.rs src/

# Cargo must add the external root and prune unrelated workspace packages.
# Seed resolution with the reviewed graph, then build from the private lock.
cp "$root/Cargo.lock" .
cargo metadata --offline --format-version=1 >/dev/null
case ${1-} in
    '') cargo run --offline --locked --target-dir "$tmp/target" ;;
    --measure) cargo run --release --offline --locked --target-dir "$tmp/target" -- --measure ;;
    *) echo 'usage: portable-rust.sh [--measure]' >&2; exit 2 ;;
esac
