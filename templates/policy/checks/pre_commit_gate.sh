#!/usr/bin/env bash
set -euo pipefail

cargo clippy -p veriengine-policy-template --all-targets --no-deps -- \
    -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods
cargo test -p veriengine-policy-template
