#!/usr/bin/env bash
set -euo pipefail

source /opt/makos/image/artifacts.env

WORK="/tmp/makos-verify-toolchain-build"
mkdir -p "$WORK" /opt/makos/{bin,lib,z3,cvc5}
trap 'rm -rf "$WORK"' EXIT

fetch() {
    local url="$1"
    local sha="$2"
    local out="$WORK/$3"
    curl -fsSL --retry 3 --retry-delay 2 -o "$out" "$url"
    printf '%s  %s\n' "$sha" "$out" | sha256sum -c - >&2
    echo "$out"
}

echo "=== 1. Install pinned Verus binaries (${VERUS_RELEASE}) ==="
verus_zip=$(fetch "$VERUS_URL" "$VERUS_SHA256" "verus.zip")
unzip -q "$verus_zip" -d "$WORK/verus-bin"
rm -rf /opt/makos/verus/bin
mv "$WORK/verus-bin/verus-x86-linux" /opt/makos/verus/bin

echo "=== 2. Install pinned Z3 + CVC5 (${CVC5_VERSION}) ==="
z3_zip=$(fetch "$Z3_URL" "$Z3_SHA256" "z3.zip")
unzip -q "$z3_zip" -d "$WORK/z3"
mv "$WORK"/z3/z3-*/* /opt/makos/z3/
ln -sfn /opt/makos/z3/bin/z3 /opt/makos/verus/bin/z3

cvc5_zip=$(fetch "$CVC5_URL" "$CVC5_SHA256" "cvc5.zip")
unzip -q "$cvc5_zip" -d "$WORK/cvc5"
mv "$WORK"/cvc5/cvc5-*/* /opt/makos/cvc5/
ln -sfn /opt/makos/cvc5/bin/cvc5 /opt/makos/verus/bin/cvc5

echo "=== 3. Install verusfmt + build tree-sitter-verus (${TREE_SITTER_VERUS_REV}) ==="
verusfmt_tar=$(fetch "$VERUSFMT_URL" "$VERUSFMT_SHA256" "verusfmt.tar.xz")
tar -xJf "$verusfmt_tar" -C "$WORK"
find "$WORK" -maxdepth 3 -name verusfmt -type f -exec install -m 755 {} /opt/makos/bin/verusfmt \;

ts_tar=$(fetch "$TREE_SITTER_VERUS_URL" "$TREE_SITTER_VERUS_SHA256" "tree-sitter-verus.tar.gz")
mkdir -p "$WORK/ts-verus"
tar -xzf "$ts_tar" --strip-components=1 -C "$WORK/ts-verus"
cc -shared -fPIC -O2 -I "$WORK/ts-verus/src" \
    "$WORK/ts-verus/src/parser.c" "$WORK/ts-verus/src/scanner.c" \
    -o /opt/makos/lib/libtree-sitter-verus.so
echo "$TREE_SITTER_VERUS_REV" > /opt/makos/lib/tree-sitter-verus.rev

echo "=== 4. Install pinned Rust Nightly (${RUST_NIGHTLY_CHANNEL}) with miri & rust-src ==="
rustup toolchain install "$RUST_NIGHTLY_CHANNEL" --profile minimal \
    --component miri --component rust-src --component llvm-tools
rustup default "$RUST_CHANNEL"

echo "=== 5. Install cargo-nextest, cargo-llvm-cov, cargo-mutants, cargo-fuzz ==="
nextest_tar=$(fetch "$CARGO_NEXTEST_URL" "$CARGO_NEXTEST_SHA256" "cargo-nextest.tar.gz")
mkdir -p "$WORK/nextest"
tar -xzf "$nextest_tar" -C "$WORK/nextest"
find "$WORK/nextest" -maxdepth 3 -name cargo-nextest -type f -exec install -m 755 {} /opt/makos/bin/cargo-nextest \;

llvm_cov_tar=$(fetch "$CARGO_LLVM_COV_URL" "$CARGO_LLVM_COV_SHA256" "cargo-llvm-cov.tar.gz")
mkdir -p "$WORK/llvm-cov"
tar -xzf "$llvm_cov_tar" -C "$WORK/llvm-cov"
find "$WORK/llvm-cov" -maxdepth 3 -name cargo-llvm-cov -type f -exec install -m 755 {} /opt/makos/bin/cargo-llvm-cov \;

mutants_tar=$(fetch "$CARGO_MUTANTS_URL" "$CARGO_MUTANTS_SHA256" "cargo-mutants.tar.gz")
mkdir -p "$WORK/mutants"
tar -xzf "$mutants_tar" -C "$WORK/mutants"
find "$WORK/mutants" -maxdepth 3 -name cargo-mutants -type f -exec install -m 755 {} /opt/makos/bin/cargo-mutants \;

fuzz_tar=$(fetch "$CARGO_FUZZ_URL" "$CARGO_FUZZ_SHA256" "cargo-fuzz.tar.gz")
mkdir -p "$WORK/fuzz"
tar -xzf "$fuzz_tar" -C "$WORK/fuzz"
find "$WORK/fuzz" -maxdepth 3 -name cargo-fuzz -type f -exec install -m 755 {} /opt/makos/bin/cargo-fuzz \;

chmod -R a+rX /opt/makos
chmod -R a+rwX /opt/makos/cargo

echo "=== 6. Smoke check installed verify versions ==="
rustc --version
verus --version
cargo-verus --help | head -n 3
z3 --version
cvc5 --version | head -n 2
verusfmt --version
ls -la /opt/vericache/lib/libtree-sitter-verus.so
cargo +"$RUST_NIGHTLY_CHANNEL" --version
cargo +"$RUST_NIGHTLY_CHANNEL" miri --version
cargo nextest --version
cargo llvm-cov --version
cargo mutants --version
cargo fuzz --version
clang --version | head -n 1
jq --version
