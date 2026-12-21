#!/usr/bin/env bash
set -euo pipefail

source /opt/veriengine/image/artifacts.env

WORK="/tmp/veriengine-dev-toolchain-build"
mkdir -p "$WORK" /opt/veriengine/{bin,lib,verus,rustup,cargo}
ln -sfn /opt/veriengine /opt/vericache
trap 'rm -rf "$WORK"' EXIT

fetch() {
    local url="$1"
    local sha="$2"
    local out="$WORK/$3"
    curl -fsSL --retry 3 --retry-delay 2 -o "$out" "$url"
    printf '%s  %s\n' "$sha" "$out" | sha256sum -c - >&2
    echo "$out"
}

echo "=== 1. Install pinned Rust ${RUST_CHANNEL} ==="
rustup_init=$(fetch "$RUSTUP_URL" "$RUSTUP_SHA256" "rustup-init")
chmod +x "$rustup_init"
"$rustup_init" -y --no-modify-path --profile minimal \
    --default-toolchain "$RUST_CHANNEL" \
    --component rustfmt --component clippy --component rustc-dev --component llvm-tools
/opt/veriengine/cargo/bin/rustup component add rust-analyzer || true

echo "=== 2. Install pinned Verus source (${VERUS_RELEASE}) for erased vstd/macro compilation ==="
verus_src=$(fetch "$VERUS_SOURCE_URL" "$VERUS_SOURCE_SHA256" "verus-src.tar.gz")
tar --no-same-owner --no-same-permissions -xzf "$verus_src" --strip-components=1 -C /opt/veriengine/verus
echo "$VERUS_REVISION" > /opt/veriengine/verus/.revision

echo "=== 3. Install ast-grep, just, ripgrep ==="
ast_grep_zip=$(fetch "$AST_GREP_URL" "$AST_GREP_SHA256" "ast-grep.zip")
mkdir -p "$WORK/ast-grep"
unzip -q "$ast_grep_zip" -d "$WORK/ast-grep"
install -m 755 "$WORK/ast-grep/ast-grep" /opt/veriengine/bin/ast-grep
install -m 755 "$WORK/ast-grep/sg" /opt/veriengine/bin/sg

just_tar=$(fetch "$JUST_URL" "$JUST_SHA256" "just.tar.gz")
mkdir -p "$WORK/just"
tar -xzf "$just_tar" -C "$WORK/just"
install -m 755 "$WORK/just/just" /opt/veriengine/bin/just

rg_tar=$(fetch "$RG_URL" "$RG_SHA256" "rg.tar.gz")
mkdir -p "$WORK/rg"
tar -xzf "$rg_tar" -C "$WORK/rg"
find "$WORK/rg" -maxdepth 3 -name rg -type f -exec install -m 755 {} /opt/veriengine/bin/rg \;

chmod -R a+rX /opt/veriengine
chmod -R a+rwX /opt/veriengine/cargo

echo "=== 4. Smoke check installed dev versions ==="
rustc --version
cargo --version
ast-grep --version
just --version
rg --version
ls -la /opt/vericache/verus/source/vstd
