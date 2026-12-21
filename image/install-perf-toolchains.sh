#!/usr/bin/env bash
set -euo pipefail

source /opt/veriengine/image/artifacts.env

WORK="/tmp/veriengine-perf-toolchain-build"
mkdir -p "$WORK" /opt/veriengine/bin
trap 'rm -rf "$WORK"' EXIT

fetch() {
    local url="$1"
    local sha="$2"
    local out="$WORK/$3"
    curl -fsSL --retry 3 --retry-delay 2 -o "$out" "$url"
    printf '%s  %s\n' "$sha" "$out" | sha256sum -c - >&2
    echo "$out"
}

echo "=== 1. Install duckdb CLI ==="
duckdb_tar=$(fetch "$DUCKDB_URL" "$DUCKDB_SHA256" "duckdb.tar.gz")
mkdir -p "$WORK/duckdb"
tar -xzf "$duckdb_tar" -C "$WORK/duckdb"
find "$WORK/duckdb" -maxdepth 3 -name duckdb -type f -exec install -m 755 {} /opt/veriengine/bin/duckdb \;

echo "=== 2. Install hyperfine ==="
hyperfine_tar=$(fetch "$HYPERFINE_URL" "$HYPERFINE_SHA256" "hyperfine.tar.gz")
mkdir -p "$WORK/hyperfine"
tar -xzf "$hyperfine_tar" -C "$WORK/hyperfine"
find "$WORK/hyperfine" -maxdepth 3 -name hyperfine -type f -exec install -m 755 {} /opt/veriengine/bin/hyperfine \;

echo "=== 3. Install inferno (${INFERNO_VERSION}) ==="
CARGO_TARGET_DIR="$WORK/inferno-target" \
    cargo install --locked --version "$INFERNO_VERSION" inferno --root /opt/veriengine

echo "=== 4. Install cross-kernel perf wrapper ==="
# Ubuntu's /usr/bin/perf wrapper errors when the host kernel version differs from
# the container's linux-tools-generic package. Prefer an exact match if present,
# otherwise invoke the installed linux-tools perf binary directly.
cat > /opt/veriengine/bin/perf <<'PERFWRAP'
#!/usr/bin/env bash
set -euo pipefail
exact="/usr/lib/linux-tools-$(uname -r)/perf"
if [[ -x "$exact" ]]; then
    exec "$exact" "$@"
fi
fallback="$(ls -1 /usr/lib/linux-tools/*/perf /usr/lib/linux-tools-*/perf 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -n "$fallback" && -x "$fallback" ]]; then
    exec "$fallback" "$@"
fi
exec /usr/bin/perf "$@"
PERFWRAP
chmod 755 /opt/veriengine/bin/perf

echo "=== 5. Ensure nsys is on PATH ==="
if ! command -v nsys >/dev/null 2>&1; then
    nsys_bin="$(find /opt/nvidia/nsight-systems -maxdepth 4 -path '*/target-linux-x64/nsys' -type f 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$nsys_bin" ]]; then
        ln -sfn "$nsys_bin" /opt/veriengine/bin/nsys
    fi
fi

chmod -R a+rX /opt/veriengine
chmod -R a+rwX /opt/veriengine/cargo

echo "=== 6. Smoke check installed perf versions ==="
nsys --version
ncu --version
duckdb --version
sqlite3 --version
gdb --version | sed -n '1p'
cuda-gdb --version | sed -n '1p'
strace -V | sed -n '1p'
hyperfine --version
inferno-collapse-perf --help | sed -n '1p'
perf --version
test -x "$(command -v ib_read_bw)"
jq --version
