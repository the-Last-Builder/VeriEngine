#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
verified_crates=(
  tokens
  kernel
  drivers
)

check_exact_list() {
  local label="$1"
  local actual="$2"
  local expected="$3"
  if [[ "$actual" != "$expected" ]]; then
    echo "TCB AUDIT FAILED [$label]:" >&2
    diff -u <(printf '%s\n' "$expected") <(printf '%s\n' "$actual") >&2 || true
    fail=1
  fi
}

# 1. Exact FFI Rust file inventory across all VeriCache crates
actual_ffi="$(
  find "${verified_crates[@]}" api \
    -type f -name '*ffi*.rs' | LC_ALL=C sort
)"
expected_ffi="$(cat <<'EOF' | LC_ALL=C sort
drivers/src/sys/bootstrap_ffi.rs
drivers/src/sys/cuda_ffi.rs
drivers/src/sys/host_ffi.rs
drivers/src/sys/nvme_ffi.rs
drivers/src/sys/rdma_ffi.rs
EOF
)"
check_exact_list "ffi-rust-files" "$actual_ffi" "$expected_ffi"

# 2. Zero native C/C++/header/assembly files across VeriCache crates
actual_native="$(
  find "${verified_crates[@]}" api \
    -type f \( -name '*.c' -o -name '*.h' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cu' -o -name '*.s' -o -name '*.S' \) \
    | LC_ALL=C sort
)"
check_exact_list "native-c-files" "$actual_native" ""

# 3. Zero build.rs scripts across VeriCache crates
actual_build="$(
  find "${verified_crates[@]}" api \
    -type f -name 'build.rs' | LC_ALL=C sort
)"
check_exact_list "build-scripts" "$actual_build" ""

# 4. No Cargo.toml may configure a custom `build = ...` script
actual_custom_build="$(
  python3 - <<'PY'
import pathlib, re
bad = []
for toml in sorted(pathlib.Path(".").glob("**/Cargo.toml")):
    if any(p in ("target", ".git", ".clice") for p in toml.parts):
        continue
    for i, line in enumerate(toml.read_text().splitlines(), 1):
        stripped = line.split("#", 1)[0].strip()
        if re.match(r"^build\s*=", stripped):
            bad.append(f"{toml}:{i}: custom build key not allowed: {stripped}")
if bad:
    print("\n".join(bad))
PY
)"
if [[ -n "$actual_custom_build" ]]; then
  echo "TCB AUDIT FAILED [cargo-custom-build]:" >&2
  echo "$actual_custom_build" >&2
  fail=1
fi

# 5. Zero `--rlimit` overrides in vericache/Justfile
if grep -nE -- "--rlimit\b" Justfile >/dev/null 2>&1; then
  echo "TCB AUDIT FAILED [justfile-rlimit]: --rlimit is forbidden in vericache/Justfile" >&2
  grep -nE -- "--rlimit\b" Justfile >&2 || true
  fail=1
fi

# 6. Mandatory `#![forbid(unsafe_code)]` on tokens, kernel, and api entry files
for entry in tokens/src/lib.rs kernel/src/lib.rs api/src/lib.rs; do
  if ! grep -q '^#!\[forbid(unsafe_code)\]' "$entry"; then
    echo "TCB AUDIT FAILED [forbid-unsafe]: missing #![forbid(unsafe_code)] in $entry" >&2
    fail=1
  fi
done

# 7. Require the exact AST scans, including the only allowed FFI exclusion glob.
actual_just_scans="$(
  python3 - "${verified_crates[@]}" <<'PY'
import difflib
import pathlib
import re
import sys

scan = "ast-grep scan --custom-languages allow -c ../sgconfig.yml -r ../rules/"
security_rules = (
    "no-assume-admit-truncate",
    "no-external-escape",
    "no-external-body",
    "no-unsafe",
    "no-unverified-code",
    "no-panicking-stubs",
)
exclude_ffi = {"no-external-body", "no-unsafe", "no-unverified-code"}
ffi_globs = {
    "drivers": "'!src/sys/*_ffi.rs'",
}
extra_rules = {
    "tokens": ["no-hardware-import-in-core.yml src", "no-link-attr.yml src", "no-spin-loop.yml src"],
    "kernel": ["no-hardware-import-in-core.yml src", "no-link-attr.yml src", "no-spin-loop.yml src"],
    "drivers": ["no-link-attr.yml src", "no-spin-loop.yml src"],
}

for crate in sys.argv[1:]:
    justfile = pathlib.Path(crate, "Justfile")
    actual = []
    for line in justfile.read_text().splitlines():
        line = line.strip()
        if not line.startswith("#") and re.search(r"\bast-grep\s+scan\b|--globs\b", line):
            actual.append(line)

    expected = []
    for rule in security_rules:
        glob = f" --globs {ffi_globs[crate]}" if crate in ffi_globs and rule in exclude_ffi else ""
        expected.append(f"{scan}{rule}.yml{glob} src")
    expected.extend(scan + rule for rule in extra_rules.get(crate, ()))
    if actual != expected:
        print("\n".join(difflib.unified_diff(expected, actual, "required scans", str(justfile), lineterm="")))
PY
)"
if [[ -n "$actual_just_scans" ]]; then
  echo "TCB AUDIT FAILED [justfile-scans]:" >&2
  echo "$actual_just_scans" >&2
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

echo "TCB whitelist OK: 5 ffi.rs, 0 C shims, 0 build.rs, 0 --rlimit"
