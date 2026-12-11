#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0

# 1. Zero FFI Rust files anywhere under verikernel/
actual_ffi="$(find . \( -path './target' -o -path './.git' \) -prune -o -type f -name '*ffi*.rs' -print | LC_ALL=C sort)"
if [[ -n "$actual_ffi" ]]; then
  echo "TCB AUDIT FAILED [ffi-rust-files]: expected 0 FFI files, found:" >&2
  echo "$actual_ffi" >&2
  fail=1
fi

# 2. Zero native C/C++/CUDA/assembly files inside Rust crate trees (only scripts/ or corpus/ may hold external benchmark harnesses)
actual_native="$(
  find core verifier dsl cli 2>/dev/null \
    -type f \( -name '*.c' -o -name '*.h' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cu' -o -name '*.s' -o -name '*.S' \) \
    | LC_ALL=C sort || true
)"
if [[ -n "$actual_native" ]]; then
  echo "TCB AUDIT FAILED [native-files-in-crates]: expected 0 native files inside crates, found:" >&2
  echo "$actual_native" >&2
  fail=1
fi

# 3. Zero build.rs files across verikernel/
actual_build="$(find . \( -path './target' -o -path './.git' \) -prune -o -type f -name 'build.rs' -print | LC_ALL=C sort)"
if [[ -n "$actual_build" ]]; then
  echo "TCB AUDIT FAILED [build-scripts]: expected 0 build.rs files, found:" >&2
  echo "$actual_build" >&2
  fail=1
fi

# 4. Zero custom Cargo build keys across verikernel/
actual_custom_build="$(
  python3 - <<'PY'
import pathlib, re
bad = []
for toml in sorted(pathlib.Path(".").glob("**/Cargo.toml")):
    if any(p in ("target", ".git") for p in toml.parts):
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

# 5. Enforce zero dependency from verikernel-dsl on verikernel-core, verikernel, or makos-* (when dsl crate exists)
if [[ -f "dsl/Cargo.toml" ]]; then
  dsl_leak="$(
    python3 - <<'PY'
import pathlib, tomllib
doc = tomllib.loads(pathlib.Path("dsl/Cargo.toml").read_text())
bad = []
for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
    for dep in doc.get(sec, {}):
        if dep in ("verikernel-core", "verikernel") or dep.startswith("makos"):
            bad.append(f"dsl/Cargo.toml [{sec}]: forbidden dependency `{dep}`")
if bad:
    print("\n".join(bad))
PY
  )"
  if [[ -n "$dsl_leak" ]]; then
    echo "TCB AUDIT FAILED [dsl-isolation]:" >&2
    echo "$dsl_leak" >&2
    fail=1
  fi
fi

# 6. Run tree-sitter-verus ast-grep security scans across verikernel-core (Zero TCB, zero exclusions)
for rule in no-assume-admit-truncate no-external-escape no-external-body no-unsafe no-unverified-code no-panicking-stubs; do
  ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/${rule}.yml" core/src
done

# 7. Enforce zero `unsafe`, mandatory root lints, and no-allow-disallowed-lint across all crates & tests
for dir in verifier dsl cli; do
  if [[ -d "${dir}/src" ]]; then
    ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/no-unsafe.yml" "${dir}/src"
    root_rs="${dir}/src/lib.rs"
    if [[ ! -f "$root_rs" && -f "${dir}/src/main.rs" ]]; then
      root_rs="${dir}/src/main.rs"
    fi
    if [[ -f "$root_rs" ]]; then
      if ! grep -q '^#!\[forbid(unsafe_code)\]' "$root_rs"; then
        echo "TCB AUDIT FAILED [missing-forbid-unsafe]: $root_rs missing #![forbid(unsafe_code)]" >&2
        fail=1
      fi
      if ! grep -q '^#!\[deny(clippy::disallowed_types, clippy::disallowed_methods)\]' "$root_rs"; then
        echo "TCB AUDIT FAILED [missing-disallowed-deny]: $root_rs missing #![deny(clippy::disallowed_types, clippy::disallowed_methods)]" >&2
        fail=1
      fi
    fi
    if grep -rnE '(allow|expect)\([^)]*clippy::disallowed_' "${dir}/src"; then
      echo "TCB AUDIT FAILED [allow-disallowed-lint]: found suppression in ${dir}/src" >&2
      fail=1
    fi
  fi
  if [[ -d "${dir}/tests" ]]; then
    ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/no-unsafe.yml" "${dir}/tests"
    for tf in "${dir}"/tests/*.rs; do
      [[ -f "$tf" ]] || continue
      if ! grep -q '^#!\[forbid(unsafe_code)\]' "$tf"; then
        echo "TCB AUDIT FAILED [missing-forbid-unsafe]: $tf missing #![forbid(unsafe_code)]" >&2
        fail=1
      fi
      if ! grep -q '^#!\[deny(clippy::disallowed_types, clippy::disallowed_methods)\]' "$tf"; then
        echo "TCB AUDIT FAILED [missing-disallowed-deny]: $tf missing #![deny(clippy::disallowed_types, clippy::disallowed_methods)]" >&2
        fail=1
      fi
      if grep -nE '(allow|expect)\([^)]*clippy::disallowed_' "$tf"; then
        echo "TCB AUDIT FAILED [allow-disallowed-lint]: found suppression in $tf" >&2
        fail=1
      fi
    done
  fi
done

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

echo "TCB audit OK: verikernel-core Zero-TCB (0 ffi.rs, 0 external_body, 0 unsafe, 0 build.rs, strict dsl isolation)"
