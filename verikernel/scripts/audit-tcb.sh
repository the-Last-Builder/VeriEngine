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

# 5. Enforce 4-crate Cargo DAG isolation (TOML + cargo tree --offline --locked)
# 5a. verikernel-dsl: strictly zero dependencies across all edge kinds
if [[ -f "dsl/Cargo.toml" ]]; then
  dsl_leak="$(
    python3 - <<'PY'
import pathlib, tomllib
doc = tomllib.loads(pathlib.Path("dsl/Cargo.toml").read_text())
bad = []
for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
    for dep in doc.get(sec, {}):
        bad.append(f"dsl/Cargo.toml [{sec}]: dependency `{dep}` violates zero-dependency isolation")
for target_cfg, tbl in doc.get("target", {}).items():
    if isinstance(tbl, dict):
        for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
            for dep in tbl.get(sec, {}):
                bad.append(f"dsl/Cargo.toml [target.{target_cfg}.{sec}]: dependency `{dep}` violates zero-dependency isolation")
if bad:
    print("\n".join(bad))
PY
  )"
  if [[ -n "$dsl_leak" ]]; then
    echo "TCB AUDIT FAILED [dsl-isolation-toml]:" >&2
    echo "$dsl_leak" >&2
    fail=1
  fi
  tree_pkgs="$(cargo tree --offline --locked -p verikernel-dsl --edges all --prefix none --format '{p}' | LC_ALL=C sort -u)"
  tree_count="$(printf '%s\n' "$tree_pkgs" | grep -c . || true)"
  if [[ "$tree_count" -ne 1 ]] || [[ "$tree_pkgs" != verikernel-dsl\ * ]]; then
    echo "TCB AUDIT FAILED [dsl-isolation-cargo-tree]: expected sole package verikernel-dsl, got:" >&2
    echo "$tree_pkgs" >&2
    fail=1
  fi
fi

# 5b. verikernel-core: direct normal dependency must be solely `vstd`, zero runtime/IO/makos/serde/rng deps
core_direct="$(cargo tree --offline --locked -p verikernel-core --edges normal --depth 1 --prefix none --format '{p}' | awk '{print $1}' | LC_ALL=C sort -u)"
core_expected="$(printf 'verikernel-core\nvstd\n')"
if [[ "$core_direct" != "$core_expected" ]]; then
  echo "TCB AUDIT FAILED [core-dag-direct]: expected only verikernel-core + vstd, got:" >&2
  echo "$core_direct" >&2
  fail=1
fi
core_bad="$(cargo tree --offline --locked -p verikernel-core --edges normal --prefix none --format '{p}' | awk '{print $1}' | grep -E '^(makos-|vericache|serde|toml|rand|getrandom|cuda|cudarc|libc|verikernel-dsl|verikernel-cli)$' || true)"
if [[ -n "$core_bad" ]]; then
  echo "TCB AUDIT FAILED [core-dag-forbidden]: forbidden transitive dependencies in verikernel-core:" >&2
  echo "$core_bad" >&2
  fail=1
fi

# 5c. verikernel: pure-CPU verifier library must stay decoupled from dsl, makos, vericache, toml, cuda, and unseeded rng
verifier_bad="$(cargo tree --offline --locked -p verikernel --edges normal --prefix none --format '{p}' | awk '{print $1}' | grep -E '^(verikernel-dsl|verikernel-cli|makos-|vericache|toml|cuda|cudarc|rand|getrandom)$' || true)"
if [[ -n "$verifier_bad" ]]; then
  echo "TCB AUDIT FAILED [verifier-dag-forbidden]: forbidden normal dependencies in verikernel:" >&2
  echo "$verifier_bad" >&2
  fail=1
fi

# 5d. verikernel-cli: sole makos-step/makos-opt adapter; must never depend on dsl, cuda/runtime/pool/serve, vericache, or unseeded rng
if [[ -f "cli/Cargo.toml" ]]; then
  cli_bad="$(cargo tree --offline --locked -p verikernel-cli --edges normal --prefix none --format '{p}' | awk '{print $1}' | grep -E '^(verikernel-dsl|makos-cuda|makos-runtime|makos-pool|makos-serve|vericache|cuda|cudarc|rand|getrandom)$' || true)"
  if [[ -n "$cli_bad" ]]; then
    echo "TCB AUDIT FAILED [cli-dag-forbidden]: forbidden normal dependencies in verikernel-cli:" >&2
    echo "$cli_bad" >&2
    fail=1
  fi
fi

# 6. Run tree-sitter-verus ast-grep security scans across verikernel-core (Zero TCB, zero exclusions)
for rule in no-assume-admit-truncate no-external-escape no-external-body no-unsafe no-unverified-code no-panicking-stubs no-allow-disallowed-lint; do
  ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/${rule}.yml" core/src
done

# 7. Enforce zero `unsafe`, AST no-allow-disallowed-lint, and mandatory root lints across ALL 4 crates and recursive test/example/bench targets
for dir in core verifier dsl cli; do
  if [[ -d "${dir}/src" ]]; then
    if [[ "$dir" != "core" ]]; then
      ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/no-unsafe.yml" "${dir}/src"
      ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/no-allow-disallowed-lint.yml" "${dir}/src"
    fi
    for root_rs in "${dir}/src/lib.rs" "${dir}/src/main.rs" "${dir}"/src/bin/*.rs; do
      [[ -f "$root_rs" ]] || continue
      if ! grep -q '^#!\[forbid(unsafe_code)\]' "$root_rs"; then
        echo "TCB AUDIT FAILED [missing-forbid-unsafe]: $root_rs missing #![forbid(unsafe_code)]" >&2
        fail=1
      fi
      if ! grep -q '^#!\[deny(clippy::disallowed_types, clippy::disallowed_methods)\]' "$root_rs"; then
        echo "TCB AUDIT FAILED [missing-disallowed-deny]: $root_rs missing #![deny(clippy::disallowed_types, clippy::disallowed_methods)]" >&2
        fail=1
      fi
    done
  fi
  for sub in tests examples benches; do
    if [[ -d "${dir}/${sub}" ]]; then
      ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/no-unsafe.yml" "${dir}/${sub}"
      ast-grep scan --custom-languages allow -c sgconfig.yml -r "rules/no-allow-disallowed-lint.yml" "${dir}/${sub}"
      while IFS= read -r tf; do
        [[ -f "$tf" ]] || continue
        if ! grep -q '^#!\[forbid(unsafe_code)\]' "$tf"; then
          echo "TCB AUDIT FAILED [missing-forbid-unsafe]: $tf missing #![forbid(unsafe_code)]" >&2
          fail=1
        fi
        if ! grep -q '^#!\[deny(clippy::disallowed_types, clippy::disallowed_methods)\]' "$tf"; then
          echo "TCB AUDIT FAILED [missing-disallowed-deny]: $tf missing #![deny(clippy::disallowed_types, clippy::disallowed_methods)]" >&2
          fail=1
        fi
      done < <(find "${dir}/${sub}" -type f -name '*.rs' | LC_ALL=C sort)
    fi
  done
done

# 8. Enforce strict kernel-neutral & model-neutral hygiene across all verikernel sources, corpus, docs, and scripts
neutral_hits="$(
  grep -rnEi \
    --exclude-dir=target \
    --exclude-dir=.git \
    --exclude='audit-tcb.sh' \
    '\b(inkling[0-9_]*|frankengine|qwen[0-9_]*|llama[0-9_]*|deepseek[0-9_]*|mistral[0-9_]*|gemma[0-9_]*)\b|\bharvest_[a-z0-9_]+' \
    core verifier dsl cli corpus docs scripts 2>/dev/null || true
)"
if [[ -n "$neutral_hits" ]]; then
  echo "TCB AUDIT FAILED [kernel-neutral]: concrete model or benchmark kernel identifiers found under verikernel/:" >&2
  echo "$neutral_hits" >&2
  fail=1
fi

# 9. Verify verikernel-dsl PUBLIC_API.rs byte-for-byte & structural invariants
if ! python3 "$ROOT/scripts/gen_dsl_api.py" check "$ROOT/.."; then
  echo "TCB AUDIT FAILED [dsl-public-api]: verikernel/dsl/PUBLIC_API.rs check failed" >&2
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

echo "TCB audit OK: 4-crate DAG isolated, kernel-neutral clean, verikernel-core Zero-TCB (0 ffi.rs, 0 external_body, 0 unsafe, 0 build.rs, zero-dep pure-std dsl isolation, PUBLIC_API.rs verified)"
