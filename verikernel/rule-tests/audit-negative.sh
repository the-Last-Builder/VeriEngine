#!/usr/bin/env bash
# Run only after a clean audit. Mutate private copies, never workspace inputs.
# Unlike the individual ast-grep rule tests, these controls exercise the
# audit's choice of files, commands and rules together. The linked workspace
# directories supply context for Cargo and the shared rule; do not edit them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset CARGO_TARGET_DIR

root_tmp=$(mktemp -d)
pids=()
cleanup() {
  for pid in "${pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  rm -rf "$root_tmp"
}
trap cleanup EXIT

base="$root_tmp/base"
mkdir -p "$base/tools" "$base/verikernel"
cp -R Cargo.toml Cargo.lock Justfile just "$base/"
ln -s "$PWD"/{vericache,veriengine,templates} "$base/"
cp -R tools/ptx-sim "$base/tools/"
cp -R verimath "$base/"
cp -R verikernel/{Justfile,model,format,check,dsl,cli,scripts,rules,sgconfig.yml} "$base/verikernel/"

# Require both failure and the expected diagnostic. For example, a Cargo error
# in the temporary workspace is not evidence that the scanner rejected an
# impl. Run the script directly rather than the recipe that calls this test.
reject() {
  if ./scripts/audit-tcb.sh >"$tmp/log" 2>&1 || ! grep -Fq "$1" "$tmp/log"; then
    cat "$tmp/log" >&2
    echo "Expected TCB rejection: $1" >&2
    exit 1
  fi
}

# Test the command, its execution environment and its callers independently.
# A leading minus leaves the displayed verifier command looking right while
# allowing Just to continue after failure. A redirected root route could
# skip even a perfectly intact local recipe.
reject_recipe() {
  local file=${2:-Justfile}
  cp "$file" "$tmp/original"
  sed -i "$1" "$file"
  reject 'mandatory VeriKernel gate recipes changed'
  mv "$tmp/original" "$file"
}

# Check the direction at each boundary before a changed lock can mask the reason.
reject_edge() {
  local manifest=$1/Cargo.toml dep=$2 kind=${3:-dependencies}
  cp "$manifest" "$tmp/original"
  printf '\n[%s.%s]\nworkspace = true\n' "$kind" "$dep" >>"$manifest"
  reject "forbidden local edge to $dep"
  mv "$tmp/original" "$manifest"
}

# An inherent eq in a private suite wins over the derived PartialEq only
# during verification, without any production reference to the suite.
# Comparing x to false gives !x via PartialEq, but the injected method tests
# inequality and returns x. Vary the impl's location, not the call site.
reject_private_suite_impls() {
  local pkg path file
  for pkg in verimath verikernel; do
    path="../$pkg/check/src"
    cp "$path/lib.rs" "$tmp/$pkg.rs"
    cat >>"$path/lib.rs" <<'RS'
verus! {
    #[derive(PartialEq, Eq)]
    pub struct Bit { pub b: bool }

    pub fn checked(x: bool) -> (r: bool) ensures r == x, {
        let a = Bit { b: x };
        let b = Bit { b: false };
        a.eq(&b)
    }
}
RS
  done
  for file in "$@"; do
    cp "$file" "$tmp/original"
    cat >>"$file" <<'RS'
verus! {
    impl crate::Bit {
        pub(crate) fn eq(&self, other: &Self) -> (r: bool)
            ensures r == (self.b != other.b),
        { self.b != other.b }
    }
}
RS
    reject 'private-proof-suites'
    mv "$tmp/original" "$file"
  done
  mv "$tmp/verimath.rs" ../verimath/check/src/lib.rs
  mv "$tmp/verikernel.rs" check/src/lib.rs
}

# A displaced declaration is not linked, even if the name and count still match.
reject_displaced_suite() {
  local dir=$1 suite=$2
  cp "$dir/lib.rs" "$tmp/original"
  sed -i '/^#\[cfg(verus_only)\]$/{N; /mod '"$suite"';/d;}' "$dir/lib.rs"
  printf '#[cfg(verus_only)]\nmod %s;\n' "$suite" >"$dir/.hidden.rs"
  reject 'expected only the two private proof suites'
  rm "$dir/.hidden.rs"
  mv "$tmp/original" "$dir/lib.rs"
}

shard_1() {
  reject_recipe '/^    proof=/c\    proof=../target'
  reject_recipe '/^    set -euo pipefail$/s/-euo/-uo/'
  reject_recipe '/^    cargo verus verify /s/ --target-dir "$proof"//'
  reject_recipe '/-p verikernel-check /s/ --no-cheating$//'
  for pkg in verimath-model verimath-check verikernel-model verikernel-format verikernel-check; do
    reject_recipe "/^    cargo verus verify .* -p $pkg /d"
  done
  reject_recipe '/^    cargo verus verify /s/$/ --verify-module example/'
  reject_recipe '/^    cargo verus verify /s/$/ --rlimit 20/'
  reject_recipe '/^    cargo verus verify /s/$/ --solver alternate/'
  reject_recipe 's/^    cargo verus verify /    -cargo verus verify /'
  reject_recipe '1i export VERUS_ARGS := "--verify-module example"'
  reject_recipe '1i set shell := ["true"]'
  reject_recipe 's/^check: fmt-check cargo-check audit /check: fmt-check cargo-check /'
  reject_recipe 's|^    ./scripts/audit-tcb.sh$|    true|'
  for route in audit check; do
    reject_recipe "s|verikernel/Justfile $route\$|verikernel/Justfile fmt|" "../just/$route.just"
  done

  # A file outside either model's src tree must not evade inventory.
  mkdir -p ../verimath/.hidden
  printf 'fn hidden() {}\n' >../verimath/.hidden/extra.rs
  reject 'incomplete Rust AST coverage'
  rm ../verimath/.hidden/extra.rs
  printf '[package]\nname = "verimath-extra"\n' >../verimath/.hidden/Cargo.toml
  reject 'unexpected or missing manifests'
  rm ../verimath/.hidden/Cargo.toml

  # The two extra manifests need not be workspace members. In contrast, the
  # extra src/bin file below changes Cargo's targets without adding a manifest.
  # Neither a workspace member count nor a disk manifest count catches both.
  mkdir -p .sixth/src
  touch .sixth/src/lib.rs
  printf '[package]\nname = "verikernel-sixth"\nversion = "0.1.0"\n' >.sixth/Cargo.toml
  reject 'unexpected or missing manifests'
  rm .sixth/Cargo.toml .sixth/src/lib.rs

  mkdir ../tools/ptx-sim/extra
  echo '[workspace]' >../tools/ptx-sim/extra/Cargo.toml
  reject 'unexpected or missing manifests'
  rm ../tools/ptx-sim/extra/Cargo.toml

  # A lockfile can keep satisfying a loose manifest. Mutate each layer in
  # isolation and require the audit's diagnostic, not a failed offline fetch.
  cp ../Cargo.toml "$tmp/original"
  for crate in vstd verus_state_machines_macros; do
    sed "/^$crate = /s/\"=/\"/" "$tmp/original" >../Cargo.toml
    reject "expected exact crates.io pin for $crate"
  done
  sed 's|^vstd = .*|vstd = { path = "/opt/veriengine/verus/source/vstd" }|' "$tmp/original" >../Cargo.toml
  reject 'expected exact crates.io pin for vstd'
  sed '/^vstd = /a other = { package = "vstd", version = "=0.0.0-2026-11-01-0251" }' "$tmp/original" >../Cargo.toml
  reject 'unexpected Verus support dependency or alias: other'
  for table in patch.crates-io replace; do
    cp "$tmp/original" ../Cargo.toml
    key=vstd
    if [[ $table == replace ]]; then key=vstd:0.0.0-2026-11-01-0251; fi
    printf '\n[%s]\n"%s" = { path = "/opt/veriengine/verus/source/vstd" }\n' "$table" "$key" >>../Cargo.toml
    reject 'Cargo source overrides are not audited'
  done
  mv "$tmp/original" ../Cargo.toml
  mkdir ../.cargo
  echo 'paths = ["verimath/model"]' >../.cargo/config.toml
  reject 'Cargo source overrides are not audited'
  rm ../.cargo/config.toml
  rmdir ../.cargo
}

shard_2() {
  cp ../Cargo.lock "$tmp/original"
  sed '/^name = "verus_syn"$/,+3s|^source = .*|source = "registry+https://example.invalid/index"|' "$tmp/original" >../Cargo.lock
  reject 'expected crates.io source for verus_syn'
  sed '/^name = "verus_builtin_macros"$/,+1s/^version = .*/version = "0.1.0"/' "$tmp/original" >../Cargo.lock
  reject 'unexpected locked version for verus_builtin_macros'
  sed '/^name = "verus_prettyplease"$/,+3s/^checksum = .*/checksum = "bad"/' "$tmp/original" >../Cargo.lock
  reject 'unexpected locked checksum for verus_prettyplease'
  cp "$tmp/original" ../Cargo.lock
  printf '\n[[package]]\nname = "verus_builtin"\nversion = "0.1.0"\n' >>../Cargo.lock
  reject 'expected one locked package for verus_builtin'
  mv "$tmp/original" ../Cargo.lock

  cp ../verimath/model/Cargo.toml "$tmp/original"
  sed 's/^vstd.workspace = true/other = { package = "vstd", version = "=0.0.0-2026-11-01-0251" }/' "$tmp/original" >../verimath/model/Cargo.toml
  reject 'forbidden Verus support dependency or features'
  sed 's/^vstd.workspace = true/vstd = { workspace = true, features = ["allow_panic"] }/' "$tmp/original" >../verimath/model/Cargo.toml
  reject 'forbidden Verus support dependency or features'
  sed 's/^vstd.workspace = true/vstd = "0.0.0-2026-11-01-0251"/' "$tmp/original" >../verimath/model/Cargo.toml
  reject 'forbidden Verus support dependency or features'
  cp "$tmp/original" ../verimath/model/Cargo.toml
  printf '\n[features]\nhidden = ["vstd/allow_panic"]\n' >>../verimath/model/Cargo.toml
  reject 'unexpected resolved features for vstd'
  mv "$tmp/original" ../verimath/model/Cargo.toml

  reject_edge ../verimath/model verikernel
  reject_edge ../verimath/check verikernel-model
  reject_edge ../verimath/check verimath
  reject_edge ../verimath/model verimath-macros
  reject_edge dsl verikernel-check
  reject_edge dsl verikernel-cli dev-dependencies
  reject_edge check verikernel
  reject_edge ../verimath/api verikernel
  reject_edge ../verimath/api verimath-check
}

shard_3() {
  reject_edge ../verimath/api verikernel-model dev-dependencies
  reject_edge ../verimath/macros verikernel-format
  reject_edge check verimath dev-dependencies
  reject_edge model verimath-check
  reject_edge format verimath-check
  reject_edge check verikernel-cli
  reject_edge ../tools/ptx-sim verikernel-check
  reject_edge ../verimath/model verikernel-model dev-dependencies
  reject_edge format verimath-check dev-dependencies
  reject_edge check verikernel-cli dev-dependencies

  mv dsl/clippy.toml "$tmp/original"
  reject 'missing or ambiguous author lint policy'
  mv "$tmp/original" dsl/clippy.toml
  mv ../verimath/api/clippy.toml "$tmp/original"
  reject 'missing or ambiguous author lint policy'
  mv "$tmp/original" ../verimath/api/clippy.toml
  cp ../verimath/macros/clippy.toml "$tmp/original"
  sed -i '/::Instant::now/d' ../verimath/macros/clippy.toml
  reject 'incomplete author lint policy for disallowed-methods'
  mv "$tmp/original" ../verimath/macros/clippy.toml

  cp ../verimath/macros/Cargo.toml "$tmp/original"
  sed -i 's/^proc-macro = true/proc-macro = false/' ../verimath/macros/Cargo.toml
  reject 'custom target'
  sed 's/"printing"/"printing", "visit"/' "$tmp/original" >../verimath/macros/Cargo.toml
  reject 'forbidden dependency or features'
  mv "$tmp/original" ../verimath/macros/Cargo.toml
}

shard_4() {
  cp check/Cargo.toml "$tmp/original"
  sed -i 's/verify = true/verify = false/' check/Cargo.toml
  reject 'expected metadata'
  cp "$tmp/original" check/Cargo.toml
  printf '\n[features]\nhidden = []\n' >>check/Cargo.toml
  reject 'unexpected features'
  mv "$tmp/original" check/Cargo.toml

  cp cli/Cargo.toml "$tmp/original"
  printf '\n[dev-dependencies.verikernel-sim]\npath = "../../tools/ptx-sim"\n' >>cli/Cargo.toml
  reject 'verikernel-sim must have no dependents'
  sed 's/^sha2.workspace = true/hash = { package = "sha2", version = "0.10" }/' "$tmp/original" >cli/Cargo.toml
  reject 'forbidden dependency or features'
  mv "$tmp/original" cli/Cargo.toml

  mkdir -p check/src/bin
  echo 'fn main() {}' >check/src/bin/extra.rs
  reject 'unexpected Cargo target'
  rm check/src/bin/extra.rs

  # The exact required text still appears, but an inner attribute in a nested
  # module does not cover its enclosing integration-test crate.
  mv cli/tests/package.rs "$tmp/original"
  echo 'mod nested { #![forbid(unsafe_code)] }' >cli/tests/package.rs
  reject 'missing #![forbid(unsafe_code)]'
  mv "$tmp/original" cli/tests/package.rs

  touch target/focus/hidden.c
  reject 'unexpected link, config, FFI, native source or build script'
  rm target/focus/hidden.c
  mkdir -p check/target/focus
  touch check/target/focus/libfixture.so
  reject 'unexpected link, config, FFI, native source or build script'
  rm check/target/focus/libfixture.so
  echo 'fn hidden() {}' >target/focus/.hidden.rs
  reject 'incomplete Rust AST coverage'
  rm target/focus/.hidden.rs

  # The independent specification is both a test module and a downstream crate.
  reference=../verimath/api/tests/attention/mod.rs
  cp "$reference" "$tmp/original"
  for attr in '#![forbid(unsafe_code)]' '#![deny(clippy::disallowed_types, clippy::disallowed_methods)]'; do
    grep -Fvx "$attr" "$tmp/original" >"$reference"
    reject "tests/attention/mod.rs: missing $attr"
  done
  mv "$tmp/original" "$reference"

  # The downstream sources are audited; their directory is not a wildcard.
  echo 'fn hidden() {}' >scripts/consumer/.hidden.rs
  reject 'incomplete Rust AST coverage'
  rm scripts/consumer/.hidden.rs
  cp scripts/consumer/warpgroup.rs "$tmp/original"
  echo '#[cfg(any())] unsafe fn hidden() {}' >>scripts/consumer/warpgroup.rs
  reject 'no-unsafe'
  mv "$tmp/original" scripts/consumer/warpgroup.rs
}

shard_5() {
  # Even disconnected, hidden and cfg-disabled files must be scanned, and both
  # declarative models must reject proof functions as well as executable code.
  echo '#[cfg(test)] mod inject { fn run() {} }' >../verimath/model/src/.hidden.rs
  reject 'spec-purity'
  echo 'verus! { #[cfg(verus_only)] pub exec fn hidden() {} }' >../verimath/model/src/.hidden.rs
  reject 'spec-purity'
  echo 'verus! { pub proof fn lemma_injected() {} }' >../verimath/model/src/.hidden.rs
  reject 'spec-purity'
  rm ../verimath/model/src/.hidden.rs
  echo 'verus! { pub fn hidden() {} }' >model/src/.hidden.rs
  reject 'spec-purity'
  echo 'verus! { pub proof fn lemma_injected() {} }' >model/src/.hidden.rs
  reject 'spec-purity'
  rm model/src/.hidden.rs
  for dir in ../verimath/check format check; do
    echo 'verus! { pub fn exposed(x: u32) requires x > 0, {} }' >"$dir/src/.hidden.rs"
    reject 'no-unverified-code'
    rm "$dir/src/.hidden.rs"
  done
  # Peer exchange stays unicast: no multicast instruction even in a comment or test.
  for file in model/src/encoding.rs format/src/emit.rs dsl/src/instructions.rs cli/tests/package.rs; do
    cp "$file" "$tmp/original"
    echo '// multimem.ld_reduce.global.add.f32' >>"$file"
    reject 'multicast or in-switch reduction instruction'
    mv "$tmp/original" "$file"
  done
}

shard_6() {
  # Even a single conditional binding can change the compiled return value.
  # In the verifier's view the second binding shadows the first, so the result
  # equals x. Ordinary Rust sees only the negation. These controls require a
  # source-level rejection, not compilation or execution of the examples.
  cat >check/src/.hidden.rs <<'RS'
use vstd::prelude::*;
verus! {
    pub fn checked(x: bool) -> (r: bool) ensures r == x, {
        let result = !x;
        #[cfg(verus_only)] let result = x;
        result
    }
}
RS
  reject 'verified-attributes'
  echo 'use b::*; #[cfg(verus_only)] use a::result;' >check/src/.hidden.rs
  reject 'verified-attributes'
  echo 'use b::*; #[cfg(verus_only)] use crate::a::alternate;' >check/src/.hidden.rs
  reject 'verified-attributes'
  echo '#[cfg(verus_only)] use crate::lifting::{eval_linear_expr, eval_linear_terms, check_shfl_collective};' >check/src/.hidden.rs
  reject 'verified-attributes'
  echo 'verus! { #[cfg(test)] proof fn obligation() ensures false, {} }' >check/src/.hidden.rs
  reject 'verified-attributes'
  echo 'verus! { #[test] proof fn obligation() ensures false, {} }' >check/src/.hidden.rs
  reject 'verified-attributes'
  rm check/src/.hidden.rs
}

shard_7() {
# Restore the original reduction import verbatim. A module and the proof
# function can share a name; the explicit import outranks the numerics glob.
for file in check/src/{reduction,lifting}.rs ../verimath/check/src/numerics/mod.rs; do
  cp "$file" "$tmp/${file##*/}"
done
sed -i '/^use verimath_check::numerics::/i #[cfg(verus_only)]\nuse crate::lifting::lemma_online_softmax_step_sound;' check/src/reduction.rs
cat >>check/src/lifting.rs <<'RS'
pub mod lemma_online_softmax_step_sound {
    use vstd::prelude::*;
    verus! { pub fn result(x: bool) -> (r: bool) ensures r == x, { x } }
}
RS
cat >>../verimath/check/src/numerics/mod.rs <<'RS'
pub mod lemma_online_softmax_step_sound {
    use vstd::prelude::*;
    verus! { pub fn result(x: bool) -> (r: bool) ensures r == !x, { !x } }
}
RS
cat >>check/src/reduction.rs <<'RS'
verus! {
    pub fn checked(x: bool) -> (r: bool) ensures r == x, {
        lemma_online_softmax_step_sound::result(x)
    }
}
RS
reject 'verified-attributes'
for file in check/src/{reduction,lifting}.rs ../verimath/check/src/numerics/mod.rs; do
  mv "$tmp/${file##*/}" "$file"
done

  # The same shadowing problem applies to a conditional executable enum.
  # While and DoWhile name distinct variants in one view but aliases of Both
  # in the fallback. The unchanged matches! expression would flip its answer.
  cp check/src/ir_aux.rs "$tmp/original"
  sed -i '/^pub ghost enum LoopKind/i #[cfg(verus_only)]\n#[derive(Copy, Clone, PartialEq, Eq, Debug)]
s/^pub ghost enum LoopKind/pub enum LoopKind/' check/src/ir_aux.rs
  cat >>check/src/ir_aux.rs <<'RS'
use fallback::*;
mod fallback {
    pub enum Same { Both }
    pub mod LoopKind {
        pub use super::Same::Both as While;
        pub use super::Same::Both as DoWhile;
    }
}
verus! {
    pub fn checked(x: bool) -> (r: bool) ensures r == x, {
        if matches!(LoopKind::While, LoopKind::DoWhile) { !x } else { x }
    }
}
RS
  reject 'verified-attributes'
  mv "$tmp/original" check/src/ir_aux.rs
}

shard_8() {
  reject_private_suite_impls \
    ../verimath/check/src/opspec_proof_tests.rs \
    ../verimath/check/src/opspec_proof_tests/{cancel,const_out,empty_undef,multi_exec,multi_wf}.rs \
    check/src/{effects_tests,effects_tests/copy,effects_tests/copy/execution,effects_tests/copy/formation,effects_tests/copy/grid}.rs
}

shard_9() {
  reject_private_suite_impls \
    ../verimath/check/src/opspec_proof_tests/{protected_inout,quantize_cast,quantized_ids,shared}.rs \
    check/src/{effects_tests/copy/math,effects_tests/copy/vector,effects_tests/fma,effects_tests/fma/execution,effects_tests/fma/math,effects_tests/shared}.rs
}

shard_10() {
  # A future child must be scanned even before it is linked.
  mkdir -p ../verimath/check/src/opspec_proof_tests/nested
  echo 'verus! { impl T for Bit {} }' >../verimath/check/src/opspec_proof_tests/nested/.hidden.rs
  reject 'private-proof-suites'
  rm ../verimath/check/src/opspec_proof_tests/nested/.hidden.rs

  mv ../verimath/check/src/opspec_proof_tests.rs "$tmp/original"
  reject 'missing private proof suite file'
  mv "$tmp/original" ../verimath/check/src/opspec_proof_tests.rs
  mv ../verimath/check/src/opspec_proof_tests/shared.rs "$tmp/original"
  reject 'missing private proof suite file: ../verimath/check/src/opspec_proof_tests/shared.rs'
  mv "$tmp/original" ../verimath/check/src/opspec_proof_tests/shared.rs
  cp ../verimath/check/src/opspec_proof_tests.rs "$tmp/original"
  sed -i '/^mod shared;$/d' ../verimath/check/src/opspec_proof_tests.rs
  reject 'unexpected or missing private proof suite module declaration'
  mv "$tmp/original" ../verimath/check/src/opspec_proof_tests.rs
  mv check/src/effects_tests/copy/vector.rs "$tmp/original"
  reject 'missing private proof suite file: check/src/effects_tests/copy/vector.rs'
  mv "$tmp/original" check/src/effects_tests/copy/vector.rs
  mv check/src/effects_tests/shared.rs "$tmp/original"
  reject 'missing private proof suite file: check/src/effects_tests/shared.rs'
  mv "$tmp/original" check/src/effects_tests/shared.rs
  cp check/src/effects_tests.rs "$tmp/original"
  sed -i '/^mod shared;$/d' check/src/effects_tests.rs
  reject 'unexpected or missing private proof suite module declaration'
  mv "$tmp/original" check/src/effects_tests.rs
  cp check/src/effects_tests/copy.rs "$tmp/original"
  sed -i '/^mod vector;$/d' check/src/effects_tests/copy.rs
  reject 'unexpected or missing private proof suite module declaration'
  mv "$tmp/original" check/src/effects_tests/copy.rs
}

shard_11() {
  for file in check/src/{effects_tests,effects_tests/copy,effects_tests/fma}.rs; do
    cp "$file" "$tmp/original"
    # Keep a nonempty source for AST coverage even when this is the only declaration.
    sed -i -E 's#^mod (fma|math);$#// Missing link.#' "$file"
    reject 'unexpected or missing private proof suite module declaration'
    mv "$tmp/original" "$file"
  done
  cp check/src/effects_tests/fma.rs "$tmp/original"
  sed -i '/^mod execution;$/d' check/src/effects_tests/fma.rs
  reject 'unexpected or missing private proof suite module declaration'
  mv "$tmp/original" check/src/effects_tests/fma.rs
  cp ../verimath/check/src/opspec_proof_tests.rs "$tmp/original"
  echo 'mod extra;' >>../verimath/check/src/opspec_proof_tests.rs
  reject 'unexpected or missing private proof suite module declaration'
  mv "$tmp/original" ../verimath/check/src/opspec_proof_tests.rs

  reject_displaced_suite ../verimath/check/src opspec_proof_tests
  reject_displaced_suite check/src effects_tests
}

all_shards=(shard_1 shard_2 shard_3 shard_4 shard_5 shard_6 shard_7 shard_8 shard_9 shard_10 shard_11)
run_portable=0
shards=()
filtered=0
if [[ $# -eq 0 ]]; then
  run_portable=1
  shards=("${all_shards[@]}")
else
  filtered=1
  for arg in "$@"; do
    case "$arg" in
      portable|portable-rust)
        run_portable=1
        ;;
      [1-9]|10|11)
        shards+=("shard_$arg")
        ;;
      shard_[1-9]|shard_10|shard_11)
        shards+=("$arg")
        ;;
      *)
        echo "Unknown audit-negative shard '$arg'. Expected: 1..11, shard_1..shard_11, or portable" >&2
        exit 2
        ;;
    esac
  done
fi

# The retired local focus target may contain objects, never author sources.
# First require success with inert objects in the exact exempt directory.
# Then vary the file kind or the directory. Pruning every target/focus tree
# would miss both the hidden source and the object in a crate-local tree.
mkdir -p "$base/verikernel/target/focus/debug/deps"
touch "$base/verikernel/target/focus/debug/deps/libfixture."{so,a,o}
(
  cd "$base/verikernel"
  ./scripts/audit-tcb.sh >"$root_tmp/base_audit.log" 2>&1 || {
    cat "$root_tmp/base_audit.log" >&2
    exit 1
  }
)

# Once the baseline audit passes, $base is frozen read-only: run the downstream
# portable-rust assembly check and selected isolated mutation shards concurrently.
portable_pid=""
if [[ $run_portable -eq 1 ]]; then
  (
    cd "$base/verikernel"
    bash ./scripts/portable-rust.sh --assemble
  ) >"$root_tmp/portable.log" 2>&1 &
  portable_pid=$!
  pids+=("$portable_pid")
fi

shard_pids=()
for name in "${shards[@]}"; do
  (
    shard="$root_tmp/$name"
    tmp="$root_tmp/work_$name"
    mkdir -p "$tmp"
    cp -RP "$base" "$shard"
    cd "$shard/verikernel"
    "$name"
  ) >"$root_tmp/$name.log" 2>&1 &
  shard_pids+=($!)
  pids+=($!)
done

failed=0
if [[ -n $portable_pid ]]; then
  if ! wait "$portable_pid"; then
    cat "$root_tmp/portable.log" >&2
    failed=1
  else
    cat "$root_tmp/portable.log"
  fi
fi

for i in "${!shards[@]}"; do
  name="${shards[$i]}"
  if ! wait "${shard_pids[$i]}"; then
    echo "TCB negative control shard failed: $name" >&2
    cat "$root_tmp/$name.log" >&2
    failed=1
  fi
done
pids=()

if [[ $failed -ne 0 ]]; then
  exit 1
fi
if [[ $filtered -eq 1 ]]; then
  echo "TCB negative controls OK (selected: $*)"
else
  echo 'TCB negative controls OK'
fi
