#!/usr/bin/env bash
# Run only after a clean audit. Mutate private copies, never workspace inputs.
# Unlike the individual ast-grep rule tests, these controls exercise the
# audit's choice of files, commands and rules together. The linked workspace
# directories supply context for Cargo and the shared rule; do not edit them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/tools" "$tmp/verikernel"
cp -R Cargo.toml Cargo.lock Justfile just "$tmp/"
ln -s "$PWD"/{vericache,veriengine,templates} "$tmp/"
cp -R tools/ptx-{dsl,sim} "$tmp/tools/"
cp -R verikernel/{Justfile,spec_model,hardware_numerics,ptx_semantics,certified,cli,scripts,rules,sgconfig.yml} "$tmp/verikernel/"
cd "$tmp/verikernel"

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

# The retired local focus target may contain objects, never author sources.
# First require success with inert objects in the exact exempt directory.
# Then vary the file kind or the directory. Pruning every target/focus tree
# would miss both the hidden source and the object in a crate-local tree.
mkdir -p target/focus/debug/deps
touch target/focus/debug/deps/libfixture.{so,a,o}
./scripts/audit-tcb.sh >"$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
bash ./scripts/portable-rust.sh
touch target/focus/hidden.c
reject 'unexpected link, config, FFI, native source or build script'
rm target/focus/hidden.c
mkdir -p certified/target/focus
touch certified/target/focus/libfixture.so
reject 'unexpected link, config, FFI, native source or build script'
rm certified/target/focus/libfixture.so
echo 'fn hidden() {}' >target/focus/.hidden.rs
reject 'incomplete Rust AST coverage'
rm target/focus/.hidden.rs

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
reject_recipe '/^    proof=/c\    proof=../target'
reject_recipe '/^    set -euo pipefail$/s/-euo/-uo/'
reject_recipe '/^    cargo verus verify /s/ --target-dir "$proof"//'
reject_recipe '/-p verikernel-certified /s/ --no-cheating$//'
reject_recipe '/^    cargo verus verify .* -p verikernel-hardware-numerics /d'
reject_recipe '/^    cargo verus verify /s/$/ --verify-module example/'
reject_recipe '/^    cargo verus verify /s/$/ --rlimit 20/'
reject_recipe '/^    cargo verus verify /s/$/ --solver alternate/'
reject_recipe 's/^    cargo verus verify /    -cargo verus verify /'
reject_recipe '1i export VERUS_ARGS := "--verify-module example"'
reject_recipe '1i set shell := ["true"]'
reject_recipe 's/^check: audit /check: /'
reject_recipe 's|^    ./scripts/audit-tcb.sh$|    true|'
for route in audit check; do
  reject_recipe "s|verikernel/Justfile $route\$|verikernel/Justfile fmt|" "../just/$route.just"
done

# The two extra manifests need not be workspace members. In contrast, the
# extra src/bin file below changes Cargo's targets without adding a manifest.
# Neither a workspace member count nor a disk manifest count catches both.
mkdir -p .sixth/src
touch .sixth/src/lib.rs
printf '[package]\nname = "verikernel-sixth"\nversion = "0.1.0"\n' >.sixth/Cargo.toml
reject 'unexpected or missing manifests'
rm .sixth/Cargo.toml .sixth/src/lib.rs

mkdir ../tools/ptx-dsl/extra
echo '[workspace]' >../tools/ptx-dsl/extra/Cargo.toml
reject 'unexpected or missing manifests'
rm ../tools/ptx-dsl/extra/Cargo.toml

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
echo 'paths = ["verikernel/spec_model"]' >../.cargo/config.toml
reject 'Cargo source overrides are not audited'
rm ../.cargo/config.toml
rmdir ../.cargo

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

cp spec_model/Cargo.toml "$tmp/original"
sed 's/^vstd.workspace = true/other = { package = "vstd", version = "=0.0.0-2026-11-01-0251" }/' "$tmp/original" >spec_model/Cargo.toml
reject 'forbidden Verus support dependency or features'
sed 's/^vstd.workspace = true/vstd = { workspace = true, features = ["allow_panic"] }/' "$tmp/original" >spec_model/Cargo.toml
reject 'forbidden Verus support dependency or features'
sed 's/^vstd.workspace = true/vstd = "0.0.0-2026-11-01-0251"/' "$tmp/original" >spec_model/Cargo.toml
reject 'forbidden Verus support dependency or features'
cp "$tmp/original" spec_model/Cargo.toml
printf '\n[features]\nhidden = ["vstd/allow_panic"]\n' >>spec_model/Cargo.toml
reject 'unexpected resolved features for vstd'
mv "$tmp/original" spec_model/Cargo.toml

cp certified/Cargo.toml "$tmp/original"
sed -i 's/verify = true/verify = false/' certified/Cargo.toml
reject 'expected metadata'
cp "$tmp/original" certified/Cargo.toml
printf '\n[features]\nhidden = []\n' >>certified/Cargo.toml
reject 'unexpected features'
mv "$tmp/original" certified/Cargo.toml

cp cli/Cargo.toml "$tmp/original"
printf '\n[dev-dependencies]\nverikernel-sim = { path = "../../tools/ptx-sim" }\n' >>cli/Cargo.toml
reject 'verikernel-sim must have no dependents'
sed 's/^syn = {/parser = { package = "syn",/' "$tmp/original" >cli/Cargo.toml
reject 'forbidden dependency or features'
mv "$tmp/original" cli/Cargo.toml

mkdir -p certified/src/bin
echo 'fn main() {}' >certified/src/bin/extra.rs
reject 'unexpected Cargo target'
rm certified/src/bin/extra.rs

# The exact required text still appears, but an inner attribute in a nested
# module does not cover its enclosing integration-test crate.
mv ../tools/ptx-dsl/tests/ptx.rs "$tmp/original"
echo 'mod nested { #![forbid(unsafe_code)] }' >../tools/ptx-dsl/tests/ptx.rs
reject 'missing #![forbid(unsafe_code)]'
mv "$tmp/original" ../tools/ptx-dsl/tests/ptx.rs

# Even disconnected, hidden and cfg-disabled files must be scanned.
echo '#[cfg(test)] mod inject { fn run() {} }' >spec_model/src/.hidden.rs
reject 'spec-purity'
echo 'verus! { #[cfg(verus_only)] pub exec fn hidden() {} }' >spec_model/src/.hidden.rs
reject 'spec-purity'
rm spec_model/src/.hidden.rs
echo 'verus! { pub fn exposed(x: u32) requires x > 0, {} }' >certified/src/.hidden.rs
reject 'no-unverified-code'

# Even a single conditional binding can change the compiled return value.
# In the verifier's view the second binding shadows the first, so the result
# equals x. Ordinary Rust sees only the negation. These controls require a
# source-level rejection, not compilation or execution of the examples.
cat >certified/src/.hidden.rs <<'RS'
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
echo 'use b::*; #[cfg(verus_only)] use a::result;' >certified/src/.hidden.rs
reject 'verified-attributes'
echo 'use b::*; #[cfg(verus_only)] use crate::a::alternate;' >certified/src/.hidden.rs
reject 'verified-attributes'
echo '#[cfg(verus_only)] use crate::lifting::{eval_linear_expr, eval_linear_terms, check_shfl_collective};' >certified/src/.hidden.rs
reject 'verified-attributes'
echo 'verus! { #[cfg(test)] proof fn obligation() ensures false, {} }' >certified/src/.hidden.rs
reject 'verified-attributes'
echo 'verus! { #[test] proof fn obligation() ensures false, {} }' >certified/src/.hidden.rs
reject 'verified-attributes'
rm certified/src/.hidden.rs

# Restore the original attention import verbatim. A module and the proof
# function can share a name; the explicit import outranks the numerics glob.
for file in attention.rs lifting.rs numerics/mod.rs; do
  cp "certified/src/$file" "$tmp/${file##*/}"
done
sed -i '/^use crate::numerics::/i #[cfg(verus_only)]\nuse crate::lifting::lemma_online_softmax_step_sound;' certified/src/attention.rs
cat >>certified/src/lifting.rs <<'RS'
pub mod lemma_online_softmax_step_sound {
    use vstd::prelude::*;
    verus! { pub fn result(x: bool) -> (r: bool) ensures r == x, { x } }
}
RS
cat >>certified/src/numerics/mod.rs <<'RS'
pub mod lemma_online_softmax_step_sound {
    use vstd::prelude::*;
    verus! { pub fn result(x: bool) -> (r: bool) ensures r == !x, { !x } }
}
RS
cat >>certified/src/attention.rs <<'RS'
verus! {
    pub fn checked(x: bool) -> (r: bool) ensures r == x, {
        lemma_online_softmax_step_sound::result(x)
    }
}
RS
reject 'verified-attributes'
for file in attention.rs lifting.rs numerics/mod.rs; do
  mv "$tmp/${file##*/}" "certified/src/$file"
done

# The same shadowing problem applies to a conditional executable enum.
# While and DoWhile name distinct variants in one view but aliases of Both
# in the fallback. The unchanged matches! expression would flip its answer.
cp certified/src/ir_aux.rs "$tmp/original"
sed -i '/^pub ghost enum LoopKind/i #[cfg(verus_only)]\n#[derive(Copy, Clone, PartialEq, Eq, Debug)]
s/^pub ghost enum LoopKind/pub enum LoopKind/' certified/src/ir_aux.rs
cat >>certified/src/ir_aux.rs <<'RS'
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
mv "$tmp/original" certified/src/ir_aux.rs

# An inherent eq in a private suite wins over the derived PartialEq only
# during verification, without any production reference to the suite.
# Comparing x to false gives !x via PartialEq, but the injected method tests
# inequality and returns x. Vary the impl's location, not the call site.
cp certified/src/attention.rs "$tmp/attention.rs"
cat >>certified/src/attention.rs <<'RS'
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
for file in certified/src/{effects_tests,opspec_proof_tests,effects_tests/copy/math,effects_tests/copy/vector,effects_tests/fma,effects_tests/fma/execution,effects_tests/fma/math}.rs; do
  cp "$file" "$tmp/original"
  cat >>"$file" <<'RS'
verus! {
    impl crate::attention::Bit {
        pub(crate) fn eq(&self, other: &Self) -> (r: bool)
            ensures r == (self.b != other.b),
        { self.b != other.b }
    }
}
RS
  reject 'private-proof-suites'
  mv "$tmp/original" "$file"
done
mv "$tmp/attention.rs" certified/src/attention.rs

# A future child must be scanned even before it is linked.
mkdir -p certified/src/opspec_proof_tests/nested
echo 'verus! { impl T for Bit {} }' >certified/src/opspec_proof_tests/nested/.hidden.rs
reject 'private-proof-suites'
rm certified/src/opspec_proof_tests/nested/.hidden.rs

mv certified/src/opspec_proof_tests.rs "$tmp/original"
reject 'missing private proof suite file'
mv "$tmp/original" certified/src/opspec_proof_tests.rs
mv certified/src/effects_tests/copy/vector.rs "$tmp/original"
reject 'missing private proof suite file: certified/src/effects_tests/copy/vector.rs'
mv "$tmp/original" certified/src/effects_tests/copy/vector.rs
cp certified/src/effects_tests/copy.rs "$tmp/original"
sed -i '/^mod vector;$/d' certified/src/effects_tests/copy.rs
reject 'unexpected or missing private proof suite module declaration'
mv "$tmp/original" certified/src/effects_tests/copy.rs
for file in certified/src/{effects_tests,effects_tests/copy,effects_tests/fma}.rs; do
  cp "$file" "$tmp/original"
  # Keep a nonempty source for AST coverage even when this is the only declaration.
  sed -i -E 's#^mod (fma|math);$#// Missing link.#' "$file"
  reject 'unexpected or missing private proof suite module declaration'
  mv "$tmp/original" "$file"
done
cp certified/src/effects_tests/fma.rs "$tmp/original"
sed -i '/^mod execution;$/d' certified/src/effects_tests/fma.rs
reject 'unexpected or missing private proof suite module declaration'
mv "$tmp/original" certified/src/effects_tests/fma.rs
cp certified/src/opspec_proof_tests.rs "$tmp/original"
echo 'mod extra;' >>certified/src/opspec_proof_tests.rs
reject 'unexpected or missing private proof suite module declaration'
mv "$tmp/original" certified/src/opspec_proof_tests.rs

# The two gated suites must stay reachable from the certified root.
# Moving a declaration preserves its name and count across scanned files,
# but an unlinked file cannot bring the suite into the verification build.
sed -i '/^#\[cfg(verus_only)\]$/{N; /mod effects_tests;/d;}' certified/src/lib.rs
echo '#[cfg(verus_only)] mod effects_tests;' >certified/src/.hidden.rs
reject 'expected only the two private proof suites'
echo 'TCB negative controls OK'
