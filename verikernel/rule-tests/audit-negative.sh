#!/usr/bin/env bash
# Run only after a clean audit. Mutate private copies, never workspace inputs.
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

reject() {
  if ./scripts/audit-tcb.sh >"$tmp/log" 2>&1 || ! grep -Fq "$1" "$tmp/log"; then
    cat "$tmp/log" >&2
    echo "Expected TCB rejection: $1" >&2
    exit 1
  fi
}

# The retired local focus target may contain objects, never author sources.
mkdir -p target/focus/debug/deps
touch target/focus/debug/deps/libfixture.{so,a,o}
./scripts/audit-tcb.sh >"$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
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

reject_recipe() {
  local file=${2:-Justfile}
  cp "$file" "$tmp/original"
  sed -i "$1" "$file"
  reject 'mandatory VeriKernel gate recipes changed'
  mv "$tmp/original" "$file"
}
reject_recipe '/-p verikernel-certified /s/ --no-cheating$//'
reject_recipe '/^    cargo verus verify .* -p verikernel-hardware-numerics /d'
reject_recipe '/^    cargo verus verify /s/$/ --verify-module example/'
reject_recipe '/^    cargo verus verify /s/$/ --rlimit 20/'
reject_recipe '/^    cargo verus verify /s/$/ --use-cvc5/'
reject_recipe 's/^    cargo verus verify /    -cargo verus verify /'
reject_recipe '1i export VERUS_ARGS := "--verify-module example"'
reject_recipe '1i set shell := ["true"]'
reject_recipe 's/^check: audit /check: /'
reject_recipe 's|^    ./scripts/audit-tcb.sh$|    true|'
for route in audit check; do
  reject_recipe "s|verikernel/Justfile $route\$|verikernel/Justfile fmt|" "../just/$route.just"
done

mkdir -p .sixth/src
touch .sixth/src/lib.rs
printf '[package]\nname = "verikernel-sixth"\nversion = "0.1.0"\n' >.sixth/Cargo.toml
reject 'unexpected or missing manifests'
rm .sixth/Cargo.toml .sixth/src/lib.rs

mkdir ../tools/ptx-dsl/extra
echo '[workspace]' >../tools/ptx-dsl/extra/Cargo.toml
reject 'unexpected or missing manifests'
rm ../tools/ptx-dsl/extra/Cargo.toml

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

# Exercise both the AST context checks and the file-scoped ghost inventory.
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
reject 'unreviewed verus_only declarations'
# Moving an otherwise approved import must also fail, even with identical text.
mv certified/src/attention.rs certified/src/.hidden.rs
reject 'unreviewed verus_only declarations'
mv certified/src/.hidden.rs certified/src/attention.rs
sed -i 's/{eval_linear_expr, eval_linear_terms}/{eval_linear_expr, eval_linear_terms, check_shfl_collective}/' certified/src/linear.rs
reject 'unreviewed verus_only declarations'
echo 'TCB negative controls OK'
