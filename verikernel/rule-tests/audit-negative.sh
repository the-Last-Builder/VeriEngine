#!/usr/bin/env bash
# Run only after a clean audit. Mutate private copies, never workspace inputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/tools" "$tmp/verikernel"
cp Cargo.toml Cargo.lock "$tmp/"
ln -s "$PWD"/{vericache,veriengine,templates} "$tmp/"
cp -R tools/ptx-{dsl,sim} "$tmp/tools/"
cp -R verikernel/{spec_model,hardware_numerics,ptx_semantics,certified,cli,scripts,rules,sgconfig.yml} "$tmp/verikernel/"
cd "$tmp/verikernel"

reject() {
  if ./scripts/audit-tcb.sh >"$tmp/log" 2>&1 || ! grep -Fq "$1" "$tmp/log"; then
    cat "$tmp/log" >&2
    echo "Expected TCB rejection: $1" >&2
    exit 1
  fi
}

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
rm spec_model/src/.hidden.rs
echo 'verus! { pub fn exposed(x: u32) requires x > 0, {} }' >certified/src/.hidden.rs
reject 'no-unverified-code'
echo 'TCB negative controls OK'
