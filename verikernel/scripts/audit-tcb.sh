#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

verified=(spec_model hardware_numerics ptx_semantics certified)
crates=("${verified[@]}" spec_io synth dsl sim cli)
sources=("${crates[@]/%//src}")
fail=0

# Cargo expands workspace inheritance, renames, optional and target-specific edges.
# Audit exactly these nine package roots, including the standalone serialization boundary.
if ! python3 - "${crates[@]}" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

roots = {"verikernel-" + d.replace("_", "-"): Path(d).resolve() for d in sys.argv[1:]}
tier0 = {"verikernel-spec-model", "verikernel-hardware-numerics", "verikernel-ptx-semantics"}
verified = tier0 | {"verikernel-certified"}
serde = {"serde", "serde_json"}
compiler = serde | {"verikernel-spec-model", "verikernel-ptx-semantics", "verikernel-spec-io", "verikernel-certified"}
required = {
    "spec_model": {"vstd"},
    "hardware_numerics": {"vstd", "verikernel-spec-model"},
    "ptx_semantics": {"vstd", "verikernel-spec-model", "verikernel-hardware-numerics"},
    "spec_io": serde | {"verikernel-spec-model"},
    "certified": {"vstd"} | tier0,
    "dsl": set(),
    "synth": compiler,
    "sim": tier0 | serde | {"verikernel-spec-io", "verikernel-synth", "sha2", "fastrand"},
    "cli": compiler | {"verikernel-synth", "clap", "veriengine-opt", "veriengine-step", "syn"},
}
test_only = {
    "sim": {"verikernel-certified", "verikernel-dsl"},
    "cli": {"verikernel-dsl"},
}
metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--offline", "--locked", "--no-deps", "--format-version=1",
]))
packages = {Path(p["manifest_path"]): p for p in metadata["packages"]}
errors = []
targets = {}
for manifest, pkg in packages.items():
    if (manifest.is_relative_to(Path.cwd()) or pkg["name"].startswith("verikernel")) and manifest.parent != roots.get(pkg["name"]):
        errors.append(f"{manifest}: unexpected VeriKernel workspace member {pkg['name']}")
    if any(dep["name"] == "verikernel-sim" for dep in pkg["dependencies"]):
        errors.append(f"{manifest}: verikernel-sim must have no dependents")

for name, root in roots.items():
    manifest = root / "Cargo.toml"
    doc = tomllib.loads(manifest.read_text())
    pkg = packages.get(manifest)
    if not pkg or pkg["name"] != name:
        errors.append(f"{manifest}: expected workspace package {name}")
        continue
    if "build" in doc["package"]:
        errors.append(f"{manifest}: custom build key is forbidden")
    if name in verified and doc["package"].get("metadata", {}).get("verus", {}).get("verify") is not True:
        errors.append(f"{manifest}: expected package.metadata.verus.verify = true")
    for target in pkg["targets"]:
        path = Path(target["src_path"])
        dirs = ("src", "tests", "examples", "benches")
        if "custom-build" in target["kind"] or not any(path.is_relative_to(root / d) for d in dirs):
            errors.append(f"{manifest}: unexpected Cargo target {path}")
        else:
            targets[path] = set()

    direct = required[root.name]
    dev = test_only.get(root.name, set())
    missing = {None: direct.copy(), "dev": dev.copy()}
    for dep in pkg["dependencies"]:
        key = dep["name"]
        kind = dep["kind"]
        if dep["optional"] or dep["target"] or key not in missing.get(kind, set()):
            errors.append(f"{manifest}: forbidden {kind or 'normal'} dependency {key}")
            continue
        missing[kind].remove(key)
        if key in roots and dep.get("path") != str(roots[key]):
            errors.append(f"{manifest}: expected {key} from {roots[key]}, got {dep.get('path')}")
        if root.name == "spec_io" and key == "serde_json" and "float_roundtrip" not in dep["features"]:
            errors.append(f"{manifest}: serde_json must enable float_roundtrip")
        if root.name == "cli" and key == "syn" and (
            dep.get("uses_default_features", True)
            or set(dep["features"]) != {"full", "parsing"}
        ):
            errors.append(f"{manifest}: syn must disable default features and enable exactly full and parsing")
    for kind, keys in missing.items():
        if keys:
            errors.append(f"{manifest}: missing {kind or 'normal'} dependencies {sorted(keys)}")

    # Resolve feature unification for the CLI's direct normal dependencies under all features
    # so a CLI feature forwarding syn defaults cannot escape the declaration check above.
    if root.name == "cli":
        resolved = subprocess.check_output([
            "cargo", "tree", "--offline", "--locked", "--target", "all", "--all-features",
            "-p", name, "--edges", "normal", "--depth", "1", "--prefix", "none",
            "--format", "{p} {f}",
        ], text=True)
        syn_entries = [line.split() for line in resolved.splitlines()]
        syn_entries = [parts for parts in syn_entries if parts and parts[0] == "syn"]
        if len(syn_entries) != 1 or len(syn_entries[0]) not in (2, 3):
            errors.append(f"{manifest}: expected one resolved direct syn dependency, got {syn_entries}")
        else:
            features = set(syn_entries[0][2].split(",")) if len(syn_entries[0]) == 3 else set()
            if features != {"full", "parsing"}:
                errors.append(
                    f"{manifest}: resolved syn features must be exactly full and parsing, got {sorted(features)}"
                )

    # Include build and test dependencies, all targets and optional features in the closure.
    tree = subprocess.check_output([
        "cargo", "tree", "--offline", "--locked", "--target", "all", "--all-features",
        "-p", name, "--edges", "normal,dev,build", "--prefix", "none", "--format", "{p}",
    ], text=True)
    closure = {line.split()[0] for line in tree.splitlines()}
    if root.name == "dsl" and closure != {name}:
        errors.append(f"{manifest}: expected zero dependencies, got {sorted(closure - {name})}")
    # Cargo includes normal dependencies of dependencies, not their test-only edges.
    permitted = direct | dev
    pending = list(permitted & roots.keys())
    while pending:
        indirect = required[roots[pending.pop()].name] - permitted
        pending.extend(indirect & roots.keys())
        permitted.update(indirect)
    for key in sorted(closure - {name}):
        if (key in {"verikernel", "rand", "getrandom"}
                or re.search(r"cuda|cvc[0-9]|^vericache", key, re.I)
                or (key.startswith(("verikernel-", "veriengine-")) and key not in permitted)
                or (name in verified and key.startswith("serde"))):
            errors.append(f"{manifest}: forbidden package in dependency tree: {key}")

# Only attributes at the file root count, not nested modules, comments or strings.
root_attrs = """
id: crate-attributes
language: verus
severity: info
rule:
  kind: inner_attribute_item
  inside:
    kind: declaration_with_attrs
    inside: {kind: source_file}
"""
attrs = json.loads(subprocess.check_output([
    "ast-grep", "scan", "--custom-languages", "allow", "-c", "sgconfig.yml",
    "--inline-rules", root_attrs, "--json=compact", *targets,
]))
for attr in attrs:
    targets[Path(attr["file"])].add(attr["text"])
for path, attrs in targets.items():
    for lint in ("#![forbid(unsafe_code)]", "#![deny(clippy::disallowed_types, clippy::disallowed_methods)]"):
        if lint not in attrs:
            errors.append(f"{path}: missing {lint}")
for error in errors:
    print(f"TCB AUDIT FAILED: {error}", file=sys.stderr)
sys.exit(bool(errors))
PY
then
  fail=1
fi

native="$(find "${crates[@]}" -type f \( -name '*ffi*.rs' -o -name build.rs -o -name '*.c' -o -name '*.h' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cu' -o -name '*.s' -o -name '*.S' \) -print)"
if [[ -n "$native" ]]; then
  printf 'TCB AUDIT FAILED: unexpected FFI, native source or build script:\n%s\n' "$native" >&2
  fail=1
fi

# Check source references as well as resolved packages (including renamed dependencies).
reject_matches() {
  if rg -in --no-ignore --hidden "$@"; then
    echo "TCB AUDIT FAILED: forbidden references above" >&2
    fail=1
  else
    [[ $? == 1 ]] || exit 1
  fi
}
reject_matches -g '*.rs' -g Cargo.toml 'cvc[0-9]|\bverikernel[-_]core\b|\bverikernel::|(verikernel|\.\.)/(core|verifier)\b' "${crates[@]}"
reject_matches -g '*.rs' -g Cargo.toml '\bverikernel[-_]sim\b|(verikernel|\.\.)/sim\b' "${verified[@]}" spec_io synth dsl cli
reject_matches '\bharvest_[a-z0-9_]+' "${crates[@]}" corpus docs scripts

scan() {
  ast-grep scan --custom-languages allow -c sgconfig.yml --no-ignore hidden --no-ignore vcs --no-ignore dot -r "$@" || fail=1
}
for rule in no-assume-admit-truncate no-external-escape no-external-body no-unverified-code; do
  scan "rules/$rule.yml" "${verified[@]/%//src}"
done
scan rules/no-panicking-stubs.yml "${sources[@]}"
scan ../veriengine/rules/no-model-or-buffer-literals.yml "${sources[@]}"
for crate in "${crates[@]}"; do
  for dir in tests examples benches; do
    if [[ -d "$crate/$dir" ]]; then
      sources+=("$crate/$dir")
    fi
  done
done
scan rules/no-unsafe.yml "${sources[@]}"
scan rules/no-allow-disallowed-lint.yml "${sources[@]}"
python3 scripts/gen_dsl_api.py check .. || fail=1

printf '\nHuman-Auditable TCB Summary (Rust source lines, including comments and blanks)\n'
for dir in spec_model/src hardware_numerics/src ptx_semantics/src; do
  lines="$(find "$dir" -type f -name '*.rs' -exec cat {} + | wc -l)"
  printf '  Tier 0          %-28s %6d\n' "$dir" "$lines"
done
lines="$(find spec_io/src -type f -name '*.rs' -exec cat {} + | wc -l)"
printf '  Tier 0.5        %-28s %6d\n' spec_io/src "$lines"
if (( fail )); then
  exit 1
fi
echo 'TCB audit OK: nine crates, audited spec_io, verified-source rules, isolated DSL API and no dependents of verikernel-sim (including cli and synth).'
