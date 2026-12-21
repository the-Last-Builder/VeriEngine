#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Only the two models are declarative. Keep every executable proof root
# after its dependencies. Scanning the tools does not verify their behavior.
specs=(../verimath/model model)
verified=(../verimath/model ../verimath/check model format check)
crates=("${verified[@]}" cli ../tools/ptx-sim ../verimath/api ../verimath/macros dsl)
sources=("${crates[@]/%//src}")
sources+=(cli/tests ../tools/ptx-sim/tests ../verimath/api/tests dsl/tests scripts/consumer)

# Inspect just's parsed recipes: --dry-run hides the '-' ignore-failure prefix.
# Only focus may select a partial proof; it is not a gate dependency.
# Trace both root routes to the local recipes. Correct command text alone
# would not catch a shell that ignores its arguments or a check that no
# longer depends on audit. The dependency list pins the presence of
# fmt-check and cargo-check, not their bodies. This inspects how check
# invokes Verus; running audit alone does not discharge proof obligations.
local_gate=$(just --justfile Justfile --dump --dump-format json)
workspace_gate=$(cd .. && just --dump --dump-format json)
if ! jq -es --args '
  def environment($cwd):
    .settings.working_directory == $cwd and .settings.shell == null and
    (.settings | .no_cd or .default_script or .export or .dotenv_load or .dotenv_required or
      .dotenv_override or .dotenv_filename or .dotenv_path or (.dotenv_command != []) | not) and
    all(.assignments[]; .export == false) and .unexports == [];
  def recipe($deps; $commands; $script):
    .attributes == [] and .parameters == [] and .shebang == $script and
    .priors == ($deps | length) and
    .dependencies == ($deps | map({recipe: ., arguments: [], star: null})) and
    .body == ($commands | map([.]));
  def recipe($deps; $commands): recipe($deps; $commands; false);
  .[0] as $vk | .[1] as $root |
  ($vk | environment(null)) and ($root | environment(null)) and
  all("check", "audit"; . as $route | $root.modules[$route] |
    environment("..") and (.recipes.verikernel |
      recipe([]; ["script/verify exec just --justfile verikernel/Justfile \($route)"]))) and
  ($vk.recipes.check | recipe(["fmt-check", "cargo-check", "audit", "verify"]; [])) and
  ($vk.recipes.audit | recipe(["audit-rules"]; ["./scripts/audit-tcb.sh", "bash rule-tests/audit-negative.sh"])) and
  ($vk.recipes["audit-rules"] | recipe([]; ["ast-grep test --custom-languages allow --skip-snapshot-tests"])) and
  ($vk.recipes.verify | recipe([]; [
    "#!/usr/bin/env bash", "set -euo pipefail", "proof=$(mktemp -d)",
    "trap \u0027rm -rf \"$proof\"\u0027 EXIT", "set -x"
  ] + ($ARGS.positional | map(
    (if startswith("../verimath/") then "verimath-" + split("/")[-1] else "verikernel-" + . end) as $pkg |
    "cargo verus verify --locked --offline --target-dir \"$proof\" --fwd-verus-args-to roots -p \($pkg) -- -V spinoff-all --no-cheating")); true)) and
  ($vk | tostring | contains("--rlimit") | not)
' "${verified[@]}" <<<"$local_gate
$workspace_gate" >/dev/null; then
  echo 'TCB AUDIT FAILED: mandatory VeriKernel gate recipes changed' >&2
  exit 1
fi

# No out-of-tree sources, Cargo overrides, suppression directives or native
# builds. The standalone GPU runner is compiled only by check-hw-harness.
for dir in spec_io synth corpus sim spec_model hardware_numerics ptx_semantics certified; do
  [[ ! -e $dir ]] || { echo "TCB AUDIT FAILED: obsolete path $dir" >&2; exit 1; }
done
# Old focus runs wrote native objects here. Never prune the directory: links,
# native sources, Rust files and manifests remain subject to the full inventory.
for retired in ../tools/ptx-dsl; do
  [[ ! -e $retired ]] || { echo "TCB AUDIT FAILED: retired path $retired" >&2; exit 1; }
done
bad=$(find . ../verimath ../tools/ptx-sim \( -type l -o -name .cargo -o -name '*ffi*.rs' -o -name build.rs \
  -o -iname '*.vkir.json' -o -iname '*.proof.json' \
  -o \( -iregex '.*\.\(c\|cc\|cpp\|cxx\|cu\|cuh\|h\|hpp\|s\|asm\)' \
        ! -path ../tools/ptx-sim/sota_driver_cublaslt_runner.cu \) \
  -o \( -iregex '.*\.\(so\|a\|o\)' ! \( -type f -path './target/focus/*' \) \) \) -print)
if [[ -n $bad || -L ../tools ]]; then
  printf 'TCB AUDIT FAILED: unexpected link, config, FFI, native source or build script:\n%s\n' "$bad" >&2
  exit 1
fi

# Cargo expands workspace inheritance, renames, optional and target-specific edges.
# Check physical inventory too: --no-deps alone misses unregistered manifests.
# Read the checks below in three passes:
#   * Compare files on disk with the expected package roots. Then compare
#     Cargo's targets with explicit entries, including auto-discovered tests.
#     Each target is a separate crate root that needs its own lint attributes.
#   * Check declared edges in both directions (missing as well as extra),
#     then inspect resolved trees across platforms. A direct declaration
#     alone cannot show which features Cargo unified for the CLI's syn.
#   * Compare every physical Rust path except the generated API with the
#     files yielding a source_file node. A disconnected file inside src must
#     still be scanned; a file outside the scan roots must fail coverage.
#     A root node says nothing about parse errors deeper in the tree; see
#     no-unverified-code for the separate check on verified sources.
python3 - "${crates[@]}" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

core = Path.cwd()
paths = [Path(d).resolve() for d in sys.argv[1:]]
math, arithmetic, kernel, encoding, checker, cli, sim = (
    "verimath-model", "verimath-check", "verikernel-model", "verikernel-format",
    "verikernel-check", "verikernel-cli", "verikernel-sim",
)
verified = {math, arithmetic, kernel, encoding, checker}
author, macros, typed = "verimath", "verimath-macros", "verikernel"
serde = {"serde", "serde_json"}
allowed = {
    math: {"vstd"},
    arithmetic: {"vstd", math},
    kernel: {"vstd", math},
    encoding: {"vstd", kernel, math},
    checker: {"vstd", math, arithmetic, kernel, encoding},
    cli: {math, arithmetic, kernel, encoding, checker, "clap", "sha2"} | serde,
    sim: {kernel},
    author: {math, macros},
    macros: {"proc-macro2", "quote", "syn"},
    typed: {author, kernel, encoding},
}
roots = dict(zip(allowed, paths, strict=True))
features = {"serde": {"derive"}, "clap": {"derive"}, "serde_json": {"float_roundtrip"}}
registry = "registry+https://github.com/rust-lang/crates.io-index"
# Published support crates matching Verus 8bf68ee. Keep these independent of
# the lockfile: --locked alone would also accept a different reviewed graph.
version = "0.0.0-2026-11-01-0251"
pins = ("vstd", "verus_state_machines_macros")
checksums = {
    "vstd": "7cfcc2fc379ffbcda31111f1a7da2a34d00bd984407cfa85d1edcf64da38dbd2",
    "verus_builtin": "b5cecde3e49b95f670dee0000707b0fe24d3894ffec56d9e6c49f404878b30e9",
    "verus_builtin_macros": "94dbd5043818524d73436d4dd20a8f67f8f8c13dc00d2662d643ce994ff2dbb5",
    "verus_state_machines_macros": "36b7a87f62a49719385cad07ad58ad9d17af29642dd331a5cdc25eba2423b716",
    "verus_prettyplease": "2b2cf0618d8d5ed0cde78122effaf56f5be0a0d0e0f9066735fa9f17d6ba6a4a",
    "verus_syn": "461620a5ec0fb547ba398e42fb25a017bd8764798a32099eed73c77dd979ac39",
}
support_features = {
    "vstd": {"default", "std", "alloc"},
    "verus_syn": {"clone-impls", "default", "derive", "extra-traits", "full", "parsing",
                  "printing", "proc-macro", "visit", "visit-mut"},
}
tests = {cli: ("package",), sim: ("gemm", "attention"),
         author: ("function",), typed: ("fragments", "grid", "guard", "loops", "scalar", "transfer", "wgmma")}

def require(condition, error):
    if not condition:
        sys.exit(f"TCB AUDIT FAILED: {error}")

for name in (author, macros, typed):
    root = roots[name]
    conf = root / "clippy.toml"
    require(conf.is_file() and not (root / ".clippy.toml").exists(), f"{root}: missing or ambiguous author lint policy")
    policy = tomllib.loads(conf.read_text())
    for kind, paths_required in {
        "disallowed-types": {"std::collections::HashMap", "std::collections::HashSet", "std::hash::RandomState",
                             "std::collections::hash_map::RandomState", "std::time::Instant", "std::time::SystemTime"},
        "disallowed-methods": {"std::time::Instant::now", "std::time::SystemTime::now", "std::time::SystemTime::elapsed"},
    }.items():
        paths_present = {entry["path"] for entry in policy.get(kind, [])}
        require(paths_required <= paths_present, f"{conf}: incomplete author lint policy for {kind}")

inventory = (core, core.parent / "verimath", roots[sim])
physical = {m for root in inventory for m in root.rglob("Cargo.toml")}
expected = {root / "Cargo.toml" for root in paths}
require(physical == expected, f"unexpected or missing manifests: {sorted(physical ^ expected)}")
workspace = tomllib.loads(Path("../Cargo.toml").read_text())
config = Path("../.cargo")
require(not {"patch", "replace"} & workspace.keys() and not config.exists() and not config.is_symlink(),
        "Cargo source overrides are not audited")
declared = workspace["workspace"]["dependencies"]
for key in pins:
    require(declared.get(key) == "=" + version, f"expected exact crates.io pin for {key}: ={version}")
for key, dep in declared.items():
    require(not key.startswith(("verimath", "verikernel")) or key in roots, f"unknown workspace dependency {key}")
    require(key in pins or (key not in checksums and
            not (isinstance(dep, dict) and dep.get("package") in checksums)),
            f"unexpected Verus support dependency or alias: {key}")

# Diagnose a corrupt or substituted lock before Cargo can fail for unrelated
# reasons. A matching entry alongside a second copy must not suffice.
locked = tomllib.loads(Path("../Cargo.lock").read_text())["package"]
for key, checksum in checksums.items():
    entries = [p for p in locked if p["name"] == key]
    require(len(entries) == 1, f"expected one locked package for {key}")
    entry = entries[0]
    require(entry.get("source") == registry and "replace" not in entry, f"expected crates.io source for {key}")
    require(entry["version"] == version, f"unexpected locked version for {key}")
    require(entry.get("checksum") == checksum, f"unexpected locked checksum for {key}")

metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--offline", "--locked", "--no-deps", "--format-version=1",
]))
packages = {Path(p["manifest_path"]): p for p in metadata["packages"]}
targets = {}
for manifest, pkg in packages.items():
    if pkg["name"].startswith(("verimath", "verikernel")) or any(manifest.is_relative_to(r) for r in inventory):
        require(manifest.parent == roots.get(pkg["name"]), f"{manifest}: unexpected member {pkg['name']}")
    require(not any(dep["name"] == sim for dep in pkg["dependencies"]), f"{manifest}: {sim} must have no dependents")
    for dep in pkg["dependencies"]:
        if pkg["name"] in roots and dep["name"] in roots:
            permitted = allowed[pkg["name"]] if dep["kind"] is None else set()
            if pkg["name"] == sim and dep["kind"] == "dev":
                permitted = {typed}
            elif pkg["name"] == cli and dep["kind"] == "dev":
                permitted = {author, typed}
            require(dep["name"] in permitted, f"{manifest}: forbidden local edge to {dep['name']}")
        if dep["name"] in checksums or dep["rename"] in checksums:
            require(dep["name"] in pins and not dep["rename"] and dep["source"] == registry
                    and dep["req"] == "=" + version and dep["uses_default_features"] and not dep["features"]
                    and not dep["optional"] and not dep["target"] and dep["kind"] is None,
                    f"{manifest}: forbidden Verus support dependency or features: {dep}")

# --no-deps checks declarations even when a mutation would invalidate the
# lock. Separately check Cargo's actual package IDs and unified features.
graph = json.loads(subprocess.check_output([
    "cargo", "metadata", "--offline", "--locked", "--all-features", "--format-version=1",
]))
nodes = {n["id"]: n for n in graph["resolve"]["nodes"]}
for key in checksums:
    matches = [p for p in graph["packages"] if p["name"] == key]
    require(len(matches) == 1 and matches[0]["source"] == registry and matches[0]["version"] == version,
            f"unexpected resolved package for {key}")
    node = nodes[matches[0]["id"]]
    require(set(node["features"]) == support_features.get(key, set()),
            f"unexpected resolved features for {key}: {node['features']}")

# Resolve build, test, optional and platform-specific edges, not just the host graph.
def isolated_cargo_env(base_dir, slot):
    cargo_home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    if not (cargo_home / "registry").exists():
        return None
    isolated = Path(base_dir) / f"cargo_{slot}"
    isolated.mkdir()
    for entry in ("bin", "env", "git", "registry"):
        src = cargo_home / entry
        if src.exists():
            (isolated / entry).symlink_to(src)
    env = os.environ.copy()
    env["CARGO_HOME"] = str(isolated)
    return env

def tree(env, name, *args):
    proc = subprocess.run([
        "cargo", "tree", "--offline", "--locked", "--target", "all", "-p", name,
        "--prefix", "none", "--format", "{p}|{f}", *args,
    ], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        return (proc.returncode, proc.stderr)
    return (0, proc.stdout.splitlines())

def tree_lines(fut):
    rc, data = fut.result()
    if rc != 0:
        sys.stderr.write(data)
        sys.exit(rc)
    return data

with tempfile.TemporaryDirectory() as cargo_tmp, ThreadPoolExecutor(max_workers=12) as pool:
    vstd_fut = pool.submit(tree, isolated_cargo_env(cargo_tmp, "vstd"), "vstd", "--edges", "normal,dev,build")
    root_tree_futs = {
        name: pool.submit(tree, isolated_cargo_env(cargo_tmp, idx), name, "--all-features", "--edges", "normal,dev,build")
        for idx, name in enumerate(roots)
    }

    vstd = {line.split("|")[0] for line in tree_lines(vstd_fut)}
    for name, root in roots.items():
        manifest = root / "Cargo.toml"
        doc = tomllib.loads(manifest.read_text())
        pkg = packages.get(manifest)
        require(pkg and pkg["name"] == name, f"{manifest}: expected workspace package {name}")
        require(not pkg["features"] and doc.keys() <= {"package", "lib", "bin", "dependencies", "dev-dependencies", "lints"}
                and doc["package"].keys() <= {"name", "version", "edition", "description", "metadata"},
                f"{manifest}: unexpected features, build, target or package settings")
        verus = {"verus": {"verify": True}} if name in verified else None
        require(pkg["metadata"] == verus and (not verus or pkg["metadata"]["verus"]["verify"] is True),
                f"{manifest}: expected metadata {verus}")
        lib = name.replace("-", "_")
        bins = [{"name": "verikernel", "path": "src/main.rs"}] if name == cli else []
        library = doc.get("lib", {})
        valid_lib = library == {"proc-macro": True} if name == macros else library.keys() <= {"name"}
        require(valid_lib and doc.get("bin", []) == bins, f"{manifest}: custom target")
        kind = "proc-macro" if name == macros else "lib"
        entries = {(kind, lib, root / "src/lib.rs")}
        if name == cli:
            entries.add(("bin", "verikernel", root / "src/main.rs"))
        entries.update(("test", t, root / f"tests/{t}.rs") for t in tests.get(name, ()))
        for target in pkg["targets"]:
            path = Path(target["src_path"])
            entry = (target["kind"][0], target["name"], path)
            require(entry in entries and target["test"], f"{manifest}: unexpected Cargo target {entry}")
            entries.remove(entry)
            targets[path] = set()
        require(not entries, f"{manifest}: missing targets {entries}")

        dev = {typed, "sha2"} | serde if name == sim else ({author, typed} if name == cli else set())
        direct = {None: allowed[name], "dev": dev}
        for dep in pkg["dependencies"]:
            key = dep["name"]
            expected_features = features.get(key, set())
            if (name, key) == (macros, "syn"):
                expected_features = {"full", "parsing", "printing", "proc-macro"}
            if name == macros:
                require(dep["req"] == ("^2" if key == "syn" else "^1"),
                        f"{manifest}: unexpected macro dependency version: {dep}")
            require(key in direct.get(dep["kind"], set()) and not dep["optional"] and not dep["target"] and not dep["rename"]
                    and set(dep["features"]) == expected_features
                    and dep["uses_default_features"] == (key != "syn"),
                    f"{manifest}: forbidden dependency or features: {dep}")
            source = str(roots[key]) if key in roots else registry
            require((dep.get("path") or dep["source"]) == source, f"{manifest}: expected {key} from {source}")
        deps = {dep["name"] for dep in pkg["dependencies"]}
        require(deps == allowed[name] | dev, f"{manifest}: expected dependencies {sorted(allowed[name] | dev)}")

        permitted = {name} | deps
        pending = list(deps & roots.keys())
        while pending:
            for key in allowed[pending.pop()] - permitted:
                permitted.add(key)
                if key in roots:
                    pending.append(key)
        for line in tree_lines(root_tree_futs[name]):
            key = line.split()[0]
            if key in permitted:
                continue
            external = line.split("|")[0]
            require((name not in verified or external in vstd)
                    and " (/" not in external
                    and not re.search(r"cuda|cvc[0-9]|^veri(cache|kernel|math|engine)|^(rand|getrandom)$", key, re.I),
                    f"{manifest}: forbidden package in dependency tree: {key}")

# Match every physical Rust source, including hidden files. The generated API
# header is not a Rust module; check it separately against rustdoc JSON.
rust = {p for root in inventory for p in root.rglob("*.rs")} - {roots[typed] / "PUBLIC_API.rs"}
source_dirs = [p / "src" for p in paths] + [roots[k] / "tests" for k in tests]
# The consumer is built as a separate Cargo root by portable-rust.sh. It
# imports both author and checker; neither is a dependency of the other.
consumer = core / "scripts/consumer/main.rs"
targets[consumer] = set()
# The same math module is compiled as src/lib.rs by the downstream package.
# Its integration-test parent cannot supply crate-level lints in that role.
targets[roots[author] / "tests/attention/mod.rs"] = set()
source_dirs.extend([consumer, consumer.with_name("warpgroup.rs"), consumer.with_name("transfer.rs"),
                    consumer.with_name("causal.rs")])
scan_threads = os.environ.get("VERIKERNEL_AUDIT_THREADS", "0")
scan = ["ast-grep", "scan", "--custom-languages", "allow", "-c", "sgconfig.yml", "-j", scan_threads]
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
with ThreadPoolExecutor(max_workers=2) as pool:
    coverage_fut = pool.submit(subprocess.check_output, [
        *scan, "--inline-rules", "{id: coverage, language: verus, severity: info, rule: {kind: source_file}}",
        "--files-with-matches", "--no-ignore", "hidden", "--no-ignore", "vcs", "--no-ignore", "dot",
        "--no-ignore", "global", "--no-ignore", "exclude", *source_dirs,
    ], text=True)
    attrs_fut = pool.submit(subprocess.check_output, [
        *scan, "--inline-rules", root_attrs, "--json=compact", *targets,
    ])
    uncovered = rust ^ set(map(Path, coverage_fut.result().splitlines()))
    require(not uncovered, f"incomplete Rust AST coverage or unexpected source path: {sorted(uncovered)}")
    attrs = json.loads(attrs_fut.result())
for attr in attrs:
    targets[Path(attr["file"])].add(attr["text"])
for path, attrs in targets.items():
    for lint in ("#![forbid(unsafe_code)]", "#![deny(clippy::disallowed_types, clippy::disallowed_methods)]"):
        if lint not in attrs:
            sys.exit(f"TCB AUDIT FAILED: {path}: missing {lint}")
PY

# Scan the roots and both complete subtrees, not just the linked files.
# A verification-only impl could change method resolution in production code.
suites=(check/src/effects_tests.rs ../verimath/check/src/opspec_proof_tests.rs)
for file in "${suites[@]}" \
  check/src/effects_tests/{copy,copy/execution,copy/formation,copy/grid,copy/math,copy/vector,fma,fma/execution,fma/math,shared}.rs \
  ../verimath/check/src/opspec_proof_tests/{cancel,const_out,empty_undef,multi_exec,multi_wf,protected_inout,quantize_cast,quantized_ids,shared}.rs; do
  [[ -f $file ]] || { echo "TCB AUDIT FAILED: missing private proof suite file: $file" >&2; exit 1; }
done
for dir in "${suites[@]%.rs}"; do
  if [[ -d $dir ]]; then suites+=("$dir"); fi
done

audit_tmp=$(mktemp -d)
audit_pids=()
audit_logs=()
cleanup_audit() {
  for pid in "${audit_pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  rm -rf "$audit_tmp"
}
trap cleanup_audit EXIT

run_check() {
  local log="$audit_tmp/job_${#audit_pids[@]}.log"
  audit_logs+=("$log")
  "$@" >"$log" 2>&1 &
  audit_pids+=($!)
}

# Check source references as well as resolved packages (including renamed dependencies).
# These are intentionally textual checks: even a comment can carry a scanner
# suppression. Only ripgrep's no-match status is clean, not a read error.
reject_matches() {
  if rg -j 1 -ain --no-ignore --hidden "$@"; then
    echo "TCB AUDIT FAILED: forbidden references above" >&2
    exit 1
  else
    [[ $? == 1 ]] || exit 1
  fi
}

# Peer traffic is direct NVLink P2P through peer pointer tables. Multicast and
# in-switch reduction instructions, which veriengine-cuda rejects in SASS, must
# not enter the models, encoder, checker, authoring API or CLI either.
reject_multicast() {
  if rg -j 1 -ain --no-ignore --hidden -g '*.rs' '\bmultimem\b|\b(ld|st|red|atom)gmc\b' "$@"; then
    echo 'TCB AUDIT FAILED: multicast or in-switch reduction instruction' >&2
    exit 1
  else
    [[ $? == 1 ]] || exit 1
  fi
}

# Keep file discovery consistent with the coverage scan above. Running a rule
# with default ignore filters could silently skip a file counted as covered.
scan_args=(--custom-languages allow -c sgconfig.yml -j "${VERIKERNEL_AUDIT_THREADS:-0}" --no-ignore hidden --no-ignore vcs --no-ignore dot --no-ignore global --no-ignore exclude)
scan() {
  ast-grep scan "${scan_args[@]}" --error -r "$@"
}

# Keep each private proof suite reachable from its own verified checker.
# verified-attributes restricts the shape of each conditional declaration.
# That local rule cannot detect a missing declaration or one copied into a
# disconnected file. Compare the entire sorted list and check every path:
# order is immaterial, but a duplicate or an empty result must fail.
verus_only='
id: verus-only
language: verus
severity: info
rule:
  kind: declaration_with_attrs
  has:
    kind: attribute_item
    has: {kind: attribute, regex: "^cfg\\(verus_only\\)$"}
'
check_verus_only() {
  if ! ast-grep scan "${scan_args[@]}" --inline-rules "$verus_only" --json=compact "${verified[@]/%//src}" |
    jq -e 'map([.file, .text]) | sort == [
      ["../verimath/check/src/lib.rs", "#[cfg(verus_only)]\nmod opspec_proof_tests;"],
      ["check/src/lib.rs", "#[cfg(verus_only)]\nmod effects_tests;"]
    ]' >/dev/null; then
    echo 'TCB AUDIT FAILED: expected only the two private proof suites in their respective checker roots' >&2
    exit 1
  fi
}

# Only the nineteen private out-of-line declarations may link suite modules.
# Check the declaring file as well as the text. Both copy and fma declare
# a module named math; two occurrences alone would not establish both links.
suite_modules='
id: suite-modules
language: verus
severity: info
rule:
  kind: declaration_with_attrs
  has: {kind: mod_item}
'
check_suite_modules() {
  if ! ast-grep scan "${scan_args[@]}" --inline-rules "$suite_modules" --json=compact "${suites[@]}" |
    jq -e 'map([.file, .text]) | sort == [
      ["../verimath/check/src/opspec_proof_tests.rs", "mod cancel;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod const_out;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod empty_undef;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod multi_exec;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod multi_wf;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod protected_inout;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod quantize_cast;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod quantized_ids;"],
      ["../verimath/check/src/opspec_proof_tests.rs", "mod shared;"],
      ["check/src/effects_tests.rs", "mod copy;"],
      ["check/src/effects_tests.rs", "mod fma;"],
      ["check/src/effects_tests.rs", "mod shared;"],
      ["check/src/effects_tests/copy.rs", "mod execution;"],
      ["check/src/effects_tests/copy.rs", "mod formation;"],
      ["check/src/effects_tests/copy.rs", "mod grid;"],
      ["check/src/effects_tests/copy.rs", "mod math;"],
      ["check/src/effects_tests/copy.rs", "mod vector;"],
      ["check/src/effects_tests/fma.rs", "mod execution;"],
      ["check/src/effects_tests/fma.rs", "mod math;"]
    ]' >/dev/null; then
    echo 'TCB AUDIT FAILED: unexpected or missing private proof suite module declaration' >&2
    exit 1
  fi
}

run_check reject_matches -g '*.rs' -g Cargo.toml 'cvc[0-9]|\bverikernel[-_](core|spec[-_]io|synth|dsl)\b|(verikernel|\.\.)/(core|verifier)\b|vkir|\bproof\.json\b|\bharvest_[a-z0-9_]+|ast-grep-ignore' "${crates[@]}" scripts/consumer
# Verified roots, math author, and CLI production sources must not consume the typed DSL.
run_check reject_matches -g '*.rs' -g Cargo.toml '\bverikernel::' "${verified[@]}" cli/src ../verimath
run_check reject_matches -g '*.rs' '\b(veri(kernel|math)[-_]check|verikernel[-_](cli|dsl|sim))\b' dsl
# Rejection tests may mention obsolete CLI flags.
run_check reject_matches -g '*.rs' -e '--(lifted|ir|proof)\b' cli/src
run_check reject_matches -g '*.rs' -g Cargo.toml '\bverikernel[-_]sim\b|(verikernel|\.\.)/sim\b|\bptx-sim\b' "${verified[@]}" cli
run_check reject_matches -g '*.rs' '\b(veri(kernel|math)[-_]check|verikernel[-_](cli|dsl|format))\b' ../tools/ptx-sim
run_check reject_matches -g '*.rs' '\bverikernel[-_](spec[-_]model|hardware[-_]numerics|ptx[-_]semantics|certified)\b' "${sources[@]}"
run_check reject_matches -g '*.rs' '\bverikernel[-_](model|check|format|cli|dsl|sim)\b' ../verimath
run_check reject_multicast ../verimath/model/src ../verimath/check/src ../verimath/api/src ../verimath/api/tests ../verimath/macros/src model/src format/src check/src dsl/src dsl/tests cli/src cli/tests scripts/consumer

run_check scan rules/spec-purity.yml "${specs[@]/%//src}"
for rule in no-assume-admit-truncate no-external-escape no-external-body no-unverified-code verified-attributes; do
  run_check scan "rules/$rule.yml" "${verified[@]/%//src}"
done
run_check check_verus_only
run_check scan rules/private-proof-suites.yml "${suites[@]}"
run_check check_suite_modules

# Integration tests are separate targets, not production code. The last
# three rules also cover them: test code must not load unchecked sources,
# introduce unsafe operations or weaken the required Clippy settings.
run_check scan rules/no-panicking-stubs.yml "${crates[@]/%//src}"
run_check scan ../veriengine/rules/no-model-or-buffer-literals.yml "${crates[@]/%//src}"
run_check scan rules/no-code-injection.yml "${sources[@]}"
run_check scan rules/no-unsafe.yml "${sources[@]}"
run_check scan rules/no-allow-disallowed-lint.yml "${sources[@]}"

failed=0
for i in "${!audit_pids[@]}"; do
  if ! wait "${audit_pids[$i]}"; then
    cat "${audit_logs[$i]}" >&2
    failed=1
  fi
done
audit_pids=()
if [[ $failed -ne 0 ]]; then
  exit 1
fi
python3 dsl/gen_dsl_api.py check ..

# This is a reading inventory, not a measure of proof coverage. The audit
# relies on the pinned parsers. It cannot prove that Verus and ordinary Rust
# resolve names identically, that the formulas express the intended operator,
# or that the numerical profiles describe the device.
printf '\nHuman-Auditable TCB Summary (Rust source lines, including comments and blanks)\n'
for dir in "${specs[@]/%//src}"; do
  read -r lines files digest < <(python3 - "$dir" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
rs_files = sorted(root.rglob("*.rs"), key=lambda p: p.relative_to(root).as_posix())
h = hashlib.sha256()
lines = 0
for p in rs_files:
    rel = p.relative_to(root).as_posix().encode("utf-8")
    data = p.read_bytes()
    lines += data.count(b"\n")
    h.update(rel + b"\0" + str(len(data)).encode("ascii") + b"\0" + data + b"\0")
print(lines, len(rs_files), h.hexdigest())
PY
  )
  printf '  Specification   %-28s %6d lines  %3d files  sha256:%s\n' "$dir" "$lines" "$files" "$digest"
done
echo 'TCB audit OK: five verified roots, two declarative models, isolated authors, CLI and simulator.'
