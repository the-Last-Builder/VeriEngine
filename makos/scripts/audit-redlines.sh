#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$ROOT"

rules=(
  no-unsafe
  no-cuda-dep
  no-vericache-internals
  no-hashmap-hashset
  no-wall-clock
  no-model-or-buffer-literals
)

# 1. Resolve workspace metadata strictly with --locked and auto-discover all pure-CPU makos crates
#    (every workspace member under makos/ except explicitly non-CPU crates `makos-cuda` / `makos-serve`).
metadata_json="$(cd "$REPO_ROOT" && cargo metadata --format-version 1 --locked)"

mapfile -t discovered < <(
  python3 - "$REPO_ROOT" 3<<<"$metadata_json" <<'PY'
import json
import os
import pathlib
import sys

repo_root = pathlib.Path(sys.argv[1]).resolve()
makos_root = (repo_root / "makos").resolve()
non_cpu_packages = {"makos-cuda", "makos-cli", "makos-serve"}

with os.fdopen(3, "r", encoding="utf-8") as meta_fd:
    metadata = json.load(meta_fd)

workspace_members = set(metadata["workspace_members"])
found = []
for pkg in metadata["packages"]:
    if pkg["id"] not in workspace_members:
        continue
    manifest_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent
    try:
        rel = manifest_dir.relative_to(makos_root)
    except ValueError:
        continue
    if pkg["name"] in non_cpu_packages:
        continue
    found.append((pkg["name"], rel.as_posix()))

if not found:
    print("MAKOS REDLINE AUDIT FAILED: no pure-CPU makos crates discovered", file=sys.stderr)
    sys.exit(1)

for name, rel in sorted(found):
    print(f"{name}\t{rel}")
PY
)

cpu_packages=()
cpu_crates=()
for entry in "${discovered[@]}"; do
  IFS=$'\t' read -r pkg_name rel_dir <<<"$entry"
  cpu_packages+=("$pkg_name")
  cpu_crates+=("$rel_dir")
done

# 2. Run all ast-grep redline rules across every discovered pure-CPU makos crate.
for rule in "${rules[@]}"; do
  ast-grep scan -c sgconfig.yml -r "rules/${rule}.yml" "${cpu_crates[@]}"
done

# 3. Audit resolved Cargo dependency graph, active features, build scripts, every Cargo target
#    entry file (`#![forbid(unsafe_code)]`), and crate-local `clippy.toml` invariants.
python3 - "$REPO_ROOT" "${cpu_crates[@]}" -- "${cpu_packages[@]}" 3<<<"$metadata_json" <<'PY'
import json
import os
import pathlib
import re
import sys

argv = sys.argv[1:]
repo_root = pathlib.Path(argv[0])
sep = argv.index("--")
crate_dirs = argv[1:sep]
pkg_names = argv[sep + 1 :]

with os.fdopen(3, "r", encoding="utf-8") as meta_fd:
    metadata = json.load(meta_fd)
failures = []

forbidden_direct_deps = {
    "vericache-core",
    "vericache-transfer",
    "vericache-transfer-core",
    "vericache-kernel",
    "vericache-foundation",
    "makos-cuda",
    "cudarc",
    "cuda-sys",
    "cublas-sys",
    "nccl-sys",
    "cupti-sys",
}

forbidden_transitive_cuda_crates = {
    "makos-cuda",
    "cudarc",
    "cuda-sys",
    "cublas-sys",
    "nccl-sys",
    "cupti-sys",
}

packages_by_name = {p["name"]: p for p in metadata["packages"]}
packages_by_id = {p["id"]: p for p in metadata["packages"]}
resolve_nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}

# Verify root workspace declares vericache with default-features = false.
root_cargo = (repo_root / "Cargo.toml").read_text()
if not re.search(r'vericache\s*=\s*\{[^}]*default-features\s*=\s*false', root_cargo, re.S):
    failures.append("root Cargo.toml must declare `vericache` with `default-features = false`")

for pkg_name in pkg_names:
    pkg = packages_by_name.get(pkg_name)
    if pkg is None:
        failures.append(f"cargo metadata missing expected package `{pkg_name}`")
        continue

    # Check direct dependencies (catches `[dependencies.foo]`, renamed crates, etc.).
    for dep in pkg["dependencies"]:
        dep_name = dep["name"]
        if dep_name in forbidden_direct_deps:
            failures.append(f"{pkg_name}: forbidden direct dependency `{dep_name}`")
        if dep_name == "vericache":
            if dep.get("uses_default_features", True):
                failures.append(
                    f"{pkg_name}: `vericache` dependency must have `default-features = false`"
                )
            if "cuda" in dep.get("features", []):
                failures.append(f"{pkg_name}: must not enable `vericache/cuda` feature")

    # Check build scripts and `#![forbid(unsafe_code)]` on every Cargo target entry file
    # (including custom `[[bin]]`, `[[test]]`, `[[bench]]`, or `[[example]]` paths).
    for target in pkg["targets"]:
        kinds = set(target.get("kind", []))
        src_path = pathlib.Path(target["src_path"])
        if "custom-build" in kinds:
            failures.append(f"{pkg_name}: custom build script `{src_path}` is forbidden")
            continue
        if src_path.suffix == ".rs" and src_path.exists():
            src_text = src_path.read_text(encoding="utf-8")
            if not re.search(r"(?m)^\s*#!\[forbid\(unsafe_code\)\]\s*$", src_text):
                failures.append(
                    f"{src_path}: missing active `#![forbid(unsafe_code)]` crate attribute"
                )

    # Walk resolved transitive dependency closure for this pure-CPU package.
    visited = set()
    stack = [pkg["id"]]
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        node = resolve_nodes.get(nid)
        if node is None:
            continue
        cur_pkg = packages_by_id.get(nid)
        if cur_pkg is not None:
            cname = cur_pkg["name"]
            if cname in forbidden_transitive_cuda_crates:
                failures.append(f"{pkg_name}: forbidden transitive CUDA dependency `{cname}`")
        for dep_edge in node.get("deps", []):
            stack.append(dep_edge["pkg"])

# Static directory-level manifest & clippy.toml invariants per pure-CPU crate.
for crate in crate_dirs:
    crate_dir = repo_root / "makos" / crate
    if (crate_dir / "build.rs").exists():
        failures.append(f"{crate_dir}/build.rs: build scripts are forbidden in pure-CPU crates")

    clippy_toml = crate_dir / "clippy.toml"
    if not clippy_toml.exists():
        failures.append(f"{clippy_toml}: missing crate-local clippy.toml")
    else:
        clippy_text = clippy_toml.read_text(encoding="utf-8")
        for banned in (
            "std::collections::HashMap",
            "std::collections::HashSet",
            "std::hash::RandomState",
            "std::time::SystemTime",
            "std::time::Instant",
        ):
            if banned not in clippy_text:
                failures.append(f"{clippy_toml}: missing disallowed-types entry for `{banned}`")

if failures:
    print("MAKOS REDLINE AUDIT FAILED:", file=sys.stderr)
    for item in failures:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)

print(
    f"makos redline audit OK: {len(crate_dirs)} pure-CPU crates verified via ast-grep and cargo metadata ({', '.join(pkg_names)})"
)
PY

# 4. Verify per-package resolved feature trees (normal + dev + build) have ZERO `cuda` features enabled on VeriCache crates.
for pkg in "${cpu_packages[@]}"; do
  tree_out="$(cd "$REPO_ROOT" && cargo tree -p "$pkg" --edges normal,dev,build --format '{p} [{f}]')"
  if printf '%s\n' "$tree_out" | grep -Eq 'vericache(-core|-transfer)? v[^[]+\[[^]]*\bcuda\b'; then
    echo "MAKOS REDLINE AUDIT FAILED: package $pkg resolves a vericache crate with feature 'cuda'" >&2
    exit 1
  fi
done

# 5. Audit `makos-cuda` boundary invariants if present in workspace:
#    - Zero VeriCache internals, zero HashMap/HashSet, zero hardcoded model/buffer literals
#    - Zero build.rs / zero build-time CUDA/cuBLAS/NCCL/CUPTI linkage across the entire resolved
#      workspace dependency closure (`vericache/cuda` is allowed ONLY in `makos-cuda` because
#      `vericache-transfer` loads `libcuda.so.1` strictly via runtime `dlopen`)
#    - Every `unsafe` block / `unsafe impl` in `makos/cuda/src/` has an immediately preceding `// SAFETY:` comment
if [[ -d "$ROOT/cuda" ]]; then
  for rule in no-vericache-internals no-hashmap-hashset no-model-or-buffer-literals no-dynamic-cuda-alloc; do
    ast-grep scan -c sgconfig.yml -r "rules/${rule}.yml" cuda
  done

  # Confine raw CUDA allocation, VMM mapping, and host-pinning symbols strictly to
  # `makos/cuda/src/sys.rs` and `makos/cuda/src/memory.rs` (every other file under `makos/cuda/`,
  # including integration tests, must allocate through ResidentResources / Engine / VeriCache).
  mapfile -t cuda_non_allocator_rs < <(
    find "$ROOT/cuda" -type f -name '*.rs' \
      ! -path "$ROOT/cuda/src/sys.rs" \
      ! -path "$ROOT/cuda/src/memory.rs" \
      ! -path '*/target/*' | sort
  )
  if (( ${#cuda_non_allocator_rs[@]} == 0 )); then
    echo "MAKOS-CUDA REDLINE AUDIT FAILED: no non-allocator Rust files discovered under makos/cuda" >&2
    exit 1
  fi
  ast-grep scan -c sgconfig.yml -r "rules/no-raw-cuda-alloc.yml" "${cuda_non_allocator_rs[@]}"

  python3 - "$REPO_ROOT" 3<<<"$metadata_json" <<'PY'
import json
import os
import pathlib
import re
import sys

repo_root = pathlib.Path(sys.argv[1])
cuda_dir = repo_root / "makos" / "cuda"
with os.fdopen(3, "r", encoding="utf-8") as meta_fd:
    metadata = json.load(meta_fd)

failures = []
pkg = next((p for p in metadata["packages"] if p["name"] == "makos-cuda"), None)
if pkg is None:
    failures.append("cargo metadata missing package `makos-cuda`")
else:
    forbidden_cuda_build_deps = {
        "vericache-core",
        "vericache-transfer",
        "vericache-transfer-core",
        "vericache-kernel",
        "vericache-foundation",
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
    }
    for dep in pkg["dependencies"]:
        dname = dep["name"]
        if dname in forbidden_cuda_build_deps:
            failures.append(f"makos-cuda: forbidden direct dependency `{dname}`")
        if dname == "vericache":
            if dep.get("uses_default_features", True):
                failures.append("makos-cuda: `vericache` dependency must have `default-features = false`")
    for target in pkg["targets"]:
        if "custom-build" in set(target.get("kind", [])):
            failures.append(f"makos-cuda: custom build script `{target['src_path']}` is forbidden (runtime dlopen only)")

if (cuda_dir / "build.rs").exists():
    failures.append("makos/cuda/build.rs: build scripts are forbidden in makos-cuda")

clippy_toml = cuda_dir / "clippy.toml"
if not clippy_toml.exists():
    failures.append("makos/cuda/clippy.toml: missing crate-local clippy.toml")
else:
    ctext = clippy_toml.read_text(encoding="utf-8")
    for banned in (
        "std::collections::HashMap",
        "std::collections::HashSet",
        "std::hash::RandomState",
    ):
        if banned not in ctext:
            failures.append(f"makos/cuda/clippy.toml: missing disallowed-types entry for `{banned}`")

# Verify no build-time CUDA/cuBLAS/NCCL/CUPTI #[link(...)] or cargo:rustc-link-lib directives
# appear anywhere in `makos/cuda/` or any workspace crate reachable from `makos-cuda` (including
# `vericache-transfer` and `vericache/api`), ensuring CPU-only hosts compile and link cleanly.
forbidden_link_re = re.compile(
    r'#\[(?:cfg_attr\s*\([^)]*,\s*)?link\s*\([^)]*(?:cuda|cudart|cublas|nccl|cupti)[^)]*\)',
    re.I,
)
forbidden_cargo_link_re = re.compile(
    r'cargo:rustc-link-(?:lib|arg)\s*=\s*[^\n"]*(?:cuda|cudart|cublas|nccl|cupti)',
    re.I,
)
packages_by_id = {p["id"]: p for p in metadata["packages"]}
resolve_nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
workspace_members = set(metadata["workspace_members"])
forbidden_transitive_sys = {
    "cudarc",
    "cuda-sys",
    "cublas-sys",
    "nccl-sys",
    "cupti-sys",
}
reachable_ws_dirs = []
if pkg is not None:
    visited = set()
    stack = [pkg["id"]]
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        p = packages_by_id.get(nid)
        if p is not None:
            if p["name"] in forbidden_transitive_sys:
                failures.append(
                    f"makos-cuda: forbidden transitive build-time CUDA crate `{p['name']}` (runtime dlopen only)"
                )
            if nid in workspace_members:
                reachable_ws_dirs.append((p["name"], pathlib.Path(p["manifest_path"]).resolve().parent))
        node = resolve_nodes.get(nid)
        if node is not None:
            for dep_edge in node.get("deps", []):
                stack.append(dep_edge["pkg"])

for wname, wdir in sorted(set(reachable_ws_dirs)):
    for rs_file in sorted(wdir.rglob("*.rs")):
        if any(part in ("target", ".git") for part in rs_file.parts):
            continue
        text = rs_file.read_text(encoding="utf-8")
        if forbidden_link_re.search(text):
            failures.append(
                f"{rs_file.relative_to(repo_root)} ({wname}): forbidden build-time CUDA #[link(...)] attribute (runtime dlopen only)"
            )
        if forbidden_cargo_link_re.search(text):
            failures.append(
                f"{rs_file.relative_to(repo_root)} ({wname}): forbidden build-time CUDA cargo:rustc-link-lib/arg directive (runtime dlopen only)"
            )

# Every `unsafe {` block / `unsafe impl` / `unsafe fn` in makos/cuda/src/ must have an
# immediately preceding `// SAFETY:` comment.
unsafe_re = re.compile(r"\bunsafe\s*(\{|impl\b|fn\b)")
for rs_file in sorted((cuda_dir / "src").rglob("*.rs")):
    text = rs_file.read_text(encoding="utf-8")
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        if unsafe_re.search(line):
            # Look upward across contiguous comment lines immediately preceding this unsafe site,
            # allowing one rustfmt-wrapped `let <pat> =` line immediately before `unsafe {`.
            has_safety = False
            j = idx - 1
            if j >= 0 and lines[j].strip().startswith("let ") and lines[j].strip().endswith("="):
                j -= 1
            while j >= 0:
                prev = lines[j].strip()
                if prev.startswith("// SAFETY:"):
                    has_safety = True
                    break
                if prev.startswith("//") or prev.startswith("#["):
                    j -= 1
                    continue
                break
            if not has_safety:
                failures.append(
                    f"{rs_file.relative_to(repo_root)}:{idx + 1}: missing immediately preceding `// SAFETY:` comment"
                )

if failures:
    print("MAKOS-CUDA REDLINE AUDIT FAILED:", file=sys.stderr)
    for item in failures:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)

print("makos-cuda redline audit OK: runtime-dlopen only across full closure, raw CUDA alloc confined to sys.rs/memory.rs, zero dynamic CUDA alloc, zero vericache internals, all unsafe blocks documented")
PY
fi

# 5b. Audit `makos-cli` boundary invariants if present in workspace:
#     - Zero unsafe (`#![forbid(unsafe_code)]` on every target + ast-grep)
#     - Zero VeriCache internals, zero HashMap/HashSet, zero hardcoded model/buffer literals
#     - Zero build.rs, zero direct CUDA link crates, zero vericache/cuda feature, zero HTTP frontend crates
if [[ -d "$ROOT/cli" ]]; then
  for rule in no-unsafe no-vericache-internals no-hashmap-hashset no-model-or-buffer-literals no-dynamic-cuda-alloc no-raw-cuda-alloc; do
    ast-grep scan -c sgconfig.yml -r "rules/${rule}.yml" cli
  done

  python3 - "$REPO_ROOT" 3<<<"$metadata_json" <<'PY'
import json
import os
import pathlib
import re
import sys

repo_root = pathlib.Path(sys.argv[1])
cli_dir = repo_root / "makos" / "cli"
with os.fdopen(3, "r", encoding="utf-8") as meta_fd:
    metadata = json.load(meta_fd)

failures = []
pkg = next((p for p in metadata["packages"] if p["name"] == "makos-cli"), None)
if pkg is None:
    failures.append("cargo metadata missing package `makos-cli`")
else:
    forbidden_cli_deps = {
        "vericache-core",
        "vericache-transfer",
        "vericache-transfer-core",
        "vericache-kernel",
        "vericache-foundation",
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
        "axum",
        "hyper",
        "tower",
        "vllm-server",
    }
    for dep in pkg["dependencies"]:
        dname = dep["name"]
        if dname in forbidden_cli_deps:
            failures.append(f"makos-cli: forbidden direct dependency `{dname}`")
        if dname == "vericache":
            if dep.get("uses_default_features", True):
                failures.append("makos-cli: `vericache` must set `default-features = false`")
            if "cuda" in dep.get("features", []):
                failures.append("makos-cli: must not enable `vericache/cuda`")
    for target in pkg["targets"]:
        kinds = set(target.get("kind", []))
        src_path = pathlib.Path(target["src_path"])
        if "custom-build" in kinds:
            failures.append(f"makos-cli: custom build script `{src_path}` is forbidden")
            continue
        if src_path.suffix == ".rs" and src_path.exists():
            src_text = src_path.read_text(encoding="utf-8")
            if not re.search(r"(?m)^\s*#!\[forbid\(unsafe_code\)\]\s*$", src_text):
                failures.append(f"{src_path}: missing active `#![forbid(unsafe_code)]` crate attribute")

    # Audit full transitive closure for build-time CUDA linkage crates and HTTP frontend crates.
    packages_by_id = {p["id"]: p for p in metadata["packages"]}
    resolve_nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    workspace_members = set(metadata["workspace_members"])
    forbidden_transitive = {
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
        "axum",
        "hyper",
        "tower",
        "vllm-server",
    }
    forbidden_link_re = re.compile(
        r'#\[(?:cfg_attr\s*\([^)]*,\s*)?link\s*\([^)]*(?:cuda|cudart|cublas|nccl|cupti)[^)]*\)',
        re.I,
    )
    forbidden_cargo_link_re = re.compile(
        r'cargo:rustc-link-(?:lib|arg)\s*=\s*[^\n"]*(?:cuda|cudart|cublas|nccl|cupti)',
        re.I,
    )
    visited = set()
    stack = [pkg["id"]]
    reachable_ws_dirs = []
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        p = packages_by_id.get(nid)
        if p is not None:
            if p["name"] in forbidden_transitive:
                failures.append(f"makos-cli: forbidden transitive dependency `{p['name']}`")
            if nid in workspace_members:
                reachable_ws_dirs.append((p["name"], pathlib.Path(p["manifest_path"]).resolve().parent))
        node = resolve_nodes.get(nid)
        if node is not None:
            for dep_edge in node.get("deps", []):
                stack.append(dep_edge["pkg"])
    for wname, wdir in sorted(set(reachable_ws_dirs)):
        for rs_file in sorted(wdir.rglob("*.rs")):
            if any(part in ("target", ".git") for part in rs_file.parts):
                continue
            text = rs_file.read_text(encoding="utf-8")
            if forbidden_link_re.search(text):
                failures.append(
                    f"{rs_file.relative_to(repo_root)} ({wname}): forbidden build-time CUDA #[link(...)] attribute"
                )
            if forbidden_cargo_link_re.search(text):
                failures.append(
                    f"{rs_file.relative_to(repo_root)} ({wname}): forbidden build-time CUDA cargo:rustc-link-lib/arg directive"
                )

if (cli_dir / "build.rs").exists():
    failures.append("makos/cli/build.rs: build scripts are forbidden in makos-cli")

clippy_toml = cli_dir / "clippy.toml"
if not clippy_toml.exists():
    failures.append("makos/cli/clippy.toml: missing crate-local clippy.toml")
else:
    ctext = clippy_toml.read_text(encoding="utf-8")
    for banned in (
        "std::collections::HashMap",
        "std::collections::HashSet",
        "std::hash::RandomState",
    ):
        if banned not in ctext:
            failures.append(f"makos/cli/clippy.toml: missing disallowed-types entry for `{banned}`")

if failures:
    print("MAKOS-CLI REDLINE AUDIT FAILED:", file=sys.stderr)
    for item in failures:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)

print("makos-cli redline audit OK: zero unsafe, frontend-free, zero direct vericache/cuda, zero vericache internals, zero model/buffer literals")
PY
fi

# 6. Audit starter templates under templates/ (zero unsafe, zero HashMap/HashSet, zero VeriCache
#    internals, zero vericache/cuda links, and crate-local clippy.toml across src + tests).
if [[ -d "$REPO_ROOT/templates/model-package" ]]; then
  for rule in no-unsafe no-hashmap-hashset no-vericache-internals no-dynamic-cuda-alloc no-raw-cuda-alloc; do
    ast-grep scan -c sgconfig.yml -r "rules/${rule}.yml" "$REPO_ROOT/templates/model-package/src" "$REPO_ROOT/templates/model-package/tests"
  done

  python3 - "$REPO_ROOT" 3<<<"$metadata_json" <<'PY'
import json
import os
import pathlib
import re
import sys

repo_root = pathlib.Path(sys.argv[1])
tpl_dir = repo_root / "templates" / "model-package"
with os.fdopen(3, "r", encoding="utf-8") as meta_fd:
    metadata = json.load(meta_fd)

failures = []
pkg = next((p for p in metadata["packages"] if p["name"] == "makos-model-package-template"), None)
if pkg is None:
    failures.append("cargo metadata missing package `makos-model-package-template`")
else:
    forbidden = {
        "vericache-core",
        "vericache-transfer",
        "vericache-transfer-core",
        "vericache-kernel",
        "vericache-foundation",
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
    }
    for dep in pkg["dependencies"]:
        dname = dep["name"]
        if dname in forbidden:
            failures.append(f"makos-model-package-template: forbidden direct dependency `{dname}`")
        if dname == "vericache":
            if dep.get("uses_default_features", True):
                failures.append("makos-model-package-template: `vericache` must set `default-features = false`")
            if "cuda" in dep.get("features", []):
                failures.append("makos-model-package-template: must not enable `vericache/cuda`")

    packages_by_id = {p["id"]: p for p in metadata["packages"]}
    resolve_nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    workspace_members = set(metadata["workspace_members"])
    forbidden_transitive_sys = {
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
    }
    forbidden_link_re = re.compile(
        r'#\[(?:cfg_attr\s*\([^)]*,\s*)?link\s*\([^)]*(?:cuda|cudart|cublas|nccl|cupti)[^)]*\)',
        re.I,
    )
    forbidden_cargo_link_re = re.compile(
        r'cargo:rustc-link-(?:lib|arg)\s*=\s*[^\n"]*(?:cuda|cudart|cublas|nccl|cupti)',
        re.I,
    )
    visited = set()
    stack = [pkg["id"]]
    reachable_ws_dirs = []
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        p = packages_by_id.get(nid)
        if p is not None:
            if p["name"] in forbidden_transitive_sys:
                failures.append(
                    f"makos-model-package-template: forbidden transitive build-time CUDA crate `{p['name']}`"
                )
            if nid in workspace_members:
                reachable_ws_dirs.append((p["name"], pathlib.Path(p["manifest_path"]).resolve().parent))
        node = resolve_nodes.get(nid)
        if node is not None:
            for dep_edge in node.get("deps", []):
                stack.append(dep_edge["pkg"])
    for wname, wdir in sorted(set(reachable_ws_dirs)):
        for rs_file in sorted(wdir.rglob("*.rs")):
            if any(part in ("target", ".git") for part in rs_file.parts):
                continue
            text = rs_file.read_text(encoding="utf-8")
            if forbidden_link_re.search(text):
                failures.append(
                    f"{rs_file.relative_to(repo_root)} ({wname}): forbidden build-time CUDA #[link(...)] attribute"
                )
            if forbidden_cargo_link_re.search(text):
                failures.append(
                    f"{rs_file.relative_to(repo_root)} ({wname}): forbidden build-time CUDA cargo:rustc-link-lib/arg directive"
                )

clippy_toml = tpl_dir / "clippy.toml"
if not clippy_toml.exists():
    failures.append("templates/model-package/clippy.toml: missing template clippy.toml")
else:
    ctext = clippy_toml.read_text(encoding="utf-8")
    for banned in (
        "std::collections::HashMap",
        "std::collections::HashSet",
        "std::hash::RandomState",
    ):
        if banned not in ctext:
            failures.append(f"templates/model-package/clippy.toml: missing disallowed-types entry for `{banned}`")

if failures:
    print("TEMPLATE REDLINE AUDIT FAILED:", file=sys.stderr)
    for item in failures:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)

print("template redline audit OK: zero unsafe, zero HashMap/HashSet, zero direct vericache/cuda, zero VeriCache internals")
PY
fi
