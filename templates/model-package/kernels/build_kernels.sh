#!/usr/bin/env bash
# Build the checked entries once. The shared object embeds the same step bytes.
set -euo pipefail
kernel_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target_sm="${1:-sm_120}"
out="${2:-$kernel_dir/build/$target_sm}"
case "$target_sm" in
    sm_90|sm_90a|sm_120|sm_120a) ;;
    *) echo "Unsupported target $target_sm" >&2; exit 2 ;;
esac

author="${VERIKERNEL_TEMPLATE_ROOT:-$kernel_dir/../../kernel}"
cargo run --offline --locked --release --manifest-path "$author/Cargo.toml" \
    --target-dir "$author/../../target/template-build" -- model "$target_sm" "$out"

(
    cd "$out"
    python3 - "$target_sm" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

names = {
    "half": "toy_init_kernels",
    "add_halves": "toy_kernels",
    "add_halves_reverse": "toy_kernels_alt",
}
catalog = json.loads(Path("catalog.json").read_bytes())
files = []
for entry, record in catalog.items():
    digest = record["sha256"]
    data = Path(digest).read_bytes()
    if record["target_sm"] != sys.argv[1] or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"invalid certified artifact for {entry}")
    path = Path(names.get(entry, entry) + ".cubin")
    path.write_bytes(data)
    files.append(path)

library = Path("libtoy_kernels.so")
with tempfile.TemporaryDirectory(dir=".") as work:
    step = Path(work) / "step.fatbin"
    obj = Path(work) / "step.o"
    arch = sys.argv[1].removeprefix("sm_")
    subprocess.run(["fatbinary", f"--create={step}", "--compress-mode=none",
                    f"--image3=kind=elf,sm={arch},file=toy_kernels.cubin"], check=True)
    subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64",
                    "--rename-section", ".data=.nv_fatbin,alloc,load,readonly,data,contents",
                    "step.fatbin", "step.o"], cwd=work, check=True)
    subprocess.run(["ld", "-shared", "--build-id=none", "-o", library, obj], check=True)
files.append(library)
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
Path("manifest.json").write_text(json.dumps({"target_sm": sys.argv[1], **hashes}, indent=2) + "\n")
Path("artifacts.sha256").write_text("".join(f"{sha}  {name}\n" for name, sha in hashes.items()))
PY
    cmp "$kernel_dir/$target_sm.sha256" artifacts.sha256
    sha256sum --check --strict "$kernel_dir/$target_sm.sha256"
)
echo "Verified artifacts for $target_sm in $out"
