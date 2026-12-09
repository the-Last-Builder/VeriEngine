#!/usr/bin/env python3
"""Mine compiled `.cubin` artifacts (either directly or extracted from ELF `.nv_fatbin` via
`cuobjdump`), store them content-addressed under `blobs/<sha256>`, and emit a `Mined` provenance
`candidate.json` plus a `kernel_index/<family>.toml` entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and index `.cubin` kernels into content-addressed blobs and kernel_index TOML."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--from-cubin",
        type=pathlib.Path,
        help="Path to an existing standalone .cubin file to hash and index.",
    )
    group.add_argument(
        "--from-elf",
        type=pathlib.Path,
        help="Path to a host shared library / binary containing embedded `.nv_fatbin` sections.",
    )
    parser.add_argument("--family", required=True, help="Kernel family name (e.g. starter).")
    parser.add_argument("--upstream", default="local", help="Upstream repository or package label.")
    parser.add_argument("--version", default="0.1.0", help="Upstream package version.")
    parser.add_argument("--license", default="Apache-2.0", help="SPDX license identifier.")
    parser.add_argument("--variant", required=True, help="Unique variant name within the family.")
    parser.add_argument("--entry", required=True, help="Kernel symbol name inside the .cubin.")
    parser.add_argument("--arch", default="sm_120", help="Exact NVIDIA SM tag (e.g. sm_90a, sm_120).")
    parser.add_argument("--block-x", type=int, default=128, help="Block X dimension.")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("blobs"),
        help="Content-addressed blob storage directory.",
    )
    parser.add_argument(
        "--index-out",
        type=pathlib.Path,
        default=None,
        help="Output path for `kernel_index/<family>.toml`.",
    )
    parser.add_argument(
        "--candidate-out",
        type=pathlib.Path,
        default=None,
        help="Optional output path for a Mined provenance skeleton Candidate JSON.",
    )
    parser.add_argument(
        "--target-op",
        default=None,
        help="Target StepGraph op name (required when --candidate-out is specified).",
    )
    return parser.parse_args()


def extract_cubin_from_elf(elf_path: pathlib.Path, target_sm: str) -> bytes:
    if shutil.which("cuobjdump") is None:
        raise RuntimeError("`cuobjdump` not found on PATH; required for --from-elf extraction")
    with tempfile.TemporaryDirectory(prefix="makos-mine-") as tmp_dir:
        proc = subprocess.run(
            ["cuobjdump", "--extract-elf", "all", str(elf_path)],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"cuobjdump failed: {proc.stderr.strip()}")
        cubins = sorted(pathlib.Path(tmp_dir).glob("*.cubin"))
        if not cubins:
            raise RuntimeError(f"no .cubin sections extracted from {elf_path}")
        exact_suffix = f".{target_sm}.cubin"
        matched = [c for c in cubins if c.name.endswith(exact_suffix)]
        if not matched:
            avail = ", ".join(c.name for c in cubins)
            raise RuntimeError(
                f"no extracted .cubin matched exact target_sm `{target_sm}` in {elf_path} "
                f"(available: {avail})"
            )
        return matched[0].read_bytes()


def main() -> int:
    args = parse_args()
    if args.candidate_out is not None and not args.target_op:
        print("error: --target-op is required when --candidate-out is specified", file=sys.stderr)
        return 2

    if args.from_cubin is not None:
        if not args.from_cubin.exists():
            print(f"error: cubin not found: {args.from_cubin}", file=sys.stderr)
            return 2
        cubin_bytes = args.from_cubin.read_bytes()
        source_desc = str(args.from_cubin)
    else:
        if not args.from_elf.exists():
            print(f"error: ELF binary not found: {args.from_elf}", file=sys.stderr)
            return 2
        try:
            cubin_bytes = extract_cubin_from_elf(args.from_elf, args.arch)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        source_desc = str(args.from_elf)

    digest = hashlib.sha256(cubin_bytes).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blob_path = args.out_dir / digest
    blob_path.write_bytes(cubin_bytes)

    abi_evidence = hashlib.sha256(
        json.dumps(
            {
                "source": source_desc,
                "entry": args.entry,
                "target_sm": args.arch,
                "sha256": digest,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    index_path = args.index_out or pathlib.Path("kernel_index") / f"{args.family}.toml"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    toml_text = (
        "[family]\n"
        f"name = {json.dumps(args.family)}\n"
        f"upstream = {json.dumps(args.upstream)}\n"
        f"version = {json.dumps(args.version)}\n"
        f"license = {json.dumps(args.license)}\n"
        f"abi_evidence_sha256 = {json.dumps(abi_evidence)}\n\n"
        "[[variant]]\n"
        f"name = {json.dumps(args.variant)}\n"
        f"sha256 = {json.dumps(digest)}\n"
        f"entry = {json.dumps(args.entry)}\n"
        f"target_sm = {json.dumps(args.arch)}\n"
        f"block = [{int(args.block_x)}, 1, 1]\n"
        "shared_mem = 0\n"
    )
    index_path.write_text(toml_text, encoding="utf-8")

    if args.candidate_out is not None:
        cand = {
            "target": {"Op": args.target_op},
            "provenance": {
                "kind": {
                    "Mined": {
                        "upstream": f"{args.upstream}@{args.version}",
                        "license": args.license,
                        "evidence_sha256": abi_evidence,
                    }
                },
                "target_sm": args.arch,
                "repro_cmd": (
                    f"python3 mine.py --from-elf {source_desc} --family {args.family} "
                    f"--variant {args.variant} --entry {args.entry} --arch {args.arch}"
                    if args.from_elf is not None
                    else f"python3 mine.py --from-cubin {source_desc} --family {args.family} "
                    f"--variant {args.variant} --entry {args.entry} --arch {args.arch}"
                ),
            },
            "modules": {
                args.variant: {
                    "sha256": digest,
                    "source": digest,
                    "kind": "Cubin",
                    "target_sm": args.arch,
                }
            },
            "implementation": {
                "scratch": {},
                "launches": [
                    {
                        "target": {
                            "Kernel": {
                                "module": args.variant,
                                "entry": args.entry,
                            }
                        },
                        "grid": [{"Const": 1}, {"Const": 1}, {"Const": 1}],
                        "block": [int(args.block_x), 1, 1],
                        "shared_mem": {"Const": 0},
                        "cluster": None,
                        "pdl": False,
                        "when": None,
                        "args": [],
                    }
                ],
            },
        }
        args.candidate_out.parent.mkdir(parents=True, exist_ok=True)
        args.candidate_out.write_text(json.dumps(cand, indent=2) + "\n", encoding="utf-8")

    print(f"mined {blob_path} (sha256={digest}) -> {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
