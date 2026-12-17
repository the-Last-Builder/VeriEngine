#!/usr/bin/env python3
"""Compile a CUDA kernel source file into a content-addressed `.cubin` blob and emit a
`veriengine::opt::OpCandidate` JSON ready for `veriengine sandbox`, `veriengine bench`, and `veriengine verify`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile a CUDA kernel into a content-addressed blob and VeriEngine Candidate JSON."
    )
    parser.add_argument(
        "--arch",
        default="sm_120",
        help="Target NVIDIA SM architecture (e.g. sm_90a, sm_120).",
    )
    parser.add_argument(
        "--src",
        type=pathlib.Path,
        default=pathlib.Path("src/residual_add.cu"),
        help="Input CUDA .cu source file.",
    )
    parser.add_argument(
        "--entry",
        default="toy_residual_add_vec4",
        help="extern \"C\" __global__ kernel symbol name.",
    )
    parser.add_argument(
        "--target-op",
        default="residual_add",
        help="Target StepGraph op name replaced by this Candidate.",
    )
    parser.add_argument(
        "--module-name",
        default="cand_residual_add_vec4",
        help="Module key inside Candidate.modules.",
    )
    parser.add_argument(
        "--block-x",
        type=int,
        default=128,
        help="Thread block X dimension.",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=16,
        help="Hidden width multiplier (`tokens * hidden`) for grid sizing.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("blobs"),
        help="Output directory for content-addressed cubin blobs.",
    )
    parser.add_argument(
        "--candidate-out",
        type=pathlib.Path,
        default=pathlib.Path("candidate.json"),
        help="Output path for generated VeriEngine Candidate JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the nvcc command without compiling.",
    )
    return parser.parse_args()


def build_candidate_dict(
    *,
    target_op: str,
    target_sm: str,
    repro_cmd: str,
    module_name: str,
    sha256_hex: str,
    blob_rel: str,
    entry: str,
    block_x: int,
    hidden: int,
) -> dict:
    total_elems = {
        "Mul": [
            {"Param": 3},
            {"Const": hidden},
        ]
    }
    grid_x = {
        "CeilDiv": [
            total_elems,
            block_x,
        ]
    }
    return {
        "op": target_op,
        "provenance": {
            "target_sm": target_sm,
            "repro_cmd": repro_cmd,
        },
        "modules": [
            {
                "name": module_name,
                "sha256": sha256_hex,
                "source": blob_rel,
                "kind": "Cubin",
                "target_sm": target_sm,
            }
        ],
        "locals": [],
        "launches": [
            {
                "when": None,
                "action": {
                    "Kernel": {
                        "module": 0,
                        "entry": entry,
                        "grid": [grid_x, {"Const": 1}, {"Const": 1}],
                        "block": [block_x, 1, 1],
                        "shared_mem": {"Const": 0},
                        "cluster": None,
                        "pdl": False,
                        "args": [
                            {"Slice": {"resource": {"Param": 0}, "byte_offset": {"Const": 0}}},
                            {"Slice": {"resource": {"Param": 1}, "byte_offset": {"Const": 0}}},
                            {"Slice": {"resource": {"Param": 2}, "byte_offset": {"Const": 0}}},
                            {"Dim": {"expr": total_elems, "dtype": "U32"}},
                        ],
                    }
                },
            }
        ],
    }


def main() -> int:
    args = parse_args()
    nvcc_cmd = [
        "nvcc",
        "-cubin",
        "-O3",
        f"-arch={args.arch}",
        str(args.src),
        "-o",
    ]
    if args.dry_run:
        print(" ".join(shlex.quote(x) for x in nvcc_cmd + ["<tmp.cubin>"]))
        return 0

    if shutil.which("nvcc") is None:
        print("error: `nvcc` not found on PATH (run inside script/dev container)", file=sys.stderr)
        return 2

    if not args.src.exists():
        print(f"error: source file not found: {args.src}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="veriengine-kernel-build-") as tmp_dir:
        tmp_cubin = pathlib.Path(tmp_dir) / "kernel.cubin"
        full_cmd = nvcc_cmd + [str(tmp_cubin)]
        proc = subprocess.run(full_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return proc.returncode

        cubin_bytes = tmp_cubin.read_bytes()
        digest = hashlib.sha256(cubin_bytes).hexdigest()
        blob_path = args.out_dir / digest
        blob_path.write_bytes(cubin_bytes)

    repro_cmd = (
        f"python3 build.py --arch {shlex.quote(args.arch)} "
        f"--src {shlex.quote(str(args.src))} --entry {shlex.quote(args.entry)} "
        f"--target-op {shlex.quote(args.target_op)} --block-x {args.block_x} "
        f"--hidden {args.hidden}"
    )
    cand = build_candidate_dict(
        target_op=args.target_op,
        target_sm=args.arch,
        repro_cmd=repro_cmd,
        module_name=args.module_name,
        sha256_hex=digest,
        blob_rel=digest,
        entry=args.entry,
        block_x=args.block_x,
        hidden=args.hidden,
    )
    args.candidate_out.parent.mkdir(parents=True, exist_ok=True)
    args.candidate_out.write_text(json.dumps(cand, indent=2) + "\n", encoding="utf-8")
    print(f"built {blob_path} (sha256={digest}) -> {args.candidate_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
