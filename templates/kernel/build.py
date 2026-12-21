#!/usr/bin/env python3
"""Compile a CUDA kernel or package a formally verified VeriKernel submission into a
content-addressed `.cubin` blob and `veriengine::opt::OpCandidate` JSON ready for
`veriengine sandbox`, `veriengine bench`, and `veriengine verify`.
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
        "--verikernel",
        action="store_true",
        help="Certify and package frozen VeriKernel (S, P, L) frames via `verikernel package`.",
    )
    parser.add_argument(
        "--spec",
        type=pathlib.Path,
        help="Frozen VeriKernel operator specification frame (S) for --verikernel mode.",
    )
    parser.add_argument(
        "--program",
        type=pathlib.Path,
        help="Frozen VeriKernel program frame (P) for --verikernel mode.",
    )
    parser.add_argument(
        "--launch",
        type=pathlib.Path,
        help="Frozen VeriKernel launch frame (L) for --verikernel mode.",
    )
    parser.add_argument(
        "--hints",
        type=pathlib.Path,
        help="Optional frozen canonical VeriKernel hints frame (H) for --verikernel mode.",
    )
    parser.add_argument(
        "--verikernel-graph",
        action="store_true",
        help="Certify and package a multi-cut VeriGraph manifest via `verikernel package-graph`.",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        help="JSON graph manifest path for --verikernel-graph mode.",
    )
    parser.add_argument(
        "--verikernel-bin",
        default="verikernel",
        help="Path to the `verikernel` CLI binary for --verikernel mode.",
    )
    parser.add_argument(
        "--ptxas",
        default="ptxas",
        help="Path to the `ptxas` assembler binary for --verikernel mode.",
    )
    parser.add_argument(
        "--dim-param",
        action="append",
        default=[],
        help="Symbolic dim-to-param override (`<dim_id>=<param_idx>`) for --verikernel mode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the build/package command without executing.",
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


def run_verikernel_package(args: argparse.Namespace) -> int:
    missing = [
        flag
        for flag, val in [("--spec", args.spec), ("--program", args.program), ("--launch", args.launch)]
        if val is None
    ]
    if missing:
        print(
            f"error: --verikernel requires {', '.join(missing)}",
            file=sys.stderr,
        )
        return 2

    repro_cmd = (
        f"python3 build.py --verikernel "
        f"--spec {shlex.quote(str(args.spec))} "
        f"--program {shlex.quote(str(args.program))} "
        f"--launch {shlex.quote(str(args.launch))} "
        f"--target-op {shlex.quote(args.target_op)} "
        f"--module-name {shlex.quote(args.module_name)} "
        f"--out-dir {shlex.quote(str(args.out_dir))} "
        f"--candidate-out {shlex.quote(str(args.candidate_out))}"
    )
    vk_cmd = [
        args.verikernel_bin,
        "package",
        "--spec",
        str(args.spec),
        "--program",
        str(args.program),
        "--launch",
        str(args.launch),
        "--op",
        args.target_op,
        "--module-name",
        args.module_name,
        "--out-dir",
        str(args.out_dir),
        "--candidate-out",
        str(args.candidate_out),
        "--repro-cmd",
        repro_cmd,
        "--ptxas",
        args.ptxas,
    ]
    if args.hints is not None:
        vk_cmd.extend(["--hints", str(args.hints)])
    for mapping in args.dim_param:
        vk_cmd.extend(["--dim-param", mapping])

    if args.dry_run:
        print(" ".join(shlex.quote(x) for x in vk_cmd))
        return 0

    for label, path in [("spec", args.spec), ("program", args.program), ("launch", args.launch)]:
        if not path.is_file():
            print(f"error: {label} frame not found: {path}", file=sys.stderr)
            return 2
    if args.hints is not None and not args.hints.is_file():
        print(f"error: hints frame not found: {args.hints}", file=sys.stderr)
        return 2

    if shutil.which(args.verikernel_bin) is None and not pathlib.Path(args.verikernel_bin).is_file():
        print(
            f"error: `{args.verikernel_bin}` not found on PATH "
            "(build with `cargo build -p verikernel-cli --bin verikernel`)",
            file=sys.stderr,
        )
        return 2

    proc = subprocess.run(vk_cmd)
    return proc.returncode


def run_verikernel_graph_package(args: argparse.Namespace) -> int:
    if args.manifest is None:
        print("error: --verikernel-graph requires --manifest", file=sys.stderr)
        return 2

    vk_cmd = [
        args.verikernel_bin,
        "package-graph",
        "--manifest",
        str(args.manifest),
        "--out-dir",
        str(args.out_dir),
        "--ptxas",
        args.ptxas,
    ]
    if args.dry_run:
        print(" ".join(shlex.quote(x) for x in vk_cmd))
        return 0

    if not args.manifest.is_file():
        print(f"error: graph manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    if shutil.which(args.verikernel_bin) is None and not pathlib.Path(args.verikernel_bin).is_file():
        print(
            f"error: `{args.verikernel_bin}` not found on PATH "
            "(build with `cargo build -p verikernel-cli --bin verikernel`)",
            file=sys.stderr,
        )
        return 2

    proc = subprocess.run(vk_cmd)
    return proc.returncode


def main() -> int:
    args = parse_args()
    if args.verikernel_graph:
        return run_verikernel_graph_package(args)
    if args.verikernel:
        return run_verikernel_package(args)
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
