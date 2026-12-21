#!/usr/bin/env python3
"""Build the checked row examples or pass frozen inputs to VeriKernel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ROWS = 64


def package_command(args, parser):
    if args.verikernel:
        if None in (args.spec, args.program, args.launch):
            parser.error("--verikernel requires --spec, --program and --launch")
        cmd = [args.verikernel_bin, "package", "--spec", args.spec, "--program",
               args.program, "--launch", args.launch, "--op", args.target_op,
               "--module-name", args.module_name, "--candidate-out", str(args.candidate_out),
               "--repro-cmd", shlex.join(["python3", *sys.argv])]
        if args.hints:
            cmd.extend(["--hints", args.hints])
        for dim in args.dim_param:
            cmd.extend(["--dim-param", dim])
    else:
        if not args.manifest:
            parser.error("graph and step packages require --manifest")
        command = "package-step" if args.verikernel_step else "package-graph"
        cmd = [args.verikernel_bin, command, "--manifest", args.manifest]
    return cmd + ["--out-dir", str(args.out_dir), "--ptxas", args.ptxas]


def build_example(args):
    command = ["cargo", "run", "--locked", "--offline", "--release", "--manifest-path",
               str(ROOT / "Cargo.toml"), "--target-dir", str(ROOT.parents[1] / "target/template-build"),
               "--", args.template, args.arch]
    if args.dry_run:
        print(shlex.join(command + ["<build-directory>"]))
        return
    with tempfile.TemporaryDirectory(prefix="verified-rows-") as temp:
        subprocess.run(command + [temp], check=True)
        bundle = Path(temp) / "bundle"
        graph = json.loads((bundle / "step_graph.json").read_bytes())
        if args.template == "residual":
            artifact = bundle / "candidates/residual_add.json"
            output = args.candidate_out
        else:
            artifact = bundle / "step_graph.json"
            output = args.graph_out
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for module in graph["modules"]:
            digest = module["sha256"]
            blob = (bundle / digest).read_bytes()
            if hashlib.sha256(blob).hexdigest() != digest or module["target_sm"] != args.arch:
                raise ValueError(f"invalid module {digest} for {args.arch}")
            (args.out_dir / digest).write_bytes(blob)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(artifact.read_bytes())
        print(f"Certified {ROWS} shapes for {args.arch} -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--template", choices=["residual", "step"], default="residual")
    mode.add_argument("--verikernel", action="store_true", help="Package a single frozen kernel")
    mode.add_argument("--verikernel-graph", action="store_true", help="Package a multi-cut graph")
    mode.add_argument("--verikernel-step", action="store_true", help="Package a step manifest")
    parser.add_argument("--arch", default="sm_120")
    parser.add_argument("--candidate-out", type=Path, default=ROOT / "candidate.json")
    parser.add_argument("--graph-out", type=Path, default=ROOT.parent / "step-graph/starter_graph.json")
    parser.add_argument("--out-dir", type=Path, default=Path("blobs"))
    parser.add_argument("--target-op", default="residual_add")
    parser.add_argument("--module-name", default="residual")
    for frame in ("spec", "program", "launch", "hints", "manifest"):
        parser.add_argument("--" + frame)
    parser.add_argument("--verikernel-bin", default="verikernel")
    parser.add_argument("--ptxas", default="ptxas", help="Assembler for frozen inputs")
    parser.add_argument("--dim-param", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.verikernel or args.verikernel_graph or args.verikernel_step:
        command = package_command(args, parser)
        if args.dry_run:
            print(shlex.join(command))
            return 0
        return subprocess.call(command)
    build_example(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
