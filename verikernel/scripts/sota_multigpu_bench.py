#!/usr/bin/env python3
"""Live 8xH20 (`sm_90a`, NVSwitch NVLS + VMM P2P) multi-GPU collective verification & NCCL 2.x
benchmark harness.

Modes:
- `--compile-only`: pure-stdlib mode compiling all 4 checked-in certified multi-GPU PTX kernels
  (`ptxas -O3 -arch=sm_90a -v --warn-on-spills`, asserting 0 spills and register/SMEM bounds) and
  compiling `sota_multigpu_nccl_runner.cu` against CUDA Driver + CUDA Runtime + NCCL headers/libs
  with zero GPU required.
- Live mode: executes `sota_multigpu_nccl_runner` across 8xH20 GPUs, enforces `spill_bytes == 0`,
  `parity_ok`, `graph_1000_ok`, `rollover_ok`, and `sota_ratio >= 0.95` on all 4 collectives, and
  writes a SHA-256-pinned JSON silicon report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

KERNEL_ORDER: list[str] = [
    "nvls_allreduce_bf16_multimem",
    "p2p_allreduce_bf16_oneshot",
    "moe_nvlink_dispatch_bf16",
    "moe_nvlink_combine_bf16",
]


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cmd(cmd: list[str], capture: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout or ''}\nstderr:\n{proc.stderr or ''}"
        )
    return proc


def resolve_cuda_root() -> pathlib.Path:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("`nvcc` not found in PATH")
    return pathlib.Path(nvcc).resolve().parent.parent


def parse_ptxas_verbose(stderr: str, entry: str) -> dict[str, int]:
    blocks = re.split(r"(?=ptxas info\s*:\s*Compiling entry function\s+')", stderr)
    for blk in blocks:
        fn_m = re.search(r"Compiling entry function '([^']+)'", blk)
        if not fn_m or fn_m.group(1) != entry:
            continue
        spill_m = re.search(
            r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
            blk,
        )
        if not spill_m:
            raise RuntimeError(f"ptxas -v missing stack/spill line for `{entry}`:\n{blk}")
        stack_b, spill_s, spill_l = map(int, spill_m.groups())
        if stack_b != 0 or spill_s != 0 or spill_l != 0:
            raise RuntimeError(
                f"non-zero spill in `{entry}`: stack={stack_b}, stores={spill_s}, loads={spill_l}"
            )
        reg_m = re.search(r"Used\s+(\d+)\s+registers", blk)
        if not reg_m:
            raise RuntimeError(f"ptxas -v missing register count for `{entry}`:\n{blk}")
        smem_m = re.search(r"Used\s+\d+\s+registers[^\n]*?,\s*(\d+)\s+bytes\s+smem", blk)
        return {
            "registers": int(reg_m.group(1)),
            "smem_bytes": int(smem_m.group(1)) if smem_m else 0,
            "spill_bytes": 0,
        }
    raise RuntimeError(f"ptxas -v output missing entry `{entry}`:\n{stderr}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--allow-below-target", action="store_true")
    args = ap.parse_args()

    script_dir = pathlib.Path(__file__).resolve().parent
    verikernel_root = script_dir.parent
    corpus_dir = verikernel_root / "corpus" / "sota_multigpu_sm90a"
    runner_src = script_dir / "sota_multigpu_nccl_runner.cu"
    cuda_root = resolve_cuda_root()

    tmp_ctx = None
    if args.work_dir is not None:
        work_dir = args.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="vk_sota_multigpu_")
        work_dir = pathlib.Path(tmp_ctx.name)

    try:
        cubin_dir = work_dir / "cubins"
        cubin_dir.mkdir(parents=True, exist_ok=True)

        ptxas_ver = run_cmd(["ptxas", "--version"]).stdout.strip().splitlines()[-1]
        nvcc_ver = run_cmd(["nvcc", "--version"]).stdout.strip().splitlines()[-1]

        ptx_stats: dict[str, dict[str, int]] = {}
        hashes: dict[str, dict[str, str]] = {}

        for name in KERNEL_ORDER:
            kdir = corpus_dir / name
            ptx_path = kdir / "kernel.ptx"
            spec_path = kdir / "spec.json"
            launch_path = kdir / "launch.json"
            launch = json.loads(launch_path.read_text())
            hashes[name] = {
                "ptx_sha256": sha256_file(ptx_path),
                "spec_sha256": sha256_file(spec_path),
                "launch_sha256": sha256_file(launch_path),
            }
            cubin_path = cubin_dir / f"{name}.cubin"
            proc = run_cmd(
                [
                    "ptxas",
                    "-O3",
                    "-arch=sm_90a",
                    "-v",
                    "--warn-on-spills",
                    str(ptx_path),
                    "-o",
                    str(cubin_path),
                ]
            )
            stats = parse_ptxas_verbose(proc.stderr, launch["entry"])
            ptx_stats[name] = stats
            block_threads = math.prod(int(d) for d in launch["block"])
            regs = stats["registers"]
            if regs > 255:
                raise RuntimeError(f"`{name}` uses {regs} registers (> 255 hardware limit)")
            if regs * block_threads > 65_536:
                raise RuntimeError(
                    f"`{name}` uses {regs} * {block_threads} = {regs * block_threads} CTA registers "
                    f"(> 65536 SM register-file limit)"
                )
            static_smem = max(int(launch.get("static_smem_bytes", 0)), stats["smem_bytes"])
            dyn_smem = int(launch.get("dynamic_smem_bytes", 0))
            if static_smem > 49_152:
                raise RuntimeError(f"`{name}` static SMEM {static_smem} exceeds 49152 B ceiling")
            if static_smem + dyn_smem > 232_448:
                raise RuntimeError(
                    f"`{name}` total SMEM {static_smem} + {dyn_smem} exceeds sm_90a limit 232448"
                )

        runner_bin = work_dir / "sota_multigpu_nccl_runner"
        nvcc_cmd = [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            str(runner_src),
            "-o",
            str(runner_bin),
        ]
        if args.compile_only:
            stubs = cuda_root / "lib64/stubs"
            if stubs.is_dir():
                nvcc_cmd.append(f"-L{stubs}")
        nvcc_cmd.extend(["-lcuda", "-lcudart", "-lnccl"])
        run_cmd(nvcc_cmd)

        if args.compile_only:
            print(
                f"compile-only OK (sm_90a multi-GPU): {len(KERNEL_ORDER)} certified cubins "
                f"(0 spills) + sota_multigpu_nccl_runner compiled cleanly"
            )
            return

        run_proc = run_cmd([str(runner_bin), str(cubin_dir)])
        gpu_name = ""
        world_size = 0
        compute_cap = ""
        driver_ver = 0
        nccl_ver = 0
        results_by_name: dict[str, dict] = {}
        for line in run_proc.stdout.splitlines():
            if line.startswith("GPU_NAME="):
                gpu_name = line.split("=", 1)[1].strip()
            elif line.startswith("WORLD_SIZE="):
                world_size = int(line.split("=", 1)[1].strip())
            elif line.startswith("COMPUTE_CAPABILITY="):
                compute_cap = line.split("=", 1)[1].strip()
            elif line.startswith("DRIVER_VERSION="):
                driver_ver = int(line.split("=", 1)[1].strip())
            elif line.startswith("NCCL_VERSION="):
                nccl_ver = int(line.split("=", 1)[1].strip())
            elif line.startswith("RESULT_JSON "):
                rec = json.loads(line.split(" ", 1)[1])
                results_by_name[rec["name"]] = rec

        report_kernels = []
        any_fail = False
        for name in KERNEL_ORDER:
            rec = results_by_name[name]
            merged = {
                "name": name,
                **hashes[name],
                **ptx_stats[name],
                "sota_baseline": rec["sota_baseline"],
                "vk_median_us": round(float(rec["vk_median_us"]), 4),
                "sota_median_us": round(float(rec["sota_median_us"]), 4),
                "sota_ratio": round(float(rec["sota_ratio"]), 6),
                "vk_bus_gbps": round(float(rec["vk_bus_gbps"]), 3),
                "sota_bus_gbps": round(float(rec["sota_bus_gbps"]), 3),
                "max_abs_err": float(rec["max_abs_err"]),
                "parity_ok": bool(rec["parity_ok"]),
                "graph_1000_ok": bool(rec["graph_1000_ok"]),
                "rollover_ok": bool(rec["rollover_ok"]),
            }
            report_kernels.append(merged)
            passed = (
                merged["spill_bytes"] == 0
                and merged["parity_ok"]
                and merged["graph_1000_ok"]
                and merged["rollover_ok"]
                and merged["sota_ratio"] >= 0.95
            )
            status = "PASS" if passed else "FAIL"
            if not passed:
                any_fail = True
            print(
                f"[{status}] {name:30s} vk={merged['vk_median_us']:8.2f}us "
                f"sota={merged['sota_median_us']:8.2f}us ratio={merged['sota_ratio']:.4f} "
                f"bus={merged['vk_bus_gbps']:6.1f}/{merged['sota_bus_gbps']:6.1f}GB/s "
                f"parity={merged['parity_ok']} graph1k={merged['graph_1000_ok']} "
                f"rollover={merged['rollover_ok']} regs={merged['registers']} "
                f"({merged['sota_baseline']})"
            )

        report = {
            "arch": "sm_90a",
            "world_size": world_size,
            "gpu_name": gpu_name,
            "compute_capability": compute_cap,
            "driver_version": driver_ver,
            "nccl_version": nccl_ver,
            "ptxas_version": ptxas_ver,
            "nvcc_version": nvcc_ver,
            "kernels": report_kernels,
        }
        payload = json.dumps(report, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload)
        else:
            print(payload)

        if any_fail and not args.allow_below_target:
            sys.exit(1)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
