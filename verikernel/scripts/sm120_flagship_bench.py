#!/usr/bin/env python3
"""Real sm_120 hardware validation & interleaved A/B benchmark orchestrator.

Single source of truth architecture:
- Validation fixtures, `OpSpec` evaluation, `simulate_grid` parity, and SHA-256 freshness
  live strictly in Rust (`verikernel/verifier/tests/{common/mod.rs, flagship_silicon_report.rs}`).
- This script compiles all flagship `.ptx` files (`ptxas -O3 -arch=sm_120a -v --warn-on-spills`),
  compiles `sm120_nvcc_baselines.cu` (`nvcc --cubin -O3 -arch=sm_120a -Xptxas=-v,--warn-on-spills`),
  compiles `sm120_driver_runner.cpp`, runs both cubin sets through the identical CUDA Driver API
  (`cuLaunchKernelEx`) path with alternating A-B / B-A timing, and writes a SHA-256-pinned JSON
  report capturing 100% of every Out/InOut buffer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

sys.dont_write_bytecode = True

SCALAR_CUDA_REF_KERNELS = frozenset(
    {
        "tiled_gemm_bf16",
        "block_scaled_gemm_nvfp4",
        "block_scaled_gemm_mxfp8",
    }
)

ELEM_BYTES = {
    "f32": 4,
    "bf16": 2,
    "f16": 2,
    "u32": 4,
    "e2m1x2": 1,
    "e4m3": 1,
    "ue4m3": 1,
    "ue8m0": 1,
}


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


def parse_ptxas_verbose(stderr: str, expected_entries: list[str]) -> dict[str, dict[str, int]]:
    """Strictly parse per-function `ptxas -v` diagnostics; fail closed on any missing entry or spill."""
    blocks = re.split(r"(?=ptxas info\s*:\s*Compiling entry function\s+')", stderr)
    stats: dict[str, dict[str, int]] = {}
    for blk in blocks:
        fn_m = re.search(r"Compiling entry function '([^']+)'", blk)
        if not fn_m:
            continue
        fn_name = fn_m.group(1)
        spill_m = re.search(
            r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
            blk,
        )
        if not spill_m:
            raise RuntimeError(f"ptxas -v missing stack/spill line for `{fn_name}`:\n{blk}")
        stack_b = int(spill_m.group(1))
        spill_s = int(spill_m.group(2))
        spill_l = int(spill_m.group(3))
        if stack_b != 0 or spill_s != 0 or spill_l != 0:
            raise RuntimeError(
                f"non-zero stack/spill in `{fn_name}`: stack={stack_b}, stores={spill_s}, loads={spill_l}"
            )
        reg_m = re.search(r"Used\s+(\d+)\s+registers(?:,\s+used\s+\d+\s+barriers)?", blk)
        if not reg_m:
            raise RuntimeError(f"ptxas -v missing register count for `{fn_name}`:\n{blk}")
        regs = int(reg_m.group(1))
        if regs <= 0:
            raise RuntimeError(f"invalid register count {regs} for `{fn_name}`")
        smem_m = re.search(r"Used\s+\d+\s+registers[^\n]*?,\s*(\d+)\s+bytes\s+smem", blk)
        smem = int(smem_m.group(1)) if smem_m else 0
        stats[fn_name] = {
            "registers": regs,
            "smem_bytes": smem,
            "spill_bytes": stack_b + spill_s + spill_l,
        }

    for entry in expected_entries:
        if entry not in stats:
            raise RuntimeError(
                f"ptxas -v output missing expected entry `{entry}` (found: {sorted(stats)})\n{stderr}"
            )
    return stats


def resolve_cuda_root() -> pathlib.Path:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("`nvcc` not found in PATH")
    return pathlib.Path(nvcc).resolve().parent.parent


def resolve_dim(tok: str, dims: dict[str, int]) -> int:
    t = tok.strip()
    if t.isdigit():
        return int(t)
    return dims[t]


def choose_bench_dims(name: str, spec: dict) -> tuple[dict[str, int], int, int, int]:
    """Return `(dims, warmup_rounds, timed_rounds, batch)` strictly within `spec.json` bounds."""
    dims: dict[str, int] = {}
    for dname, bound in spec["dims"].items():
        if bound.get("eq") is not None:
            dims[dname] = int(bound["eq"])
            continue
        lo = int(bound.get("min") or 1)
        hi = int(bound.get("max") or 1024)
        if name == "causal_conv1d_pdl" and dname == "tokens":
            # Keep every active CTA on its own slot (`1..=255`) inside `slots.max = 256` (zero races).
            target = min(hi, 255)
        elif name == "causal_conv1d_pdl" and dname == "slots":
            target = min(hi, 256)
        elif name == "residual_rmsnorm_bf16" and dname == "M":
            target = min(hi, 4096)
        elif name == "decode_gemv_bf16_pdl" and dname == "N":
            target = min(hi, 1024)
        elif name == "cluster_decode_gemv_dsmem" and dname == "N":
            target = min(hi, 256)
        elif name == "online_softmax_swa_attn_bf16" and dname == "T":
            target = min(hi, 128)
        else:
            target = min(hi, 256)
        dims[dname] = max(lo, min(hi, target))

    # Fixed-tile GEMMs use higher batch count to reduce timer quantization noise while keeping
    # identical batch sizes between verikernel and nvcc.
    if name in SCALAR_CUDA_REF_KERNELS:
        return dims, 20, 80, 16
    return dims, 20, 80, 16


def synthesize_bench_buffer(name: str, param: dict, dims: dict[str, int]) -> bytes:
    """Create realistic non-zero, non-racing benchmark input bytes."""
    total_elems = 1
    for tok in param["shape"]:
        total_elems *= resolve_dim(tok, dims)
    dtype = param["dtype"]
    elem_b = ELEM_BYTES[dtype]
    bname = param["name"]
    access = param["access"]

    if access == "out":
        return bytes(total_elems * elem_b)
    if bname == "slot_ids":
        # Distinct non-zero in-bounds slots `1..=tokens` (zero concurrent write races).
        n_slots = dims["slots"]
        vals = [((i % (n_slots - 1)) + 1) for i in range(total_elems)]
        return struct.pack(f"<{total_elems}I", *vals)
    if bname == "positions":
        vals = [(i % 4) for i in range(total_elems)]
        return struct.pack(f"<{total_elems}I", *vals)
    if bname == "tensor_scale":
        return struct.pack("<f", 0.75)

    if dtype == "f32":
        pattern = struct.pack("<4f", 0.375, -0.25, 0.5, -0.125)
    elif dtype == "bf16":
        # BF16 bit patterns for 0.375, -0.25, 0.5, -0.125
        pattern = struct.pack("<4H", 0x3EC0, 0xBE80, 0x3F00, 0xBE00)
    elif dtype == "e2m1x2":
        pattern = bytes([0x21, 0x3A, 0x14, 0x92])
    elif dtype == "e4m3":
        pattern = bytes([0x38, 0x3C, 0xB4, 0x30])
    elif dtype == "ue4m3":
        pattern = bytes([0x38, 0x30, 0x3C, 0x40])
    elif dtype == "ue8m0":
        pattern = bytes([127, 126, 128, 127])
    elif dtype == "u32":
        pattern = struct.pack("<4I", 1, 2, 3, 4)
    else:
        raise RuntimeError(f"unsupported bench dtype `{dtype}` in `{name}`")

    total_bytes = total_elems * elem_b
    reps = (total_bytes + len(pattern) - 1) // len(pattern)
    return (pattern * reps)[:total_bytes]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--flagship-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "corpus/flagship",
    )
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--bundle", type=pathlib.Path, default=None)
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()

    script_dir = pathlib.Path(__file__).resolve().parent
    nvcc_src = script_dir / "sm120_nvcc_baselines.cu"
    runner_src = script_dir / "sm120_driver_runner.cpp"
    cuda_root = resolve_cuda_root()

    manifest: list[str] = json.loads((args.flagship_dir / "manifest.json").read_text())
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cubin_dir = args.work_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    ptxas_ver = run_cmd(["ptxas", "--version"]).stdout.strip().splitlines()[-1]
    nvcc_ver = run_cmd(["nvcc", "--version"]).stdout.strip().splitlines()[-1]

    # 1. Compile all flagship PTX files with strict zero-spill verification.
    vk_stats: dict[str, dict[str, int]] = {}
    specs: dict[str, dict] = {}
    launches: dict[str, dict] = {}
    for name in manifest:
        kdir = args.flagship_dir / name
        specs[name] = json.loads((kdir / "spec.json").read_text())
        launches[name] = json.loads((kdir / "launch.json").read_text())
        entry = launches[name]["entry"]
        ptx_path = kdir / "kernel.ptx"
        cubin_path = cubin_dir / f"{name}.vk.cubin"
        proc = run_cmd(
            [
                "ptxas",
                "-O3",
                "-arch=sm_120a",
                "-v",
                "--warn-on-spills",
                str(ptx_path),
                "-o",
                str(cubin_path),
            ]
        )
        parsed = parse_ptxas_verbose(proc.stderr, [entry])
        vk_stats[name] = parsed[entry]

    # 2. Compile all nvcc baselines into a single cubin with strict per-function ptxas -v audit.
    nvcc_cubin = cubin_dir / "nvcc_baselines.cubin"
    nvcc_entries = [launches[name]["entry"] for name in manifest]
    nvcc_proc = run_cmd(
        [
            "nvcc",
            "--cubin",
            "-O3",
            "-arch=sm_120a",
            "-std=c++17",
            "-Xptxas=-v,--warn-on-spills",
            str(nvcc_src),
            "-o",
            str(nvcc_cubin),
        ]
    )
    nvcc_stats_by_entry = parse_ptxas_verbose(nvcc_proc.stderr, nvcc_entries)

    # 3. Compile generic Driver API runner.
    runner_bin = args.work_dir / "sm120_driver_runner"
    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("C++ compiler (`g++` or `c++`) not found in PATH")
    link_cmd = [
        cxx,
        "-O2",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{cuda_root / 'include'}",
        str(runner_src),
        "-o",
        str(runner_bin),
    ]
    if args.compile_only:
        stubs = cuda_root / "lib64/stubs"
        if stubs.is_dir():
            link_cmd.append(f"-L{stubs}")
    link_cmd.append("-lcuda")
    run_cmd(link_cmd)

    if args.compile_only:
        print(
            f"compile-only OK: {len(manifest)} flagship PTX cubins + {len(nvcc_entries)} nvcc "
            f"baseline cubins (0 spills) + sm120_driver_runner compiled cleanly"
        )
        return

    if args.bundle is None or args.out_json is None:
        raise RuntimeError("--bundle and --out-json are required unless --compile-only is set")

    bundle_bytes = args.bundle.read_bytes()
    input_bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
    bundle = json.loads(bundle_bytes.decode("utf-8"))
    bundle_kernels = {k["name"]: k for k in bundle["kernels"]}
    if [k["name"] for k in bundle["kernels"]] != manifest:
        raise RuntimeError("bundle kernel list does not match flagship manifest.json")

    io_dir = args.work_dir / "io"
    io_dir.mkdir(parents=True, exist_ok=True)
    tasks_lines: list[str] = []
    out_paths: dict[str, dict[str, tuple[pathlib.Path, pathlib.Path]]] = {}
    bench_meta: dict[str, dict] = {}

    for name in manifest:
        kdir = args.flagship_dir / name
        bk = bundle_kernels[name]
        spec = specs[name]
        launch = launches[name]
        entry = launch["entry"]

        # Fail closed if bundle provenance does not match local corpus files.
        for key, fname in (
            ("ptx_sha256", "kernel.ptx"),
            ("spec_sha256", "spec.json"),
            ("launch_sha256", "launch.json"),
        ):
            actual = sha256_file(kdir / fname)
            if bk[key] != actual:
                raise RuntimeError(f"bundle `{name}` {key} mismatch: bundle={bk[key]} disk={actual}")

        vg = bk["val_grid"]
        blk = launch["block"]
        pdl_flag = 1 if launch.get("pdl", False) else 0
        dyn_smem = int(launch.get("dynamic_smem_bytes", 0))
        cluster_ctas = int(launch.get("cluster_ctas", 1))
        vk_cubin = cubin_dir / f"{name}.vk.cubin"

        params = spec["params"]
        tasks_lines.append(
            f"TASK {name} {entry} {vk_cubin} {nvcc_cubin} "
            f"{vg[0]} {vg[1]} {vg[2]} {blk[0]} {blk[1]} {blk[2]} "
            f"{cluster_ctas} {pdl_flag} {dyn_smem} {len(params)}"
        )
        out_paths[name] = {}
        for p in params:
            pname = p["name"]
            if p["kind"] == "buffer":
                in_path = io_dir / f"{name}.val.{pname}.in.bin"
                in_path.write_bytes(bytes.fromhex(bk["buffers_hex"][pname]))
                if p["access"] in ("out", "in_out"):
                    out_vk = io_dir / f"{name}.val.{pname}.vk.bin"
                    out_nv = io_dir / f"{name}.val.{pname}.nvcc.bin"
                    out_paths[name][pname] = (out_vk, out_nv)
                    tasks_lines.append(f"  BUF {in_path} {out_vk} {out_nv}")
                elif p["access"] == "in":
                    tasks_lines.append(f"  BUF {in_path} NONE NONE")
                else:
                    raise RuntimeError(f"unknown buffer access `{p['access']}` for `{name}.{pname}`")
            elif p["kind"] == "scalar":
                tasks_lines.append(f"  U32 {int(bk['scalars_u64'][pname])}")
            else:
                raise RuntimeError(f"unknown param kind `{p['kind']}`")

        bdims, warmup, timed, batch = choose_bench_dims(name, spec)
        bgrid = [resolve_dim(g, bdims) for g in launch["grid"]]
        bench_meta[name] = {"bench_grid": bgrid, "bench_batch": batch}
        tasks_lines.append(
            f"BENCH {bgrid[0]} {bgrid[1]} {bgrid[2]} {warmup} {timed} {batch} {len(params)}"
        )
        for p in params:
            pname = p["name"]
            if p["kind"] == "buffer":
                bin_path = io_dir / f"{name}.bench.{pname}.bin"
                bin_path.write_bytes(synthesize_bench_buffer(name, p, bdims))
                tasks_lines.append(f"  BUF {bin_path}")
            elif p["kind"] == "scalar":
                bdim = p.get("binds_dim")
                val = bdims[bdim] if bdim else 1
                tasks_lines.append(f"  U32 {val}")
        tasks_lines.append("END_TASK")

    tasks_path = args.work_dir / "tasks.txt"
    tasks_path.write_text("\n".join(tasks_lines) + "\n")

    # 4. Run on real sm_120 GPU.
    run_proc = run_cmd([str(runner_bin), str(tasks_path)])
    gpu_name = ""
    compute_cap = ""
    driver_ver = 0
    timings: dict[str, tuple[float, float]] = {}
    for line in run_proc.stdout.splitlines():
        if line.startswith("GPU_NAME="):
            gpu_name = line.split("=", 1)[1].strip()
        elif line.startswith("COMPUTE_CAPABILITY="):
            compute_cap = line.split("=", 1)[1].strip()
        elif line.startswith("DRIVER_VERSION="):
            driver_ver = int(line.split("=", 1)[1].strip())
        elif line.startswith("KERNEL "):
            _, kname, vk_us, nv_us = line.split()
            timings[kname] = (float(vk_us), float(nv_us))

    # 5. Assemble SHA-256-pinned full-buffer JSON report.
    report_kernels = []
    for name in manifest:
        kdir = args.flagship_dir / name
        entry = launches[name]["entry"]
        vk_us, nv_us = timings[name]
        is_scalar_ref = name in SCALAR_CUDA_REF_KERNELS
        baseline_kind = "scalar_cuda_ref" if is_scalar_ref else "same_isa_nvcc"
        timing_regime = "micro_tile_latency" if is_scalar_ref else "sustained"
        speedup = None if is_scalar_ref else (nv_us / vk_us)

        vk_outs = {}
        nv_outs = {}
        for pname, (p_vk, p_nv) in sorted(out_paths[name].items()):
            vk_outs[pname] = p_vk.read_bytes().hex()
            nv_outs[pname] = p_nv.read_bytes().hex()

        report_kernels.append(
            {
                "name": name,
                "ptx_sha256": sha256_file(kdir / "kernel.ptx"),
                "spec_sha256": sha256_file(kdir / "spec.json"),
                "launch_sha256": sha256_file(kdir / "launch.json"),
                "baseline_kind": baseline_kind,
                "timing_regime": timing_regime,
                "bench_grid": bench_meta[name]["bench_grid"],
                "bench_batch": bench_meta[name]["bench_batch"],
                "verikernel_us": vk_us,
                "nvcc_us": nv_us,
                "speedup_vs_nvcc": speedup,
                "registers": vk_stats[name]["registers"],
                "smem_bytes": vk_stats[name]["smem_bytes"],
                "spill_bytes": vk_stats[name]["spill_bytes"],
                "nvcc_registers": nvcc_stats_by_entry[entry]["registers"],
                "nvcc_smem_bytes": nvcc_stats_by_entry[entry]["smem_bytes"],
                "nvcc_spill_bytes": nvcc_stats_by_entry[entry]["spill_bytes"],
                "verikernel_outputs_hex": vk_outs,
                "nvcc_outputs_hex": nv_outs,
            }
        )

    report = {
        "gpu_name": gpu_name,
        "compute_capability": compute_cap,
        "driver_version": driver_ver,
        "ptxas_version": ptxas_ver,
        "nvcc_version": nvcc_ver,
        "input_bundle_sha256": input_bundle_sha256,
        "kernels": report_kernels,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    for k in report_kernels:
        sp = f"{k['speedup_vs_nvcc']:.2f}x" if k["speedup_vs_nvcc"] is not None else "n/a (scalar_ref)"
        print(
            f"HW {k['name']}: regime={k['timing_regime']} "
            f"vk={k['verikernel_us']:.2f}us ({k['registers']}r/{k['smem_bytes']}B) "
            f"nvcc={k['nvcc_us']:.2f}us ({k['nvcc_registers']}r/{k['nvcc_smem_bytes']}B) "
            f"ratio={sp}",
            flush=True,
        )


if __name__ == "__main__":
    main()
