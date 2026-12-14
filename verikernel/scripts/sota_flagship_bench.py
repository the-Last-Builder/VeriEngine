#!/usr/bin/env python3
"""Production-scale SOTA flagship kernel benchmark & silicon verification harness.

Supports both Hopper (`sm_90a`) and Blackwell (`sm_120a`) checked-in certified corpora:
- `--compile-only`: pure-stdlib mode compiling all 5 certified PTX kernels (`ptxas -O3 -v --warn-on-spills`,
  asserting 0 spills) and compiling `sota_driver_cublaslt_runner.cu` against CUDA Driver + cuBLASLt
  headers/stubs with zero GPU or PyTorch dependency.
- Live mode: runs `sota_driver_cublaslt_runner` for GEMM/MoE/Gated-Delta-Rule kernels plus
  4D TMA `flash_attention_gqa_{wgmma,mma}` via `ctypes` `libcuda.so.1` against FlashInfer /
  PyTorch FA3 SDPA, emitting a SHA-256-pinned JSON report and enforcing `parity_ok` and
  `sota_ratio >= 0.95`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

ARCH_KERNEL_ORDER: dict[str, list[str]] = {
    "sm_90a": [
        "tiled_gemm_bf16_wgmma",
        "tiled_gemm_fp8_wgmma",
        "flash_attention_gqa_wgmma",
        "gated_delta_rule_step",
        "grouped_moe_gemm_bf16_wgmma",
    ],
    "sm_120a": [
        "tiled_gemm_bf16_mma",
        "tiled_gemm_nvfp4_mma",
        "flash_attention_gqa_mma",
        "gated_delta_rule_step",
        "grouped_moe_gemm_bf16_mma",
    ],
}

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9
CU_TENSOR_MAP_INTERLEAVE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_128B = 3
CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0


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


def benchmark_flash_attention_live(
    arch: str,
    kname: str,
    cubin_path: pathlib.Path,
    launch: dict,
) -> dict:
    """Benchmark 4D TMA causal GQA FlashAttention against FlashInfer / PyTorch FA3 SDPA."""
    import torch
    import torch.nn.functional as F

    torch.cuda.init()
    torch.cuda.set_device(0)
    _ = torch.empty(1, device="cuda")
    libcuda = ctypes.CDLL("libcuda.so.1")

    def cu_check(res: int, label: str) -> None:
        if res != 0:
            raise RuntimeError(f"CUDA Driver error {res} in {label}")

    class CUtensorMap(ctypes.Structure):
        _fields_ = [("opaque", ctypes.c_uint64 * 16)]

    class CUlaunchConfig(ctypes.Structure):
        _fields_ = [
            ("gridDimX", ctypes.c_uint),
            ("gridDimY", ctypes.c_uint),
            ("gridDimZ", ctypes.c_uint),
            ("blockDimX", ctypes.c_uint),
            ("blockDimY", ctypes.c_uint),
            ("blockDimZ", ctypes.c_uint),
            ("sharedMemBytes", ctypes.c_uint),
            ("hStream", ctypes.c_void_p),
            ("attrs", ctypes.c_void_p),
            ("numAttrs", ctypes.c_uint),
        ]

    libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    libcuda.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    libcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    libcuda.cuTensorMapEncodeTiled.argtypes = [
        ctypes.POINTER(CUtensorMap),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    libcuda.cuLaunchKernelEx.argtypes = [
        ctypes.POINTER(CUlaunchConfig),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    libcuda.cuModuleUnload.argtypes = [ctypes.c_void_p]

    cubin_bytes = cubin_path.read_bytes()
    cubin_buf = ctypes.create_string_buffer(cubin_bytes, len(cubin_bytes))
    mod = ctypes.c_void_p()
    cu_check(libcuda.cuModuleLoadData(ctypes.byref(mod), cubin_buf), "cuModuleLoadData")
    fn = ctypes.c_void_p()
    cu_check(
        libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, launch["entry"].encode("utf-8")),
        "cuModuleGetFunction",
    )
    dyn_smem = int(launch["dynamic_smem_bytes"])
    if dyn_smem > 0:
        cu_check(
            libcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem),
            "cuFuncSetAttribute",
        )

    B, H_q, H_kv, S, D = 4, 32, 8, 4096, 128
    q_tile_rows = 128
    block_x = int(launch["block"][0])

    gen = torch.Generator(device="cuda").manual_seed(42)
    q = (torch.rand((B, H_q, S, D), device="cuda", dtype=torch.float32, generator=gen) - 0.5).to(
        torch.bfloat16
    ).contiguous()
    k = (torch.rand((B, H_kv, S, D), device="cuda", dtype=torch.float32, generator=gen) - 0.5).to(
        torch.bfloat16
    ).contiguous()
    v = (torch.rand((B, H_kv, S, D), device="cuda", dtype=torch.float32, generator=gen) - 0.5).to(
        torch.bfloat16
    ).contiguous()
    out_vk = torch.zeros_like(q)

    def encode_tmap_4d(t: torch.Tensor, h_dim: int) -> CUtensorMap:
        tmap = CUtensorMap()
        gdims = (ctypes.c_uint64 * 4)(D, S, h_dim, B)
        elem_b = 2
        gstrides = (ctypes.c_uint64 * 3)(
            D * elem_b,
            D * S * elem_b,
            D * S * h_dim * elem_b,
        )
        bdims = (ctypes.c_uint32 * 4)(64, 64, 1, 1)
        estrides = (ctypes.c_uint32 * 4)(1, 1, 1, 1)
        cu_check(
            libcuda.cuTensorMapEncodeTiled(
                ctypes.byref(tmap),
                CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                4,
                ctypes.c_void_p(t.data_ptr()),
                gdims,
                gstrides,
                bdims,
                estrides,
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            ),
            "cuTensorMapEncodeTiled(4D)",
        )
        return tmap

    tmap_q = encode_tmap_4d(q, H_q)
    tmap_k = encode_tmap_4d(k, H_kv)
    tmap_v = encode_tmap_4d(v, H_kv)
    tmap_o = encode_tmap_4d(out_vk, H_q)
    seq_len_c = ctypes.c_uint32(S)
    params = (ctypes.c_void_p * 5)(
        ctypes.addressof(tmap_q),
        ctypes.addressof(tmap_k),
        ctypes.addressof(tmap_v),
        ctypes.addressof(tmap_o),
        ctypes.addressof(seq_len_c),
    )

    stream_ptr = torch.cuda.current_stream().cuda_stream
    grid_dim_map = {
        "cdiv(S, 128)": S // q_tile_rows,
        "H_q": H_q,
        "B": B,
    }
    gx, gy, gz = (grid_dim_map[g] for g in launch["grid"])
    cfg = CUlaunchConfig(
        gridDimX=gx,
        gridDimY=gy,
        gridDimZ=gz,
        blockDimX=block_x,
        blockDimY=1,
        blockDimZ=1,
        sharedMemBytes=dyn_smem,
        hStream=ctypes.c_void_p(stream_ptr),
        attrs=None,
        numAttrs=0,
    )

    def run_vk() -> None:
        cu_check(libcuda.cuLaunchKernelEx(ctypes.byref(cfg), fn, params, None), "cuLaunchKernelEx")

    # Reference parity via PyTorch SDPA (GQA causal BF16).
    run_vk()
    ref_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    torch.cuda.synchronize()
    max_abs_err = float((out_vk.float() - ref_sdpa.float()).abs().max().item())
    parity_ok = bool(torch.isfinite(out_vk).all().item() and max_abs_err <= 5e-2)

    # Candidate SOTA baselines: PyTorch SDPA (FA2/FA3/cuDNN) and FlashInfer (if available).
    l2_buf = torch.empty((10 * 1024 * 1024,), device="cuda", dtype=torch.int32)

    def measure_pair(fn_a, fn_b) -> tuple[float, float]:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(10):
            fn_a()
            fn_b()
        torch.cuda.synchronize()
        a_us: list[float] = []
        b_us: list[float] = []
        for r in range(30):
            order = ((fn_a, a_us), (fn_b, b_us)) if (r & 1) == 0 else ((fn_b, b_us), (fn_a, a_us))
            for fn_cur, dst in order:
                l2_buf.add_(1)
                ev0.record()
                fn_cur()
                ev1.record()
                ev1.synchronize()
                dst.append(float(ev0.elapsed_time(ev1)) * 1000.0)
        return statistics.median(a_us), statistics.median(b_us)

    def run_sdpa() -> None:
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    vk_med, sota_med = measure_pair(run_vk, run_sdpa)
    baseline_name = "pytorch_sdpa_gqa_causal_bf16"

    # Also test FlashInfer BatchPrefillWithRaggedKVCacheWrapper if installed and runnable.
    try:
        import flashinfer

        q_rag = q.transpose(1, 2).reshape(B * S, H_q, D).contiguous()
        k_rag = k.transpose(1, 2).reshape(B * S, H_kv, D).contiguous()
        v_rag = v.transpose(1, 2).reshape(B * S, H_kv, D).contiguous()
        indptr = torch.arange(0, (B + 1) * S, S, device="cuda", dtype=torch.int32)
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
        wrapper.plan(
            indptr,
            indptr,
            H_q,
            H_kv,
            D,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )

        def run_fi() -> None:
            _ = wrapper.run(q_rag, k_rag, v_rag)

        fi_out = wrapper.run(q_rag, k_rag, v_rag)
        torch.cuda.synchronize()
        if torch.isfinite(fi_out).all().item():
            vk_med_fi, fi_med = measure_pair(run_vk, run_fi)
            if fi_med < sota_med:
                vk_med, sota_med = vk_med_fi, fi_med
                baseline_name = "flashinfer_batch_prefill_gqa_causal_bf16"
    except ImportError:
        pass
    except Exception as exc:
        print(f"warning: FlashInfer baseline skipped for {kname}: {exc}", file=sys.stderr)

    cu_check(libcuda.cuModuleUnload(mod), "cuModuleUnload")
    return {
        "name": kname,
        "sota_baseline": baseline_name,
        "vk_median_us": round(vk_med, 4),
        "sota_median_us": round(sota_med, 4),
        "sota_ratio": round(sota_med / vk_med, 6),
        "max_abs_err": max_abs_err,
        "parity_ok": parity_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("sm_90a", "sm_120a"), required=True)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--allow-below-target", action="store_true")
    args = ap.parse_args()

    script_dir = pathlib.Path(__file__).resolve().parent
    verikernel_root = script_dir.parent
    corpus_dir = verikernel_root / "corpus" / f"sota_{args.arch.replace('_', '')}"
    runner_src = script_dir / "sota_driver_cublaslt_runner.cu"
    cuda_root = resolve_cuda_root()
    kernel_names = ARCH_KERNEL_ORDER[args.arch]

    tmp_ctx = None
    if args.work_dir is not None:
        work_dir = args.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"vk_sota_{args.arch}_")
        work_dir = pathlib.Path(tmp_ctx.name)

    try:
        cubin_dir = work_dir / "cubins"
        cubin_dir.mkdir(parents=True, exist_ok=True)

        ptxas_ver = run_cmd(["ptxas", "--version"]).stdout.strip().splitlines()[-1]
        nvcc_ver = run_cmd(["nvcc", "--version"]).stdout.strip().splitlines()[-1]

        launches: dict[str, dict] = {}
        ptx_stats: dict[str, dict[str, int]] = {}
        hashes: dict[str, dict[str, str]] = {}

        for name in kernel_names:
            kdir = corpus_dir / name
            ptx_path = kdir / "kernel.ptx"
            spec_path = kdir / "spec.json"
            launch_path = kdir / "launch.json"
            launch = json.loads(launch_path.read_text())
            launches[name] = launch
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
                    f"-arch={args.arch}",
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
            max_smem = 232_448 if args.arch == "sm_90a" else 101_376
            if static_smem > 49_152:
                raise RuntimeError(f"`{name}` static SMEM {static_smem} exceeds 49152 B ceiling")
            if static_smem + dyn_smem > max_smem:
                raise RuntimeError(
                    f"`{name}` total SMEM {static_smem} + {dyn_smem} = {static_smem + dyn_smem} "
                    f"exceeds {args.arch} limit {max_smem}"
                )
            (cubin_dir / f"{name}.dyn_smem").write_text(str(dyn_smem))

        runner_bin = work_dir / f"sota_driver_cublaslt_runner_{args.arch}"
        nvcc_cmd = [
            "nvcc",
            "-O3",
            "-std=c++17",
            f"-arch={args.arch}",
            str(runner_src),
            "-o",
            str(runner_bin),
        ]
        if args.compile_only:
            stubs = cuda_root / "lib64/stubs"
            if stubs.is_dir():
                nvcc_cmd.append(f"-L{stubs}")
        nvcc_cmd.extend(["-lcuda", "-lcublasLt"])
        run_cmd(nvcc_cmd)

        if args.compile_only:
            print(
                f"compile-only OK ({args.arch}): {len(kernel_names)} certified cubins (0 spills) "
                f"+ sota_driver_cublaslt_runner compiled cleanly"
            )
            return

        run_proc = run_cmd([str(runner_bin), args.arch, str(cubin_dir)])
        gpu_name = ""
        compute_cap = ""
        driver_ver = 0
        results_by_name: dict[str, dict] = {}
        for line in run_proc.stdout.splitlines():
            if line.startswith("GPU_NAME="):
                gpu_name = line.split("=", 1)[1].strip()
            elif line.startswith("COMPUTE_CAPABILITY="):
                compute_cap = line.split("=", 1)[1].strip()
            elif line.startswith("DRIVER_VERSION="):
                driver_ver = int(line.split("=", 1)[1].strip())
            elif line.startswith("RESULT_JSON "):
                rec = json.loads(line.split(" ", 1)[1])
                results_by_name[rec["name"]] = rec

        fa_name = "flash_attention_gqa_wgmma" if args.arch == "sm_90a" else "flash_attention_gqa_mma"
        results_by_name[fa_name] = benchmark_flash_attention_live(
            args.arch, fa_name, cubin_dir / f"{fa_name}.cubin", launches[fa_name]
        )

        report_kernels = []
        any_fail = False
        for name in kernel_names:
            rec = results_by_name[name]
            merged = {
                "name": name,
                **hashes[name],
                **ptx_stats[name],
                "sota_baseline": rec["sota_baseline"],
                "vk_median_us": rec["vk_median_us"],
                "sota_median_us": rec["sota_median_us"],
                "sota_ratio": rec["sota_ratio"],
                "max_abs_err": rec["max_abs_err"],
                "parity_ok": rec["parity_ok"],
            }
            report_kernels.append(merged)
            status = "PASS" if (merged["parity_ok"] and merged["sota_ratio"] >= 0.95) else "FAIL"
            if status != "PASS":
                any_fail = True
            print(
                f"[{status}] {name:30s} vk={merged['vk_median_us']:8.2f}us "
                f"sota={merged['sota_median_us']:8.2f}us ratio={merged['sota_ratio']:.4f} "
                f"err={merged['max_abs_err']:.3e} parity={merged['parity_ok']} "
                f"regs={merged['registers']} ({merged['sota_baseline']})"
            )

        report = {
            "arch": args.arch,
            "gpu_name": gpu_name,
            "compute_capability": compute_cap,
            "driver_version": driver_ver,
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
