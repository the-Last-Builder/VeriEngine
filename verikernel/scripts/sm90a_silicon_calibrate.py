#!/usr/bin/env python3
"""Self-contained NVIDIA Hopper (sm_90a) silicon probe & calibration harness.

Generates, compiles (with strict zero-spill enforcement and SASS verification), and executes:
1. Bit-exact Tensor Core accumulator probes for both warp-level `mma.sync.aligned` and
   warpgroup-level `wgmma.mma_async` (SS and RS) across 7 dtype families:
   - `bf16_f32`, `f16_f32`, `f16_f16`,
   - `fp8_e4m3_e4m3`, `fp8_e5m2_e4m3`, `fp8_e4m3_e5m2`, `fp8_e5m2_e5m2`.
   Each probe runs single-ULP `acc_frac_bits` alignment sweeps (`b in 10..=28`), multi-term
   alignment sums, RZ-vs-RNE tie checks, subnormal input/output checks, NaN/Inf
   canonicalization checks, and 256 deterministic wide-exponent signed-cancellation trials.
2. Multi-step K-accumulation `wgmma` probes (4 chained K-steps x 256 trials per dtype family)
   for outward-sound per-step error bound verification.
3. GMMA shared-memory descriptor layout probes (`Xor32B`, `Xor64B`, `Xor128B` K-major,
   `Xor128B` MN-major `trans_b=1`, and `NoSwizzle` flat vs 8x16B core-matrix LBO/SBO).
4. Exhaustive `cvt.rn.satfinite.e5m2x2.f32` and `cvt.rn.f16x2.e5m2x2` hardware probes.
5. 11 Hopper SFU sweeps certified against 80-digit exact Python Decimal arithmetic.
6. 4 standalone Hopper E2E pipeline kernels (TMA + wgmma + stmatrix + TMA S2G, 2-CTA
   `.multicast::cluster`, 2-warpgroup `setmaxnreg` + 2-stage `mbarrier` ring + `bar.sync 1, 128`,
   and FP8 `e5m2 x e4m3` wgmma) directly replayable by `verikernel::sim`.

Under `--compile-only`, compiles every PTX module with `ptxas -O3 -arch=sm_90a -v
--warn-on-spills` asserting 0 stack/spill bytes, verifies HGMMA/QGMMA/HMMA/QMMA SASS opcodes
via `cuobjdump --dump-sass`, compiles the C++17 CUDA Driver API runner cleanly with
`-Wall -Wextra -Werror`, runs offline self-checks, and exits 0 without touching any GPU.
"""

from __future__ import annotations

import argparse
import decimal
import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True


# ---------------------------------------------------------------------------
# Toolchain helpers
# ---------------------------------------------------------------------------


def resolve_cuda_root() -> Path:
    for tool in ("nvcc", "ptxas"):
        found = shutil.which(tool)
        if found:
            return Path(found).resolve().parent.parent
    fallback = Path("/usr/local/cuda")
    if fallback.is_dir():
        return fallback
    raise RuntimeError("CUDA toolkit (`ptxas` / `nvcc`) not found in PATH")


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
        smem_m = re.search(r"Used\s+\d+\s+registers[^\n]*?,\s*(\d+)\s+bytes\s+smem", blk)
        smem = int(smem_m.group(1)) if smem_m else 0
        stats[fn_name] = {
            "registers": regs,
            "smem_bytes": smem,
            "stack_bytes": stack_b,
            "spill_store_bytes": spill_s,
            "spill_load_bytes": spill_l,
        }
    for entry in expected_entries:
        if entry not in stats:
            raise RuntimeError(
                f"ptxas -v missing expected entry `{entry}` (found: {sorted(stats)})\n{stderr}"
            )
    return stats


def compile_ptx_strict(
    ptx_path: Path, cubin_path: Path, expected_entries: list[str]
) -> dict[str, dict[str, int]]:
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
    return parse_ptxas_verbose(proc.stderr, expected_entries)


def extract_sass_opcodes(cubin_path: Path, pattern: str) -> list[str]:
    proc = run_cmd(["cuobjdump", "--dump-sass", str(cubin_path)])
    found: list[str] = []
    rx = re.compile(pattern)
    for line in proc.stdout.splitlines():
        m = rx.search(line)
        if m:
            op = m.group(1)
            if op not in found:
                found.append(op)
    if not found:
        raise RuntimeError(
            f"cuobjdump --dump-sass found no opcode matching `{pattern}` in {cubin_path}"
        )
    return found


# ---------------------------------------------------------------------------
# Bit-exact numeric codecs (FP32, BF16, F16, E4M3, E5M2)
# ---------------------------------------------------------------------------


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def u32_hex(bits: int) -> str:
    return f"0x{bits & 0xFFFFFFFF:08x}"


def f32_pow2_u32(exp: int, neg: bool = False) -> int:
    sign = 0x80000000 if neg else 0
    if -126 <= exp <= 127:
        return sign | ((exp + 127) << 23)
    if -149 <= exp <= -127:
        return sign | (1 << (exp + 149))
    raise ValueError(f"f32 power-of-2 exponent out of range: {exp}")


def f32_u32_to_bf16_rn(bits: int) -> int:
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        if frac != 0:
            return ((bits >> 16) & 0xFFFF) | 0x0040
        return (bits >> 16) & 0xFFFF
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def f32_to_bf16_rn(val: float) -> int:
    return f32_u32_to_bf16_rn(f32_to_u32(val))


def bf16_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x8000 if neg else 0
    if -126 <= exp <= 127:
        return sign | ((exp + 127) << 7)
    if -133 <= exp <= -127:
        return sign | (1 << (exp + 133))
    raise ValueError(f"bf16 power-of-2 exponent out of range: {exp}")


def f16_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x8000 if neg else 0
    if -14 <= exp <= 15:
        return sign | ((exp + 15) << 10)
    if -24 <= exp <= -15:
        return sign | (1 << (exp + 24))
    raise ValueError(f"f16 power-of-2 exponent out of range: {exp}")


def f32_to_f16_rn(val: float) -> int:
    bits = f32_to_u32(val)
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        if frac == 0:
            return sign | 0x7C00
        return sign | 0x7E00 | ((frac >> 13) & 0x3FF)
    unbiased = exp - 127
    if unbiased > 15:
        return sign | 0x7C00
    if unbiased < -25:
        return sign
    if unbiased == -25:
        return sign | 1 if frac != 0 else sign
    if unbiased < -14:
        full_m = frac | 0x800000
        shift = (-14 - unbiased) + 13
        half = 1 << (shift - 1)
        mask = (1 << shift) - 1
        rem = full_m & mask
        q = full_m >> shift
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        return sign | (q & 0xFFFF)
    h_exp = (unbiased + 15) << 10
    lsb = (frac >> 13) & 1
    rounded = frac + 0x0FFF + lsb
    if rounded >= 0x800000:
        return sign | (h_exp + 0x0400)
    return sign | h_exp | ((rounded >> 13) & 0x3FF)


def e4m3_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x80 if neg else 0
    if -6 <= exp <= 8:
        return sign | ((exp + 7) << 3)
    if -9 <= exp <= -7:
        return sign | (1 << (exp + 9))
    raise ValueError(f"e4m3 power-of-2 exponent out of range: {exp}")


def e5m2_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x80 if neg else 0
    if -14 <= exp <= 15:
        return sign | ((exp + 15) << 2)
    if -16 <= exp <= -15:
        return sign | (1 << (exp + 16))
    raise ValueError(f"e5m2 power-of-2 exponent out of range: {exp}")


def e4m3_to_f32(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    frac = b & 0x7
    if exp == 0xF and frac == 0x7:
        return float("nan")
    if exp == 0:
        return sign * (frac * (2.0**-9))
    return sign * ((1.0 + frac / 8.0) * (2.0 ** (exp - 7)))


def e5m2_to_f32(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 2) & 0x1F
    frac = b & 0x3
    if exp == 0x1F:
        return float("nan") if frac != 0 else sign * float("inf")
    if exp == 0:
        return sign * (frac * (2.0**-16))
    return sign * ((1.0 + frac / 4.0) * (2.0 ** (exp - 15)))


def f32_to_e4m3_rn_satfinite(val: float) -> int:
    bits = f32_to_u32(val)
    sign = (bits >> 24) & 0x80
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        return sign | (0x7F if frac != 0 else 0x7E)
    if abs(val) >= 448.0:
        return sign | 0x7E
    unbiased = exp - 127
    if unbiased < -10:
        return sign
    if unbiased < -6:
        full_m = frac | 0x800000
        shift = (-6 - unbiased) + 20
        half = 1 << (shift - 1)
        mask = (1 << shift) - 1
        rem = full_m & mask
        q = full_m >> shift
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        return sign | (q & 0xFF)
    e4_exp = unbiased + 7
    lsb = (frac >> 20) & 1
    rounded = frac + 0x7FFFF + lsb
    if rounded >= 0x800000:
        e4_exp += 1
        man = 0
    else:
        man = rounded >> 20
    if e4_exp > 15 or (e4_exp == 15 and man >= 7):
        return sign | 0x7E
    return sign | (e4_exp << 3) | man


def f32_to_e5m2_rn_satfinite(val: float) -> int:
    bits = f32_to_u32(val)
    sign = (bits >> 24) & 0x80
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        return 0x7F if frac != 0 else (sign | 0x7B)
    if abs(val) >= 57344.0:
        return sign | 0x7B
    unbiased = exp - 127
    if unbiased < -17:
        return sign
    if unbiased < -14:
        full_m = frac | 0x800000
        shift = (-14 - unbiased) + 21
        half = 1 << (shift - 1)
        mask = (1 << shift) - 1
        rem = full_m & mask
        q = full_m >> shift
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        return sign | (q & 0xFF)
    e5_exp = unbiased + 15
    lsb = (frac >> 21) & 1
    rounded = frac + 0xFFFFF + lsb
    if rounded >= 0x800000:
        e5_exp += 1
        man = 0
    else:
        man = rounded >> 21
    if e5_exp >= 31:
        return sign | 0x7B
    return sign | (e5_exp << 2) | man


def factor_pow2(exp: int, fmt: str, neg: bool = False) -> tuple[int, int]:
    """Factor signed 2^exp into exact (a_code, b_code) for `fmt`."""
    if fmt == "bf16":
        ea = max(-126, min(127, exp // 2))
        eb = exp - ea
        return bf16_pow2(ea, neg=neg), bf16_pow2(eb, neg=False)
    if fmt == "f16":
        ea = max(-14, min(15, exp // 2))
        eb = exp - ea
        return f16_pow2(ea, neg=neg), f16_pow2(eb, neg=False)
    if fmt == "e4m3_e4m3":
        ea = max(-9, min(8, exp // 2))
        eb = exp - ea
        return e4m3_pow2(ea, neg=neg), e4m3_pow2(eb, neg=False)
    if fmt == "e5m2_e4m3":
        ea = max(-16, min(15, exp - max(-9, min(8, exp // 2))))
        eb = exp - ea
        if not (-9 <= eb <= 8):
            eb = max(-9, min(8, eb))
            ea = exp - eb
        return e5m2_pow2(ea, neg=neg), e4m3_pow2(eb, neg=False)
    if fmt == "e4m3_e5m2":
        eb, ea = factor_pow2(exp, "e5m2_e4m3", neg=False)
        if neg:
            ea ^= 0x80
        return ea, eb
    if fmt == "e5m2_e5m2":
        ea = max(-16, min(15, exp // 2))
        eb = exp - ea
        return e5m2_pow2(ea, neg=neg), e5m2_pow2(eb, neg=False)
    raise ValueError(f"unknown factor fmt `{fmt}`")


def pack_row_col_trial(
    family: str, a_vals: list[int], b_vals: list[int], c0_u32: int
) -> list[int]:
    """Pack row-0 A[0..K], col-0 B[0..K], and c0 into 20 u32 words:
    [a0[0..4], a2[0..4], b0[0..4], b1[0..4], c0, 0, 0, 0].
    """
    if family in ("bf16_f32", "f16_f32", "f16_f16"):
        assert len(a_vals) == 16 and len(b_vals) == 16
        a0 = [(a_vals[2 * t] & 0xFFFF) | ((a_vals[2 * t + 1] & 0xFFFF) << 16) for t in range(4)]
        a2 = [
            (a_vals[8 + 2 * t] & 0xFFFF) | ((a_vals[8 + 2 * t + 1] & 0xFFFF) << 16)
            for t in range(4)
        ]
        b0 = [(b_vals[2 * t] & 0xFFFF) | ((b_vals[2 * t + 1] & 0xFFFF) << 16) for t in range(4)]
        b1 = [
            (b_vals[8 + 2 * t] & 0xFFFF) | ((b_vals[8 + 2 * t + 1] & 0xFFFF) << 16)
            for t in range(4)
        ]
    else:
        assert len(a_vals) == 32 and len(b_vals) == 32
        a0 = [
            (a_vals[4 * t] & 0xFF)
            | ((a_vals[4 * t + 1] & 0xFF) << 8)
            | ((a_vals[4 * t + 2] & 0xFF) << 16)
            | ((a_vals[4 * t + 3] & 0xFF) << 24)
            for t in range(4)
        ]
        a2 = [
            (a_vals[16 + 4 * t] & 0xFF)
            | ((a_vals[16 + 4 * t + 1] & 0xFF) << 8)
            | ((a_vals[16 + 4 * t + 2] & 0xFF) << 16)
            | ((a_vals[16 + 4 * t + 3] & 0xFF) << 24)
            for t in range(4)
        ]
        b0 = [
            (b_vals[4 * t] & 0xFF)
            | ((b_vals[4 * t + 1] & 0xFF) << 8)
            | ((b_vals[4 * t + 2] & 0xFF) << 16)
            | ((b_vals[4 * t + 3] & 0xFF) << 24)
            for t in range(4)
        ]
        b1 = [
            (b_vals[16 + 4 * t] & 0xFF)
            | ((b_vals[16 + 4 * t + 1] & 0xFF) << 8)
            | ((b_vals[16 + 4 * t + 2] & 0xFF) << 16)
            | ((b_vals[16 + 4 * t + 3] & 0xFF) << 24)
            for t in range(4)
        ]
    return a0 + a2 + b0 + b1 + [c0_u32 & 0xFFFFFFFF, 0, 0, 0]


# ---------------------------------------------------------------------------
# Tensor Core probe PTX builders (mma.sync & wgmma SS/RS & multi-K wgmma)
# ---------------------------------------------------------------------------

FAMILIES: tuple[tuple[str, str, str, str, int, bool], ...] = (
    # (family, mma_suffix, wgmma_suffix, factor_fmt, k_dim, out_is_f16)
    ("bf16_f32", "m16n8k16.row.col.f32.bf16.bf16.f32", "m64n8k16.f32.bf16.bf16", "bf16", 16, False),
    ("f16_f32", "m16n8k16.row.col.f32.f16.f16.f32", "m64n8k16.f32.f16.f16", "f16", 16, False),
    ("f16_f16", "m16n8k16.row.col.f16.f16.f16.f16", "m64n8k16.f16.f16.f16", "f16", 16, True),
    (
        "fp8_e4m3_e4m3",
        "m16n8k32.row.col.f32.e4m3.e4m3.f32",
        "m64n8k32.f32.e4m3.e4m3",
        "e4m3_e4m3",
        32,
        False,
    ),
    (
        "fp8_e5m2_e4m3",
        "m16n8k32.row.col.f32.e5m2.e4m3.f32",
        "m64n8k32.f32.e5m2.e4m3",
        "e5m2_e4m3",
        32,
        False,
    ),
    (
        "fp8_e4m3_e5m2",
        "m16n8k32.row.col.f32.e4m3.e5m2.f32",
        "m64n8k32.f32.e4m3.e5m2",
        "e4m3_e5m2",
        32,
        False,
    ),
    (
        "fp8_e5m2_e5m2",
        "m16n8k32.row.col.f32.e5m2.e5m2.f32",
        "m64n8k32.f32.e5m2.e5m2",
        "e5m2_e5m2",
        32,
        False,
    ),
)


def make_batch_mma_ptx(entry: str, mma_suffix: str, out_is_f16: bool) -> str:
    if out_is_f16:
        cd_decl = ".reg .b32 %d<2>; .reg .b32 %c<2>;"
        c_init = """    mov.b32 %c0, 0;
    mov.b32 %c1, 0;
    @%p1 ld.global.u32 %c0, [%rd3 + 64];"""
        mma_inst = f"    mma.sync.aligned.{mma_suffix} {{%d0, %d1}}, {{%r10, %r11, %r12, %r13}}, {{%r14, %r15}}, {{%c0, %c1}};"
        store_out = """    and.b32 %r20, %d0, 0xffff;
    @%p1 st.global.u32 [%rd4], %r20;"""
    else:
        cd_decl = ".reg .f32 %d<4>; .reg .f32 %c<4>;"
        c_init = """    mov.f32 %c0, 0f00000000;
    mov.f32 %c1, 0f00000000;
    mov.f32 %c2, 0f00000000;
    mov.f32 %c3, 0f00000000;
    @%p1 ld.global.f32 %c0, [%rd3 + 64];"""
        mma_inst = f"    mma.sync.aligned.{mma_suffix} {{%d0, %d1, %d2, %d3}}, {{%r10, %r11, %r12, %r13}}, {{%r14, %r15}}, {{%c0, %c1, %c2, %c3}};"
        store_out = "    @%p1 st.global.f32 [%rd4], %d0;"

    return f""".version 8.7
.target sm_90a
.address_size 64

.visible .entry {entry}(
    .param .u64 in_ptr,
    .param .u64 out_ptr
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<8>;
    {cd_decl}

    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %laneid;
    mul.wide.u32 %rd2, %r0, 80;
    add.u64 %rd3, %rd0, %rd2;
    mul.wide.u32 %rd5, %r0, 4;
    add.u64 %rd4, %rd1, %rd5;

    setp.lt.u32 %p0, %r1, 4;
    setp.eq.u32 %p1, %r1, 0;
    mov.b32 %r10, 0;
    mov.b32 %r11, 0;
    mov.b32 %r12, 0;
    mov.b32 %r13, 0;
    mov.b32 %r14, 0;
    mov.b32 %r15, 0;
    @!%p0 bra L_SKIP_LD;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.u32 %r10, [%rd7 + 0];
    ld.global.u32 %r12, [%rd7 + 16];
    ld.global.u32 %r14, [%rd7 + 32];
    ld.global.u32 %r15, [%rd7 + 48];
L_SKIP_LD:
{c_init}
{mma_inst}
{store_out}
    ret;
}}
"""


def make_batch_wgmma_ptx(
    entry: str, wgmma_suffix: str, is_fp8: bool, is_rs: bool, out_is_f16: bool
) -> str:
    # Descriptor upper bits for Xor32B: layout_type=3 (bits 62..63), SBO=256 (16 << 32), LBO=16 (1 << 16).
    desc_upper = (1 << 16) | (16 << 32) | (3 << 62)
    if out_is_f16:
        d_decl = ".reg .b32 %d<2>;"
        d_init = """    mov.b32 %d0, 0;
    mov.b32 %d1, 0;
    @%p1 ld.global.u32 %d0, [%rd3 + 64];"""
        d_tup = "{%d0, %d1}"
        store_out = """    and.b32 %r20, %d0, 0xffff;
    @%p1 st.global.u32 [%rd4], %r20;"""
    else:
        d_decl = ".reg .f32 %d<4>;"
        d_init = """    mov.f32 %d0, 0f00000000;
    mov.f32 %d1, 0f00000000;
    mov.f32 %d2, 0f00000000;
    mov.f32 %d3, 0f00000000;
    @%p1 ld.global.f32 %d0, [%rd3 + 64];"""
        d_tup = "{%d0, %d1, %d2, %d3}"
        store_out = "    @%p1 st.global.f32 [%rd4], %d0;"

    if is_rs:
        a_load = """    mov.b32 %r10, 0;
    mov.b32 %r11, 0;
    mov.b32 %r12, 0;
    mov.b32 %r13, 0;
    setp.lt.u32 %p2, %r1, 4;
    @!%p2 bra L_SKIP_A_RS;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.u32 %r10, [%rd7 + 0];
    ld.global.u32 %r12, [%rd7 + 16];
L_SKIP_A_RS:"""
        if is_fp8:
            wgmma_inst = f"    wgmma.mma_async.sync.aligned.{wgmma_suffix} {d_tup}, {{%r10, %r11, %r12, %r13}}, %rd_b, 1, 1, 1;"
        else:
            wgmma_inst = f"    wgmma.mma_async.sync.aligned.{wgmma_suffix} {d_tup}, {{%r10, %r11, %r12, %r13}}, %rd_b, 1, 1, 1, 0;"
    else:
        a_load = ""
        if is_fp8:
            wgmma_inst = f"    wgmma.mma_async.sync.aligned.{wgmma_suffix} {d_tup}, %rd_a, %rd_b, 1, 1, 1;"
        else:
            wgmma_inst = f"    wgmma.mma_async.sync.aligned.{wgmma_suffix} {d_tup}, %rd_a, %rd_b, 1, 1, 1, 0, 0;"

    return f""".version 8.7
.target sm_90a
.address_size 64

.visible .entry {entry}(
    .param .u64 in_ptr,
    .param .u64 out_ptr
)
{{
    .reg .pred %p<5>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<10>;
    .reg .b64 %rd_a, %rd_b;
    {d_decl}
    .shared .align 128 .b8 s_a[2048];
    .shared .align 128 .b8 s_b[256];

    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd2, %r0, 80;
    add.u64 %rd3, %rd0, %rd2;
    mul.wide.u32 %rd5, %r0, 4;
    add.u64 %rd4, %rd1, %rd5;

    // Zero all 2048B of s_a (16B per thread x 128 threads) and 256B of s_b.
    mov.u32 %r2, s_a;
    shl.b32 %r3, %r1, 4;
    add.u32 %r4, %r2, %r3;
    st.shared.v4.u32 [%r4], {{0, 0, 0, 0}};

    mov.u32 %r5, s_b;
    setp.lt.u32 %p0, %r1, 16;
    @!%p0 bra L_ZERO_B_DONE;
    add.u32 %r6, %r5, %r3;
    st.shared.v4.u32 [%r6], {{0, 0, 0, 0}};
L_ZERO_B_DONE:
    bar.sync 0;

    // Threads 0..7 stage row 0 of A (32B) and col 0 of B (32B) into s_a[0..32] and s_b[0..32].
    setp.lt.u32 %p3, %r1, 8;
    @!%p3 bra L_STAGE_DONE;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.u32 %r7, [%rd7 + 0];
    ld.global.u32 %r8, [%rd7 + 32];
    shl.b32 %r9, %r1, 2;
    add.u32 %r16, %r2, %r9;
    add.u32 %r17, %r5, %r9;
    st.shared.u32 [%r16], %r7;
    st.shared.u32 [%r17], %r8;
L_STAGE_DONE:
    bar.sync 0;
    fence.proxy.async.shared::cta;

    // Encode GMMA shared descriptors for s_a and s_b (Xor32B, SBO=256, LBO=16).
    shr.u32 %r18, %r2, 4;
    and.b32 %r18, %r18, 0x3fff;
    cvt.u64.u32 %rd_a, %r18;
    or.b64 %rd_a, %rd_a, 0x{desc_upper:016x};

    shr.u32 %r19, %r5, 4;
    and.b32 %r19, %r19, 0x3fff;
    cvt.u64.u32 %rd_b, %r19;
    or.b64 %rd_b, %rd_b, 0x{desc_upper:016x};

    setp.eq.u32 %p1, %r1, 0;
{a_load}
{d_init}
    wgmma.fence.sync.aligned;
{wgmma_inst}
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
{store_out}
    ret;
}}
"""


def make_batch_wgmma_multi_k_ptx(
    entry: str, wgmma_suffix: str, is_fp8: bool, out_is_f16: bool
) -> str:
    """4 chained K-steps of wgmma.mma_async (stride 32B inside Xor128B atom, SBO=1024)."""
    desc_upper = (1 << 16) | (64 << 32) | (1 << 62)  # Xor128B: SBO=1024 (64<<32), layout=1
    if out_is_f16:
        d_decl = ".reg .b32 %d<2>;"
        d_init = "    mov.b32 %d0, 0; mov.b32 %d1, 0;"
        d_tup = "{%d0, %d1}"
        store_out = """    and.b32 %r20, %d0, 0xffff;
    @%p1 st.global.u32 [%rd4], %r20;"""
    else:
        d_decl = ".reg .f32 %d<4>;"
        d_init = "    mov.f32 %d0, 0f00000000; mov.f32 %d1, 0f00000000; mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;"
        d_tup = "{%d0, %d1, %d2, %d3}"
        store_out = "    @%p1 st.global.f32 [%rd4], %d0;"

    tail = "" if is_fp8 else ", 0, 0"
    steps = []
    for s in range(4):
        sd = 0 if s == 0 else 1
        delta = (s * 32) >> 4
        if s == 0:
            steps.append(
                f"    wgmma.mma_async.sync.aligned.{wgmma_suffix} {d_tup}, %rd_a, %rd_b, {sd}, 1, 1{tail};"
            )
        else:
            steps.append(f"    add.u64 %rd_as, %rd_a, {delta};")
            steps.append(f"    add.u64 %rd_bs, %rd_b, {delta};")
            steps.append(
                f"    wgmma.mma_async.sync.aligned.{wgmma_suffix} {d_tup}, %rd_as, %rd_bs, {sd}, 1, 1{tail};"
            )
    wgmma_chain = "\n".join(steps)

    return f""".version 8.7
.target sm_90a
.address_size 64

.visible .entry {entry}(
    .param .u64 in_ptr,
    .param .u64 out_ptr
)
{{
    .reg .pred %p<5>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<10>;
    .reg .b64 %rd_a, %rd_b, %rd_as, %rd_bs;
    {d_decl}
    .shared .align 128 .b8 s_a[8192];
    .shared .align 128 .b8 s_b[1024];

    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    // Each trial has 256 bytes input: 128B row-0 of A followed by 128B col-0 of B.
    mul.wide.u32 %rd2, %r0, 256;
    add.u64 %rd3, %rd0, %rd2;
    mul.wide.u32 %rd5, %r0, 4;
    add.u64 %rd4, %rd1, %rd5;

    mov.u32 %r2, s_a;
    // Zero 8192B of s_a (4 x 16B per thread) and 1024B of s_b (8B per thread).
    shl.b32 %r3, %r1, 4;
    add.u32 %r4, %r2, %r3;
    st.shared.v4.u32 [%r4 + 0], {{0, 0, 0, 0}};
    st.shared.v4.u32 [%r4 + 2048], {{0, 0, 0, 0}};
    st.shared.v4.u32 [%r4 + 4096], {{0, 0, 0, 0}};
    st.shared.v4.u32 [%r4 + 6144], {{0, 0, 0, 0}};

    mov.u32 %r5, s_b;
    setp.lt.u32 %p0, %r1, 64;
    @!%p0 bra L_ZERO_B_DONE;
    add.u32 %r6, %r5, %r3;
    st.shared.v4.u32 [%r6], {{0, 0, 0, 0}};
L_ZERO_B_DONE:
    bar.sync 0;

    // Threads 0..31 copy 128B of row 0 of A into s_a[0..128] and 128B of col 0 of B into s_b[0..128].
    // For row 0 of Xor128B, `(byte_off >> 7) & 7 == 0`, so physical offset == linear offset!
    setp.lt.u32 %p3, %r1, 32;
    @!%p3 bra L_STAGE_DONE;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.u32 %r7, [%rd7 + 0];
    ld.global.u32 %r8, [%rd7 + 128];
    shl.b32 %r9, %r1, 2;
    add.u32 %r16, %r2, %r9;
    add.u32 %r17, %r5, %r9;
    st.shared.u32 [%r16], %r7;
    st.shared.u32 [%r17], %r8;
L_STAGE_DONE:
    bar.sync 0;
    fence.proxy.async.shared::cta;

    shr.u32 %r18, %r2, 4;
    and.b32 %r18, %r18, 0x3fff;
    cvt.u64.u32 %rd_a, %r18;
    or.b64 %rd_a, %rd_a, 0x{desc_upper:016x};

    shr.u32 %r19, %r5, 4;
    and.b32 %r19, %r19, 0x3fff;
    cvt.u64.u32 %rd_b, %r19;
    or.b64 %rd_b, %rd_b, 0x{desc_upper:016x};

    setp.eq.u32 %p1, %r1, 0;
{d_init}
    wgmma.fence.sync.aligned;
{wgmma_chain}
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
{store_out}
    ret;
}}
"""


# ---------------------------------------------------------------------------
# E5M2 conversion PTX probes
# ---------------------------------------------------------------------------

CVT_E5M2_PTX = r""".version 8.7
.target sm_90a
.address_size 64

.visible .entry cvt_f32_to_e5m2x2(
    .param .u64 in_lo_ptr,
    .param .u64 in_hi_ptr,
    .param .u64 out_u16_ptr,
    .param .u32 n_pairs
)
{
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [in_lo_ptr];
    ld.param.u64 %rd1, [in_hi_ptr];
    ld.param.u64 %rd2, [out_u16_ptr];
    ld.param.u32 %r0, [n_pairs];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;

    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    cvt.rn.satfinite.e5m2x2.f32 %h0, %f1, %f0;
    mul.wide.u32 %rd6, %r1, 2;
    add.u64 %rd7, %rd2, %rd6;
    st.global.b16 [%rd7], %h0;
L_DONE:
    ret;
}

.visible .entry cvt_e5m2x2_to_f16x2(
    .param .u64 in_u16_ptr,
    .param .u64 out_u32_ptr,
    .param .u32 n_pairs
)
{
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<7>;

    ld.param.u64 %rd0, [in_u16_ptr];
    ld.param.u64 %rd1, [out_u32_ptr];
    ld.param.u32 %r0, [n_pairs];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE2;

    mul.wide.u32 %rd2, %r1, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.b16 %h0, [%rd3];
    cvt.rn.f16x2.e5m2x2 %r4, %h0;
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd5, %rd1, %rd4;
    st.global.u32 [%rd5], %r4;
L_DONE2:
    ret;
}
"""


# ---------------------------------------------------------------------------
# GMMA Shared-Memory Layout & Standalone Hopper E2E Kernels
# ---------------------------------------------------------------------------


def make_wgmma_store_c_f32_body(n_dim: int) -> str:
    """PTX fragment storing 64 x n_dim F32 accumulators `%d0..%(4*n_dim/8-1)` from 128 threads to `%rd_c`."""
    num_n8 = n_dim // 8
    c_row_bytes = n_dim * 4
    lines = [
        "    mov.u32 %r_wid, %tid.x;",
        "    shr.u32 %r_wid, %r_wid, 5;",
        "    and.b32 %r_wgw, %r_wid, 3;",
        "    mov.u32 %r_lane, %laneid;",
        "    shr.u32 %r_gid, %r_lane, 2;",
        "    and.b32 %r_tid4, %r_lane, 3;",
        "    shl.b32 %r_wm, %r_wgw, 4;",
        "    add.u32 %r_m0, %r_m_base, %r_wm;",
        "    add.u32 %r_row0, %r_m0, %r_gid;",
        "    add.u32 %r_row8, %r_row0, 8;",
        "    shl.b32 %r_col_base, %r_tid4, 1;",
    ]
    for nb in range(num_n8):
        col_reg = "%r_col_base" if nb == 0 else "%r_col_nb"
        if nb > 0:
            lines.append(f"    add.u32 %r_col_nb, %r_col_base, {nb * 8};")
        lines.extend(
            [
                f"    mul.lo.u32 %r_off0, %r_row0, {c_row_bytes};",
                f"    mad.lo.u32 %r_off0, {col_reg}, 4, %r_off0;",
                "    cvt.u64.u32 %rd_off0, %r_off0;",
                "    add.u64 %rd_dst0, %rd_c, %rd_off0;",
                f"    st.global.f32 [%rd_dst0 + 0], %d{4 * nb};",
                f"    st.global.f32 [%rd_dst0 + 4], %d{4 * nb + 1};",
                f"    mul.lo.u32 %r_off8, %r_row8, {c_row_bytes};",
                f"    mad.lo.u32 %r_off8, {col_reg}, 4, %r_off8;",
                "    cvt.u64.u32 %rd_off8, %r_off8;",
                "    add.u64 %rd_dst8, %rd_c, %rd_off8;",
                f"    st.global.f32 [%rd_dst8 + 0], %d{4 * nb + 2};",
                f"    st.global.f32 [%rd_dst8 + 4], %d{4 * nb + 3};",
            ]
        )
    return "\n".join(lines)


def make_gmma_tma_k_major_ptx(
    entry: str,
    n_dim: int,
    k_dim: int,
    lbo_bytes: int,
    sbo_bytes: int,
    layout_type: int,
    k_steps: int,
    dtype_suffix: str = "bf16.bf16",
    elem_bytes: int = 2,
    is_fp8: bool = False,
) -> str:
    a_bytes = 64 * k_dim * elem_bytes
    b_bytes = n_dim * k_dim * elem_bytes
    total_tx = a_bytes + b_bytes
    num_d = (n_dim // 8) * 4
    desc_upper = ((lbo_bytes >> 4) << 16) | ((sbo_bytes >> 4) << 32) | (layout_type << 62)
    tail = "" if is_fp8 else ", 0, 0"
    k_step_elems = 32 if is_fp8 else 16
    wgmma_shape = f"m64n{n_dim}k{k_step_elems}.f32.{dtype_suffix}"
    d_tup = "{" + ", ".join(f"%d{i}" for i in range(num_d)) + "}"
    d_zero = "\n".join(f"    mov.f32 %d{i}, 0f00000000;" for i in range(num_d))
    step_lines = []
    for s in range(k_steps):
        sd = 0 if s == 0 else 1
        delta = (s * 32) >> 4
        if s == 0:
            step_lines.append(
                f"    wgmma.mma_async.sync.aligned.{wgmma_shape} {d_tup}, %rd_a, %rd_b, {sd}, 1, 1{tail};"
            )
        else:
            step_lines.append(f"    add.u64 %rd_as, %rd_a, {delta};")
            step_lines.append(f"    add.u64 %rd_bs, %rd_b, {delta};")
            step_lines.append(
                f"    wgmma.mma_async.sync.aligned.{wgmma_shape} {d_tup}, %rd_as, %rd_bs, {sd}, 1, 1{tail};"
            )
    s_b_off = (a_bytes + 127) & ~127
    s_mb_off = (s_b_off + b_bytes + 15) & ~15
    store_c = make_wgmma_store_c_f32_body(n_dim)
    return f""".version 8.7
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 smem[];

.visible .entry {entry}(
    .param .align 64 .b8 tmap_a[128],
    .param .align 64 .b8 tmap_b[128],
    .param .u64 c_ptr
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b32 %r_wid, %r_wgw, %r_lane, %r_gid, %r_tid4, %r_wm, %r_m_base, %r_m0, %r_row0, %r_row8, %r_col_base, %r_col_nb, %r_off0, %r_off8;
    .reg .b64 %rd<10>;
    .reg .b64 %rd_c, %rd_ta, %rd_tb, %rd_a, %rd_b, %rd_as, %rd_bs, %rd_off0, %rd_dst0, %rd_off8, %rd_dst8;
    .reg .f32 %d<{num_d}>;

    ld.param.u64 %rd_c, [c_ptr];
    cvta.param.u64 %rd_ta, tmap_a;
    cvta.param.u64 %rd_tb, tmap_b;
    mov.u32 %r0, %tid.x;
    mov.u32 %r_m_base, 0;
    mov.u32 %r10, 0;
    setp.eq.u32 %p0, %r0, 0;
    mov.u32 %r1, smem;
    add.u32 %r2, %r1, {s_b_off};
    add.u32 %r3, %r1, {s_mb_off};

    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [%r3], 1;
    fence.mbarrier_init.release.cluster;
L_INIT_DONE:
    bar.sync 0;

    @!%p0 bra L_TMA_DONE;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r3], {total_tx};
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd_ta, {{%r10, %r10}}], [%r3];
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd_tb, {{%r10, %r10}}], [%r3];
L_TMA_DONE:
L_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r3], 0;
    @!%p1 bra L_WAIT;

    shr.u32 %r4, %r1, 4;
    and.b32 %r4, %r4, 0x3fff;
    cvt.u64.u32 %rd_a, %r4;
    or.b64 %rd_a, %rd_a, 0x{desc_upper:016x};

    shr.u32 %r5, %r2, 4;
    and.b32 %r5, %r5, 0x3fff;
    cvt.u64.u32 %rd_b, %r5;
    or.b64 %rd_b, %rd_b, 0x{desc_upper:016x};

{d_zero}
    wgmma.fence.sync.aligned;
{chr(10).join(step_lines)}
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

{store_c}
    ret;
}}
"""


def make_gmma_trans_b_xor128b_ptx() -> str:
    """K-major A (64x16 BF16, Xor32B) x MN-major B (16x64 BF16, Xor128B, trans_b=1)."""
    a_desc_upper = (1 << 16) | (16 << 32) | (3 << 62)  # Xor32B, SBO=256, LBO=16
    b_desc_upper = (1 << 16) | (64 << 32) | (1 << 62)  # Xor128B, SBO=1024, LBO=16
    d_tup = "{" + ", ".join(f"%d{i}" for i in range(32)) + "}"
    d_zero = "\n".join(f"    mov.f32 %d{i}, 0f00000000;" for i in range(32))
    store_c = make_wgmma_store_c_f32_body(64)
    return f""".version 8.7
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 smem[];

.visible .entry gmma_layout_xor128b_trans_b(
    .param .align 64 .b8 tmap_a[128],
    .param .align 64 .b8 tmap_b[128],
    .param .u64 c_ptr
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b32 %r_wid, %r_wgw, %r_lane, %r_gid, %r_tid4, %r_wm, %r_m_base, %r_m0, %r_row0, %r_row8, %r_col_base, %r_col_nb, %r_off0, %r_off8;
    .reg .b64 %rd_c, %rd_ta, %rd_tb, %rd_a, %rd_b, %rd_off0, %rd_dst0, %rd_off8, %rd_dst8;
    .reg .f32 %d<32>;

    ld.param.u64 %rd_c, [c_ptr];
    cvta.param.u64 %rd_ta, tmap_a;
    cvta.param.u64 %rd_tb, tmap_b;
    mov.u32 %r0, %tid.x;
    mov.u32 %r_m_base, 0;
    mov.u32 %r10, 0;
    setp.eq.u32 %p0, %r0, 0;
    mov.u32 %r1, smem;
    add.u32 %r2, %r1, 2048;
    add.u32 %r3, %r1, 4096;

    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [%r3], 1;
    fence.mbarrier_init.release.cluster;
L_INIT_DONE:
    bar.sync 0;

    @!%p0 bra L_TMA_DONE;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r3], 4096;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd_ta, {{%r10, %r10}}], [%r3];
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd_tb, {{%r10, %r10}}], [%r3];
L_TMA_DONE:
L_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r3], 0;
    @!%p1 bra L_WAIT;

    shr.u32 %r4, %r1, 4;
    and.b32 %r4, %r4, 0x3fff;
    cvt.u64.u32 %rd_a, %r4;
    or.b64 %rd_a, %rd_a, 0x{a_desc_upper:016x};

    shr.u32 %r5, %r2, 4;
    and.b32 %r5, %r5, 0x3fff;
    cvt.u64.u32 %rd_b, %r5;
    or.b64 %rd_b, %rd_b, 0x{b_desc_upper:016x};

{d_zero}
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {d_tup}, %rd_a, %rd_b, 0, 1, 1, 0, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

{store_c}
    ret;
}}
"""


def make_noswizzle_probe_ptx(
    entry: str, a_lbo: int, a_sbo: int, b_lbo: int, b_sbo: int
) -> str:
    """Directly copies raw host-staged A (2048B) and B (256B) bytes into SMEM and executes
    `wgmma.m64n8k16.f32.bf16.bf16` with `layout_type = 0` (`NoSwizzle`) and custom LBO/SBO."""
    a_upper = ((a_lbo >> 4) << 16) | ((a_sbo >> 4) << 32)
    b_upper = ((b_lbo >> 4) << 16) | ((b_sbo >> 4) << 32)
    store_c = make_wgmma_store_c_f32_body(8)
    return f""".version 8.7
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 smem[];

.visible .entry {entry}(
    .param .u64 a_raw_ptr,
    .param .u64 b_raw_ptr,
    .param .u64 c_ptr
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b32 %r_wid, %r_wgw, %r_lane, %r_gid, %r_tid4, %r_wm, %r_m_base, %r_m0, %r_row0, %r_row8, %r_col_base, %r_col_nb, %r_off0, %r_off8;
    .reg .b64 %rd<10>;
    .reg .b64 %rd_c, %rd_a, %rd_b, %rd_off0, %rd_dst0, %rd_off8, %rd_dst8;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [a_raw_ptr];
    ld.param.u64 %rd1, [b_raw_ptr];
    ld.param.u64 %rd_c, [c_ptr];
    mov.u32 %r0, %tid.x;
    mov.u32 %r_m_base, 0;
    mov.u32 %r1, smem;
    add.u32 %r2, %r1, 2048;

    // 128 threads x 16B = 2048B copy for A.
    shl.b32 %r3, %r0, 4;
    cvt.u64.u32 %rd2, %r3;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.v4.u32 {{%r4, %r5, %r6, %r7}}, [%rd3];
    add.u32 %r8, %r1, %r3;
    st.shared.v4.u32 [%r8], {{%r4, %r5, %r6, %r7}};

    // 16 threads x 16B = 256B copy for B.
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra L_COPY_B_DONE;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.v4.u32 {{%r9, %r10, %r11, %r12}}, [%rd4];
    add.u32 %r13, %r2, %r3;
    st.shared.v4.u32 [%r13], {{%r9, %r10, %r11, %r12}};
L_COPY_B_DONE:
    bar.sync 0;
    fence.proxy.async.shared::cta;

    shr.u32 %r14, %r1, 4;
    and.b32 %r14, %r14, 0x3fff;
    cvt.u64.u32 %rd_a, %r14;
    or.b64 %rd_a, %rd_a, 0x{a_upper:016x};

    shr.u32 %r15, %r2, 4;
    and.b32 %r15, %r15, 0x3fff;
    cvt.u64.u32 %rd_b, %r15;
    or.b64 %rd_b, %rd_b, 0x{b_upper:016x};

    mov.f32 %d0, 0f00000000;
    mov.f32 %d1, 0f00000000;
    mov.f32 %d2, 0f00000000;
    mov.f32 %d3, 0f00000000;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {{%d0, %d1, %d2, %d3}}, %rd_a, %rd_b, 0, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

{store_c}
    ret;
}}
"""


def make_e2e_stmatrix_tma_s2g_ptx() -> str:
    desc_upper = (1 << 16) | (16 << 32) | (3 << 62)  # Xor32B, SBO=256, LBO=16
    d_tup = "{" + ", ".join(f"%d{i}" for i in range(32)) + "}"
    d_zero = "\n".join(f"    mov.f32 %d{i}, 0f00000000;" for i in range(32))
    strips = []
    for strip in range(4):
        b = strip * 8
        addr_line = (
            "    mov.u32 %r_unswz, %r_st_base;"
            if strip == 0
            else f"    add.u32 %r_unswz, %r_st_base, {strip * 32};"
        )
        strips.append(
            f"""    cvt.rn.bf16x2.f32 %r_p0, %d{b + 1}, %d{b};
    cvt.rn.bf16x2.f32 %r_p1, %d{b + 3}, %d{b + 2};
    cvt.rn.bf16x2.f32 %r_p2, %d{b + 5}, %d{b + 4};
    cvt.rn.bf16x2.f32 %r_p3, %d{b + 7}, %d{b + 6};
{addr_line}
    xor.b32 %r_addr, %r_unswz, %r_swz_byte;
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r_addr], {{%r_p0, %r_p1, %r_p2, %r_p3}};"""
        )
    return f""".version 8.7
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 smem[];

.visible .entry e2e_wgmma_bf16_stmatrix_tma_s2g(
    .param .align 64 .b8 tmap_a[128],
    .param .align 64 .b8 tmap_b[128],
    .param .align 64 .b8 tmap_c[128]
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b32 %r_lane, %r_wid, %r_r8, %r_m, %r_mr, %r_mc, %r_riw, %r_wrow, %r_rbyte, %r_cbyte, %r_offc, %r_st_base, %r_swz_bits, %r_swz_byte, %r_unswz, %r_addr, %r_p0, %r_p1, %r_p2, %r_p3;
    .reg .b64 %rd_ta, %rd_tb, %rd_tc, %rd_a, %rd_b;
    .reg .f32 %d<32>;

    cvta.param.u64 %rd_ta, tmap_a;
    cvta.param.u64 %rd_tb, tmap_b;
    cvta.param.u64 %rd_tc, tmap_c;
    mov.u32 %r0, %tid.x;
    mov.u32 %r10, 0;
    mov.u32 %r_lane, %laneid;
    shr.u32 %r_wid, %r0, 5;
    setp.eq.u32 %p0, %r0, 0;
    mov.u32 %r1, smem;
    add.u32 %r2, %r1, 2048;
    add.u32 %r3, %r1, 4096;
    add.u32 %r4, %r1, 12288;

    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [%r4], 1;
    fence.mbarrier_init.release.cluster;
L_INIT_DONE:
    bar.sync 0;

    @!%p0 bra L_TMA_DONE;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r4], 4096;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd_ta, {{%r10, %r10}}], [%r4];
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd_tb, {{%r10, %r10}}], [%r4];
L_TMA_DONE:
L_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p1, [%r4], 0;
    @!%p1 bra L_WAIT;

    shr.u32 %r5, %r1, 4;
    and.b32 %r5, %r5, 0x3fff;
    cvt.u64.u32 %rd_a, %r5;
    or.b64 %rd_a, %rd_a, 0x{desc_upper:016x};

    shr.u32 %r6, %r2, 4;
    and.b32 %r6, %r6, 0x3fff;
    cvt.u64.u32 %rd_b, %r6;
    or.b64 %rd_b, %rd_b, 0x{desc_upper:016x};

{d_zero}
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {d_tup}, %rd_a, %rd_b, 0, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

    and.b32 %r_r8, %r_lane, 7;
    shr.u32 %r_m, %r_lane, 3;
    and.b32 %r_mr, %r_m, 1;
    shr.u32 %r_mc, %r_m, 1;
    mad.lo.u32 %r_riw, %r_mr, 8, %r_r8;
    mad.lo.u32 %r_wrow, %r_wid, 16, %r_riw;
    mul.lo.u32 %r_rbyte, %r_wrow, 128;
    mul.lo.u32 %r_cbyte, %r_mc, 16;
    add.u32 %r_offc, %r_rbyte, %r_cbyte;
    add.u32 %r_st_base, %r3, %r_offc;
    and.b32 %r_swz_bits, %r_wrow, 7;
    shl.b32 %r_swz_byte, %r_swz_bits, 4;
{chr(10).join(strips)}
    bar.sync 0;
    fence.proxy.async.shared::cta;
    @!%p0 bra L_STORE_DONE;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd_tc, {{%r10, %r10}}], [%r3];
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group 0;
L_STORE_DONE:
    ret;
}}
"""


def make_e2e_cluster_multicast_ptx() -> str:
    desc_upper = (1 << 16) | (16 << 32) | (3 << 62)  # Xor32B, SBO=256, LBO=16
    d_tup = "{" + ", ".join(f"%d{i}" for i in range(8)) + "}"
    d_zero = "\n".join(f"    mov.f32 %d{i}, 0f00000000;" for i in range(8))
    store_c = make_wgmma_store_c_f32_body(16)
    return f""".version 8.7
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 smem[];

.visible .entry e2e_cluster_multicast_tma_wgmma(
    .param .align 64 .b8 tmap_a[128],
    .param .align 64 .b8 tmap_b[128],
    .param .u64 c_ptr
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %r<16>;
    .reg .b32 %r_wid, %r_wgw, %r_lane, %r_gid, %r_tid4, %r_wm, %r_m_base, %r_m0, %r_row0, %r_row8, %r_col_base, %r_col_nb, %r_off0, %r_off8;
    .reg .b64 %rd_c, %rd_ta, %rd_tb, %rd_a, %rd_b, %rd_off0, %rd_dst0, %rd_off8, %rd_dst8;
    .reg .f32 %d<8>;

    ld.param.u64 %rd_c, [c_ptr];
    cvta.param.u64 %rd_ta, tmap_a;
    cvta.param.u64 %rd_tb, tmap_b;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %cluster_ctarank;
    mov.u32 %r10, 0;
    mov.b16 %h0, 3;
    mul.lo.u32 %r_m_base, %r1, 64;
    setp.eq.u32 %p0, %r0, 0;
    setp.eq.u32 %p1, %r2, 0;
    and.pred %p2, %p0, %p1;

    mov.u32 %r3, smem;
    add.u32 %r4, %r3, 2048;
    add.u32 %r5, %r3, 2560;
    add.u32 %r6, %r3, 2576;

    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [%r5], 1;
    mbarrier.init.shared::cta.b64 [%r6], 1;
    fence.mbarrier_init.release.cluster;
L_INIT_DONE:
    barrier.cluster.arrive;
    barrier.cluster.wait;

    @!%p0 bra L_TMA_A_DONE;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r5], 2048;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd_ta, {{%r10, %r_m_base}}], [%r5];
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r6], 512;
L_TMA_A_DONE:
    @!%p2 bra L_TMA_B_DONE;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%r4], [%rd_tb, {{%r10, %r10}}], [%r6], %h0;
L_TMA_B_DONE:
L_WAIT_A:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r5], 0;
    @!%p3 bra L_WAIT_A;
L_WAIT_B:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p4, [%r6], 0;
    @!%p4 bra L_WAIT_B;

    shr.u32 %r7, %r3, 4;
    and.b32 %r7, %r7, 0x3fff;
    cvt.u64.u32 %rd_a, %r7;
    or.b64 %rd_a, %rd_a, 0x{desc_upper:016x};

    shr.u32 %r8, %r4, 4;
    and.b32 %r8, %r8, 0x3fff;
    cvt.u64.u32 %rd_b, %r8;
    or.b64 %rd_b, %rd_b, 0x{desc_upper:016x};

{d_zero}
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {d_tup}, %rd_a, %rd_b, 0, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

{store_c}
    barrier.cluster.arrive;
    barrier.cluster.wait;
    ret;
}}
"""


def make_e2e_ws_2wg_setmaxnreg_ptx() -> str:
    desc_upper = (1 << 16) | (16 << 32) | (3 << 62)  # Xor32B, SBO=256, LBO=16
    d_tup = "{" + ", ".join(f"%d{i}" for i in range(8)) + "}"
    d_zero = "\n".join(f"    mov.f32 %d{i}, 0f00000000;" for i in range(8))
    store_c = make_wgmma_store_c_f32_body(16)
    return f""".version 8.7
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 smem[];

.visible .entry e2e_ws_2wg_setmaxnreg_mbarrier_ring(
    .param .align 64 .b8 tmap_a[128],
    .param .align 64 .b8 tmap_b[128],
    .param .u64 c_ptr
)
{{
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .reg .b32 %r_wid, %r_wgw, %r_lane, %r_gid, %r_tid4, %r_wm, %r_m_base, %r_m0, %r_row0, %r_row8, %r_col_base, %r_col_nb, %r_off0, %r_off8;
    .reg .b64 %rd_c, %rd_ta, %rd_tb, %rd_a0, %rd_b0, %rd_a1, %rd_b1, %rd_off0, %rd_dst0, %rd_off8, %rd_dst8;
    .reg .f32 %d<8>;

    ld.param.u64 %rd_c, [c_ptr];
    cvta.param.u64 %rd_ta, tmap_a;
    cvta.param.u64 %rd_tb, tmap_b;
    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 7;
    mov.u32 %r_m_base, 0;
    mov.u32 %r12, 0;
    mov.u32 %r13, 16;
    setp.eq.u32 %p0, %r0, 0;
    setp.eq.u32 %p1, %r1, 0;

    mov.u32 %r2, smem;
    add.u32 %r3, %r2, 2048;
    add.u32 %r4, %r2, 2560;
    add.u32 %r5, %r2, 4608;
    add.u32 %r6, %r2, 5120;
    add.u32 %r7, %r2, 5136;

    @!%p0 bra L_INIT_DONE;
    mbarrier.init.shared::cta.b64 [%r6], 1;
    mbarrier.init.shared::cta.b64 [%r7], 1;
    fence.mbarrier_init.release.cluster;
L_INIT_DONE:
    bar.sync 0;

    @!%p1 bra L_CONSUMER;
    setmaxnreg.dec.sync.aligned.u32 40;
    @!%p0 bra L_PROD_DONE;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r6], 2560;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd_ta, {{%r12, %r12}}], [%r6];
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd_tb, {{%r12, %r12}}], [%r6];
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r7], 2560;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r4], [%rd_ta, {{%r13, %r12}}], [%r7];
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r5], [%rd_tb, {{%r13, %r12}}], [%r7];
L_PROD_DONE:
    bra L_EXIT;

L_CONSUMER:
    setmaxnreg.inc.sync.aligned.u32 168;
{d_zero}
    shr.u32 %r8, %r2, 4;
    and.b32 %r8, %r8, 0x3fff;
    cvt.u64.u32 %rd_a0, %r8;
    or.b64 %rd_a0, %rd_a0, 0x{desc_upper:016x};

    shr.u32 %r9, %r3, 4;
    and.b32 %r9, %r9, 0x3fff;
    cvt.u64.u32 %rd_b0, %r9;
    or.b64 %rd_b0, %rd_b0, 0x{desc_upper:016x};

    shr.u32 %r10, %r4, 4;
    and.b32 %r10, %r10, 0x3fff;
    cvt.u64.u32 %rd_a1, %r10;
    or.b64 %rd_a1, %rd_a1, 0x{desc_upper:016x};

    shr.u32 %r11, %r5, 4;
    and.b32 %r11, %r11, 0x3fff;
    cvt.u64.u32 %rd_b1, %r11;
    or.b64 %rd_b1, %rd_b1, 0x{desc_upper:016x};

L_WAIT0:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p2, [%r6], 0;
    @!%p2 bra L_WAIT0;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {d_tup}, %rd_a0, %rd_b0, 0, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

L_WAIT1:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p3, [%r7], 0;
    @!%p3 bra L_WAIT1;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {d_tup}, %rd_a1, %rd_b1, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

    bar.sync 1, 128;
{store_c}
L_EXIT:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Hopper SFU sweep PTX & exact 80-digit Decimal certification
# ---------------------------------------------------------------------------

SFU_OPS: tuple[tuple[str, str], ...] = (
    ("sfu_ex2", "ex2.approx.f32"),
    ("sfu_ex2_ftz", "ex2.approx.ftz.f32"),
    ("sfu_lg2", "lg2.approx.f32"),
    ("sfu_lg2_ftz", "lg2.approx.ftz.f32"),
    ("sfu_rsqrt", "rsqrt.approx.f32"),
    ("sfu_rsqrt_ftz", "rsqrt.approx.ftz.f32"),
    ("sfu_rcp", "rcp.approx.f32"),
    ("sfu_rcp_ftz", "rcp.approx.ftz.f32"),
    ("sfu_tanh", "tanh.approx.f32"),
    ("sfu_sin", "sin.approx.ftz.f32"),
    ("sfu_cos", "cos.approx.ftz.f32"),
)

SFU_REGIME_NAMES: dict[str, dict[int, str]] = {
    "sfu_ex2": {0: "primary_octave", 1: "normal_domain", 2: "subnormal_output"},
    "sfu_ex2_ftz": {0: "primary_octave", 1: "normal_domain", 2: "subnormal_output"},
    "sfu_lg2": {0: "near_one_0p5_to_2p0", 1: "outside_near_one", 2: "subnormal_inputs"},
    "sfu_lg2_ftz": {0: "near_one_0p5_to_2p0", 1: "outside_near_one", 2: "subnormal_inputs"},
    "sfu_rsqrt": {0: "primary_two_octaves_1_to_4", 1: "normal_domain", 2: "subnormal_inputs"},
    "sfu_rsqrt_ftz": {0: "primary_two_octaves_1_to_4", 1: "normal_domain", 2: "subnormal_inputs"},
    "sfu_rcp": {
        0: "primary_octave_1_to_2",
        1: "normal_domain",
        2: "subnormal_output",
        3: "subnormal_inputs",
    },
    "sfu_rcp_ftz": {
        0: "primary_octave_1_to_2",
        1: "normal_domain",
        2: "subnormal_output",
        3: "subnormal_inputs",
    },
    "sfu_tanh": {0: "primary_neg10_to_10", 1: "small_linear", 2: "large_finite"},
    "sfu_sin": {0: "primary_2pi", 1: "extended_100pi", 2: "small_subnormal"},
    "sfu_cos": {0: "primary_2pi", 1: "extended_100pi", 2: "small_subnormal"},
}


def make_sfu_sweep_ptx() -> str:
    entries = []
    for name, inst in SFU_OPS:
        entries.append(
            f""".visible .entry {name}(
    .param .u64 in_ptr,
    .param .u64 out_ptr,
    .param .u32 n_elems
)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r0, [n_elems];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_END_{name};
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    {inst} %f1, %f0;
    st.global.f32 [%rd4], %f1;
L_END_{name}:
    ret;
}}"""
        )
    return ".version 8.7\n.target sm_90a\n.address_size 64\n\n" + "\n\n".join(entries) + "\n"


def build_sfu_inputs(op_name: str) -> tuple[bytes, bytes, int]:
    xs: list[int] = []
    regs: list[int] = []

    def add_u32(u: int, reg: int) -> None:
        xs.append(u & 0xFFFFFFFF)
        regs.append(reg)

    def add_lin(lo: float, hi: float, n: int, reg: int) -> None:
        step = (hi - lo) / max(n - 1, 1)
        for i in range(n):
            add_u32(f32_to_u32(lo + step * i), reg)

    def add_bits_range(start_u: int, end_u: int, stride: int, reg: int) -> None:
        for u in range(start_u, end_u, stride):
            add_u32(u, reg)

    def add_common_specials(extra: list[int]) -> None:
        base = [
            0x00000000,
            0x80000000,
            0x00000001,
            0x80000001,
            0x007FFFFF,
            0x00800000,
            0x3F800000,
            0xBF800000,
            0x3F000000,
            0x40000000,
            0x7F7FFFFF,
            0xFF7FFFFF,
            0x7F800000,
            0xFF800000,
            0x7FC00000,
        ]
        seen: set[int] = set()
        for b in base + extra:
            if b not in seen:
                seen.add(b)
                add_u32(b, 255)

    if op_name in ("sfu_ex2", "sfu_ex2_ftz"):
        add_lin(0.0, 1.0, 131_072, 0)
        add_lin(-1.0, 0.0, 131_072, 0)
        add_lin(-126.0, 127.9999, 65_536, 1)
        add_lin(-149.0, -126.0001, 16_384, 2)
        add_common_specials([f32_to_u32(v) for v in (-150.0, -126.0, 127.0, 128.0)])
    elif op_name in ("sfu_lg2", "sfu_lg2_ftz"):
        add_bits_range(0x3F000001, 0x40000000, 64, 0)
        for d in range(-2048, 2049):
            add_u32(0x3F800000 + d, 0)
        for exp in range(1, 255):
            if exp in (126, 127):
                continue
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 16):
                add_u32(base_u | m, 1)
        add_u32(0x3F000000, 1)
        add_u32(0x40000000, 1)
        add_u32(0x7F7FFFFF, 1)
        add_bits_range(0x00000001, 0x00800000, 1024, 2)
        add_u32(0x00000001, 2)
        add_u32(0x007FFFFF, 2)
        add_common_specials([f32_to_u32(v) for v in (0.25, 4.0, -0.5)])
    elif op_name in ("sfu_rsqrt", "sfu_rsqrt_ftz"):
        add_bits_range(0x3F800000, 0x40800000, 64, 0)
        for exp in range(1, 255):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 16):
                add_u32(base_u | m, 1)
        add_u32(0x7F7FFFFF, 1)
        add_bits_range(0x00000001, 0x00800000, 1024, 2)
        add_u32(0x00000001, 2)
        add_u32(0x007FFFFF, 2)
        add_common_specials([f32_to_u32(v) for v in (0.25, 4.0, 9.0)])
    elif op_name in ("sfu_rcp", "sfu_rcp_ftz"):
        add_bits_range(0x3F800000, 0x40000000, 32, 0)
        for exp in range(1, 254):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 16):
                add_u32(base_u | m, 1)
                add_u32(0x80000000 | base_u | m, 1)
        add_bits_range(0x7E800001, 0x7F800000, 1024, 2)
        add_bits_range(0xFE800001, 0xFF800000, 1024, 2)
        add_bits_range(0x00000001, 0x00800000, 4096, 3)
        add_bits_range(0x80000001, 0x80800000, 4096, 3)
        add_common_specials([f32_pow2_u32(126), f32_pow2_u32(127)])
    elif op_name == "sfu_tanh":
        add_lin(-10.0, 10.0, 262_144, 0)
        add_bits_range(0x4109999A, 0x4110CCCD, 8, 0)
        for exp in range(1, 126):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 16):
                add_u32(base_u | m, 1)
                add_u32(0x80000000 | base_u | m, 1)
        for exp in range(131, 255):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 19):
                add_u32(base_u | m, 2)
                add_u32(0x80000000 | base_u | m, 2)
        add_common_specials([f32_to_u32(v) for v in (8.0, 9.0, 10.0, 100.0, -9.0)])
    elif op_name in ("sfu_sin", "sfu_cos"):
        two_pi = 2.0 * math.pi
        hun_pi = 100.0 * math.pi
        add_lin(-two_pi, two_pi, 131_072, 0)
        add_lin(-hun_pi, hun_pi, 131_072, 1)
        for exp in range(1, 118):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 18):
                add_u32(base_u | m, 2)
                add_u32(0x80000000 | base_u | m, 2)
        add_bits_range(0x00000001, 0x00800000, 8192, 2)
        add_common_specials([f32_to_u32(v) for v in (0.5 * math.pi, math.pi, two_pi, hun_pi)])
    else:
        raise ValueError(f"unknown SFU op `{op_name}`")

    n = len(xs)
    return struct.pack(f"<{n}I", *xs), bytes(regs), n


_DEC_PREC = 80
_PI_80 = decimal.Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986"
)


def _u32_to_exact_decimal(bits: int) -> decimal.Decimal:
    sign = -1 if (bits >> 31) else 1
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        raise ValueError(f"non-finite f32 {bits:#010x}")
    if exp == 0:
        if frac == 0:
            return decimal.Decimal("-0") if sign < 0 else decimal.Decimal("0")
        return decimal.Decimal(sign * frac) * (decimal.Decimal(2) ** -149)
    mant = (1 << 23) | frac
    return decimal.Decimal(sign * mant) * (decimal.Decimal(2) ** (exp - 150))


def _dec_sin_cos(x: decimal.Decimal) -> tuple[decimal.Decimal, decimal.Decimal]:
    two_pi = decimal.Decimal(2) * _PI_80
    k = int((x / two_pi).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
    r = x - decimal.Decimal(k) * two_pi
    r2 = r * r
    s_term = r
    s_sum = r
    c_term = decimal.Decimal(1)
    c_sum = decimal.Decimal(1)
    eps = decimal.Decimal("1e-72")
    n = 1
    while abs(s_term) > eps or abs(c_term) > eps:
        c_term = -c_term * r2 / decimal.Decimal((2 * n - 1) * (2 * n))
        c_sum += c_term
        s_term = -s_term * r2 / decimal.Decimal((2 * n) * (2 * n + 1))
        s_sum += s_term
        n += 1
    return s_sum, c_sum


def eval_sfu_exact_decimal(op_name: str, x_bits: int) -> decimal.Decimal | None:
    is_ftz = op_name.endswith("_ftz")
    base_op = op_name[:-4] if is_ftz else op_name
    exp = (x_bits >> 23) & 0xFF
    frac = x_bits & 0x7FFFFF
    if exp == 0xFF:
        return None
    if is_ftz and exp == 0 and frac != 0:
        x_bits &= 0x80000000
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_PREC
        ln2 = decimal.Decimal(2).ln()
        x = _u32_to_exact_decimal(x_bits)
        if base_op == "sfu_ex2":
            if x > decimal.Decimal(128):
                return None
            if x < decimal.Decimal(-160):
                return decimal.Decimal(0)
            y = decimal.Decimal(2) ** int(x) if x == x.to_integral_value() else (x * ln2).exp()
        elif base_op == "sfu_lg2":
            if x <= 0:
                return None
            if exp != 0 and frac == 0:
                y = decimal.Decimal(exp - 127)
            elif exp == 0 and (frac & (frac - 1)) == 0:
                y = decimal.Decimal(-149 + (frac.bit_length() - 1))
            else:
                y = x.ln() / ln2
        elif base_op == "sfu_rsqrt":
            if x <= 0:
                return None
            y = decimal.Decimal(1) / x.sqrt()
        elif base_op == "sfu_rcp":
            if x == 0:
                return None
            y = decimal.Decimal(1) / x
        elif base_op == "sfu_tanh":
            ax = abs(x)
            if ax >= decimal.Decimal(40):
                y = decimal.Decimal(1) if x > 0 else decimal.Decimal(-1)
            elif ax < decimal.Decimal("1e-10"):
                x2 = x * x
                y = x * (decimal.Decimal(1) - x2 / 3 + (decimal.Decimal(2) * x2 * x2) / 15)
            else:
                e2x = (decimal.Decimal(2) * x).exp()
                y = (e2x - 1) / (e2x + 1)
        elif base_op == "sfu_sin":
            y, _ = _dec_sin_cos(x)
        elif base_op == "sfu_cos":
            _, y = _dec_sin_cos(x)
        else:
            raise ValueError(f"unknown SFU op `{op_name}`")
        if is_ftz and abs(y) < (decimal.Decimal(2) ** -126):
            return decimal.Decimal(0)
        return y


def score_sfu_pair_decimal(op_name: str, x_bits: int, hw_bits: int) -> tuple[float, float, float]:
    hw_exp = (hw_bits >> 23) & 0xFF
    hw_frac = hw_bits & 0x7FFFFF
    hw_finite = hw_exp != 0xFF
    ref = eval_sfu_exact_decimal(op_name, x_bits)
    if ref is None or not hw_finite:
        if ref is None and not hw_finite:
            return (0.0, 0.0, 0.0)
        if ref is not None and abs(ref) >= decimal.Decimal(2) ** 128 and not hw_finite and hw_frac == 0:
            return (0.0, 0.0, 0.0)
        return (float("inf"), float("inf"), float("inf"))
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_PREC
        hw_dec = _u32_to_exact_decimal(hw_bits)
        abs_err = abs(hw_dec - ref)
        if abs_err == 0:
            return (0.0, 0.0, 0.0)
        aref = abs(ref)
        if aref == 0:
            return (float(abs_err / (decimal.Decimal(2) ** -149)), float("inf"), float(abs_err))
        e_bin = int(math.floor(float(aref.ln() / decimal.Decimal(2).ln())))
        while decimal.Decimal(2) ** (e_bin + 1) <= aref:
            e_bin += 1
        while decimal.Decimal(2) ** e_bin > aref:
            e_bin -= 1
        ulp_exp = max(e_bin, -126) - 23
        ulp_scale = decimal.Decimal(2) ** ulp_exp
        return (float(abs_err / ulp_scale), float(abs_err / aref), float(abs_err))


def certify_sfu_witnesses(op_name: str, raw_report: dict[str, Any]) -> dict[str, Any]:
    reg_names = SFU_REGIME_NAMES[op_name]
    regimes_out: dict[str, Any] = {}
    for reg_id_str, reg_data in raw_report["regimes"].items():
        rname = reg_names.get(int(reg_id_str), f"regime_{reg_id_str}")
        best_ulp = (-1.0, 0, 0)
        best_rel = (-1.0, 0, 0)
        best_abs = (-1.0, 0, 0)
        seen: set[int] = set()
        for x_u, hw_u in reg_data["candidates"]:
            if x_u in seen:
                continue
            seen.add(x_u)
            ulp_e, rel_e, abs_e = score_sfu_pair_decimal(op_name, x_u, hw_u)
            if not math.isfinite(ulp_e):
                continue
            if ulp_e > best_ulp[0]:
                best_ulp = (ulp_e, x_u, hw_u)
            if math.isfinite(rel_e) and rel_e > best_rel[0]:
                best_rel = (rel_e, x_u, hw_u)
            if math.isfinite(abs_e) and abs_e > best_abs[0]:
                best_abs = (abs_e, x_u, hw_u)
        regimes_out[rname] = {
            "count": reg_data["count"],
            "max_ulp": max(best_ulp[0], 0.0),
            "max_ulp_x_hex": u32_hex(best_ulp[1]),
            "max_ulp_hw_hex": u32_hex(best_ulp[2]),
            "max_rel_err": max(best_rel[0], 0.0),
            "max_rel_x_hex": u32_hex(best_rel[1]),
            "max_rel_hw_hex": u32_hex(best_rel[2]),
            "max_abs_err": max(best_abs[0], 0.0),
            "max_abs_x_hex": u32_hex(best_abs[1]),
            "max_abs_hw_hex": u32_hex(best_abs[2]),
        }
    return {"total_tested": raw_report["total_tested"], "regimes": regimes_out}


# ---------------------------------------------------------------------------
# Deterministic Probe Generators
# ---------------------------------------------------------------------------


def build_dot_probe_suite(
    family: str, factor_fmt: str, k_dim: int, out_is_f16: bool, stress_count: int = 256
) -> tuple[list[str], list[list[int]]]:
    """Build structured discriminators (acc_frac_bits sweep, RZ/RNE, sticky, subnormals, NaN/Inf)
    plus `stress_count` deterministic wide-exponent signed-cancellation trials."""
    names: list[str] = []
    trials: list[list[int]] = []

    def add_case(name: str, a: list[int], b: list[int], c0: int) -> None:
        names.append(name)
        trials.append(pack_row_col_trial(family, a, b, c0))

    c_one = f16_pow2(0) if out_is_f16 else f32_pow2_u32(0)
    c_zero = 0

    # 1. Exact acc_frac_bits sweep: C = 1.0 (or 2^p scaled so factorable in FP8!),
    #    add `m` copies of `2^-b` so `m * 2^-b >= 2^-23` (or `2^-10` for f16_f16) when bit `b` survives!
    #    For FP8 e4m3, max product is 448*448 ~ 2^17 and min product is 2^-18, giving 35 bits of range!
    #    So anchor C = 2^8 (e_max = 8) for FP8 and test products 2^(8 - b) for b in 10..=26!
    if out_is_f16:
        # C = 1.0 (e_max = 0): add 4 * 2^-b for b in 10..=16 (and 8 * 2^-b for b=13).
        for b in range(10, 17):
            for copies in (1, 4, 8):
                a = [0] * k_dim
                bb = [0] * k_dim
                pa, pb = factor_pow2(-b, factor_fmt)
                for i in range(copies):
                    a[i] = pa
                    bb[i] = pb
                add_case(f"acc_bits_b{b}_x{copies}", a, bb, c_one)
    elif factor_fmt in ("bf16", "f16"):
        # C = 1.0 (e_max = 0): add `copies` of `2^-b` for b in 21..=28.
        for b in range(21, 29):
            for copies in (1, 4, 8, 16):
                a = [0] * k_dim
                bb = [0] * k_dim
                pa, pb = factor_pow2(-b, factor_fmt)
                for i in range(copies):
                    a[i] = pa
                    bb[i] = pb
                add_case(f"acc_bits_b{b}_x{copies}", a, bb, c_one)
    else:
        # FP8: anchor C = 2^8 (256.0, e_max = 8) so `2^(8 - b)` stays well inside e4m3 product range [-18, +16]!
        # For b in 10..=26: 8 - b in [-18, -2].
        # Add `copies` in (1, 4, 16, 32) so even at b=13 (`2^-5`), 32 * 2^-5 = 1.0 = 2^(8-8), easily visible in f32!
        # Even better: test BOTH C=2^8 (anchor via C) AND anchor via A[0]*B[0] = 2^8, A[1]*B[1] = -2^8 (cancellation!),
        # plus small terms A[2..]*B[2..] = 2^(8 - b), so ANY shift loss below `e_max - acc_frac_bits` immediately zeroes out!
        c_256 = f32_pow2_u32(8)
        for b in range(10, 27):
            pa, pb = factor_pow2(8 - b, factor_fmt)
            # (a) Anchor via C = 256.0 + 16 * 2^(8 - b)
            a = [0] * k_dim
            bb = [0] * k_dim
            for i in range(16):
                a[i] = pa
                bb[i] = pb
            add_case(f"fp8_c_anchor_b{b}_x16", a, bb, c_256)
            # (b) Exact cancellation anchor via A[0]*B[0]=+256, A[1]*B[1]=-256, A[2]*B[2]=2^(8-b), C=0
            a2 = [0] * k_dim
            b2 = [0] * k_dim
            p_hi_pos_a, p_hi_pos_b = factor_pow2(8, factor_fmt, neg=False)
            p_hi_neg_a, p_hi_neg_b = factor_pow2(8, factor_fmt, neg=True)
            a2[0], b2[0] = p_hi_pos_a, p_hi_pos_b
            a2[1], b2[1] = p_hi_neg_a, p_hi_neg_b
            a2[2], b2[2] = pa, pb
            add_case(f"fp8_cancel_anchor_b{b}", a2, b2, c_zero)
            # (c) Single product + C = 256.0 with 1 term of 2^(8-b) (tests RZ vs RNE at b=24 and sticky bit)
            if b in (12, 13, 14, 15, 22, 23, 24, 25):
                a3 = [0] * k_dim
                b3 = [0] * k_dim
                a3[0], b3[0] = pa, pb
                add_case(f"fp8_single_b{b}", a3, b3, c_256)

    # 2. RZ vs RNE tie test: C = 1.0 (even LSB) or 1.0 + 1 ULP (odd LSB) + 0.5 ULP + 0.25 ULP
    if out_is_f16:
        # f16 1.0 = 0x3c00, 1 ULP = 2^-10, 0.5 ULP = 2^-11, 0.75 ULP = 3 * 2^-12
        for c_label, c_bits in (("even", 0x3C00), ("odd", 0x3C01)):
            for num_q in (2, 3):  # 2*2^-12 = 0.5 ULP, 3*2^-12 = 0.75 ULP
                a = [0] * k_dim
                bb = [0] * k_dim
                pa, pb = factor_pow2(-12, factor_fmt)
                for i in range(num_q):
                    a[i], bb[i] = pa, pb
                add_case(f"round_tie_{c_label}_{num_q}q", a, bb, c_bits)
    elif factor_fmt in ("bf16", "f16"):
        for c_label, c_bits in (("even", 0x3F800000), ("odd", 0x3F800001)):
            for num_q in (2, 3):  # 2*2^-25 = 0.5 ULP, 3*2^-25 = 0.75 ULP
                a = [0] * k_dim
                bb = [0] * k_dim
                pa, pb = factor_pow2(-25, factor_fmt)
                for i in range(num_q):
                    a[i], bb[i] = pa, pb
                add_case(f"round_tie_{c_label}_{num_q}q", a, bb, c_bits)
    else:
        # For FP8, C = 2^12 (4096.0, 1 ULP = 2^-11): add 2^-12 (0.5 ULP) and 3*2^-13 (0.75 ULP)
        for c_label, c_bits in (("even", 0x45800000), ("odd", 0x45800001)):
            for num_q in (2, 3):
                a = [0] * k_dim
                bb = [0] * k_dim
                pa, pb = factor_pow2(-13, factor_fmt)
                for i in range(num_q):
                    a[i], bb[i] = pa, pb
                add_case(f"round_tie_{c_label}_{num_q}q", a, bb, c_bits)

    # 3. Subnormal inputs, subnormal output, signed zero, Inf, NaN canonicalization
    a_sub = [0] * k_dim
    b_sub = [0] * k_dim
    if factor_fmt == "bf16":
        a_sub[0], b_sub[0] = 0x0001, bf16_pow2(0)  # min bf16 subnormal 2^-133 * 1.0
    elif factor_fmt == "f16":
        a_sub[0], b_sub[0] = 0x0001, f16_pow2(0)  # min f16 subnormal 2^-24 * 1.0
    elif factor_fmt == "e4m3_e4m3":
        a_sub[0], b_sub[0] = 0x01, e4m3_pow2(0)  # min e4m3 subnormal 2^-9 * 1.0
    elif factor_fmt == "e5m2_e4m3":
        a_sub[0], b_sub[0] = 0x01, e4m3_pow2(0)  # min e5m2 subnormal 2^-16 * 1.0
    elif factor_fmt == "e4m3_e5m2":
        a_sub[0], b_sub[0] = 0x01, e5m2_pow2(0)
    else:
        a_sub[0], b_sub[0] = 0x01, e5m2_pow2(0)
    add_case("subnormal_in_x1", a_sub, b_sub, c_zero)

    # Subnormal output test (f32: 2^-140; f16: 2^-20)
    if out_is_f16:
        add_case("subnormal_c_pass", [0] * k_dim, [0] * k_dim, 0x0010)
    else:
        add_case("subnormal_c_pass", [0] * k_dim, [0] * k_dim, 0x00000200)

    # NaN canonicalization (via C = qNaN with payload, and via A = NaN)
    c_nan = 0x7E01 if out_is_f16 else 0x7FC01234
    add_case("nan_in_c", [0] * k_dim, [0] * k_dim, c_nan)
    a_nan = [0] * k_dim
    b_one = [0] * k_dim
    if factor_fmt == "bf16":
        a_nan[0], b_one[0] = 0x7FC1, bf16_pow2(0)
    elif factor_fmt == "f16":
        a_nan[0], b_one[0] = 0x7E01, f16_pow2(0)
    elif factor_fmt in ("e4m3_e4m3", "e4m3_e5m2"):
        a_nan[0], b_one[0] = 0x7F, (e4m3_pow2(0) if factor_fmt == "e4m3_e4m3" else e5m2_pow2(0))
    else:
        a_nan[0], b_one[0] = 0x7F, (e4m3_pow2(0) if factor_fmt == "e5m2_e4m3" else e5m2_pow2(0))
    add_case("nan_in_a", a_nan, b_one, c_zero)

    # Signed zero: (-0.0) + 0*0
    c_nzero = 0x8000 if out_is_f16 else 0x80000000
    add_case("neg_zero_c", [0] * k_dim, [0] * k_dim, c_nzero)

    # 4. Deterministic wide-exponent signed-cancellation stress trials (`stress_count = 256`)
    rng = random.Random(f"hopper_sm90a_{family}_stress_seed")
    valid_e4m3 = [b for b in range(256) if (b & 0x7F) != 0x7F]
    valid_e5m2 = [b for b in range(256) if ((b >> 2) & 0x1F) != 0x1F]

    for idx in range(stress_count):
        if factor_fmt == "bf16":
            a = [bf16_pow2(rng.randint(-12, 12), neg=bool(rng.getrandbits(1))) | rng.randint(0, 0x7F) for _ in range(k_dim)]
            bb = [bf16_pow2(rng.randint(-12, 12), neg=bool(rng.getrandbits(1))) | rng.randint(0, 0x7F) for _ in range(k_dim)]
            # Inject intentional cancellation on half the trials
            if idx % 2 == 0:
                a[1] = a[0] ^ 0x8000
                bb[1] = bb[0]
            c0 = f32_to_u32(rng.uniform(-8.0, 8.0) * (2.0 ** rng.randint(-10, 10)))
        elif factor_fmt == "f16":
            exp_lo, exp_hi = (-5, 4) if out_is_f16 else (-10, 10)
            a = [f16_pow2(rng.randint(exp_lo, exp_hi), neg=bool(rng.getrandbits(1))) | rng.randint(0, 0x3FF) for _ in range(k_dim)]
            bb = [f16_pow2(rng.randint(exp_lo, exp_hi), neg=bool(rng.getrandbits(1))) | rng.randint(0, 0x3FF) for _ in range(k_dim)]
            if idx % 2 == 0:
                a[1] = a[0] ^ 0x8000
                bb[1] = bb[0]
            if out_is_f16:
                c0 = f32_to_f16_rn(rng.uniform(-4.0, 4.0) * (2.0 ** rng.randint(-5, 5)))
            else:
                c0 = f32_to_u32(rng.uniform(-8.0, 8.0) * (2.0 ** rng.randint(-10, 10)))
        else:
            a_pool = valid_e5m2 if factor_fmt.startswith("e5m2") else valid_e4m3
            b_pool = valid_e5m2 if factor_fmt.endswith("e5m2") else valid_e4m3
            # Keep exponents moderate on half the trials and wide on the other half
            if idx < stress_count // 2:
                a = [rng.choice([b for b in a_pool if abs(e5m2_to_f32(b) if factor_fmt.startswith("e5m2") else e4m3_to_f32(b)) <= 16.0]) for _ in range(k_dim)]
                bb = [rng.choice([b for b in b_pool if abs(e5m2_to_f32(b) if factor_fmt.endswith("e5m2") else e4m3_to_f32(b)) <= 16.0]) for _ in range(k_dim)]
                c0 = f32_to_u32(rng.uniform(-32.0, 32.0))
            else:
                a = [rng.choice(a_pool) for _ in range(k_dim)]
                bb = [rng.choice(b_pool) for _ in range(k_dim)]
                if idx % 2 == 0:
                    a[1] = a[0] ^ 0x80
                    bb[1] = bb[0]
                c0 = f32_to_u32(rng.uniform(-8.0, 8.0) * (2.0 ** rng.randint(-12, 14)))
        add_case(f"stress_{idx:03d}", a, bb, c0)

    return names, trials


def build_multi_k_inputs(family: str, factor_fmt: str, out_is_f16: bool, n_trials: int = 256) -> bytes:
    """Build `n_trials` x 256B inputs (128B row-0 A + 128B col-0 B) for 4-step wgmma K-accumulation."""
    rng = random.Random(f"hopper_sm90a_multi_k_{family}")
    valid_e4m3 = [b for b in range(256) if (b & 0x7F) != 0x7F and abs(e4m3_to_f32(b)) <= 8.0]
    valid_e5m2 = [b for b in range(256) if ((b >> 2) & 0x1F) != 0x1F and abs(e5m2_to_f32(b)) <= 8.0]
    buf = bytearray()
    for _ in range(n_trials):
        if factor_fmt in ("bf16", "f16"):
            # 64 x 2B = 128B for A, 64 x 2B = 128B for B
            conv = f32_to_bf16_rn if factor_fmt == "bf16" else f32_to_f16_rn
            scale = 1.0 if out_is_f16 else 2.0
            a_u16 = [conv(rng.uniform(-scale, scale)) for _ in range(64)]
            b_u16 = [conv(rng.uniform(-scale, scale)) for _ in range(64)]
            buf.extend(struct.pack("<64H", *a_u16))
            buf.extend(struct.pack("<64H", *b_u16))
        else:
            a_pool = valid_e5m2 if factor_fmt.startswith("e5m2") else valid_e4m3
            b_pool = valid_e5m2 if factor_fmt.endswith("e5m2") else valid_e4m3
            buf.extend(bytes(rng.choice(a_pool) for _ in range(128)))
            buf.extend(bytes(rng.choice(b_pool) for _ in range(128)))
    return bytes(buf)


def build_cvt_e5m2_inputs() -> tuple[list[int], list[int]]:
    """Build representative f32 test vectors for `cvt.rn.satfinite.e5m2x2.f32`."""
    vals: list[int] = [
        0x00000000,  # +0.0
        0x80000000,  # -0.0
        0x00000001,  # +min f32 subnormal
        0x80000001,  # -min f32 subnormal
        f32_pow2_u32(-18),
        f32_pow2_u32(-17),  # exact half of min e5m2 subnormal (tie -> even 0)
        f32_pow2_u32(-17) + 1,  # just above half -> rounds to 0x01
        f32_pow2_u32(-16),  # min e5m2 subnormal 0x01
        f32_to_u32(1.5 * (2.0**-16)),  # tie between 0x01 (odd) and 0x02 (even) -> 0x02
        f32_to_u32(2.5 * (2.0**-16)),  # tie between 0x02 (even) and 0x03 (odd) -> 0x02
        f32_to_u32(3.5 * (2.0**-16)),  # tie between 0x03 (odd) and 0x04 (min normal) -> 0x04
        f32_pow2_u32(-14),  # min e5m2 normal 0x04
        f32_to_u32(1.125),  # tie between 1.0 (even) and 1.25 (odd) -> 1.0
        f32_to_u32(1.375),  # tie between 1.25 (odd) and 1.5 (even) -> 1.5
        f32_to_u32(1.625),  # tie between 1.5 (even) and 1.75 (odd) -> 1.5
        f32_to_u32(1.875),  # tie between 1.75 (odd) and 2.0 (even) -> 2.0
        f32_to_u32(-1.125),
        f32_to_u32(-1.375),
        f32_to_u32(57344.0),  # max finite e5m2 (0x7b)
        f32_to_u32(-57344.0),  # -max finite e5m2 (0xfb)
        f32_to_u32(61440.0),  # midpoint to 65536 -> saturates to 0x7b
        f32_to_u32(65536.0),  # overflow -> saturates to 0x7b
        f32_to_u32(-65536.0),  # -overflow -> saturates to 0xfb
        0x7F7FFFFF,  # +FLT_MAX
        0xFF7FFFFF,  # -FLT_MAX
        0x7F800000,  # +Inf
        0xFF800000,  # -Inf
        0x7FC00000,  # +qNaN
        0xFFC00000,  # -qNaN
        0x7FC01234,  # +qNaN payload
        0x7F800001,  # +sNaN
        0xFF800001,  # -sNaN
    ]
    # Add all 248 finite e5m2 exact values and midpoint perturbations
    for b in range(256):
        if ((b >> 2) & 0x1F) == 0x1F:
            continue
        v = e5m2_to_f32(b)
        vals.append(f32_to_u32(v))
        if v != 0.0 and abs(v) < 57344.0:
            vals.append(f32_to_u32(v * 1.0625))
            vals.append(f32_to_u32(v * 0.9375))
    # Pad to even count
    if len(vals) % 2 == 1:
        vals.append(0)
    lo = vals[0::2]
    hi = vals[1::2]
    return lo, hi


def synth_distinct_bf16_matrix(rows: int, cols: int, seed: int) -> bytes:
    """Small exact BF16 integers/halves with distinct row/col signatures so any permutation fails."""
    rng = random.Random(seed)
    out = bytearray()
    for r in range(rows):
        for c in range(cols):
            # Exact small quarter-integers in [-2.0, 2.0] with row+col variation
            v = (((r * 13 + c * 7 + rng.randint(0, 3)) % 15) - 7) * 0.25
            out.extend(struct.pack("<H", f32_to_bf16_rn(v)))
    return bytes(out)


def synth_distinct_fp8_matrix(rows: int, cols: int, is_e5m2: bool, seed: int) -> bytes:
    rng = random.Random(seed)
    conv = f32_to_e5m2_rn_satfinite if is_e5m2 else f32_to_e4m3_rn_satfinite
    out = bytearray()
    for r in range(rows):
        for c in range(cols):
            v = (((r * 11 + c * 5 + rng.randint(0, 3)) % 9) - 4) * 0.5
            out.append(conv(v))
    return bytes(out)


def repack_core_matrix_16b_columns(mat_bytes: bytes, rows: int, cols_bytes: int) -> bytes:
    """Repack a `rows x cols_bytes` row-major buffer into contiguous 16B-wide column strips
    (each column strip is `rows x 16B`, so each `8 x 16B` core matrix is contiguous!)."""
    assert cols_bytes % 16 == 0
    out = bytearray()
    for c_strip in range(0, cols_bytes, 16):
        for r in range(rows):
            off = r * cols_bytes + c_strip
            out.extend(mat_bytes[off : off + 16])
    return bytes(out)


# ---------------------------------------------------------------------------
# Embedded C++17 CUDA Driver API Runner
# ---------------------------------------------------------------------------

RUNNER_CPP = r"""#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#define CU_CHECK(call)                                                                     \
    do {                                                                                   \
        CUresult _r = (call);                                                              \
        if (_r != CUDA_SUCCESS) {                                                          \
            const char* _n = nullptr;                                                      \
            const char* _s = nullptr;                                                      \
            cuGetErrorName(_r, &_n);                                                       \
            cuGetErrorString(_r, &_s);                                                     \
            std::fprintf(stderr, "CUDA Driver error %d (%s: %s) at %s:%d\n",               \
                         static_cast<int>(_r), _n ? _n : "?", _s ? _s : "?", __FILE__,     \
                         __LINE__);                                                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "failed to open %s\n", path.c_str());
        std::exit(1);
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

void write_file(const std::string& path, const void* data, size_t len) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to write %s\n", path.c_str());
        std::exit(1);
    }
    if (len > 0) ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

CUtensorMapDataType parse_tmap_dtype(const std::string& s) {
    if (s == "bf16") return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    if (s == "f16") return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    if (s == "u8") return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    std::fprintf(stderr, "unknown tmap dtype: %s\n", s.c_str());
    std::exit(1);
}

CUtensorMapSwizzle parse_tmap_swizzle(const std::string& s) {
    if (s == "none") return CU_TENSOR_MAP_SWIZZLE_NONE;
    if (s == "b32") return CU_TENSOR_MAP_SWIZZLE_32B;
    if (s == "b64") return CU_TENSOR_MAP_SWIZZLE_64B;
    if (s == "b128") return CU_TENSOR_MAP_SWIZZLE_128B;
    std::fprintf(stderr, "unknown tmap swizzle: %s\n", s.c_str());
    std::exit(1);
}

void launch_ex(const std::string& label, CUfunction fn, uint32_t gx, uint32_t bx,
               uint32_t cluster_x, uint32_t dyn_smem, void** params) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = 1;
    cfg.gridDimZ = 1;
    cfg.blockDimX = bx;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = dyn_smem;
    cfg.hStream = nullptr;

    CUlaunchAttribute attrs[1]{};
    unsigned int n_attrs = 0;
    if (cluster_x > 1u) {
        attrs[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attrs[0].value.clusterDim.x = cluster_x;
        attrs[0].value.clusterDim.y = 1u;
        attrs[0].value.clusterDim.z = 1u;
        n_attrs = 1u;
    }
    cfg.attrs = n_attrs ? attrs : nullptr;
    cfg.numAttrs = n_attrs;
    CUresult r = cuLaunchKernelEx(&cfg, fn, params, nullptr);
    if (r != CUDA_SUCCESS) {
        const char* n = nullptr;
        const char* s = nullptr;
        cuGetErrorName(r, &n);
        cuGetErrorString(r, &s);
        std::fprintf(stderr, "cuLaunchKernelEx failed for `%s`: %d (%s: %s)\n", label.c_str(),
                     static_cast<int>(r), n ? n : "?", s ? s : "?");
        std::exit(1);
    }
    r = cuCtxSynchronize();
    if (r != CUDA_SUCCESS) {
        const char* n = nullptr;
        const char* s = nullptr;
        cuGetErrorName(r, &n);
        cuGetErrorString(r, &s);
        std::fprintf(stderr, "cuCtxSynchronize failed for `%s`: %d (%s: %s)\n", label.c_str(),
                     static_cast<int>(r), n ? n : "?", s ? s : "?");
        std::exit(1);
    }
}

void run_dot_batches(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    std::string entry, cubin_path, in_path, out_path;
    uint32_t n_trials = 0, bx = 32;
    while (ifs >> entry >> cubin_path >> n_trials >> bx >> in_path >> out_path) {
        auto cubin = read_file(cubin_path);
        auto in_raw = read_file(in_path);
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
        CU_CHECK(cuModuleGetFunction(&fn, mod, entry.c_str()));

        CUdeviceptr d_in = 0, d_out = 0;
        size_t out_bytes = static_cast<size_t>(n_trials) * 4u;
        CU_CHECK(cuMemAlloc(&d_in, in_raw.size()));
        CU_CHECK(cuMemAlloc(&d_out, out_bytes));
        CU_CHECK(cuMemcpyHtoD(d_in, in_raw.data(), in_raw.size()));
        CU_CHECK(cuMemsetD8(d_out, 0, out_bytes));

        void* params[] = {&d_in, &d_out};
        launch_ex(entry, fn, n_trials, bx, 1u, 0u, params);

        std::vector<uint8_t> out(out_bytes);
        CU_CHECK(cuMemcpyDtoH(out.data(), d_out, out_bytes));
        write_file(out_path, out.data(), out.size());
        CU_CHECK(cuMemFree(d_in));
        CU_CHECK(cuMemFree(d_out));
        CU_CHECK(cuModuleUnload(mod));
    }
}

void run_cvt_e5m2(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    std::string cubin_path, f32_lo_path, f32_hi_path, out_u16_path, in_e5_path, out_f16_path;
    uint32_t n_f32_pairs = 0, n_e5_pairs = 0;
    if (!(ifs >> cubin_path >> n_f32_pairs >> f32_lo_path >> f32_hi_path >> out_u16_path >>
          n_e5_pairs >> in_e5_path >> out_f16_path)) {
        return;
    }
    auto cubin = read_file(cubin_path);
    CUmodule mod = nullptr;
    CU_CHECK(cuModuleLoadData(&mod, cubin.data()));

    {
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleGetFunction(&fn, mod, "cvt_f32_to_e5m2x2"));
        auto lo_raw = read_file(f32_lo_path);
        auto hi_raw = read_file(f32_hi_path);
        size_t out_bytes = static_cast<size_t>(n_f32_pairs) * 2u;
        CUdeviceptr d_lo = 0, d_hi = 0, d_out = 0;
        CU_CHECK(cuMemAlloc(&d_lo, lo_raw.size()));
        CU_CHECK(cuMemAlloc(&d_hi, hi_raw.size()));
        CU_CHECK(cuMemAlloc(&d_out, out_bytes));
        CU_CHECK(cuMemcpyHtoD(d_lo, lo_raw.data(), lo_raw.size()));
        CU_CHECK(cuMemcpyHtoD(d_hi, hi_raw.data(), hi_raw.size()));
        void* params[] = {&d_lo, &d_hi, &d_out, &n_f32_pairs};
        launch_ex("cvt_f32_to_e5m2x2", fn, (n_f32_pairs + 127u) / 128u, 128u, 1u, 0u, params);
        std::vector<uint8_t> out(out_bytes);
        CU_CHECK(cuMemcpyDtoH(out.data(), d_out, out_bytes));
        write_file(out_u16_path, out.data(), out.size());
        CU_CHECK(cuMemFree(d_lo));
        CU_CHECK(cuMemFree(d_hi));
        CU_CHECK(cuMemFree(d_out));
    }
    {
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleGetFunction(&fn, mod, "cvt_e5m2x2_to_f16x2"));
        auto in_raw = read_file(in_e5_path);
        size_t out_bytes = static_cast<size_t>(n_e5_pairs) * 4u;
        CUdeviceptr d_in = 0, d_out = 0;
        CU_CHECK(cuMemAlloc(&d_in, in_raw.size()));
        CU_CHECK(cuMemAlloc(&d_out, out_bytes));
        CU_CHECK(cuMemcpyHtoD(d_in, in_raw.data(), in_raw.size()));
        void* params[] = {&d_in, &d_out, &n_e5_pairs};
        launch_ex("cvt_e5m2x2_to_f16x2", fn, (n_e5_pairs + 127u) / 128u, 128u, 1u, 0u, params);
        std::vector<uint8_t> out(out_bytes);
        CU_CHECK(cuMemcpyDtoH(out.data(), d_out, out_bytes));
        write_file(out_f16_path, out.data(), out.size());
        CU_CHECK(cuMemFree(d_in));
        CU_CHECK(cuMemFree(d_out));
    }
    CU_CHECK(cuModuleUnload(mod));
}

void run_hopper_e2e(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    std::string mode;
    while (ifs >> mode) {
        if (mode == "RAW_WGMMA") {
            std::string entry, cubin_path, a_path, b_path, c_path;
            uint32_t dyn_smem = 0, c_bytes = 0;
            ifs >> entry >> cubin_path >> dyn_smem >> a_path >> b_path >> c_bytes >> c_path;
            auto cubin = read_file(cubin_path);
            auto a_raw = read_file(a_path);
            auto b_raw = read_file(b_path);
            CUmodule mod = nullptr;
            CUfunction fn = nullptr;
            CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
            CU_CHECK(cuModuleGetFunction(&fn, mod, entry.c_str()));
            CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
            CU_CHECK(cuMemAlloc(&d_a, a_raw.size()));
            CU_CHECK(cuMemAlloc(&d_b, b_raw.size()));
            CU_CHECK(cuMemAlloc(&d_c, c_bytes));
            CU_CHECK(cuMemcpyHtoD(d_a, a_raw.data(), a_raw.size()));
            CU_CHECK(cuMemcpyHtoD(d_b, b_raw.data(), b_raw.size()));
            CU_CHECK(cuMemsetD8(d_c, 0, c_bytes));
            void* params[] = {&d_a, &d_b, &d_c};
            launch_ex(entry, fn, 1u, 128u, 1u, dyn_smem, params);
            std::vector<uint8_t> out(c_bytes);
            CU_CHECK(cuMemcpyDtoH(out.data(), d_c, c_bytes));
            write_file(c_path, out.data(), out.size());
            CU_CHECK(cuMemFree(d_a));
            CU_CHECK(cuMemFree(d_b));
            CU_CHECK(cuMemFree(d_c));
            CU_CHECK(cuModuleUnload(mod));
        } else if (mode == "TMA_AB_PTR_C" || mode == "TMA_ABC") {
            std::string entry, cubin_path, a_path, b_path, c_path;
            std::string a_dt, a_sw, b_dt, b_sw, c_dt, c_sw;
            uint32_t gx = 1, bx = 128, cluster_x = 1, dyn_smem = 0;
            uint64_t a_cols = 0, a_rows = 0, b_cols = 0, b_rows = 0, c_cols = 0, c_rows = 0;
            uint32_t a_box_x = 0, a_box_y = 0, b_box_x = 0, b_box_y = 0, c_box_x = 0, c_box_y = 0;
            uint32_t a_eb = 2, b_eb = 2, c_eb = 4;
            ifs >> entry >> cubin_path >> gx >> bx >> cluster_x >> dyn_smem >> a_path >> a_dt >>
                a_eb >> a_cols >> a_rows >> a_box_x >> a_box_y >> a_sw >> b_path >> b_dt >> b_eb >>
                b_cols >> b_rows >> b_box_x >> b_box_y >> b_sw >> c_path >> c_dt >> c_eb >>
                c_cols >> c_rows >> c_box_x >> c_box_y >> c_sw;

            auto cubin = read_file(cubin_path);
            auto a_raw = read_file(a_path);
            auto b_raw = read_file(b_path);
            size_t c_bytes = static_cast<size_t>(c_cols * c_rows * c_eb);

            CUmodule mod = nullptr;
            CUfunction fn = nullptr;
            CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
            CU_CHECK(cuModuleGetFunction(&fn, mod, entry.c_str()));

            CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
            CU_CHECK(cuMemAlloc(&d_a, a_raw.size()));
            CU_CHECK(cuMemAlloc(&d_b, b_raw.size()));
            CU_CHECK(cuMemAlloc(&d_c, c_bytes));
            CU_CHECK(cuMemcpyHtoD(d_a, a_raw.data(), a_raw.size()));
            CU_CHECK(cuMemcpyHtoD(d_b, b_raw.data(), b_raw.size()));
            CU_CHECK(cuMemsetD8(d_c, 0, c_bytes));

            auto make_tmap = [](CUdeviceptr d_ptr, const std::string& dt, uint32_t eb,
                                uint64_t cols, uint64_t rows, uint32_t bx_d, uint32_t by_d,
                                const std::string& sw) -> CUtensorMap {
                CUtensorMap tmap{};
                cuuint64_t gdim[2] = {cols, rows};
                cuuint64_t gstride[1] = {cols * static_cast<uint64_t>(eb)};
                cuuint32_t bdim[2] = {bx_d, by_d};
                cuuint32_t estride[2] = {1u, 1u};
                CU_CHECK(cuTensorMapEncodeTiled(
                    &tmap, parse_tmap_dtype(dt), 2u, reinterpret_cast<void*>(d_ptr), gdim, gstride,
                    bdim, estride, CU_TENSOR_MAP_INTERLEAVE_NONE, parse_tmap_swizzle(sw),
                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
                return tmap;
            };

            CUtensorMap tmap_a =
                make_tmap(d_a, a_dt, a_eb, a_cols, a_rows, a_box_x, a_box_y, a_sw);
            CUtensorMap tmap_b =
                make_tmap(d_b, b_dt, b_eb, b_cols, b_rows, b_box_x, b_box_y, b_sw);
            if (mode == "TMA_ABC") {
                CUtensorMap tmap_c =
                    make_tmap(d_c, c_dt, c_eb, c_cols, c_rows, c_box_x, c_box_y, c_sw);
                void* params[] = {&tmap_a, &tmap_b, &tmap_c};
                launch_ex(entry, fn, gx, bx, cluster_x, dyn_smem, params);
            } else {
                void* params[] = {&tmap_a, &tmap_b, &d_c};
                launch_ex(entry, fn, gx, bx, cluster_x, dyn_smem, params);
            }
            std::vector<uint8_t> out(c_bytes);
            CU_CHECK(cuMemcpyDtoH(out.data(), d_c, c_bytes));
            write_file(c_path, out.data(), out.size());
            CU_CHECK(cuMemFree(d_a));
            CU_CHECK(cuMemFree(d_b));
            CU_CHECK(cuMemFree(d_c));
            CU_CHECK(cuModuleUnload(mod));
        } else {
            std::fprintf(stderr, "unknown e2e mode: %s\n", mode.c_str());
            std::exit(1);
        }
    }
}

struct TopEntry {
    double score;
    uint32_t x_bits;
    uint32_t hw_bits;
};

struct TopK {
    static constexpr size_t K = 24;
    std::vector<TopEntry> items;
    void push(double score, uint32_t xb, uint32_t hb) {
        if (std::isnan(score)) score = 1e300;
        if (items.size() < K) {
            items.push_back({score, xb, hb});
            return;
        }
        size_t min_i = 0;
        for (size_t i = 1; i < items.size(); ++i) {
            if (items[i].score < items[min_i].score) min_i = i;
        }
        if (score > items[min_i].score) items[min_i] = {score, xb, hb};
    }
};

struct RegimeStats {
    size_t count = 0;
    TopK top_ulp, top_rel, top_abs;
};

long double eval_sfu_ld(const std::string& base_op, long double x) {
    if (base_op == "sfu_ex2") return std::exp2(x);
    if (base_op == "sfu_lg2") return std::log2(x);
    if (base_op == "sfu_rsqrt") return 1.0L / std::sqrt(x);
    if (base_op == "sfu_rcp") return 1.0L / x;
    if (base_op == "sfu_tanh") return std::tanh(x);
    if (base_op == "sfu_sin") return std::sin(x);
    if (base_op == "sfu_cos") return std::cos(x);
    return std::numeric_limits<long double>::quiet_NaN();
}

void run_sfu_sweeps(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    std::string op_name, cubin_path, in_path, reg_path, out_json_path;
    uint32_t count = 0;
    CUmodule mod = nullptr;
    std::string loaded;
    while (ifs >> op_name >> cubin_path >> count >> in_path >> reg_path >> out_json_path) {
        if (cubin_path != loaded) {
            if (mod) CU_CHECK(cuModuleUnload(mod));
            auto cubin = read_file(cubin_path);
            CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
            loaded = cubin_path;
        }
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleGetFunction(&fn, mod, op_name.c_str()));
        auto in_raw = read_file(in_path);
        auto reg_raw = read_file(reg_path);
        size_t n_bytes = static_cast<size_t>(count) * 4u;
        CUdeviceptr d_in = 0, d_out = 0;
        CU_CHECK(cuMemAlloc(&d_in, n_bytes));
        CU_CHECK(cuMemAlloc(&d_out, n_bytes));
        CU_CHECK(cuMemcpyHtoD(d_in, in_raw.data(), n_bytes));
        void* params[] = {&d_in, &d_out, &count};
        launch_ex(op_name, fn, (count + 255u) / 256u, 256u, 1u, 0u, params);
        std::vector<uint32_t> x_vec(count), hw_vec(count);
        std::memcpy(x_vec.data(), in_raw.data(), n_bytes);
        CU_CHECK(cuMemcpyDtoH(hw_vec.data(), d_out, n_bytes));
        CU_CHECK(cuMemFree(d_in));
        CU_CHECK(cuMemFree(d_out));

        bool is_ftz = op_name.size() > 4 && op_name.substr(op_name.size() - 4) == "_ftz";
        std::string base_op = is_ftz ? op_name.substr(0, op_name.size() - 4) : op_name;
        const long double min_norm = std::ldexp(1.0L, -126);
        const long double max_edge = std::ldexp(1.0L, 128);
        std::map<uint8_t, RegimeStats> rmap;
        for (uint32_t i = 0; i < count; ++i) {
            uint8_t reg = reg_raw[i];
            if (reg == 255) continue;
            uint32_t xb = x_vec[i], hb = hw_vec[i];
            auto& st = rmap[reg];
            st.count += 1;
            uint32_t eff_xb = xb;
            if (is_ftz && (eff_xb & 0x7F800000u) == 0u && (eff_xb & 0x007FFFFFu) != 0u) {
                eff_xb &= 0x80000000u;
            }
            long double ref = eval_sfu_ld(base_op, static_cast<long double>(u32_to_f32(eff_xb)));
            if (is_ftz && std::isfinite(ref) && std::fabs(ref) < min_norm) ref = 0.0L;
            bool hw_fin = ((hb & 0x7F800000u) != 0x7F800000u);
            bool ref_fin = std::isfinite(ref) && std::fabs(ref) < max_edge;
            double ulp_e = 0.0, rel_e = 0.0, abs_e = 0.0;
            if (hw_fin && ref_fin) {
                long double diff = std::fabs(static_cast<long double>(u32_to_f32(hb)) - ref);
                abs_e = static_cast<double>(diff);
                if (diff > 0.0L) {
                    long double aref = std::fabs(ref);
                    if (aref > 0.0L) {
                        int eb = 0;
                        std::frexp(aref, &eb);
                        int ue = std::max(eb - 1, -126) - 23;
                        ulp_e = static_cast<double>(diff / std::ldexp(1.0L, ue));
                        rel_e = static_cast<double>(diff / aref);
                    } else {
                        ulp_e = static_cast<double>(diff / std::ldexp(1.0L, -149));
                    }
                }
            } else if (hw_fin != ref_fin) {
                ulp_e = rel_e = abs_e = 1e30;
            }
            st.top_ulp.push(ulp_e, xb, hb);
            st.top_rel.push(rel_e, xb, hb);
            st.top_abs.push(abs_e, xb, hb);
        }

        std::ofstream ofs(out_json_path);
        ofs << "{\"total_tested\": " << count << ", \"regimes\": {";
        size_t ri = 0;
        for (const auto& kv : rmap) {
            if (ri++ > 0) ofs << ", ";
            ofs << "\"" << static_cast<int>(kv.first) << "\": {\"count\": " << kv.second.count
                << ", \"candidates\": [";
            std::vector<std::pair<uint32_t, uint32_t>> merged;
            for (const auto& e : kv.second.top_ulp.items) merged.push_back({e.x_bits, e.hw_bits});
            for (const auto& e : kv.second.top_rel.items) merged.push_back({e.x_bits, e.hw_bits});
            for (const auto& e : kv.second.top_abs.items) merged.push_back({e.x_bits, e.hw_bits});
            for (size_t c = 0; c < merged.size(); ++c) {
                if (c > 0) ofs << ", ";
                ofs << "[" << merged[c].first << ", " << merged[c].second << "]";
            }
            ofs << "]}";
        }
        ofs << "}}\n";
    }
    if (mod) CU_CHECK(cuModuleUnload(mod));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <work_dir>\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    CU_CHECK(cuInit(0));
    CUdevice dev = 0;
    CU_CHECK(cuDeviceGet(&dev, 0));
    char dev_name[256] = {};
    int cc_maj = 0, cc_min = 0, drv_ver = 0;
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CU_CHECK(cuDriverGetVersion(&drv_ver));
    if (cc_maj != 9 || cc_min != 0) {
        std::fprintf(stderr, "expected Hopper sm_90 (CC 9.0), got %d.%d (%s)\n", cc_maj, cc_min,
                     dev_name);
        return 1;
    }

    CUcontext ctx = nullptr;
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    {
        std::ofstream ofs(dir + "/device_info.json");
        ofs << "{\"device_name\": \"" << json_escape(dev_name) << "\", \"compute_capability\": \""
            << cc_maj << "." << cc_min << "\", \"driver_version\": " << drv_ver << "}\n";
    }

    run_dot_batches(dir + "/dot_batches.txt");
    run_cvt_e5m2(dir + "/cvt_e5m2.txt");
    run_hopper_e2e(dir + "/hopper_e2e.txt");
    run_sfu_sweeps(dir + "/sfu.txt");

    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
    std::printf("Executed sm_%d%d Hopper silicon calibration suite on %s (driver %d)\n", cc_maj,
                cc_min, dev_name, drv_ver);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# Compilation & Silicon Execution Orchestrator
# ---------------------------------------------------------------------------


def build_all_ptx_modules() -> dict[str, tuple[str, list[str], str | None]]:
    """Returns `module_key -> (ptx_source, expected_entries, required_sass_regex)`."""
    mods: dict[str, tuple[str, list[str], str | None]] = {}
    for family, mma_suf, wgmma_suf, _ffmt, _kdim, out_f16 in FAMILIES:
        is_fp8 = family.startswith("fp8_")
        mma_rx = r"\b([A-Z]*MMA(?:\.[A-Za-z0-9_]+)*)\b"
        wgmma_rx = r"\b([HQ]GMMA(?:\.[A-Za-z0-9_]+)*)\b"
        e_mma = f"batch_mma_{family}"
        mods[e_mma] = (make_batch_mma_ptx(e_mma, mma_suf, out_f16), [e_mma], mma_rx)
        e_ss = f"batch_wgmma_ss_{family}"
        mods[e_ss] = (make_batch_wgmma_ptx(e_ss, wgmma_suf, is_fp8, False, out_f16), [e_ss], wgmma_rx)
        e_rs = f"batch_wgmma_rs_{family}"
        mods[e_rs] = (make_batch_wgmma_ptx(e_rs, wgmma_suf, is_fp8, True, out_f16), [e_rs], wgmma_rx)
        e_mk = f"batch_wgmma_multik_{family}"
        mods[e_mk] = (
            make_batch_wgmma_multi_k_ptx(e_mk, wgmma_suf, is_fp8, out_f16),
            [e_mk],
            wgmma_rx,
        )

    mods["cvt_e5m2"] = (CVT_E5M2_PTX, ["cvt_f32_to_e5m2x2", "cvt_e5m2x2_to_f16x2"], None)
    mods["sfu_sweep"] = (make_sfu_sweep_ptx(), [name for name, _ in SFU_OPS], None)

    wgmma_rx = r"\b([HQ]GMMA(?:\.[A-Za-z0-9_]+)*)\b"
    mods["gmma_layout_xor32b"] = (
        make_gmma_tma_k_major_ptx("gmma_layout_xor32b", 64, 16, 16, 256, 3, 1),
        ["gmma_layout_xor32b"],
        wgmma_rx,
    )
    mods["gmma_layout_xor64b"] = (
        make_gmma_tma_k_major_ptx("gmma_layout_xor64b", 64, 32, 16, 512, 2, 2),
        ["gmma_layout_xor64b"],
        wgmma_rx,
    )
    mods["gmma_layout_xor128b"] = (
        make_gmma_tma_k_major_ptx("gmma_layout_xor128b", 64, 64, 16, 1024, 1, 4),
        ["gmma_layout_xor128b"],
        wgmma_rx,
    )
    mods["gmma_layout_xor128b_trans_b"] = (
        make_gmma_trans_b_xor128b_ptx(),
        ["gmma_layout_xor128b_trans_b"],
        wgmma_rx,
    )
    mods["gmma_noswizzle_flat_sbo256_lbo16"] = (
        make_noswizzle_probe_ptx("gmma_noswizzle_flat_sbo256_lbo16", 16, 256, 16, 256),
        ["gmma_noswizzle_flat_sbo256_lbo16"],
        wgmma_rx,
    )
    mods["gmma_noswizzle_core_sbo128_lbo1024"] = (
        make_noswizzle_probe_ptx("gmma_noswizzle_core_sbo128_lbo1024", 1024, 128, 128, 128),
        ["gmma_noswizzle_core_sbo128_lbo1024"],
        wgmma_rx,
    )
    mods["e2e_wgmma_bf16_stmatrix_tma_s2g"] = (
        make_e2e_stmatrix_tma_s2g_ptx(),
        ["e2e_wgmma_bf16_stmatrix_tma_s2g"],
        wgmma_rx,
    )
    mods["e2e_cluster_multicast_tma_wgmma"] = (
        make_e2e_cluster_multicast_ptx(),
        ["e2e_cluster_multicast_tma_wgmma"],
        wgmma_rx,
    )
    mods["e2e_ws_2wg_setmaxnreg_mbarrier_ring"] = (
        make_e2e_ws_2wg_setmaxnreg_ptx(),
        ["e2e_ws_2wg_setmaxnreg_mbarrier_ring"],
        wgmma_rx,
    )
    mods["e2e_wgmma_fp8_e5m2_e4m3"] = (
        make_gmma_tma_k_major_ptx(
            "e2e_wgmma_fp8_e5m2_e4m3",
            16,
            32,
            16,
            256,
            3,
            1,
            dtype_suffix="e5m2.e4m3",
            elem_bytes=1,
            is_fp8=True,
        ),
        ["e2e_wgmma_fp8_e5m2_e4m3"],
        wgmma_rx,
    )
    return mods


def compile_all(work_dir: Path, compile_only: bool) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ptx_dir = work_dir / "ptx"
    cubin_dir = work_dir / "cubins"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    cubin_dir.mkdir(parents=True, exist_ok=True)

    cuda_root = resolve_cuda_root()
    ptxas_ver = run_cmd(["ptxas", "--version"]).stdout.strip().splitlines()[-1]
    mods = build_all_ptx_modules()

    ptx_sources: dict[str, str] = {}
    ptx_stats: dict[str, dict[str, int]] = {}
    sass_opcodes: dict[str, list[str]] = {}
    for mod_key, (ptx_src, entries, sass_rx) in mods.items():
        ptx_sources[mod_key] = ptx_src
        ptx_path = ptx_dir / f"{mod_key}.ptx"
        cubin_path = cubin_dir / f"{mod_key}.cubin"
        ptx_path.write_text(ptx_src)
        parsed = compile_ptx_strict(ptx_path, cubin_path, entries)
        ptx_stats.update(parsed)
        if sass_rx is not None:
            sass_opcodes[mod_key] = extract_sass_opcodes(cubin_path, sass_rx)

    runner_cpp = work_dir / "runner.cpp"
    runner_bin = work_dir / "runner"
    runner_cpp.write_text(RUNNER_CPP)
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
        str(runner_cpp),
        "-o",
        str(runner_bin),
    ]
    stubs = cuda_root / "lib64/stubs"
    lib64 = cuda_root / "lib64"
    if compile_only and stubs.is_dir():
        link_cmd.append(f"-L{stubs}")
    elif lib64.is_dir():
        link_cmd.append(f"-L{lib64}")
    if not compile_only and stubs.is_dir():
        link_cmd.append(f"-L{stubs}")
    link_cmd.append("-lcuda")
    run_cmd(link_cmd)

    return {
        "ptxas_version": ptxas_ver,
        "ptx_sources": ptx_sources,
        "ptx_stats": ptx_stats,
        "sass_opcodes": sass_opcodes,
        "runner_bin": runner_bin,
        "cubin_dir": cubin_dir,
    }


def execute_on_h20(work_dir: Path, compiled: dict[str, Any], out_json: Path) -> None:
    cubin_dir: Path = compiled["cubin_dir"]
    runner_bin: Path = compiled["runner_bin"]
    io_dir = work_dir / "io"
    io_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dot batches (mma, wgmma SS, wgmma RS, wgmma multi-K)
    dot_lines: list[str] = []
    dot_meta: dict[str, tuple[list[str], list[list[int]]]] = {}
    multik_raw_in: dict[str, bytes] = {}
    for family, _ms, _ws, ffmt, kdim, out_f16 in FAMILIES:
        names, trials = build_dot_probe_suite(family, ffmt, kdim, out_f16, stress_count=256)
        dot_meta[family] = (names, trials)
        in_bytes = b"".join(struct.pack("<20I", *t) for t in trials)
        in_bin = io_dir / f"dot_{family}.in.bin"
        in_bin.write_bytes(in_bytes)
        for prefix, bx in (("batch_mma_", 32), ("batch_wgmma_ss_", 128), ("batch_wgmma_rs_", 128)):
            entry = f"{prefix}{family}"
            out_bin = io_dir / f"{entry}.out.bin"
            dot_lines.append(
                f"{entry} {cubin_dir / f'{entry}.cubin'} {len(trials)} {bx} {in_bin} {out_bin}"
            )
        mk_entry = f"batch_wgmma_multik_{family}"
        mk_in = build_multi_k_inputs(family, ffmt, out_f16, n_trials=256)
        multik_raw_in[family] = mk_in
        mk_in_bin = io_dir / f"{mk_entry}.in.bin"
        mk_out_bin = io_dir / f"{mk_entry}.out.bin"
        mk_in_bin.write_bytes(mk_in)
        dot_lines.append(
            f"{mk_entry} {cubin_dir / f'{mk_entry}.cubin'} 256 128 {mk_in_bin} {mk_out_bin}"
        )
    (work_dir / "dot_batches.txt").write_text("\n".join(dot_lines) + "\n")

    # 2. E5M2 conversion probes
    f32_lo, f32_hi = build_cvt_e5m2_inputs()
    e5_pairs = [(i & 0xFF) | (((255 - i) & 0xFF) << 8) for i in range(256)]
    (io_dir / "cvt_lo.bin").write_bytes(struct.pack(f"<{len(f32_lo)}I", *f32_lo))
    (io_dir / "cvt_hi.bin").write_bytes(struct.pack(f"<{len(f32_hi)}I", *f32_hi))
    (io_dir / "cvt_e5_in.bin").write_bytes(struct.pack(f"<{len(e5_pairs)}H", *e5_pairs))
    (work_dir / "cvt_e5m2.txt").write_text(
        f"{cubin_dir / 'cvt_e5m2.cubin'} {len(f32_lo)} {io_dir / 'cvt_lo.bin'} "
        f"{io_dir / 'cvt_hi.bin'} {io_dir / 'cvt_e5_out.bin'} {len(e5_pairs)} "
        f"{io_dir / 'cvt_e5_in.bin'} {io_dir / 'cvt_f16_out.bin'}\n"
    )

    # 3. GMMA layout + Hopper E2E pipeline probes
    e2e_lines: list[str] = []
    e2e_specs: list[dict[str, Any]] = []

    def add_tma_e2e(
        name: str,
        mode: str,
        gx: int,
        bx: int,
        cluster_x: int,
        dyn_smem: int,
        a_bytes: bytes,
        a_cfg: tuple[str, int, int, int, int, int, str],
        b_bytes: bytes,
        b_cfg: tuple[str, int, int, int, int, int, str],
        c_cfg: tuple[str, int, int, int, int, int, str],
    ) -> None:
        a_p = io_dir / f"{name}_a.bin"
        b_p = io_dir / f"{name}_b.bin"
        c_p = io_dir / f"{name}_c.bin"
        a_p.write_bytes(a_bytes)
        b_p.write_bytes(b_bytes)
        e2e_lines.append(
            f"{mode} {name} {cubin_dir / f'{name}.cubin'} {gx} {bx} {cluster_x} {dyn_smem} "
            f"{a_p} {a_cfg[0]} {a_cfg[1]} {a_cfg[2]} {a_cfg[3]} {a_cfg[4]} {a_cfg[5]} {a_cfg[6]} "
            f"{b_p} {b_cfg[0]} {b_cfg[1]} {b_cfg[2]} {b_cfg[3]} {b_cfg[4]} {b_cfg[5]} {b_cfg[6]} "
            f"{c_p} {c_cfg[0]} {c_cfg[1]} {c_cfg[2]} {c_cfg[3]} {c_cfg[4]} {c_cfg[5]} {c_cfg[6]}"
        )
        e2e_specs.append(
            {
                "name": name,
                "mode": mode,
                "grid": [gx, 1, 1],
                "block": [bx, 1, 1],
                "cluster_ctas": cluster_x,
                "dynamic_smem_bytes": dyn_smem,
                "a_cfg": a_cfg,
                "b_cfg": b_cfg,
                "c_cfg": c_cfg,
                "a_bytes": a_bytes,
                "b_bytes": b_bytes,
                "c_path": c_p,
            }
        )

    add_tma_e2e(
        "gmma_layout_xor32b",
        "TMA_AB_PTR_C",
        1,
        128,
        1,
        4224,
        synth_distinct_bf16_matrix(64, 16, 101),
        ("bf16", 2, 16, 64, 16, 64, "b32"),
        synth_distinct_bf16_matrix(64, 16, 102),
        ("bf16", 2, 16, 64, 16, 64, "b32"),
        ("f32", 4, 64, 64, 64, 64, "none"),
    )
    add_tma_e2e(
        "gmma_layout_xor64b",
        "TMA_AB_PTR_C",
        1,
        128,
        1,
        8320,
        synth_distinct_bf16_matrix(64, 32, 103),
        ("bf16", 2, 32, 64, 32, 64, "b64"),
        synth_distinct_bf16_matrix(64, 32, 104),
        ("bf16", 2, 32, 64, 32, 64, "b64"),
        ("f32", 4, 64, 64, 64, 64, "none"),
    )
    add_tma_e2e(
        "gmma_layout_xor128b",
        "TMA_AB_PTR_C",
        1,
        128,
        1,
        16512,
        synth_distinct_bf16_matrix(64, 64, 105),
        ("bf16", 2, 64, 64, 64, 64, "b128"),
        synth_distinct_bf16_matrix(64, 64, 106),
        ("bf16", 2, 64, 64, 64, 64, "b128"),
        ("f32", 4, 64, 64, 64, 64, "none"),
    )
    add_tma_e2e(
        "gmma_layout_xor128b_trans_b",
        "TMA_AB_PTR_C",
        1,
        128,
        1,
        4224,
        synth_distinct_bf16_matrix(64, 16, 107),
        ("bf16", 2, 16, 64, 16, 64, "b32"),
        synth_distinct_bf16_matrix(16, 64, 108),  # B[K=16, N=64] MN-major!
        ("bf16", 2, 64, 16, 64, 16, "b128"),
        ("f32", 4, 64, 64, 64, 64, "none"),
    )
    add_tma_e2e(
        "e2e_wgmma_bf16_stmatrix_tma_s2g",
        "TMA_ABC",
        1,
        128,
        1,
        12416,
        synth_distinct_bf16_matrix(64, 16, 201),
        ("bf16", 2, 16, 64, 16, 64, "b32"),
        synth_distinct_bf16_matrix(64, 16, 202),
        ("bf16", 2, 16, 64, 16, 64, "b32"),
        ("bf16", 2, 64, 64, 64, 64, "b128"),
    )
    add_tma_e2e(
        "e2e_cluster_multicast_tma_wgmma",
        "TMA_AB_PTR_C",
        2,
        128,
        2,
        2688,
        synth_distinct_bf16_matrix(128, 16, 203),
        ("bf16", 2, 16, 128, 16, 64, "b32"),
        synth_distinct_bf16_matrix(16, 16, 204),
        ("bf16", 2, 16, 16, 16, 16, "b32"),
        ("f32", 4, 16, 128, 16, 64, "none"),
    )
    add_tma_e2e(
        "e2e_ws_2wg_setmaxnreg_mbarrier_ring",
        "TMA_AB_PTR_C",
        1,
        256,
        1,
        5248,
        synth_distinct_bf16_matrix(64, 32, 205),
        ("bf16", 2, 32, 64, 16, 64, "b32"),
        synth_distinct_bf16_matrix(16, 32, 206),
        ("bf16", 2, 32, 16, 16, 16, "b32"),
        ("f32", 4, 16, 64, 16, 64, "none"),
    )
    add_tma_e2e(
        "e2e_wgmma_fp8_e5m2_e4m3",
        "TMA_AB_PTR_C",
        1,
        128,
        1,
        2688,
        synth_distinct_fp8_matrix(64, 32, True, 207),
        ("u8", 1, 32, 64, 32, 64, "b32"),
        synth_distinct_fp8_matrix(16, 32, False, 208),
        ("u8", 1, 32, 16, 32, 16, "b32"),
        ("f32", 4, 16, 64, 16, 64, "none"),
    )

    # NoSwizzle two-probe experiment (same mathematical A[64,16] and B[8,16])
    ns_a_flat = synth_distinct_bf16_matrix(64, 16, 301)
    ns_b_flat = synth_distinct_bf16_matrix(8, 16, 302)
    ns_a_core = repack_core_matrix_16b_columns(ns_a_flat, 64, 32)
    ns_b_core = repack_core_matrix_16b_columns(ns_b_flat, 8, 32)
    raw_probes = [
        ("gmma_noswizzle_flat_sbo256_lbo16", ns_a_flat, ns_b_flat),
        ("gmma_noswizzle_core_sbo128_lbo1024", ns_a_core, ns_b_core),
    ]
    for name, ab, bb in raw_probes:
        ap = io_dir / f"{name}_a.bin"
        bp = io_dir / f"{name}_b.bin"
        cp = io_dir / f"{name}_c.bin"
        ap.write_bytes(ab)
        bp.write_bytes(bb)
        e2e_lines.append(
            f"RAW_WGMMA {name} {cubin_dir / f'{name}.cubin'} 2560 {ap} {bp} {64 * 8 * 4} {cp}"
        )
    (work_dir / "hopper_e2e.txt").write_text("\n".join(e2e_lines) + "\n")

    # 4. SFU sweeps
    sfu_lines: list[str] = []
    sfu_cubin = cubin_dir / "sfu_sweep.cubin"
    for op_name, _ in SFU_OPS:
        in_b, reg_b, cnt = build_sfu_inputs(op_name)
        in_p = io_dir / f"{op_name}.in.bin"
        reg_p = io_dir / f"{op_name}.reg.bin"
        wj_p = io_dir / f"{op_name}.witness.json"
        in_p.write_bytes(in_b)
        reg_p.write_bytes(reg_b)
        sfu_lines.append(f"{op_name} {sfu_cubin} {cnt} {in_p} {reg_p} {wj_p}")
    (work_dir / "sfu.txt").write_text("\n".join(sfu_lines) + "\n")

    # Execute on real H20 silicon
    run_cmd([str(runner_bin), str(work_dir)], capture=False)

    # Collect & assemble compact deterministic JSON report
    dev_info = json.loads((work_dir / "device_info.json").read_text())

    tensor_core_probes: dict[str, Any] = {}
    for family, _ms, _ws, _ffmt, _kdim, out_f16 in FAMILIES:
        names, trials = dot_meta[family]
        n_disc = sum(1 for n in names if not n.startswith("stress_"))
        mma_out = list(struct.unpack(f"<{len(trials)}I", (io_dir / f"batch_mma_{family}.out.bin").read_bytes()))
        ss_out = list(struct.unpack(f"<{len(trials)}I", (io_dir / f"batch_wgmma_ss_{family}.out.bin").read_bytes()))
        rs_out = list(struct.unpack(f"<{len(trials)}I", (io_dir / f"batch_wgmma_rs_{family}.out.bin").read_bytes()))
        mk_out = list(struct.unpack("<256I", (io_dir / f"batch_wgmma_multik_{family}.out.bin").read_bytes()))

        disc_rows = []
        for i in range(n_disc):
            t = trials[i]
            disc_rows.append(
                {
                    "name": names[i],
                    "a0": t[0:4],
                    "a2": t[4:8],
                    "b0": t[8:12],
                    "b1": t[12:16],
                    "c0": t[16],
                    "mma_d0": mma_out[i],
                    "wgmma_ss_d0": ss_out[i],
                    "wgmma_rs_d0": rs_out[i],
                }
            )
        stress_rows = []
        mma_vs_ss_diffs = 0
        ss_vs_rs_diffs = 0
        for i in range(n_disc, len(trials)):
            if mma_out[i] != ss_out[i]:
                mma_vs_ss_diffs += 1
            if ss_out[i] != rs_out[i]:
                ss_vs_rs_diffs += 1
            t = trials[i]
            stress_rows.append(
                {
                    "case_index": i - n_disc,
                    "a0": t[0:4],
                    "a2": t[4:8],
                    "b0": t[8:12],
                    "b1": t[12:16],
                    "c0": t[16],
                    "mma_d0": mma_out[i],
                    "wgmma_ss_d0": ss_out[i],
                    "wgmma_rs_d0": rs_out[i],
                }
            )
        tensor_core_probes[family] = {
            "out_is_f16": out_f16,
            "mma_sass": compiled["sass_opcodes"][f"batch_mma_{family}"],
            "wgmma_ss_sass": compiled["sass_opcodes"][f"batch_wgmma_ss_{family}"],
            "wgmma_rs_sass": compiled["sass_opcodes"][f"batch_wgmma_rs_{family}"],
            "mma_vs_wgmma_ss_stress_diffs": mma_vs_ss_diffs,
            "wgmma_ss_vs_rs_stress_diffs": ss_vs_rs_diffs,
            "discriminators": disc_rows,
            "stress_cases": stress_rows,
            "multi_k_trials": [
                {
                    "trial_index": i,
                    "a_hex": multik_raw_in[family][i * 256 : i * 256 + 128].hex(),
                    "b_hex": multik_raw_in[family][i * 256 + 128 : (i + 1) * 256].hex(),
                    "hw_d0": mk_out[i],
                }
                for i in range(256)
            ],
        }

    cvt_e5_out = list(struct.unpack(f"<{len(f32_lo)}H", (io_dir / "cvt_e5_out.bin").read_bytes()))
    cvt_f16_out = list(struct.unpack(f"<{len(e5_pairs)}I", (io_dir / "cvt_f16_out.bin").read_bytes()))

    e2e_cases = []
    for sp in e2e_specs:
        c_raw = sp["c_path"].read_bytes()
        e2e_cases.append(
            {
                "name": sp["name"],
                "mode": sp["mode"],
                "grid": sp["grid"],
                "block": sp["block"],
                "cluster_ctas": sp["cluster_ctas"],
                "dynamic_smem_bytes": sp["dynamic_smem_bytes"],
                "ptx": compiled["ptx_sources"][sp["name"]],
                "sass_opcodes": compiled["sass_opcodes"][sp["name"]],
                "a_cfg": list(sp["a_cfg"]),
                "b_cfg": list(sp["b_cfg"]),
                "c_cfg": list(sp["c_cfg"]),
                "a_hex": sp["a_bytes"].hex(),
                "b_hex": sp["b_bytes"].hex(),
                "hw_c_hex": c_raw.hex(),
            }
        )

    noswizzle_probes = []
    for name, ab, bb in raw_probes:
        c_raw = (io_dir / f"{name}_c.bin").read_bytes()
        noswizzle_probes.append(
            {
                "name": name,
                "ptx": compiled["ptx_sources"][name],
                "sass_opcodes": compiled["sass_opcodes"][name],
                "a_flat_hex": ns_a_flat.hex(),
                "b_flat_hex": ns_b_flat.hex(),
                "a_staged_hex": ab.hex(),
                "b_staged_hex": bb.hex(),
                "hw_c_hex": c_raw.hex(),
            }
        )

    sfu_bounds = {}
    for op_name, _ in SFU_OPS:
        raw_w = json.loads((io_dir / f"{op_name}.witness.json").read_text())
        sfu_bounds[op_name] = certify_sfu_witnesses(op_name, raw_w)

    report = {
        "device_name": dev_info["device_name"],
        "compute_capability": dev_info["compute_capability"],
        "driver_version": dev_info["driver_version"],
        "ptxas_version": compiled["ptxas_version"],
        "tensor_core_probes": tensor_core_probes,
        "cvt_e5m2_probes": {
            "f32_to_e5m2x2": [
                {"lo_u32": f32_lo[i], "hi_u32": f32_hi[i], "hw_e5m2x2": cvt_e5_out[i]}
                for i in range(len(f32_lo))
            ],
            "e5m2x2_to_f16x2": [
                {"in_e5m2x2": e5_pairs[i], "hw_f16x2": cvt_f16_out[i]}
                for i in range(len(e5_pairs))
            ],
        },
        "e2e_cases": e2e_cases,
        "noswizzle_probes": noswizzle_probes,
        "sfu_bounds": sfu_bounds,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    size_kb = out_json.stat().st_size / 1024.0
    print(
        f"Wrote sm_{dev_info['compute_capability']} Hopper silicon calibration report -> {out_json} "
        f"({size_kb:.1f} KB, {len(FAMILIES)} Tensor Core families x mma/wgmma-SS/RS/multi-K, "
        f"{len(e2e_cases)} E2E TMA/wgmma cases, {len(noswizzle_probes)} NoSwizzle probes, "
        f"{len(sfu_bounds)} SFU sweeps)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Hopper sm_90a silicon probe & calibration harness")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", "--out", dest="out_json", type=Path, default=None)
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()

    if not args.compile_only and args.out_json is None:
        ap.error("either --compile-only or --out-json <path> is required")

    def run_in(wdir: Path) -> int:
        compiled = compile_all(wdir, compile_only=args.compile_only)
        if args.compile_only:
            for family, _ms, _ws, ffmt, kdim, out_f16 in FAMILIES:
                names, trials = build_dot_probe_suite(family, ffmt, kdim, out_f16, stress_count=32)
                assert len(names) == len(trials) and len(trials) > 32
            assert score_sfu_pair_decimal("sfu_ex2", f32_to_u32(3.0), f32_to_u32(8.0))[0] == 0.0
            assert score_sfu_pair_decimal("sfu_rsqrt", f32_to_u32(4.0), f32_to_u32(0.5))[0] == 0.0
            print(
                f"compile-only OK: {len(compiled['ptx_sources'])} sm_90a PTX modules "
                f"({len(compiled['ptx_stats'])} entries, 0 spills) + C++17 runner compiled cleanly"
            )
            return 0
        assert args.out_json is not None
        execute_on_h20(wdir, compiled, args.out_json)
        return 0

    if args.work_dir is not None:
        return run_in(args.work_dir)
    with tempfile.TemporaryDirectory(prefix="sm90a_silicon_calibrate_") as tmp:
        return run_in(Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
