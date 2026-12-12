#!/usr/bin/env python3
"""Self-contained sm_120a HPEC silicon probe & calibration harness.

Generates and compiles:
- 7 original + 16 new HPEC diagnostic standalone 1-CTA 32-lane sm_120a PTX micro-kernels
  (all replayable directly by `verikernel::sim::simulate_grid` from raw PTX),
- 4 table-driven batch HPEC MMA probe PTX modules (`batch_mma_bf16`, `batch_mma_f16`,
  `batch_mma_mxfp8`, `batch_mma_nvfp4`) running structured HPEC discriminators `(a1)..(e2)`
  plus 1,000 deterministic-seed wide-exponent signed-cancellation stress cases per MmaKind,
- 1 standalone 11-entry SFU sweep PTX module (`sfu_ex2`, `sfu_ex2_ftz`, `sfu_lg2`,
  `sfu_lg2_ftz`, `sfu_rsqrt`, `sfu_rsqrt_ftz`, `sfu_rcp`, `sfu_rcp_ftz`, `sfu_tanh`,
  `sfu_sin`, `sfu_cos`), certified against exact >50-digit Python `decimal` arithmetic,
- A minimal CUDA Driver API C++ runner compiled cleanly with `g++ -Wall -Wextra -Werror`.

Under `--compile-only`, compiles every PTX module with `ptxas -O3 -arch=sm_120a -v
--warn-on-spills` asserting 0 bytes stack frame / spill stores / spill loads, dumps SASS
via `cuobjdump --dump-sass`, compiles the C++ runner, self-checks discriminator builders,
and exits 0 without touching any GPU.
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
    """Strictly parse per-function `ptxas -v` diagnostics; fail closed on missing entry or spill."""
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


def compile_ptx_strict(ptx_path: Path, cubin_path: Path, expected_entries: list[str]) -> dict[str, dict[str, int]]:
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
    return parse_ptxas_verbose(proc.stderr, expected_entries)


def extract_mma_sass_opcodes(cubin_path: Path) -> list[str]:
    proc = run_cmd(["cuobjdump", "--dump-sass", str(cubin_path)])
    found: list[str] = []
    for line in proc.stdout.splitlines():
        m = re.search(r"\b([A-Z]*MMA(?:\.[A-Za-z0-9_]+)*)\b", line)
        if m:
            op = m.group(1)
            if op not in found:
                found.append(op)
    if not found:
        raise RuntimeError(f"cuobjdump --dump-sass found no MMA opcode in {cubin_path}")
    return found


# ---------------------------------------------------------------------------
# Bit-exact numeric codecs (FP32, BF16, F16, E4M3, UE4M3, UE8M0, E2M1)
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


def bf16_exact(val: float) -> int:
    bits = f32_to_u32(val)
    if (bits & 0xFFFF) != 0:
        raise ValueError(f"value {val} ({bits:#010x}) is not exact in bf16")
    return (bits >> 16) & 0xFFFF


def bf16_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x8000 if neg else 0
    if -126 <= exp <= 127:
        return sign | ((exp + 127) << 7)
    if -133 <= exp <= -127:
        return sign | (1 << (exp + 133))
    raise ValueError(f"bf16 power-of-2 exponent out of range: {exp}")


def bf16_1p5_pow2(exp: int, neg: bool = False) -> int:
    if not (-126 <= exp <= 127):
        raise ValueError(f"bf16 1.5*2^e exponent out of range: {exp}")
    sign = 0x8000 if neg else 0
    return sign | ((exp + 127) << 7) | 0x0040


def f16_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x8000 if neg else 0
    if -14 <= exp <= 15:
        return sign | ((exp + 15) << 10)
    if -24 <= exp <= -15:
        return sign | (1 << (exp + 24))
    raise ValueError(f"f16 power-of-2 exponent out of range: {exp}")


def f16_1p5_pow2(exp: int, neg: bool = False) -> int:
    if not (-14 <= exp <= 15):
        raise ValueError(f"f16 1.5*2^e exponent out of range: {exp}")
    sign = 0x8000 if neg else 0
    return sign | ((exp + 15) << 10) | 0x0200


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
    if unbiased < -24:
        return sign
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


def f16_to_f32(bits: int) -> float:
    sign = (bits & 0x8000) << 16
    exp = (bits >> 10) & 0x1F
    frac = bits & 0x03FF
    if exp == 0:
        if frac == 0:
            return u32_to_f32(sign)
        m = frac
        e = -14
        while (m & 0x0400) == 0:
            m <<= 1
            e -= 1
        m &= 0x03FF
        return u32_to_f32(sign | ((e + 127) << 23) | (m << 13))
    if exp == 0x1F:
        f32_frac = 0 if frac == 0 else ((frac << 13) | 0x00400000)
        return u32_to_f32(sign | 0x7F800000 | f32_frac)
    return u32_to_f32(sign | ((exp + 112) << 23) | (frac << 13))


def f16_exact(val: float) -> int:
    h = f32_to_f16_rn(val)
    if f32_to_u32(f16_to_f32(h)) != f32_to_u32(val):
        raise ValueError(f"value {val} is not exact in f16 (got {h:#06x})")
    return h


def e4m3_pow2(exp: int, neg: bool = False) -> int:
    sign = 0x80 if neg else 0
    if -6 <= exp <= 8:
        return sign | ((exp + 7) << 3)
    if -9 <= exp <= -7:
        return sign | (1 << (exp + 9))
    raise ValueError(f"e4m3 power-of-2 exponent out of range: {exp}")


def e4m3_1p5_pow2(exp: int, neg: bool = False) -> int:
    if not (-6 <= exp <= 8):
        raise ValueError(f"e4m3 1.5*2^e exponent out of range: {exp}")
    sign = 0x80 if neg else 0
    return sign | ((exp + 7) << 3) | 0x04


def factor_e4m3_pow2(exp: int, neg: bool = False) -> tuple[int, int]:
    """Factor signed 2^exp (-18 <= exp <= 16) into exact (e4m3_a, e4m3_b)."""
    if not (-18 <= exp <= 16):
        raise ValueError(f"e4m3 product power-of-2 exponent out of range: {exp}")
    ea = exp // 2
    eb = exp - ea
    return e4m3_pow2(ea, neg=neg), e4m3_pow2(eb, neg=False)


def factor_e4m3_1p5_pow2(exp: int, neg: bool = False) -> tuple[int, int]:
    """Factor signed 1.5 * 2^exp (-15 <= exp <= 16) into exact (e4m3_a, e4m3_b)."""
    ea = max(-6, min(8, exp // 2))
    eb = exp - ea
    if not (-9 <= eb <= 8):
        raise ValueError(f"cannot factor 1.5 * 2^{exp} in e4m3")
    return e4m3_1p5_pow2(ea, neg=neg), e4m3_pow2(eb, neg=False)


def factor_f16_pow2_normal(exp: int, neg: bool = False) -> tuple[int, int]:
    """Factor signed 2^exp (-28 <= exp <= 30) into two NORMAL f16 values."""
    if not (-28 <= exp <= 30):
        raise ValueError(f"normal f16 product exponent out of range: {exp}")
    ea = max(-14, min(15, exp // 2))
    eb = exp - ea
    assert -14 <= eb <= 15
    return f16_pow2(ea, neg=neg), f16_pow2(eb, neg=False)


def factor_f16_1p5_pow2_normal(exp: int, neg: bool = False) -> tuple[int, int]:
    if not (-28 <= exp <= 30):
        raise ValueError(f"normal f16 1.5*2^e product exponent out of range: {exp}")
    ea = max(-14, min(15, exp // 2))
    eb = exp - ea
    assert -14 <= eb <= 15
    return f16_1p5_pow2(ea, neg=neg), f16_pow2(eb, neg=False)


def factor_ue4m3_pow2(exp: int) -> tuple[int, int]:
    """Factor unsigned 2^exp (-18 <= exp <= 16) into (ue4m3_sfa, ue4m3_sfb)."""
    if not (-18 <= exp <= 16):
        raise ValueError(f"ue4m3 scale product exponent out of range: {exp}")
    ea = exp // 2
    eb = exp - ea
    return e4m3_pow2(ea, neg=False), e4m3_pow2(eb, neg=False)


# E2M1 positive nibble map: value -> nibble
E2M1_POS = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}
E2M1_NEG_ZERO = 0x8

# Exact integer products achievable by two positive e2m1 nibbles (a_nib, b_nib)
_E2M1_INT_PROD_PAIRS: dict[int, tuple[int, int]] = {}
for _va, _na in E2M1_POS.items():
    for _vb, _nb in E2M1_POS.items():
        _p = _va * _vb
        if _p >= 1.0 and _p == int(_p):
            _E2M1_INT_PROD_PAIRS.setdefault(int(_p), (_na, _nb))

# DP table for minimum-length decomposition of integers 0..=576 into <=16 e2m1*e2m1 terms
_NVFP4_INT_DP: list[list[tuple[int, int]] | None] = [None] * 577
_NVFP4_INT_DP[0] = []
for _val in range(1, 577):
    best: list[tuple[int, int]] | None = None
    for _p, _pair in sorted(_E2M1_INT_PROD_PAIRS.items(), reverse=True):
        if _p <= _val and _NVFP4_INT_DP[_val - _p] is not None:
            cand = _NVFP4_INT_DP[_val - _p]
            assert cand is not None
            if len(cand) < 16 and (best is None or len(cand) + 1 < len(best)):
                best = cand + [_pair]
    _NVFP4_INT_DP[_val] = best


def nvfp4_subblock_for_int(target: int, neg: bool = False) -> tuple[list[int], list[int]]:
    """Build 16 (a_nib, b_nib) e2m1 pairs whose exact dot product equals (+/-)target."""
    if not (0 <= target <= 576) or _NVFP4_INT_DP[target] is None:
        raise ValueError(f"cannot represent integer {target} in 16 e2m1*e2m1 terms")
    pairs = _NVFP4_INT_DP[target]
    assert pairs is not None
    a_nibs = [0] * 16
    b_nibs = [0] * 16
    for i, (na, nb) in enumerate(pairs):
        a_nibs[i] = (na | 0x8) if neg else na
        b_nibs[i] = nb
    return a_nibs, b_nibs


# ---------------------------------------------------------------------------
# Fragment packer (100% identical to verikernel/verifier/src/sim/warp.rs)
# ---------------------------------------------------------------------------


def pack_mma_tile_lanes(
    kind: str,
    a_mat: list[list[int]],
    b_mat: list[list[int]],
    c_mat: list[list[int]],
    sfa_lanes: list[int] | None = None,
    sfb_lanes: list[int] | None = None,
) -> list[list[int]]:
    """Pack mathematical matrices A[16][K], B[8][K], C[16][8], sfa[32], sfb[32] into
    32 lanes x 12 u32 words: [a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, sfa, sfb].
    """
    lanes: list[list[int]] = []
    sfa = sfa_lanes if sfa_lanes is not None else [0] * 32
    sfb = sfb_lanes if sfb_lanes is not None else [0] * 32
    for lane in range(32):
        g = lane // 4
        t = lane % 4
        if kind in ("bf16", "f16", "f16_out_f16"):
            a0 = (a_mat[g][2 * t] & 0xFFFF) | ((a_mat[g][2 * t + 1] & 0xFFFF) << 16)
            a1 = (a_mat[g + 8][2 * t] & 0xFFFF) | ((a_mat[g + 8][2 * t + 1] & 0xFFFF) << 16)
            a2 = (a_mat[g][8 + 2 * t] & 0xFFFF) | ((a_mat[g][8 + 2 * t + 1] & 0xFFFF) << 16)
            a3 = (a_mat[g + 8][8 + 2 * t] & 0xFFFF) | ((a_mat[g + 8][8 + 2 * t + 1] & 0xFFFF) << 16)
            b0 = (b_mat[g][2 * t] & 0xFFFF) | ((b_mat[g][2 * t + 1] & 0xFFFF) << 16)
            b1 = (b_mat[g][8 + 2 * t] & 0xFFFF) | ((b_mat[g][8 + 2 * t + 1] & 0xFFFF) << 16)
        elif kind == "mxfp8":
            a0 = a1 = a2 = a3 = b0 = b1 = 0
            for b in range(4):
                a0 |= (a_mat[g][t * 4 + b] & 0xFF) << (8 * b)
                a1 |= (a_mat[g + 8][t * 4 + b] & 0xFF) << (8 * b)
                a2 |= (a_mat[g][16 + t * 4 + b] & 0xFF) << (8 * b)
                a3 |= (a_mat[g + 8][16 + t * 4 + b] & 0xFF) << (8 * b)
                b0 |= (b_mat[g][t * 4 + b] & 0xFF) << (8 * b)
                b1 |= (b_mat[g][16 + t * 4 + b] & 0xFF) << (8 * b)
        elif kind == "nvfp4":
            a0 = a1 = a2 = a3 = b0 = b1 = 0
            for nib in range(8):
                a0 |= (a_mat[g][t * 8 + nib] & 0xF) << (4 * nib)
                a1 |= (a_mat[g + 8][t * 8 + nib] & 0xF) << (4 * nib)
                a2 |= (a_mat[g][32 + t * 8 + nib] & 0xF) << (4 * nib)
                a3 |= (a_mat[g + 8][32 + t * 8 + nib] & 0xF) << (4 * nib)
                b0 |= (b_mat[g][t * 8 + nib] & 0xF) << (4 * nib)
                b1 |= (b_mat[g][32 + t * 8 + nib] & 0xF) << (4 * nib)
        else:
            raise ValueError(f"unknown MMA kind `{kind}`")

        if kind == "f16_out_f16":
            c0 = (c_mat[g][2 * t] & 0xFFFF) | ((c_mat[g][2 * t + 1] & 0xFFFF) << 16)
            c1 = (c_mat[g + 8][2 * t] & 0xFFFF) | ((c_mat[g + 8][2 * t + 1] & 0xFFFF) << 16)
            c2 = 0
            c3 = 0
        else:
            c0 = c_mat[g][2 * t] & 0xFFFFFFFF
            c1 = c_mat[g][2 * t + 1] & 0xFFFFFFFF
            c2 = c_mat[g + 8][2 * t] & 0xFFFFFFFF
            c3 = c_mat[g + 8][2 * t + 1] & 0xFFFFFFFF

        lanes.append([a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, sfa[lane] & 0xFFFFFFFF, sfb[lane] & 0xFFFFFFFF])
    return lanes


def make_mxfp8_scale_lanes(row_sfa: list[int], col_sfb: list[int]) -> tuple[list[int], list[int]]:
    """Map per-row ue8m0 (len 16) and per-col ue8m0 (len 8) onto 32-lane words for sel {0, 0}."""
    sfa = [0x7F7F7F7F] * 32
    sfb = [0x7F7F7F7F] * 32
    for r in range(16):
        lane = (r % 8) * 4 + (r // 8)
        sfa[lane] = (sfa[lane] & 0xFFFFFF00) | (row_sfa[r] & 0xFF)
    for n in range(8):
        lane = n * 4
        sfb[lane] = (sfb[lane] & 0xFFFFFF00) | (col_sfb[n] & 0xFF)
    return sfa, sfb


def make_nvfp4_scale_lanes(row_sfa_words: list[int], col_sfb_words: list[int]) -> tuple[list[int], list[int]]:
    """Map per-row 4x-ue4m3 u32 (len 16) and per-col 4x-ue4m3 u32 (len 8) onto 32 lanes for sel {0, 0}."""
    sfa = [0x38383838] * 32
    sfb = [0x38383838] * 32
    for r in range(16):
        lane = (r % 8) * 4 + (r // 8)
        sfa[lane] = row_sfa_words[r] & 0xFFFFFFFF
    for n in range(8):
        lane = n * 4
        sfb[lane] = col_sfb_words[n] & 0xFFFFFFFF
    return sfa, sfb


def pack_u8x4(b0: int, b1: int, b2: int, b3: int) -> int:
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


def format_const_u32_table(sym: str, lanes: list[list[int]]) -> str:
    flat: list[str] = []
    for lane_words in lanes:
        assert len(lane_words) == 12
        flat.extend(f"0x{w & 0xFFFFFFFF:08x}" for w in lane_words)
    rows = []
    for i in range(0, len(flat), 12):
        rows.append("    " + ", ".join(flat[i : i + 12]))
    body = ",\n".join(rows)
    return f".const .align 16 .u32 {sym}[384] = {{\n{body}\n}};\n"


def build_standalone_mma_ptx(
    name: str,
    kind: str,
    lanes: list[list[int]],
    comment: str = "",
) -> str:
    tbl_sym = f"{name}_tbl"
    const_decl = format_const_u32_table(tbl_sym, lanes)
    hdr_comment = f"// {comment}\n" if comment else ""

    if kind == "f16_out_f16":
        return (
            f"{hdr_comment}.version 8.7\n.target sm_120a\n.address_size 64\n\n"
            f"{const_decl}\n"
            f".visible .entry {name}(\n"
            f"    .param .u64 out_ptr\n"
            f")\n{{\n"
            f"    .reg .b32 %r<16>;\n"
            f"    .reg .u64 %rd<4>;\n\n"
            f"    ld.param.u64 %rd0, [out_ptr];\n"
            f"    mov.u32 %r0, %laneid;\n"
            f"    mov.u64 %rd1, {tbl_sym};\n"
            f"    mul.wide.u32 %rd2, %r0, 48;\n"
            f"    add.u64 %rd1, %rd1, %rd2;\n\n"
            f"    ld.const.v4.b32 {{%r1, %r2, %r3, %r4}}, [%rd1];\n"
            f"    ld.const.v2.b32 {{%r5, %r6}}, [%rd1 + 16];\n"
            f"    ld.const.v2.b32 {{%r7, %r8}}, [%rd1 + 24];\n\n"
            f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16\n"
            f"        {{%r9, %r10}},\n"
            f"        {{%r1, %r2, %r3, %r4}},\n"
            f"        {{%r5, %r6}},\n"
            f"        {{%r7, %r8}};\n\n"
            f"    mul.wide.u32 %rd2, %r0, 16;\n"
            f"    add.u64 %rd3, %rd0, %rd2;\n"
            f"    mov.u32 %r11, 0;\n"
            f"    st.global.u32 [%rd3], %r9;\n"
            f"    st.global.u32 [%rd3 + 4], %r10;\n"
            f"    st.global.u32 [%rd3 + 8], %r11;\n"
            f"    st.global.u32 [%rd3 + 12], %r11;\n"
            f"    ret;\n"
            f"}}\n"
        )

    if kind == "bf16":
        mma_inst = (
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n"
            "        {%f4, %f5, %f6, %f7},\n"
            "        {%r1, %r2, %r3, %r4},\n"
            "        {%r5, %r6},\n"
            "        {%f0, %f1, %f2, %f3};"
        )
        load_sf = ""
    elif kind == "f16":
        mma_inst = (
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n"
            "        {%f4, %f5, %f6, %f7},\n"
            "        {%r1, %r2, %r3, %r4},\n"
            "        {%r5, %r6},\n"
            "        {%f0, %f1, %f2, %f3};"
        )
        load_sf = ""
    elif kind == "mxfp8":
        mma_inst = (
            "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n"
            "        {%f4, %f5, %f6, %f7},\n"
            "        {%r1, %r2, %r3, %r4},\n"
            "        {%r5, %r6},\n"
            "        {%f0, %f1, %f2, %f3},\n"
            "        %r7, {0, 0},\n"
            "        %r8, {0, 0};"
        )
        load_sf = "    ld.const.v2.b32 {%r7, %r8}, [%rd1 + 40];\n"
    elif kind == "nvfp4":
        mma_inst = (
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n"
            "        {%f4, %f5, %f6, %f7},\n"
            "        {%r1, %r2, %r3, %r4},\n"
            "        {%r5, %r6},\n"
            "        {%f0, %f1, %f2, %f3},\n"
            "        %r7, {0, 0},\n"
            "        %r8, {0, 0};"
        )
        load_sf = "    ld.const.v2.b32 {%r7, %r8}, [%rd1 + 40];\n"
    else:
        raise ValueError(f"unknown standalone MMA kind `{kind}`")

    return (
        f"{hdr_comment}.version 8.7\n.target sm_120a\n.address_size 64\n\n"
        f"{const_decl}\n"
        f".visible .entry {name}(\n"
        f"    .param .u64 out_ptr\n"
        f")\n{{\n"
        f"    .reg .b32 %r<12>;\n"
        f"    .reg .f32 %f<8>;\n"
        f"    .reg .u64 %rd<4>;\n\n"
        f"    ld.param.u64 %rd0, [out_ptr];\n"
        f"    mov.u32 %r0, %laneid;\n"
        f"    mov.u64 %rd1, {tbl_sym};\n"
        f"    mul.wide.u32 %rd2, %r0, 48;\n"
        f"    add.u64 %rd1, %rd1, %rd2;\n\n"
        f"    ld.const.v4.b32 {{%r1, %r2, %r3, %r4}}, [%rd1];\n"
        f"    ld.const.v2.b32 {{%r5, %r6}}, [%rd1 + 16];\n"
        f"    ld.const.v2.f32 {{%f0, %f1}}, [%rd1 + 24];\n"
        f"    ld.const.v2.f32 {{%f2, %f3}}, [%rd1 + 32];\n"
        f"{load_sf}\n"
        f"{mma_inst}\n\n"
        f"    mul.wide.u32 %rd2, %r0, 16;\n"
        f"    add.u64 %rd3, %rd0, %rd2;\n"
        f"    st.global.f32 [%rd3], %f4;\n"
        f"    st.global.f32 [%rd3 + 4], %f5;\n"
        f"    st.global.f32 [%rd3 + 8], %f6;\n"
        f"    st.global.f32 [%rd3 + 12], %f7;\n"
        f"    ret;\n"
        f"}}\n"
    )


def build_dual_mxfp8_nvfp4_ptx(
    name: str,
    mxfp8_lanes: list[list[int]],
    nvfp4_lanes: list[list[int]],
    comment: str = "",
) -> str:
    tbl_a = f"{name}_mxfp8_tbl"
    tbl_b = f"{name}_nvfp4_tbl"
    hdr = f"// {comment}\n" if comment else ""
    return (
        f"{hdr}.version 8.7\n.target sm_120a\n.address_size 64\n\n"
        f"{format_const_u32_table(tbl_a, mxfp8_lanes)}\n"
        f"{format_const_u32_table(tbl_b, nvfp4_lanes)}\n"
        f".visible .entry {name}(\n"
        f"    .param .u64 out_ptr\n"
        f")\n{{\n"
        f"    .reg .b32 %r<12>;\n"
        f"    .reg .f32 %f<12>;\n"
        f"    .reg .u64 %rd<5>;\n\n"
        f"    ld.param.u64 %rd0, [out_ptr];\n"
        f"    mov.u32 %r0, %laneid;\n"
        f"    mul.wide.u32 %rd2, %r0, 48;\n\n"
        f"    // Stage 1: MXFP8 NaN scale and data probes -> words [0, 1] (rows 0..7)\n"
        f"    mov.u64 %rd1, {tbl_a};\n"
        f"    add.u64 %rd1, %rd1, %rd2;\n"
        f"    ld.const.v4.b32 {{%r1, %r2, %r3, %r4}}, [%rd1];\n"
        f"    ld.const.v2.b32 {{%r5, %r6}}, [%rd1 + 16];\n"
        f"    ld.const.v2.f32 {{%f0, %f1}}, [%rd1 + 24];\n"
        f"    ld.const.v2.f32 {{%f2, %f3}}, [%rd1 + 32];\n"
        f"    ld.const.v2.b32 {{%r7, %r8}}, [%rd1 + 40];\n"
        f"    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n"
        f"        {{%f4, %f5, %f6, %f7}},\n"
        f"        {{%r1, %r2, %r3, %r4}},\n"
        f"        {{%r5, %r6}},\n"
        f"        {{%f0, %f1, %f2, %f3}},\n"
        f"        %r7, {{0, 0}},\n"
        f"        %r8, {{0, 0}};\n\n"
        f"    // Stage 2: NVFP4 NaN scale probes -> words [2, 3] (rows 0..7)\n"
        f"    mov.u64 %rd1, {tbl_b};\n"
        f"    add.u64 %rd1, %rd1, %rd2;\n"
        f"    ld.const.v4.b32 {{%r1, %r2, %r3, %r4}}, [%rd1];\n"
        f"    ld.const.v2.b32 {{%r5, %r6}}, [%rd1 + 16];\n"
        f"    ld.const.v2.f32 {{%f0, %f1}}, [%rd1 + 24];\n"
        f"    ld.const.v2.f32 {{%f2, %f3}}, [%rd1 + 32];\n"
        f"    ld.const.v2.b32 {{%r7, %r8}}, [%rd1 + 40];\n"
        f"    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n"
        f"        {{%f8, %f9, %f10, %f11}},\n"
        f"        {{%r1, %r2, %r3, %r4}},\n"
        f"        {{%r5, %r6}},\n"
        f"        {{%f0, %f1, %f2, %f3}},\n"
        f"        %r7, {{0, 0}},\n"
        f"        %r8, {{0, 0}};\n\n"
        f"    mul.wide.u32 %rd3, %r0, 16;\n"
        f"    add.u64 %rd4, %rd0, %rd3;\n"
        f"    st.global.f32 [%rd4], %f4;\n"
        f"    st.global.f32 [%rd4 + 4], %f5;\n"
        f"    st.global.f32 [%rd4 + 8], %f8;\n"
        f"    st.global.f32 [%rd4 + 12], %f9;\n"
        f"    ret;\n"
        f"}}\n"
    )


# ---------------------------------------------------------------------------
# Original 7 standalone micro-kernels (preserved verbatim for backward compat)
# ---------------------------------------------------------------------------

ORIGINAL_KERNELS: dict[str, str] = {
    # 1. Asymmetric BF16 m16n8k16 MMA: unique per-lane, per-register inputs.
    "mma_bf16_asym": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry mma_bf16_asym(
    .param .u64 out_ptr
)
{
    .reg .b16 %rs<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<12>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    // Construct distinct small exact integer values encoded as BF16 via cvt.rn.bf16.f32
    // a0_lo = (lane % 4) + 1, a0_hi = (lane / 4) + 1
    and.b32 %r1, %r0, 3;
    add.u32 %r1, %r1, 1;
    shr.u32 %r2, %r0, 2;
    add.u32 %r2, %r2, 1;
    cvt.rn.f32.u32 %f0, %r1;
    cvt.rn.f32.u32 %f1, %r2;
    cvt.rn.bf16.f32 %rs0, %f0;
    cvt.rn.bf16.f32 %rs1, %f1;
    cvt.u32.u16 %r3, %rs0;
    cvt.u32.u16 %r4, %rs1;
    shl.b32 %r4, %r4, 16;
    or.b32 %r5, %r3, %r4;

    // a1 = (2, -1), a2 = (1, 1), a3 = (-2, 1)
    mov.b32 %r6, 0xbf804000;
    mov.b32 %r7, 0x3f803f80;
    mov.b32 %r8, 0x3f80c000;

    // b0 = (lane % 4 + 1, 1.0), b1 = (1.0, -0.5)
    mov.b32 %r9, 0x3f800000;
    or.b32 %r9, %r9, %r3;
    mov.b32 %r10, 0xbf003f80;

    // c = (lane * 0.25, 0.5, -0.25, 1.0)
    cvt.rn.f32.u32 %f2, %r0;
    mul.f32 %f2, %f2, 0f3e800000;
    mov.f32 %f3, 0f3f000000;
    mov.f32 %f4, 0fbe800000;
    mov.f32 %f5, 0f3f800000;

    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
        {%f6, %f7, %f8, %f9},
        {%r5, %r6, %r7, %r8},
        {%r9, %r10},
        {%f2, %f3, %f4, %f5};

    mul.wide.u32 %rd1, %r0, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f6;
    st.global.f32 [%rd2 + 4], %f7;
    st.global.f32 [%rd2 + 8], %f8;
    st.global.f32 [%rd2 + 12], %f9;
    ret;
}
""",
    # 2a. Asymmetric MXFP8 m16n8k32 block_scale scale_vec::1X with selector {0, 0} and {1, 0}
    "mma_mxfp8_sel_0_0": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry mma_mxfp8_sel_0_0(
    .param .u64 out_ptr
)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    // A: e4m3 bytes: 0x38=1.0, 0x40=2.0, 0xb8=-1.0, 0x30=0.5
    // Make A depend on lane so every row/k-chunk is asymmetric
    mov.b32 %r1, 0x30b84038;
    mov.b32 %r2, 0x38384038;
    mov.b32 %r3, 0x383038b8;
    mov.b32 %r4, 0x40383038;

    // B: e4m3 bytes: distinct per lane group
    mov.b32 %r5, 0x38403838;
    mov.b32 %r6, 0x3038b838;

    // sfa: unique ue8m0 byte per lane!
    // byte0 = 127 + (lane & 3), byte1 = 126 + (lane & 1), byte2 = 128, byte3 = 125
    and.b32 %r7, %r0, 3;
    add.u32 %r8, %r7, 127;
    and.b32 %r9, %r0, 1;
    add.u32 %r9, %r9, 126;
    shl.b32 %r9, %r9, 8;
    or.b32 %r8, %r8, %r9;
    or.b32 %r8, %r8, 0x7d800000;

    // sfb: unique ue8m0 byte per lane!
    // byte0 = 126 + (lane >> 3), byte1 = 127 + (lane & 1), byte2 = 129, byte3 = 127
    shr.u32 %r10, %r0, 3;
    add.u32 %r10, %r10, 126;
    and.b32 %r11, %r0, 1;
    add.u32 %r11, %r11, 127;
    shl.b32 %r11, %r11, 8;
    or.b32 %r10, %r10, %r11;
    or.b32 %r10, %r10, 0x7f810000;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
        {%f4, %f5, %f6, %f7},
        {%r1, %r2, %r3, %r4},
        {%r5, %r6},
        {%f0, %f1, %f2, %f3},
        %r8, {0, 0},
        %r10, {0, 0};

    mul.wide.u32 %rd1, %r0, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f4;
    st.global.f32 [%rd2 + 4], %f5;
    st.global.f32 [%rd2 + 8], %f6;
    st.global.f32 [%rd2 + 12], %f7;
    ret;
}
""",
    # 2b. MXFP8 with non-zero selector pair {1, 1} and {3, 1} + ue8m0 == 0 (2^-127)
    # (kernel symbol name preserved to match golden silicon_vectors.json)
    "mma_mxfp8_sel_1_2_ue8m0_zero": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry mma_mxfp8_sel_1_2_ue8m0_zero(
    .param .u64 out_ptr
)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    mov.b32 %r1, 0x38383838;
    mov.b32 %r2, 0x40404040;
    mov.b32 %r3, 0x38383838;
    mov.b32 %r4, 0x40404040;
    mov.b32 %r5, 0x38383838;
    mov.b32 %r6, 0x38383838;

    // Put distinct ue8m0 in every byte & lane, including 0x00 (2^-127) on lane 2 byte 1!
    // lane 2 -> row 0 when tid_a=1 (quad lanes {2, 3}); lane 3 -> row 8 when tid_a=1.
    // byte1 = (lane == 2) ? 0 : (126 + (lane & 3))
    and.b32 %r7, %r0, 3;
    add.u32 %r7, %r7, 126;
    .reg .pred %p0;
    setp.eq.u32 %p0, %r0, 2;
    selp.u32 %r7, 0, %r7, %p0;
    shl.b32 %r8, %r7, 8;
    or.b32 %r8, %r8, 0x7f7f007f;

    // sfb byte3 = 127 + (lane >> 2) % 4
    shr.u32 %r9, %r0, 2;
    and.b32 %r9, %r9, 3;
    add.u32 %r9, %r9, 127;
    shl.b32 %r10, %r9, 24;
    or.b32 %r10, %r10, 0x007f7f7f;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
        {%f4, %f5, %f6, %f7},
        {%r1, %r2, %r3, %r4},
        {%r5, %r6},
        {%f0, %f1, %f2, %f3},
        %r8, {1, 1},
        %r10, {3, 1};

    mul.wide.u32 %rd1, %r0, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f4;
    st.global.f32 [%rd2 + 4], %f5;
    st.global.f32 [%rd2 + 8], %f6;
    st.global.f32 [%rd2 + 12], %f7;
    ret;
}
""",
    # 3a. Asymmetric NVFP4 m16n8k64 block_scale scale_vec::4X ue4m3 with {0, 0} and {0, 2}
    "mma_nvfp4_asym_0_0": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry mma_nvfp4_asym_0_0(
    .param .u64 out_ptr
)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    // e2m1 nibbles: 0x2=1.0, 0x3=1.5, 0x4=2.0, 0xa=-1.0, 0x1=0.5, 0x6=4.0
    mov.b32 %r1, 0x2a432122;
    mov.b32 %r2, 0x22223344;
    mov.b32 %r3, 0xa2124232;
    mov.b32 %r4, 0x11223322;
    mov.b32 %r5, 0x22222222;
    mov.b32 %r6, 0x4422a212;

    // Distinct ue4m3 per 16-K block AND per lane:
    // ue4m3: 0x38=1.0, 0x40=2.0, 0x30=0.5, 0x3c=1.5, 0x44=3.0
    // Vary byte0 based on (lane & 1) so row 0..7 vs 8..15 scales are distinct!
    .reg .pred %p0;
    and.b32 %r7, %r0, 1;
    setp.eq.u32 %p0, %r7, 0;
    selp.b32 %r8, 0x443c4038, 0x38303c40, %p0;

    // Vary sfb based on (lane >> 2) & 1 so even vs odd N columns differ!
    shr.u32 %r9, %r0, 2;
    and.b32 %r9, %r9, 1;
    setp.eq.u32 %p0, %r9, 0;
    selp.b32 %r10, 0x38384038, 0x403c3038, %p0;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f4, %f5, %f6, %f7},
        {%r1, %r2, %r3, %r4},
        {%r5, %r6},
        {%f0, %f1, %f2, %f3},
        %r8, {0, 0},
        %r10, {0, 0};

    mul.wide.u32 %rd1, %r0, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f4;
    st.global.f32 [%rd2 + 4], %f5;
    st.global.f32 [%rd2 + 8], %f6;
    st.global.f32 [%rd2 + 12], %f7;
    ret;
}
""",
    # 3b. NVFP4 with selector {0, 1} on sfa and {0, 3} on sfb (tests TidA / TidB exact bit mapping!)
    # (kernel symbol name preserved to match golden silicon_vectors.json)
    "mma_nvfp4_sel_0_2": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry mma_nvfp4_sel_0_2(
    .param .u64 out_ptr
)
{
    .reg .b32 %r<16>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    mov.b32 %r1, 0x22222222;
    mov.b32 %r2, 0x22222222;
    mov.b32 %r3, 0x22222222;
    mov.b32 %r4, 0x22222222;
    mov.b32 %r5, 0x22222222;
    mov.b32 %r6, 0x22222222;

    // Assign different scales to (lane & 3) == 0, 1, 2, 3 so TidA=2 vs TidA=0 and TidB=3 vs TidB=0
    // produce completely distinct outputs!
    // lane&3 == 0: 0x38 (1.0), ==1: 0x3c (1.5), ==2: 0x40 (2.0), ==3: 0x44 (3.0)
    and.b32 %r7, %r0, 3;
    setp.eq.u32 %p0, %r7, 0;
    selp.b32 %r8, 0x38383838, 0x3c3c3c3c, %p0;
    setp.eq.u32 %p0, %r7, 2;
    selp.b32 %r8, 0x40404040, %r8, %p0;
    setp.eq.u32 %p0, %r7, 3;
    selp.b32 %r8, 0x44444444, %r8, %p0;

    // sfb: lane&3 == 3 gets 0x40 (2.0), all others get 0x30 (0.5)
    setp.eq.u32 %p1, %r7, 3;
    selp.b32 %r10, 0x40404040, 0x30303030, %p1;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f4, %f5, %f6, %f7},
        {%r1, %r2, %r3, %r4},
        {%r5, %r6},
        {%f0, %f1, %f2, %f3},
        %r8, {0, 1},
        %r10, {0, 3};

    mul.wide.u32 %rd1, %r0, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f4;
    st.global.f32 [%rd2 + 4], %f5;
    st.global.f32 [%rd2 + 8], %f6;
    st.global.f32 [%rd2 + 12], %f7;
    ret;
}
""",
    # 4. ldmatrix.x4 and ldmatrix.x4.trans with unique u16 entries
    "ldmatrix_x4_both": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry ldmatrix_x4_both(
    .param .u64 out_ptr
)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;
    .shared .align 128 .b16 tile[256];

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    // Each of 32 lanes writes 8 u16 values (row = lane, col = 0..7): val = (lane << 4) | col
    mul.lo.u32 %r1, %r0, 16;
    mov.u32 %r2, tile;
    add.u32 %r3, %r2, %r1;
    shl.b32 %r4, %r0, 4;

    // Pack 2 u16 per u32 store (4 stores = 16 bytes)
    add.u32 %r5, %r4, 1;
    shl.b32 %r5, %r5, 16;
    or.b32 %r5, %r5, %r4;
    st.shared.u32 [%r3], %r5;

    add.u32 %r6, %r4, 2;
    add.u32 %r7, %r4, 3;
    shl.b32 %r7, %r7, 16;
    or.b32 %r6, %r6, %r7;
    st.shared.u32 [%r3 + 4], %r6;

    add.u32 %r6, %r4, 4;
    add.u32 %r7, %r4, 5;
    shl.b32 %r7, %r7, 16;
    or.b32 %r6, %r6, %r7;
    st.shared.u32 [%r3 + 8], %r6;

    add.u32 %r6, %r4, 6;
    add.u32 %r7, %r4, 7;
    shl.b32 %r7, %r7, 16;
    or.b32 %r6, %r6, %r7;
    st.shared.u32 [%r3 + 12], %r6;

    bar.sync 0;

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r8, %r9, %r10, %r11}, [%r3];
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r12, %r13, %r14, %r15}, [%r3];

    mul.wide.u32 %rd1, %r0, 32;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r8;
    st.global.u32 [%rd2 + 4], %r9;
    st.global.u32 [%rd2 + 8], %r10;
    st.global.u32 [%rd2 + 12], %r11;
    st.global.u32 [%rd2 + 16], %r12;
    st.global.u32 [%rd2 + 20], %r13;
    st.global.u32 [%rd2 + 24], %r14;
    st.global.u32 [%rd2 + 28], %r15;
    ret;
}
""",
    # 5. Sub-warp shfl.sync.bfly (width=8) + cp.async partial/zero fill
    "shfl_subwarp_and_cp_async": r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry shfl_subwarp_and_cp_async(
    .param .u64 out_ptr
)
{
    .reg .b32 %r<10>;
    .reg .b64 %rd<4>;
    .shared .align 16 .b8 buf[512];

    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;

    // Sub-warp width=8 bfly reduction: clamp_segmask = ((32 - 8) << 8) | 31 = 0x181f = 6175
    add.u32 %r1, %r0, 1;
    shfl.sync.bfly.b32 %r2, %r1, 4, 6175, 0xffffffff;
    add.u32 %r1, %r1, %r2;
    shfl.sync.bfly.b32 %r2, %r1, 2, 6175, 0xffffffff;
    add.u32 %r1, %r1, %r2;
    shfl.sync.bfly.b32 %r2, %r1, 1, 6175, 0xffffffff;
    add.u32 %r1, %r1, %r2;

    // Also test cp.async src_size=0 zero-fill over sentinel 0xdeadbeef
    mov.u32 %r3, buf;
    mul.lo.u32 %r4, %r0, 16;
    add.u32 %r5, %r3, %r4;
    mov.u32 %r6, 0xdeadbeef;
    st.shared.u32 [%r5], %r6;
    bar.sync 0;
    cp.async.ca.shared.global [%r5], [%rd0], 16, 0;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.u32 %r7, [%r5];

    mul.wide.u32 %rd1, %r0, 8;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r1;
    st.global.u32 [%rd2 + 4], %r7;
    ret;
}
""",
}

# ---------------------------------------------------------------------------
# 16 New standalone 1-CTA 32-lane sm_120a HPEC diagnostic micro-kernels
# ---------------------------------------------------------------------------


def _build_hpec_standalone_kernels() -> dict[str, str]:
    out: dict[str, str] = {}

    # Helper constructors for blank tiles
    def zeros(r: int, c: int) -> list[list[int]]:
        return [[0] * c for _ in range(r)]

    # 1. mma_bf16_hpec_neab_rz
    def mk_bf16_hpec_neab_rz() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = bf16_pow2(0)
        mone = bf16_pow2(0, neg=True)
        for k in range(16):
            B[0][k] = one
            B[1][k] = mone
            B[2][k] = bf16_exact(1.5) if k == 0 else one
            B[3][k] = bf16_pow2(1) if k == 0 else one
            B[4][k] = bf16_pow2(2) if k == 0 else one
            B[5][k] = one if k < 8 else mone
            B[6][k] = bf16_pow2(-1)
            B[7][k] = bf16_pow2(1)
        # r=0: neab s=25 equal terms: 1.0 + 4 * 2^-25
        A[0][0] = one
        for k in range(1, 5):
            A[0][k] = bf16_pow2(-25)
        # r=1: neab s=26 equal terms: 1.0 + 8 * 2^-26
        A[1][0] = one
        for k in range(1, 9):
            A[1][k] = bf16_pow2(-26)
        # r=2: neab s=27 with C=1.0 + 16 * 2^-27
        for k in range(16):
            A[2][k] = bf16_pow2(-27)
        C[2][0] = f32_pow2_u32(0)
        C[2][1] = f32_pow2_u32(0, neg=True)
        # r=3..6: geometric ladders s=25..28
        for idx, s in enumerate((25, 26, 27, 28)):
            r = 3 + idx
            A[r][0] = one
            pos = 1
            for j in range(24, s):
                A[r][pos] = bf16_pow2(-j)
                pos += 1
            A[r][pos] = bf16_pow2(-s)
            A[r][pos + 1] = bf16_pow2(-s)
        # r=7,8: denorm_prd 1.5*1.5=2.25 (on n=2) vs 2.0*1.0 (on n=3 with A[r][0]=1.0)
        A[7][0] = bf16_exact(1.5)
        A[7][1], A[7][2], A[7][3], A[7][4] = bf16_pow2(-23), bf16_pow2(-24), bf16_pow2(-25), bf16_pow2(-25)
        A[8][0] = bf16_exact(1.5)
        A[8][1], A[8][2], A[8][3], A[8][4], A[8][5] = (
            bf16_pow2(-23), bf16_pow2(-24), bf16_pow2(-25), bf16_pow2(-26), bf16_pow2(-26),
        )
        # r=9: RZ vs RNE +-(2.0 + 1.5*2^-23)
        A[9][0], A[9][1], A[9][2] = bf16_pow2(1), bf16_pow2(-23), bf16_pow2(-24)
        # r=10: 0.5 ULP tie on even LSB +-(1.0 + 2^-24)
        A[10][0], A[10][1] = one, bf16_pow2(-24)
        # r=11: 0.5 ULP tie on odd LSB +-(1.0 + 2^-23 + 2^-24)
        A[11][0], A[11][1], A[11][2] = one, bf16_pow2(-23), bf16_pow2(-24)
        # r=12: 0.75 ULP on +-1.0: 1.0 + 2^-24 + 2^-25
        A[12][0], A[12][1], A[12][2] = one, bf16_pow2(-24), bf16_pow2(-25)
        # r=13: C cancellation mask (+2^16 - 2^16 + C_small)
        A[13][0], A[13][1] = bf16_pow2(16), bf16_pow2(16, neg=True)
        C[13][0] = f32_pow2_u32(-16)
        C[13][1] = f32_pow2_u32(-20)
        C[13][2] = f32_pow2_u32(0)
        C[13][3] = f32_pow2_u32(-16, neg=True)
        # r=14: subnormal bf16 input 0x0040 (2^-127)
        A[14][0] = 0x0040
        # r=15: smallest subnormal bf16 input 0x0001 (2^-133) + 0x0040
        A[15][0] = 0x0001
        A[15][1] = 0x0040
        C[15][0] = 0x00400000
        return build_standalone_mma_ptx(
            "mma_bf16_hpec_neab_rz",
            "bf16",
            pack_mma_tile_lanes("bf16", A, B, C),
            "BF16 HPEC neab boundary, denorm_prd, RZ/RNE ties, C-cancel, subnormal bf16",
        )

    # 2. mma_bf16_hpec_k_group_c_order
    def mk_bf16_hpec_k_group_c_order() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = bf16_pow2(0)
        for k in range(16):
            B[0][k] = one
            B[1][k] = bf16_pow2(0, neg=True)
            B[2][k] = bf16_pow2(1)
            B[3][k] = bf16_pow2(-1)
            for n in range(4, 8):
                B[n][k] = one
        big = bf16_pow2(16)
        mbig = bf16_pow2(16, neg=True)
        eps = bf16_pow2(-16)
        # Rows 0..5: K-group cancellation across boundaries g=2, 4, 8
        A[0][0], A[0][1], A[0][2] = big, mbig, eps
        A[1][0], A[1][2], A[1][1] = big, mbig, eps
        A[2][0], A[2][1], A[2][4] = big, mbig, eps
        A[3][0], A[3][4], A[3][1] = big, mbig, eps
        A[4][0], A[4][1], A[4][8] = big, mbig, eps
        A[5][0], A[5][8], A[5][1] = big, mbig, eps
        # Rows 6..8: Two-step rounding boundary test across g=2, 4, 8
        A[6][0], A[6][1], A[6][2] = one, bf16_pow2(-24), bf16_pow2(-24)
        A[7][0], A[7][1], A[7][4] = one, bf16_pow2(-24), bf16_pow2(-24)
        A[8][0], A[8][1], A[8][8] = one, bf16_pow2(-24), bf16_pow2(-24)
        # Rows 9..11: C placement (first-half cancel, second-half cancel, C-cancels-p0)
        A[9][0], A[9][1] = big, mbig
        C[9][0] = f32_pow2_u32(-20)
        A[10][8], A[10][9] = big, mbig
        C[10][0] = f32_pow2_u32(-20)
        A[11][0], A[11][1] = big, eps
        C[11][0] = f32_pow2_u32(16, neg=True)
        # Rows 12..15: Late-C RNE vs RZ discriminators
        # r=12: dot = 2.0 + 2^-23, C = 2^-23
        A[12][0], A[12][1] = bf16_pow2(1), bf16_pow2(-23)
        C[12][0] = f32_pow2_u32(-23)
        # r=13: dot = 2.0 + 2^-22 (odd LSB), C = 2^-23
        A[13][0], A[13][1] = bf16_pow2(1), bf16_pow2(-22)
        C[13][0] = f32_pow2_u32(-23)
        # r=14: dot = 2.0, C = 1.5*2^-23 (0.75 ULP)
        A[14][0] = bf16_pow2(1)
        C[14][0] = f32_to_u32(1.5 * (2.0**-23))
        C[14][1] = f32_to_u32(-1.5 * (2.0**-23))
        # r=15: fused C extra bits: dot = 1.0 + 2^-24, C = 2^-24
        A[15][0], A[15][1] = one, bf16_pow2(-24)
        C[15][0] = f32_pow2_u32(-24)
        return build_standalone_mma_ptx(
            "mma_bf16_hpec_k_group_c_order",
            "bf16",
            pack_mma_tile_lanes("bf16", A, B, C),
            "BF16 HPEC K-grouping equivalence and C placement / late-C rounding",
        )

    # 3. mma_bf16_hpec_sticky_align
    def mk_bf16_hpec_sticky_align() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = bf16_pow2(0)
        for k in range(16):
            B[0][k] = one
            B[1][k] = bf16_pow2(0, neg=True)
            B[2][k] = 0 if k == 1 else one  # drops k=1 so (1.0 - 2^-s)
            for n in range(3, 8):
                B[n][k] = one
        # r=0..6: (1.0 + 2^-23) - 2^-s on n=0; (1.0 - 2^-s) on n=2 for s=24..30
        for idx, s in enumerate(range(24, 31)):
            A[idx][0] = one
            A[idx][1] = bf16_pow2(-23)
            A[idx][2] = bf16_pow2(-s, neg=True)
        # r=7..13: 1.0 + 2^-24 + 2^-s (RNE tie-break sticky) for s=25..31
        for idx, s in enumerate(range(25, 32)):
            r = 7 + idx
            A[r][0] = one
            A[r][1] = bf16_pow2(-24)
            A[r][2] = bf16_pow2(-s)
        # r=14: subnormal C preservation
        C[14][0] = 0x00400000  # 2^-127
        C[14][1] = 0x00000001  # 2^-149
        C[14][2] = 0x80400000  # -2^-127
        C[14][3] = 0x007FFFFF  # max f32 subnormal
        # r=15: 1.0 + 15 * 2^-28 alignment truncation vs rounding check
        A[15][0] = one
        for k in range(1, 16):
            A[15][k] = bf16_pow2(-28)
        return build_standalone_mma_ptx(
            "mma_bf16_hpec_sticky_align",
            "bf16",
            pack_mma_tile_lanes("bf16", A, B, C),
            "BF16 HPEC alignment sticky bit vs truncation and subnormal C",
        )

    # 4. mma_bf16_min_exp_and_specials
    def mk_bf16_min_exp_and_specials() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = bf16_pow2(0)
        mone = bf16_pow2(0, neg=True)
        # n=0: dedicated normal BF16 powers for 2^-148 - 2^-m (m=149..153)
        B[0][0] = bf16_pow2(-74)
        B[0][1] = bf16_pow2(-75)
        B[0][2] = bf16_pow2(-75)
        B[0][3] = bf16_pow2(-76)
        B[0][4] = bf16_pow2(-76)
        B[0][5] = bf16_pow2(-77)
        B[0][6] = bf16_pow2(-75)
        B[0][7] = bf16_pow2(-63)
        for k in range(8, 16):
            B[0][k] = one
        for k in range(16):
            B[1][k] = one
            B[2][k] = mone
            B[5][k] = 0x8000  # -0.0
            B[6][k] = bf16_pow2(10)
        B[3][0] = 0x7F80  # +Inf
        B[3][1] = one
        B[4][0] = 0xFF80  # -Inf
        B[4][1] = 0x7F80  # +Inf
        B[7][0] = 0x7FC1  # qNaN
        B[7][1] = one

        # r=0..4 (col 0): 2^-148 - 2^-m for m=149..153
        A[0][0], A[0][1] = bf16_pow2(-74), bf16_pow2(-74, neg=True)
        A[1][0], A[1][2] = bf16_pow2(-74), bf16_pow2(-75, neg=True)
        A[2][0], A[2][3] = bf16_pow2(-74), bf16_pow2(-75, neg=True)
        A[3][0], A[3][4] = bf16_pow2(-74), bf16_pow2(-76, neg=True)
        A[4][0], A[4][5] = bf16_pow2(-74), bf16_pow2(-76, neg=True)
        # r=5 (col 0): 2^-149 + 2^-150 + 2^-150
        A[5][1], A[5][2], A[5][6] = bf16_pow2(-74), bf16_pow2(-75), bf16_pow2(-75)
        # r=6 (col 0): 2^-126 - 2^-150
        A[6][7], A[6][2] = bf16_pow2(-63), bf16_pow2(-75, neg=True)
        # r=7: signed zero (+0)*(+1)+(+0) and (+0)+(-0)
        C[7][1] = 0x80000000  # -0.0
        # r=8: all (-0.0)*(+1.0) + (-0.0) on col 1, + (+0.0) on col 2
        for k in range(16):
            A[8][k] = 0x8000
        C[8][1] = 0x80000000
        # r=9: 1.0 - 1.0 + (-0.0)
        A[9][0], A[9][1] = one, mone
        C[9][1] = 0x80000000
        # r=10: 0 * +Inf (col 3) -> canonical NaN
        A[10][0] = 0x0000
        # r=11: +Inf + (-Inf) inside dot (col 4) -> canonical NaN
        A[11][0], A[11][1] = one, one
        # r=12: +Inf * 1.0 + C(-Inf) (col 3) -> canonical NaN
        A[12][0] = one
        C[12][3] = 0xFF800000
        # r=13: qNaN in A and C
        A[13][0] = 0x7FC1
        C[13][1] = 0x7FC01234
        # r=14: FP32 overflow -> +Inf (col 6)
        A[14][0] = bf16_pow2(127)
        # r=15: FP32 overflow cancellation +(2^137) - (2^137) (col 6)
        A[15][0], A[15][1] = bf16_pow2(127), bf16_pow2(127, neg=True)
        return build_standalone_mma_ptx(
            "mma_bf16_min_exp_and_specials",
            "bf16",
            pack_mma_tile_lanes("bf16", A, B, C),
            "BF16 min_exp_limit subnormal floor, signed zero, 0*Inf, Inf-Inf canonical NaN",
        )

    # 5. mma_f16_hpec_neab_rz
    def mk_f16_hpec_neab_rz() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = f16_pow2(0)
        mone = f16_pow2(0, neg=True)
        # For normal F16 tiny products 2^-24..2^-28: put 2^-14 in B[0][1..15], 1.0 in B[0][0]!
        B[0][0] = one
        B[1][0] = mone
        B[2][0] = f16_exact(1.5)
        B[3][0] = f16_pow2(1)
        for k in range(1, 16):
            B[0][k] = f16_pow2(-14)
            B[1][k] = f16_pow2(-14, neg=True)
            B[2][k] = f16_pow2(-14)
            B[3][k] = f16_pow2(-14)
        for k in range(16):
            B[4][k] = one
            B[5][k] = mone
            B[6][k] = f16_pow2(10)  # 2^10 for f16 subnormal 0x0001 * 2^10 = 2^-14!
            B[7][k] = f16_pow2(8)   # 2^8 for scaled 2^16 anchor
        # r=0: 1.0 + 4 * 2^-25 (using A=2^-11 * B=2^-14 = 2^-25)
        A[0][0] = one
        for k in range(1, 5):
            A[0][k] = f16_pow2(-11)
        # r=1: 1.0 + 8 * 2^-26 (A=2^-12 * B=2^-14)
        A[1][0] = one
        for k in range(1, 9):
            A[1][k] = f16_pow2(-12)
        # r=2: 1.0 (in C) + 16 * 2^-27 (A=2^-13 * B=2^-14 for k=1..15 plus k=0 uses B=1 -> 2^-24? No, use k=1..15)
        for k in range(1, 16):
            A[2][k] = f16_pow2(-13)
        C[2][0] = f32_pow2_u32(0)
        # r=3..6: geometric ladders s=25..28 (A[r][pos] = 2^{14-j}, multiplied by B[0][pos]=2^-14 -> 2^-j!)
        for idx, s in enumerate((25, 26, 27, 28)):
            r = 3 + idx
            A[r][0] = one
            pos = 1
            for j in range(24, s):
                A[r][pos] = f16_pow2(14 - j)
                pos += 1
            A[r][pos] = f16_pow2(14 - s)
            A[r][pos + 1] = f16_pow2(14 - s)
        # r=7,8: denorm_prd 1.5*1.5 = 2.25 (on n=2) vs 2.0*1.0 (on n=3 with A=1.0)
        A[7][0] = f16_exact(1.5)
        A[7][1], A[7][2], A[7][3], A[7][4] = f16_pow2(-9), f16_pow2(-10), f16_pow2(-11), f16_pow2(-11)
        A[8][0] = f16_exact(1.5)
        A[8][1], A[8][2], A[8][3], A[8][4], A[8][5] = (
            f16_pow2(-9), f16_pow2(-10), f16_pow2(-11), f16_pow2(-12), f16_pow2(-12),
        )
        # r=9: RZ vs RNE +-(2.0 + 1.5*2^-23) (n=0 positive, n=1 negative)
        A[9][0], A[9][1], A[9][2] = f16_pow2(1), f16_pow2(-9), f16_pow2(-10)
        # r=10: 0.5 ULP tie even +-(1.0 + 2^-24)
        A[10][0], A[10][1] = one, f16_pow2(-10)
        # r=11: 0.5 ULP tie odd +-(1.0 + 2^-23 + 2^-24)
        A[11][0], A[11][1], A[11][2] = one, f16_pow2(-9), f16_pow2(-10)
        # r=12: 0.75 ULP on +-1.0
        A[12][0], A[12][1], A[12][2] = one, f16_pow2(-10), f16_pow2(-11)
        # r=13: C cancellation mask (+2^16 - 2^16 + C_small on n=7 where B[7]=2^8!)
        A[13][0], A[13][1] = f16_pow2(8), f16_pow2(8, neg=True)
        C[13][7] = f32_pow2_u32(-16)
        C[13][4] = f32_pow2_u32(-16)
        # r=14: f16 subnormal 0x0001 (2^-24) * 2^10 (on n=6 -> 2^-14) and * 1.0 (on n=4 -> 2^-24)
        A[14][0] = 0x0001
        # r=15: f16 subnormal 0x03ff (max f16 subnormal) * 2^10
        A[15][0] = 0x03FF
        return build_standalone_mma_ptx(
            "mma_f16_hpec_neab_rz",
            "f16",
            pack_mma_tile_lanes("f16", A, B, C),
            "F16 (f32 accum) HPEC neab, denorm_prd, RZ/RNE ties, C-cancel, f16 subnormal 0x0001*2^10",
        )

    # 6. mma_f16_hpec_k_group_c_order
    def mk_f16_hpec_k_group_c_order() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = f16_pow2(0)
        # B[0]: k=0,1,2,4,8,9 -> 2^8 so 2^8*2^8 = 2^16, others 2^-8 so 2^-8*2^-8 = 2^-16?
        # Simpler: B[0] = all 2^4 (16.0); then +2^16 = 2^12 * 2^4, 2^-16 = 2^-12 * 2^-4?
        # Even cleaner: B[0] = all 1.0 (A in [2^-14, 2^15], ratio 2^29!),
        # and B[1] = [1.0, 2^-14, 2^-14, 2^-14, 2^-14, ..., 2^-14] for exact 2^-24 two-step rounding!
        for k in range(16):
            B[0][k] = one
            B[1][k] = one if k == 0 else f16_pow2(-14)
            B[2][k] = f16_pow2(0, neg=True) if k == 0 else f16_pow2(-14, neg=True)
            B[3][k] = f16_pow2(2)
            for n in range(4, 8):
                B[n][k] = one
        big = f16_pow2(15)
        mbig = f16_pow2(15, neg=True)
        eps = f16_pow2(-14)  # ratio 2^-29, strictly below FP32+neab!
        A[0][0], A[0][1], A[0][2] = big, mbig, eps
        A[1][0], A[1][2], A[1][1] = big, mbig, eps
        A[2][0], A[2][1], A[2][4] = big, mbig, eps
        A[3][0], A[3][4], A[3][1] = big, mbig, eps
        A[4][0], A[4][1], A[4][8] = big, mbig, eps
        A[5][0], A[5][8], A[5][1] = big, mbig, eps
        # Two-step rounding across g=2,4,8 on col n=1 (B[1][0]=1, B[1][k>0]=2^-14, A=2^-10 -> 2^-24!)
        A[6][0], A[6][1], A[6][2] = one, f16_pow2(-10), f16_pow2(-10)
        A[7][0], A[7][1], A[7][4] = one, f16_pow2(-10), f16_pow2(-10)
        A[8][0], A[8][1], A[8][8] = one, f16_pow2(-10), f16_pow2(-10)
        # C placement
        A[9][0], A[9][1] = big, mbig
        C[9][0] = f32_pow2_u32(-16)
        A[10][8], A[10][9] = big, mbig
        C[10][0] = f32_pow2_u32(-16)
        A[11][0], A[11][1] = big, eps
        C[11][0] = f32_pow2_u32(15, neg=True)
        # Late-C RNE vs RZ (on col n=1 where B[1][0]=1, B[1][1]=2^-14)
        A[12][0], A[12][1] = f16_pow2(1), f16_pow2(-9)  # 2.0 + 2^-23
        C[12][1] = f32_pow2_u32(-23)
        A[13][0], A[13][1] = f16_pow2(1), f16_pow2(-8)  # 2.0 + 2^-22
        C[13][1] = f32_pow2_u32(-23)
        A[14][0] = f16_pow2(1)
        C[14][1] = f32_to_u32(1.5 * (2.0**-23))
        C[14][2] = f32_to_u32(-1.5 * (2.0**-23))
        A[15][0], A[15][1] = one, f16_pow2(-10)  # 1.0 + 2^-24
        C[15][1] = f32_pow2_u32(-24)
        return build_standalone_mma_ptx(
            "mma_f16_hpec_k_group_c_order",
            "f16",
            pack_mma_tile_lanes("f16", A, B, C),
            "F16 (f32 accum) HPEC K-grouping and C placement / late-C rounding",
        )

    # 7. mma_f16_hpec_sticky_and_min_exp
    def mk_f16_hpec_sticky_and_min_exp() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = f16_pow2(0)
        mone = f16_pow2(0, neg=True)
        B[0][0] = one
        B[1][0] = one
        for k in range(1, 16):
            B[0][k] = f16_pow2(-14)
            B[1][k] = 0 if k == 1 else f16_pow2(-14)
        for k in range(16):
            B[2][k] = one
            B[3][k] = mone
            B[6][k] = 0x8000  # -0.0
            B[7][k] = f16_pow2(14)
        B[4][0] = 0x7C00  # +Inf
        B[4][1] = one
        B[5][0] = 0xFC00  # -Inf
        B[5][1] = 0x7C00  # +Inf
        # r=0..4: (1.0 + 2^-23) - 2^-s (n=0) and (1.0 - 2^-s) (n=1) for s=24..28
        for idx, s in enumerate(range(24, 29)):
            A[idx][0] = one
            A[idx][1] = f16_pow2(-9)  # 2^-23
            A[idx][2] = f16_pow2(14 - s, neg=True)
        # r=5..8: 1.0 + 2^-24 + 2^-s for s=25..28
        for idx, s in enumerate(range(25, 29)):
            r = 5 + idx
            A[r][0] = one
            A[r][1] = f16_pow2(-10)  # 2^-24
            A[r][2] = f16_pow2(14 - s)
        # r=9: subnormal C preservation
        C[9][2] = 0x00400000
        C[9][3] = 0x00000001
        # r=10..12: signed zero
        C[10][2] = 0x80000000
        for k in range(16):
            A[11][k] = 0x8000
        C[11][2] = 0x80000000
        A[12][0], A[12][1] = one, mone
        C[12][2] = 0x80000000
        # r=13..15: 0*Inf, Inf-Inf, qNaN
        A[13][0] = 0x0000
        A[14][0], A[14][1] = one, one
        A[15][0] = 0x7E01
        C[15][2] = 0x7FC01234
        return build_standalone_mma_ptx(
            "mma_f16_hpec_sticky_and_min_exp",
            "f16",
            pack_mma_tile_lanes("f16", A, B, C),
            "F16 (f32 accum) alignment sticky, subnormal C, signed zero, and Inf/NaN specials",
        )

    # 8. mma_f16_out_f16_rne (Explicitly Required: .f16.f16.f16.f16)
    def mk_f16_out_f16_rne() -> str:
        A = zeros(16, 16)
        B = zeros(8, 16)
        C = zeros(16, 8)
        one = f16_pow2(0)
        mone = f16_pow2(0, neg=True)
        for k in range(16):
            B[0][k] = one
            B[1][k] = mone
            B[2][k] = f16_pow2(-12)  # for 2^-23 - 2^-m subnormal probes!
            B[3][k] = f16_pow2(-14)  # for 2^-24..2^-28 probes!
            B[4][k] = f16_pow2(10)   # for subnormal input 0x0001 * 2^10 = 2^-14
            B[5][k] = one
            B[6][k] = 0x7C00 if k == 0 else one  # +Inf
            B[7][k] = 0xFC00 if k == 0 else (0x7C00 if k == 1 else 0)
        # r=0: RNE tie even: +-(1.0 + 2^-11) -> 0x3c00 / 0xbc00
        A[0][0], A[0][1] = one, f16_pow2(-11)
        # r=1: RNE tie odd: +-(1.0 + 2^-10 + 2^-11) -> 0x3c02 (RNE) vs 0x3c01 (RZ)
        A[1][0], A[1][1], A[1][2] = one, f16_pow2(-10), f16_pow2(-11)
        # r=2: 0.75 ULP: +-(1.0 + 2^-11 + 2^-12) -> 0x3c01 (RNE) vs 0x3c00 (RZ)
        A[2][0], A[2][1], A[2][2] = one, f16_pow2(-11), f16_pow2(-12)
        # r=3: neab F16-out: 1.0 + 4 * 2^-12
        A[3][0] = one
        for k in range(1, 5):
            A[3][k] = f16_pow2(-12)
        # r=4: neab F16-out: 1.0 + 8 * 2^-13
        A[4][0] = one
        for k in range(1, 9):
            A[4][k] = f16_pow2(-13)
        # r=5: neab F16-out: C=1.0 + 16 * 2^-14
        for k in range(16):
            A[5][k] = f16_pow2(-14)
        C[5][0] = one
        # r=6..9 (on n=2 where B=2^-12): min_exp_limit 2^-23 - 2^-m for m=24,25,26,27
        # Wait: on n=3 (B=2^-14), A=2^-9 gives 2^-23, A=-2^-10..-2^-14 gives -2^-24..-2^-28 (all normal f16!)
        A[6][0], A[6][1] = f16_pow2(-9), f16_pow2(-10, neg=True)  # 2^-23 - 2^-24
        A[7][0], A[7][1] = f16_pow2(-9), f16_pow2(-11, neg=True)  # 2^-23 - 2^-25
        A[8][0], A[8][1] = f16_pow2(-9), f16_pow2(-12, neg=True)  # 2^-23 - 2^-26
        A[9][0], A[9][1] = f16_pow2(-9), f16_pow2(-13, neg=True)  # 2^-23 - 2^-27
        A[10][0], A[10][1] = f16_pow2(-9), f16_pow2(-14, neg=True)  # 2^-23 - 2^-28
        # r=11 (on n=3, B=2^-14): subnormal RNE ties: 2^-24 + 2^-25 (odd 0x0001 + 0.5 ULP -> 0x0002)
        A[11][0], A[11][1] = f16_pow2(-10), f16_pow2(-11)
        # r=12 (on n=3, B=2^-14): subnormal RNE tie even: 0 + 2^-25 -> 0x0000
        A[12][0] = f16_pow2(-11)
        # r=13: f16 subnormal input 0x0001 (* 2^10 on n=4 -> 2^-14 = 0x0400)
        A[13][0] = 0x0001
        # r=14: f16 overflow (32768 + 32768 -> +Inf 0x7c00) + signed zero on n=5
        A[14][0], A[14][1] = f16_pow2(15), f16_pow2(15)
        C[14][5] = 0x8000
        # r=15: 0*Inf (n=6 with A[15][0]=0), Inf-Inf (n=7 with A[15][0]=1, A[15][1]=1 -> on r=14? put on r=15!)
        A[15][0], A[15][1] = one, one  # n=7 gives -Inf + Inf = NaN; n=6 gives Inf + 1 = Inf
        C[15][0] = 0x8000  # 1+1 + (-0)
        return build_standalone_mma_ptx(
            "mma_f16_out_f16_rne",
            "f16_out_f16",
            pack_mma_tile_lanes("f16_out_f16", A, B, C),
            "F16-output MMA (f16.f16.f16.f16) RNE ties, neab, and min_exp_limit subnormals",
        )

    # 9. mma_mxfp8_hpec_neab_rz
    def mk_mxfp8_hpec_neab_rz() -> str:
        A = zeros(16, 32)
        B = zeros(8, 32)
        C = zeros(16, 8)
        # Put B[0][0] = 2^8 (256), B[0][1..31] = 2^-9 (0x01) so A[r][0]=2^8 -> 2^16,
        # and A[r][k>0] = 2^e -> 2^{e-9} spanning 2^-18..2^-1 (relative shifts s=17..34)!
        # With sfa = 127-16 = 111, sfb = 127 -> scaled anchor is 1.0!
        B[0][0] = e4m3_pow2(8)
        B[1][0] = e4m3_pow2(8, neg=True)
        B[2][0] = e4m3_1p5_pow2(8)  # 1.5*2^8 -> with A=1.5*2^8 gives 2.25*2^16 (denorm_prd!)
        B[3][0] = e4m3_pow2(8)
        for k in range(1, 32):
            B[0][k] = e4m3_pow2(-9)
            B[1][k] = e4m3_pow2(-9, neg=True)
            B[2][k] = e4m3_pow2(-9)
            B[3][k] = e4m3_pow2(-9)
        for k in range(32):
            B[4][k] = e4m3_pow2(0)
            B[5][k] = e4m3_pow2(0, neg=True)
            B[6][k] = e4m3_pow2(-9)
            B[7][k] = e4m3_pow2(8)
        row_sfa = [111] * 16
        col_sfb = [127] * 8
        # r=0: 1.0 + 4 * 2^-25 (unscaled 2^16 + 4 * 2^-9 -> A=2^0 * B=2^-9 = 2^-9)
        A[0][0] = e4m3_pow2(8)
        for k in range(1, 5):
            A[0][k] = e4m3_pow2(0)
        # r=1: 1.0 + 8 * 2^-26 (unscaled 2^16 + 8 * 2^-10 -> A=2^-1 * B=2^-9)
        A[1][0] = e4m3_pow2(8)
        for k in range(1, 9):
            A[1][k] = e4m3_pow2(-1)
        # r=2: 1.0 + 16 * 2^-27 (unscaled 2^16 + 16 * 2^-11 -> A=2^-2 * B=2^-9)
        A[2][0] = e4m3_pow2(8)
        for k in range(1, 17):
            A[2][k] = e4m3_pow2(-2)
        # r=3..8: geometric ladders s=25..30 (term 2^{16-j} = A(2^{25-j}) * B(2^-9))
        for idx, s in enumerate(range(25, 31)):
            r = 3 + idx
            A[r][0] = e4m3_pow2(8)
            pos = 1
            for j in range(24, s):
                A[r][pos] = e4m3_pow2(25 - j)
                pos += 1
            A[r][pos] = e4m3_pow2(25 - s)
            A[r][pos + 1] = e4m3_pow2(25 - s)
        # r=9,10: denorm_prd 1.5*1.5 = 2.25 (on n=2) ladders s=25,26
        A[9][0] = e4m3_1p5_pow2(8)
        A[9][1], A[9][2], A[9][3], A[9][4] = e4m3_pow2(2), e4m3_pow2(1), e4m3_pow2(0), e4m3_pow2(0)
        A[10][0] = e4m3_1p5_pow2(8)
        A[10][1], A[10][2], A[10][3], A[10][4], A[10][5] = (
            e4m3_pow2(2), e4m3_pow2(1), e4m3_pow2(0), e4m3_pow2(-1), e4m3_pow2(-1),
        )
        # r=11: RZ vs RNE +-(2.0 + 1.5*2^-23) -> unscaled 2^17 + 2^-7 + 2^-8 -> with row_sfa=112? No:
        # keep row_sfa=111 so anchor 1.0 -> put A[11][0]=2^8 (1.0) and use row_sfa[11]=112 (2.0)!
        row_sfa[11] = 112
        A[11][0], A[11][1], A[11][2] = e4m3_pow2(8), e4m3_pow2(1), e4m3_pow2(0)  # 2.0 + 2^-23 + 2^-24
        # r=12: 0.5 ULP tie even +-(1.0 + 2^-24)
        A[12][0], A[12][1] = e4m3_pow2(8), e4m3_pow2(1)
        # r=13: 0.5 ULP tie odd +-(1.0 + 2^-23 + 2^-24)
        A[13][0], A[13][1], A[13][2] = e4m3_pow2(8), e4m3_pow2(2), e4m3_pow2(1)
        # r=14: 0.75 ULP +-(1.0 + 2^-24 + 2^-25)
        A[14][0], A[14][1], A[14][2] = e4m3_pow2(8), e4m3_pow2(1), e4m3_pow2(0)
        # r=15: subnormal e4m3 0x01 * 0x01
        row_sfa[15] = 127
        A[15][0] = 0x01
        sfa, sfb = make_mxfp8_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_mxfp8_hpec_neab_rz",
            "mxfp8",
            pack_mma_tile_lanes("mxfp8", A, B, C, sfa, sfb),
            "MXFP8 HPEC neab sweep s=25..30, denorm_prd, and RZ/RNE rounding discriminators",
        )

    # 10. mma_mxfp8_hpec_cancel_c_mode (Explicitly Required)
    def mk_mxfp8_hpec_cancel_c_mode() -> str:
        A = zeros(16, 32)
        B = zeros(8, 32)
        C = zeros(16, 8)
        # B[0]: all 2^8 (except k where small term lives? Use B[0]=all 2^0=1.0 -> A has 2^8 to 2^-9, ratio 2^17;
        # wait: for ratio 2^34, set B[0][k] alternating: even k = 2^8, odd k = 2^8 on cancel slots,
        # and k=2,4,8,16 -> 2^-9? Even simpler: B[0] = [2^8, 2^8, 2^-9, 2^8, 2^-9, 2^8, 2^8, 2^8, ...]!)
        # Actually set B[0] = all 2^8 for k in {0,1,3,5,7,9,16,17} and 2^-9 for {2,4,6,8,18} -> ratio 2^34!
        # And B[1] = [2^8, 2^-9, 2^-9, ...] for exact late-C tests with row_sfa = 112 (2.0)!
        small_ks = {2, 4, 6, 10, 18}
        for k in range(32):
            B[0][k] = e4m3_pow2(-9) if k in small_ks else e4m3_pow2(8)
            B[1][k] = e4m3_pow2(8) if k == 0 else e4m3_pow2(-9)
            B[2][k] = e4m3_pow2(8, neg=True) if k == 0 else e4m3_pow2(-9, neg=True)
            B[3][k] = e4m3_pow2(0)
            for n in range(4, 8):
                B[n][k] = e4m3_pow2(0)
        row_sfa = [127] * 16
        col_sfb = [127] * 8
        big = e4m3_pow2(8)
        mbig = e4m3_pow2(8, neg=True)
        tiny = e4m3_pow2(-9)  # with B=2^-9 -> 2^-18, ratio vs 2^16 is 2^-34!
        # r=0..7: K-group cancellation across boundaries g=2,4,8,16
        A[0][0], A[0][1], A[0][2] = big, mbig, tiny       # cancel in [0,1], tiny at 2
        A[1][0], A[1][3], A[1][2] = big, mbig, tiny       # cancel split [0,3], tiny at 2
        A[2][0], A[2][1], A[2][4] = big, mbig, tiny       # cancel in [0,1], tiny at 4
        A[3][0], A[3][5], A[3][2] = big, mbig, tiny       # cancel split across 4
        A[4][0], A[4][1], A[4][10] = big, mbig, tiny      # cancel in [0,1], tiny at 10 (past 8)
        A[5][0], A[5][9], A[5][2] = big, mbig, tiny       # cancel split across 8
        A[6][0], A[6][1], A[6][18] = big, mbig, tiny      # cancel in [0,1], tiny at 18 (past 16)
        A[7][0], A[7][17], A[7][2] = big, mbig, tiny      # cancel split across 16
        # r=8,9: C placement (+2^16 - 2^16 + C_small) in first half vs second half
        A[8][0], A[8][1] = big, mbig
        C[8][0] = f32_pow2_u32(-18)
        C[8][3] = f32_pow2_u32(-18)
        A[9][16], A[9][17] = big, mbig
        C[9][0] = f32_pow2_u32(-18)
        # r=10: C cancels p0 (+2^16 + C(-2^16) + 2^-18)
        A[10][0], A[10][2] = big, tiny
        C[10][0] = f32_pow2_u32(16, neg=True)
        # r=11..14 (on col n=1 with row_sfa=112 -> scaled 2.0): late-C RNE vs RZ!
        # r=11: dot = 2.0 + 2^-23, C = 2^-23  (2^16 * 2^-15 = 2.0; 2^-8 * 2^-15 = 2^-23 -> A=2^1 * B=2^-9)
        row_sfa[11] = 112
        A[11][0], A[11][1] = e4m3_pow2(8), e4m3_pow2(1)
        C[11][1] = f32_pow2_u32(-23)
        # r=12: dot = 2.0 + 2^-22 (odd LSB), C = 2^-23
        row_sfa[12] = 112
        A[12][0], A[12][1] = e4m3_pow2(8), e4m3_pow2(2)
        C[12][1] = f32_pow2_u32(-23)
        # r=13: dot = 2.0 (n=1) / -2.0 (n=2), C = +-1.5*2^-23
        row_sfa[13] = 112
        A[13][0] = e4m3_pow2(8)
        C[13][1] = f32_to_u32(1.5 * (2.0**-23))
        C[13][2] = f32_to_u32(-1.5 * (2.0**-23))
        # r=14: fused C extra bits: dot = 1.0 + 2^-24, C = 2^-24 (row_sfa=111)
        row_sfa[14] = 111
        A[14][0], A[14][1] = e4m3_pow2(8), e4m3_pow2(1)
        C[14][1] = f32_pow2_u32(-24)
        # r=15: e4m3 subnormal 0x01 + subnormal C 0x00400000
        A[15][0] = 0x01
        C[15][3] = 0x00400000
        sfa, sfb = make_mxfp8_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_mxfp8_hpec_cancel_c_mode",
            "mxfp8",
            pack_mma_tile_lanes("mxfp8", A, B, C, sfa, sfb),
            "MXFP8 wide-exponent K-cancellation, C placement, and late-C RNE vs RZ discriminators",
        )

    # 11. mma_mxfp8_hpec_sticky_and_signed_zero
    def mk_mxfp8_hpec_sticky_and_signed_zero() -> str:
        A = zeros(16, 32)
        B = zeros(8, 32)
        C = zeros(16, 8)
        B[0][0] = e4m3_pow2(8)
        B[1][0] = e4m3_pow2(8)
        for k in range(1, 32):
            B[0][k] = e4m3_pow2(-9)
            B[1][k] = 0 if k == 1 else e4m3_pow2(-9)
        for k in range(32):
            B[2][k] = e4m3_pow2(0)
            B[3][k] = e4m3_pow2(0, neg=True)
            B[4][k] = 0x80  # -0.0 in e4m3
            for n in range(5, 8):
                B[n][k] = e4m3_pow2(0)
        row_sfa = [111] * 16
        col_sfb = [127] * 8
        # r=0..6: (1.0 + 2^-23) - 2^-s (n=0) and (1.0 - 2^-s) (n=1) for s=24..30
        for idx, s in enumerate(range(24, 31)):
            A[idx][0] = e4m3_pow2(8)
            A[idx][1] = e4m3_pow2(2)
            A[idx][2] = e4m3_pow2(25 - s, neg=True)
        # r=7..11: min_exp_limit 2^-148 - 2^-m (m=149..153)
        # With sfa=0 (2^-127), sfb=127-37=90 (2^-37) -> scale = 2^-164!
        # Then 2^16 * 2^-164 = 2^-148! And 2^{16-(m-148)} * 2^-164 = 2^-m!
        col_sfb[0] = 127
        # Use rows 7..11 with row_sfa = 0 (2^-127) and col_sfb[5] = 90 (2^-37) -> scale 2^-164!
        # Wait: on n=5, B[5][0]=2^8, B[5][1]=2^8 -> set B[5][0]=2^8, B[5][1]=2^0!
        B[5][0] = e4m3_pow2(8)
        B[5][1] = e4m3_pow2(0)
        col_sfb[5] = 90
        for idx, m in enumerate(range(149, 154)):
            r = 7 + idx
            row_sfa[r] = 0
            A[r][0] = e4m3_pow2(8)  # 2^16 * 2^-164 = 2^-148
            # Need -2^{16 - (m-148)} with B[5][1]=2^0 -> e = 16 - (m - 148) in [15, 11]? Too big for e4m3 (max 8)!
            # Instead set B[5][1] = e4m3_pow2(8), then e = 8 - (m - 148) in [7, 3] — all normal e4m3!
            B[5][1] = e4m3_pow2(8)
            A[r][1] = e4m3_pow2(8 - (m - 148), neg=True)
        # r=12..15: signed zero tests on n=2 (B=1.0), row_sfa=127
        for r in range(12, 16):
            row_sfa[r] = 127
        C[12][2] = 0x80000000  # (+0)*1 + (-0)
        for k in range(32):
            A[13][k] = 0x80  # all -0.0
        C[13][2] = 0x80000000
        A[14][0], A[14][1] = e4m3_pow2(0), e4m3_pow2(0, neg=True)  # 1 - 1 + (-0.0)
        C[14][2] = 0x80000000
        C[15][2] = 0x00000001  # min f32 subnormal C
        sfa, sfb = make_mxfp8_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_mxfp8_hpec_sticky_and_signed_zero",
            "mxfp8",
            pack_mma_tile_lanes("mxfp8", A, B, C, sfa, sfb),
            "MXFP8 alignment sticky, min_exp_limit 2^-148 - 2^-m, and signed zero",
        )

    # 12. mma_mxfp8_extreme_ue8m0_subnormal (Explicitly Required)
    def mk_mxfp8_extreme_ue8m0_subnormal() -> str:
        A = zeros(16, 32)
        B = zeros(8, 32)
        C = zeros(16, 8)
        # Columns carry distinct ue8m0 scales sfb:
        # n=0: sfb=0   (2^-127)
        # n=1: sfb=198 (2^+71)
        # n=2: sfb=100 (2^-27)
        # n=3: sfb=200 (2^+73)
        # n=4: sfb=254 (2^+127)
        # n=5: sfb=110 (2^-17)
        # n=6: sfb=199 (2^+72)
        # n=7: sfb=127 (2^0)
        col_sfb = [0, 198, 100, 200, 254, 110, 199, 127]
        # Rows carry distinct ue8m0 scales sfa:
        row_sfa = [254, 254, 198, 198, 0, 0, 200, 254, 0, 199, 0, 254, 198, 0, 200, 127]
        # Populate B columns cleanly:
        for k in range(32):
            B[0][k] = e4m3_pow2(0) if k == 0 else 0  # single 1.0
            B[1][k] = 0x01 if k == 0 else 0          # single e4m3 2^-9
            B[2][k] = 0x7E                           # all 32 lanes = 448.0!
            B[3][k] = 0x00                           # all 0.0 (for A=B=0, C=1.0)
            B[4][k] = 0x00                           # all 0.0
            B[5][k] = 0x7E                           # all 448.0
            B[6][k] = 0x01 if k == 0 else 0          # single 2^-9
            B[7][k] = e4m3_pow2(0) if k == 0 else 0  # single 1.0
        # r=0 (sfa=254): opposing scales with n=0 (sfb=0) -> sa*sb = 1.0; A[0][0]=1.0
        A[0][0] = e4m3_pow2(0)
        # r=1 (sfa=254): opposing scales with n=0 (sfb=0), A[1][0]=448.0
        A[1][0] = 0x7E
        # r=2 (sfa=198): super-FP32 with n=1 (sfb=198 -> 2^142) and e4m3=0x01*0x01=2^-18 -> 2^124 finite!
        A[2][0] = 0x01
        # r=3 (sfa=198): super-FP32 with n=1, A=0x02 (2^-8) * 0x01 (2^-9) = 2^-17 -> 2^125 finite!
        A[3][0] = 0x02
        # r=4 (sfa=0): sub-FP32 with n=2 (sfb=100 -> 2^-154), 1 term 448*448 -> non-zero FP32 subnormal 0x00001880!
        A[4][0] = 0x7E
        # r=5 (sfa=0): sub-FP32 with n=2 (sfb=100 -> 2^-154), 32 terms 448*448 -> 0x00031000 subnormal!
        for k in range(32):
            A[5][k] = 0x7E
        # r=6 (sfa=200): super-FP32 zero dot with n=3 (sfb=200), A=B=0, C=1.0 -> MUST yield 1.0, NOT NaN!
        C[6][3] = f32_pow2_u32(0)
        C[6][4] = f32_pow2_u32(0)
        # r=7 (sfa=254): max-scale zero dot with n=4 (sfb=254), A=B=0, C=1.0 -> 1.0!
        C[7][4] = f32_pow2_u32(0)
        # r=8 (sfa=0): min-scale zero dot with n=3,4 (A=B=0, C=1.0) and with n=0 (sfa=0,sfb=0,A=0,C=1.0)!
        C[8][0] = f32_pow2_u32(0)
        C[8][3] = f32_pow2_u32(0)
        # r=9 (sfa=199): super-FP32 with n=6 (sfb=199 -> 2^144) and 0x01*0x01=2^-18 -> 2^126 finite!
        A[9][0] = 0x01
        # r=10 (sfa=0): sub-FP32 with n=5 (sfb=110 -> 2^-144), 1 term 448*448 -> 49*2^-132 subnormal
        A[10][0] = 0x7E
        # r=11 (sfa=254): overflow test with n=1 (sfb=198 -> 2^198) and 0x01*0x01 -> +Inf
        A[11][0] = 0x01
        # r=12 (sfa=198): opposing sign cancel at super-FP32 scale (sfb=198 on n=1? put on n=2: +448 - 448 = 0!)
        A[12][0], A[12][1] = 0x7E, 0xFE
        C[12][2] = f32_pow2_u32(0)
        # r=13 (sfa=0): underflow to 0 on n=0 (sfa=0, sfb=0, A=1, B=1 -> 2^-254 -> 0) + C=1.0
        A[13][0] = e4m3_pow2(0)
        C[13][0] = f32_pow2_u32(0)
        # r=14 (sfa=200): A=0, B=non-zero on n=0,1,2, C=1.0 -> MUST yield 1.0, NOT NaN!
        for n in range(8):
            C[14][n] = f32_pow2_u32(0)
        # r=15 (sfa=127): exact reference 1.0 on n=7
        A[15][0] = e4m3_pow2(0)
        sfa, sfb = make_mxfp8_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_mxfp8_extreme_ue8m0_subnormal",
            "mxfp8",
            pack_mma_tile_lanes("mxfp8", A, B, C, sfa, sfb),
            "MXFP8 extreme ue8m0 opposing (254+0), super-FP32 (198+198), sub-FP32 (0+100), and zero-dot C=1",
        )

    # 13. mma_nvfp4_hpec_neab_rz
    def mk_nvfp4_hpec_neab_rz() -> str:
        A = zeros(16, 64)
        B = zeros(8, 64)
        C = zeros(16, 8)
        # For NVFP4 inter-subblock neab ladder:
        # sb0 = 2^16 (sfa=2^8, sfb=2^8, a=1, b=1)
        # sb1 = (2^{s-23}-1) * 2^{16-s} (scales factor 2^{16-s})
        # sb2 = 1 * 2^{16-s} (scales factor 2^{16-s})
        # With col n=0 having sfb0=2^8, sfb1=2^-9, sfb2=2^-9, sfb3=2^-9:
        # sb1/sb2 scale product = sfa[sb] * 2^-9, so sfa[sb] = 2^{25-s} (valid for s=17..34 -> 2^8..2^-9)!
        # Wait: what about the 16 elements inside sb1? B[0][16..31] = all 1.0 (nibble 0x2) if we only need up to 16*6=96!
        # Wait: for s=29, 2^6 - 1 = 63 <= 96! For s=30, 2^7 - 1 = 127 -> need b=2.0 (nibble 0x4) -> max 16*12 = 192!
        # Better: put B[0][16..31] = all 2.0 (0x4) and B[0][32..47] = all 1.0 (0x2),
        # or put B[0][16..31] = all 4.0 (0x6) -> wait: with b_i = 1.0, e2m1 a_i in {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        # can hit EVERY integer 0..96! Using 0.5 step, 2*target in {0..192} -> scale down by 2 in sfa!
        # CHECK THAT! With b_i = 1.0 (0x2), a_i in {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> 2*a_i in {0,1,2,3,4,6,8,12} ->
        # 16 terms can represent EVERY integer 0..192 (as half-integers 0..96.0)!!
        # Let's make a tiny helper for half-integer sum with b_i = 1.0:
        def fill_sb_half_int(row: int, sb: int, twice_val: int, neg: bool = False) -> None:
            # Decompose twice_val (0..192) into <=16 values from [12, 8, 6, 4, 3, 2, 1]
            rem = twice_val
            vals = [(12, 7), (8, 6), (6, 5), (4, 4), (3, 3), (2, 2), (1, 1)]
            idx = 0
            for v, nib in vals:
                while rem >= v and idx < 16:
                    A[row][sb * 16 + idx] = (nib | 0x8) if neg else nib
                    rem -= v
                    idx += 1
            assert rem == 0, f"failed to decompose twice_val={twice_val}"

        # B columns:
        for k in range(64):
            B[0][k] = 0x2  # +1.0
            B[1][k] = 0xA  # -1.0
            B[2][k] = 0x3 if k == 0 else 0x2  # 1.5 at k=0 for denorm_prd 1.5*1.5=2.25!
            B[3][k] = 0x4 if k == 0 else 0x2  # 2.0 at k=0
            for n in range(4, 8):
                B[n][k] = 0x2

        col_sfb = [
            pack_u8x4(e4m3_pow2(8), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9)),  # n=0
            pack_u8x4(e4m3_pow2(8), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9)),  # n=1
            pack_u8x4(e4m3_pow2(8), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9)),  # n=2
            pack_u8x4(e4m3_pow2(8), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9)),  # n=3
            pack_u8x4(e4m3_pow2(0), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9)),  # n=4
            pack_u8x4(e4m3_pow2(0), e4m3_pow2(0), e4m3_pow2(0), e4m3_pow2(0)),     # n=5
            pack_u8x4(e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9)), # n=6
            pack_u8x4(e4m3_pow2(8), e4m3_pow2(8), e4m3_pow2(8), e4m3_pow2(8)),     # n=7
        ]
        row_sfa = [pack_u8x4(e4m3_pow2(8), e4m3_pow2(0), e4m3_pow2(0), e4m3_pow2(0))] * 16

        # r=0..6: inter-subblock neab ladder s=24..30
        # sb0 = 2^16 (A[0]=1, B[0]=1, sfa0=2^8, sfb0=2^8)
        # sb1 = ((2^{s-23}-1)/2) * 2^{17-s} -> twice_val = 2^{s-23}-1 (1..127 <= 192!), sfa1 = 2^{26-s} (for sfb1=2^-9)!
        # sb2 = (1/2) * 2^{17-s} -> twice_val = 1 (A=0.5), sfa2 = 2^{26-s}!
        for idx, s in enumerate(range(24, 31)):
            A[idx][0] = 0x2
            fill_sb_half_int(idx, 1, (1 << (s - 23)) - 1)
            fill_sb_half_int(idx, 2, 1)
            sf_small = e4m3_pow2(26 - s)
            row_sfa[idx] = pack_u8x4(e4m3_pow2(8), sf_small, sf_small, e4m3_pow2(-9))

        # r=7,8: denorm_prd 1.5*1.5 = 2.25*2^16 (on n=2 where B[2][0]=1.5) ladders s=25,26
        # ULP of 2.25*2^16 is 2^-6 -> (2^{s-22}-1)/2 * 2^{17-s}? Wait: relative to 2^17:
        # s=25 (bit 2^{16-25}=2^-9): sb1 = (2^3-1)/2 * 2^-8 = 7 * 2^-9, sb2 = 1 * 2^-9 -> sum 8*2^-9 = 2^-6 = 1 ULP!
        A[7][0] = 0x3  # 1.5
        fill_sb_half_int(7, 1, 7)
        fill_sb_half_int(7, 2, 1)
        row_sfa[7] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(1), e4m3_pow2(1), e4m3_pow2(-9))
        A[8][0] = 0x3  # 1.5
        fill_sb_half_int(8, 1, 15)
        fill_sb_half_int(8, 2, 1)
        row_sfa[8] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(0), e4m3_pow2(0), e4m3_pow2(-9))

        # r=9..12: final rounding RZ vs RNE (n=0 positive, n=1 negative!)
        # r=9: +-(2.0*2^16 + 1.5*2^-7) = +-(2^17 + 3*2^-8) = sb0(2*2^16) + sb1(1.5 * 2^-7)
        A[9][0] = 0x4  # 2.0 -> 2^17
        A[9][16] = 0x3  # 1.5 -> with scale 2^-7 (sfa1 = 2^2, sfb1 = 2^-9) gives 1.5 * 2^-7 (0.75 ULP of 2^17!)
        row_sfa[9] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(2), e4m3_pow2(-9), e4m3_pow2(-9))
        # r=10: +-(1.0*2^16 + 2^-8) = 0.5 ULP even tie
        A[10][0] = 0x2  # 2^16
        A[10][16] = 0x2  # 1.0 * 2^-8 (sfa1 = 2^1)
        row_sfa[10] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(1), e4m3_pow2(-9), e4m3_pow2(-9))
        # r=11: +-(1.0*2^16 + 2^-7 + 2^-8) = 0.5 ULP odd tie (1.5 * 2^-7? No, 2^-7+2^-8 = 1.5*2^-7!)
        A[11][0] = 0x2
        A[11][16] = 0x3  # 1.5 * 2^-7 = 2^-7 + 2^-8
        row_sfa[11] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(2), e4m3_pow2(-9), e4m3_pow2(-9))
        # r=12: +-(1.0*2^16 + 0.75 ULP) = 1.0*2^16 + 1.5*2^-8
        A[12][0] = 0x2
        A[12][16] = 0x3  # 1.5 * 2^-8 (sfa1 = 2^1)
        row_sfa[12] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(1), e4m3_pow2(-9), e4m3_pow2(-9))
        # r=13..15: 3-subblock equal-term tests (sb0=2^16, sb1=sb2=sb3=2^-8 / 2^-9)
        A[13][0], A[13][16], A[13][32] = 0x2, 0x2, 0x2
        row_sfa[13] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(1), e4m3_pow2(1), e4m3_pow2(-9))
        A[14][0], A[14][16], A[14][32], A[14][48] = 0x2, 0x4, 0x2, 0x2  # 2^16 + (2+1+1)*2^-9 = 2^16 + 2^-7
        row_sfa[14] = pack_u8x4(e4m3_pow2(8), e4m3_pow2(0), e4m3_pow2(0), e4m3_pow2(0))
        A[15][0] = 0x1  # 0.5 * 1.0 * 2^-18 on n=6
        row_sfa[15] = pack_u8x4(e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9), e4m3_pow2(-9))
        sfa, sfb = make_nvfp4_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_nvfp4_hpec_neab_rz",
            "nvfp4",
            pack_mma_tile_lanes("nvfp4", A, B, C, sfa, sfb),
            "NVFP4 HPEC inter-subblock neab ladder s=24..30, denorm_prd, and RZ/RNE rounding",
        )

    # 14. mma_nvfp4_hpec_intra_inter_cancel (Explicitly Required)
    def mk_nvfp4_hpec_intra_inter_cancel() -> str:
        A = zeros(16, 64)
        B = zeros(8, 64)
        C = zeros(16, 8)
        # B[0]: sb0=0.5 (0x1), sb1=+6 (0x7), sb2=1.0 (0x2), sb3=1.0 (0x2)
        # B[1]: all +1.0 (0x2)
        # B[2]: all -1.0 (0xA)
        for k in range(64):
            if k < 16:
                B[0][k] = 0x1
            elif k < 32:
                B[0][k] = 0x7
            else:
                B[0][k] = 0x2
            B[1][k] = 0x2
            B[2][k] = 0xA
            B[3][k] = 0x7 if k < 16 else 0x1
            for n in range(4, 8):
                B[n][k] = 0x2
        col_sfb = [
            pack_u8x4(0x01, 0x7E, 0x01, 0x01),             # n=0: sb0=2^-9, sb1=448, sb2=2^-9, sb3=2^-9
            pack_u8x4(0x78, 0x78, 0x01, 0x01),             # n=1: sb0=256, sb1=256, sb2=2^-9, sb3=2^-9
            pack_u8x4(0x78, 0x78, 0x01, 0x01),             # n=2: negative B
            pack_u8x4(0x7E, 0x01, 0x78, 0x78),             # n=3: sb0=448, sb1=2^-9, sb2=256, sb3=256
            pack_u8x4(0x01, 0x78, 0x78, 0x01),             # n=4: sb0=2^-9, sb1=256, sb2=256, sb3=2^-9
            pack_u8x4(0x78, 0x01, 0x78, 0x01),             # n=5: sb0=256, sb1=2^-9, sb2=256, sb3=2^-9
            pack_u8x4(0x38, 0x01, 0x01, 0x01),             # n=6: sb0=1.0, sb1=2^-9 (for late-C!)
            pack_u8x4(0x38, 0x38, 0x38, 0x38),             # n=7: all 1.0
        ]
        row_sfa = [pack_u8x4(0x38, 0x38, 0x38, 0x38)] * 16

        # r=0 (col 0): intra-subblock exact cancel: sb0=0.5*0.5*2^-18 = 2^-20, sb1=(+36-36)*448*448=0!
        A[0][0] = 0x1
        A[0][16], A[0][17] = 0x7, 0xF  # +6*6 - 6*6 = 0
        row_sfa[0] = pack_u8x4(0x01, 0x7E, 0x01, 0x01)
        # r=1 (col 3): reversed intra-subblock cancel: sb0=(+36-36)*448*448=0, sb1=2^-20!
        A[1][0], A[1][1] = 0x7, 0xF
        A[1][16] = 0x1
        row_sfa[1] = pack_u8x4(0x7E, 0x01, 0x01, 0x01)
        # r=2 (col 1): 4-subblock wide cancel: sb0=+2^16, sb1=-2^16, sb2=+2^-18
        A[2][0], A[2][16], A[2][32] = 0x2, 0xA, 0x2
        row_sfa[2] = pack_u8x4(0x78, 0x78, 0x01, 0x01)
        # r=3 (col 4): permuted: sb0=+2^-18, sb1=+2^16, sb2=-2^16
        A[3][0], A[3][16], A[3][32] = 0x2, 0x2, 0xA
        row_sfa[3] = pack_u8x4(0x01, 0x78, 0x78, 0x01)
        # r=4 (col 5): non-adjacent cancel: sb0=+2^16, sb1=+2^-18, sb2=-2^16
        A[4][0], A[4][16], A[4][32] = 0x2, 0x2, 0xA
        row_sfa[4] = pack_u8x4(0x78, 0x01, 0x78, 0x01)
        # r=5 (col 1): sb0=+2^16, sb1=-2^16, sb3=+2^-18
        A[5][0], A[5][16], A[5][48] = 0x2, 0xA, 0x2
        row_sfa[5] = pack_u8x4(0x78, 0x78, 0x01, 0x01)
        # r=6 (col 1): C placement discriminator: sb0=+2^16, sb1=-2^16, C=2^-18
        A[6][0], A[6][16] = 0x2, 0xA
        row_sfa[6] = pack_u8x4(0x78, 0x78, 0x01, 0x01)
        C[6][1] = f32_pow2_u32(-18)
        # r=7 (col 3): C placement with cancel in sb2/sb3: sb2=+2^16, sb3=-2^16, C=2^-18
        A[7][32], A[7][48] = 0x2, 0xA
        row_sfa[7] = pack_u8x4(0x01, 0x01, 0x78, 0x78)
        C[7][3] = f32_pow2_u32(-18)
        # r=8 (col 6): late-C RNE vs RZ: dot = 2.0 + 2^-23? Put dot = 2.0*2^5? No, on col 6 sfb0=1.0, sfb1=2^-9!
        # With sfa0=2.0 (0x40), A[0]=1 -> 2.0; wait: sfa1=0x01 (2^-9) gives 2^-18, too big for 2^-23!
        # Use col 1 (sfb0=256, sfb1=256, sfb2=2^-9): with sfa0=2^-7 (0x04), A[0]=1 -> 2.0!
        # And sfa2=2^-9 (0x01), A[32]=0.5 -> 2^-19; wait: 2^-23 relative to 2.0 needs scale 2^-22:
        # Factor 2^16 anchor on col 1 (sfb0=256, sfb2=2^-9): sfa0=2^8 -> 2^16; sfa2=2^2 -> 2^-7 (0.5 ULP of 2^17)!
        # r=8 (col 1): dot = 2^17 + 2^-7, C = 2^-7
        A[8][0], A[8][32] = 0x4, 0x2  # 2*2^16 + 1*2^-7 (sfa2=2^2=0x48 * sfb2=2^-9 = 2^-7)
        row_sfa[8] = pack_u8x4(0x78, 0x00, 0x48, 0x00)
        C[8][1] = f32_pow2_u32(-7)
        # r=9 (col 1): dot = 2^17 + 2^-6 (odd LSB), C = 2^-7
        A[9][0], A[9][32] = 0x4, 0x4  # 2*2^16 + 2*2^-7
        row_sfa[9] = pack_u8x4(0x78, 0x00, 0x48, 0x00)
        C[9][1] = f32_pow2_u32(-7)
        # r=10 (col 7): dot = 2.0, C = 1.5*2^-23 (and -2.0 on col 2 with C=-1.5*2^-23)
        A[10][0] = 0x4  # 2.0 on n=7 (sfa0=1, sfb0=1)
        row_sfa[10] = pack_u8x4(0x38, 0x00, 0x00, 0x00)
        C[10][7] = f32_to_u32(1.5 * (2.0**-23))
        # r=11 (col 7): dot = -2.0, C = -1.5*2^-23
        A[11][0] = 0xC  # -2.0
        row_sfa[11] = pack_u8x4(0x38, 0x00, 0x00, 0x00)
        C[11][7] = f32_to_u32(-1.5 * (2.0**-23))
        # r=12 (col 7): ue4m3 subnormal 0x01 (2^-9) * 1.0 -> 2^-9
        A[12][0] = 0x2
        row_sfa[12] = pack_u8x4(0x01, 0x00, 0x00, 0x00)
        # r=13 (col 0): ue4m3 subnormal 0x01 * 0x01 * 0.5 * 0.5 = 2^-20
        A[13][0] = 0x1
        row_sfa[13] = pack_u8x4(0x01, 0x00, 0x00, 0x00)
        # r=14 (col 7): ue4m3 zero scale 0x00 with non-zero A=6, B=1, C=1.5
        A[14][0] = 0x7
        row_sfa[14] = pack_u8x4(0x00, 0x00, 0x00, 0x00)
        C[14][7] = f32_to_u32(1.5)
        # r=15 (col 1): fused C extra bits: sb0=2^16, sb2=2^-8, C=2^-8
        A[15][0], A[15][32] = 0x2, 0x1  # 0.5 * 2^-7 = 2^-8
        row_sfa[15] = pack_u8x4(0x78, 0x00, 0x48, 0x00)
        C[15][1] = f32_pow2_u32(-8)
        sfa, sfb = make_nvfp4_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_nvfp4_hpec_intra_inter_cancel",
            "nvfp4",
            pack_mma_tile_lanes("nvfp4", A, B, C, sfa, sfb),
            "NVFP4 intra/inter subblock cancellation, C placement/late-C, and ue4m3 subnormal 0x01",
        )

    # 15. mma_nvfp4_hpec_sticky_and_signed_zero
    def mk_nvfp4_hpec_sticky_and_signed_zero() -> str:
        A = zeros(16, 64)
        B = zeros(8, 64)
        C = zeros(16, 8)
        for k in range(64):
            B[0][k] = 0x2  # +1.0
            B[1][k] = 0x2 if (k < 16 or k >= 32) else 0x0  # drops sb1
            B[2][k] = 0xA  # -1.0
            B[3][k] = 0x8  # -0.0
            for n in range(4, 8):
                B[n][k] = 0x2
        col_sfb = [
            pack_u8x4(0x78, 0x01, 0x01, 0x01),  # n=0: sb0=2^8, sb1..3=2^-9
            pack_u8x4(0x78, 0x01, 0x01, 0x01),  # n=1: sb1 B=0 -> (1.0 - 2^-s)
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=2
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=3
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=4
            pack_u8x4(0x00, 0x00, 0x00, 0x00),  # n=5: zero scale
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=6
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=7
        ]
        row_sfa = [pack_u8x4(0x38, 0x38, 0x38, 0x38)] * 16
        # r=0..6: (2^16 + 2^-7) - 2^{16-s} (n=0) and (2^16 - 2^{16-s}) (n=1) for s=24..30
        for idx, s in enumerate(range(24, 31)):
            A[idx][0] = 0x2   # 2^16
            A[idx][16] = 0x2  # +2^-7 (sfa1=2^2=0x48)
            A[idx][32] = 0xA  # -1.0 * 2^{16-s} -> sfa2 = 2^{25-s}
            row_sfa[idx] = pack_u8x4(0x78, 0x48, e4m3_pow2(25 - s), 0x00)
        # r=7..10: 2^16 + 2^-8 + 2^{16-s} for s=25..28
        for idx, s in enumerate(range(25, 29)):
            r = 7 + idx
            A[r][0] = 0x2
            A[r][16] = 0x2  # +2^-8 (sfa1=2^1=0x40)
            A[r][32] = 0x2  # +2^{16-s} (sfa2=2^{25-s})
            row_sfa[r] = pack_u8x4(0x78, 0x40, e4m3_pow2(25 - s), 0x00)
        # r=11..15: signed zero, zero scale, subnormal C
        C[11][4] = 0x80000000  # (+0) + (-0)
        for k in range(64):
            A[12][k] = 0x8  # all -0.0
        C[12][4] = 0x80000000
        A[13][0], A[13][1] = 0x2, 0xA  # 1 - 1 + (-0.0)
        C[13][4] = 0x80000000
        A[14][0] = 0xA  # -1 * 1 * 0.0 (on n=5) + (-0.0)
        C[14][5] = 0x80000000
        C[15][4] = 0x00400000
        C[15][6] = 0x00000001
        sfa, sfb = make_nvfp4_scale_lanes(row_sfa, col_sfb)
        return build_standalone_mma_ptx(
            "mma_nvfp4_hpec_sticky_and_signed_zero",
            "nvfp4",
            pack_mma_tile_lanes("nvfp4", A, B, C, sfa, sfb),
            "NVFP4 alignment sticky, signed zero, zero ue4m3 scale, and subnormal C",
        )

    # 16. mma_mxfp8_nvfp4_nan_scales (Explicitly Required: dual MXFP8 + NVFP4 NaN probes)
    def mk_mxfp8_nvfp4_nan_scales() -> str:
        # Stage 1: MXFP8 rows 0..7
        Am = zeros(16, 32)
        Bm = zeros(8, 32)
        Cm = zeros(16, 8)
        row_sfa_m = [127] * 16
        col_sfb_m = [127, 0xFF, 127, 0xFF, 127, 127, 127, 127]
        for k in range(32):
            for n in (0, 1, 4, 6):
                Bm[n][k] = e4m3_pow2(0) if k == 0 else 0  # non-zero B=1.0
            for n in (2, 3, 5, 7):
                Bm[n][k] = 0x00  # zero B=0.0
        # r=0: sfa=0xff (NaN), non-zero A=1.0, C=1.0
        row_sfa_m[0] = 0xFF
        Am[0][0] = e4m3_pow2(0)
        for n in range(8):
            Cm[0][n] = f32_pow2_u32(0)
        # r=1: sfa=0xff (NaN), ZERO A=0.0, C=1.0 (tests NaN scale * 0!)
        row_sfa_m[1] = 0xFF
        for n in range(8):
            Cm[1][n] = f32_pow2_u32(0)
        # r=2: sfa=127, A=1.0 vs B=1/0 with sfb=0xff on odd cols, C=1.0
        Am[2][0] = e4m3_pow2(0)
        for n in range(8):
            Cm[2][n] = f32_pow2_u32(0)
        # r=3: sfa=127, ZERO A=0.0 with sfb=0xff on odd cols, C=1.0
        for n in range(8):
            Cm[3][n] = f32_pow2_u32(0)
        # r=4: e4m3=0x7f (+NaN) in A, B=1 (even) vs B=0 (odd), C=1.0
        Am[4][0] = 0x7F
        for n in range(8):
            Cm[4][n] = f32_pow2_u32(0)
        # r=5: e4m3=0xff (-NaN) in A, sfa=0 (2^-127), C=1.0
        row_sfa_m[5] = 0
        Am[5][0] = 0xFF
        for n in range(8):
            Cm[5][n] = f32_pow2_u32(0)
        # r=6: finite A=0, B=0, C=qNaN (0x7fc01234)
        for n in range(8):
            Cm[6][n] = 0x7FC01234
        # r=7: finite A=1, B=1, C=+Inf / -Inf
        Am[7][0] = e4m3_pow2(0)
        Cm[7][0] = 0x7F800000
        Cm[7][1] = 0xFF800000
        Cm[7][2] = 0x7F800000
        Cm[7][3] = 0xFF800000
        sfa_m, sfb_m = make_mxfp8_scale_lanes(row_sfa_m, col_sfb_m)
        mxfp8_lanes = pack_mma_tile_lanes("mxfp8", Am, Bm, Cm, sfa_m, sfb_m)

        # Stage 2: NVFP4 rows 0..7
        An = zeros(16, 64)
        Bn = zeros(8, 64)
        Cn = zeros(16, 8)
        row_sfa_n = [pack_u8x4(0x38, 0x38, 0x38, 0x38)] * 16
        col_sfb_n = [
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=0: finite
            pack_u8x4(0x7F, 0x38, 0x38, 0x38),  # n=1: sfb0 = NaN
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=2: finite (with B=0)
            pack_u8x4(0x7F, 0x38, 0x38, 0x38),  # n=3: sfb0 = NaN (with B=0)
            pack_u8x4(0x00, 0x38, 0x38, 0x38),  # n=4: sfb0 = 0.0
            pack_u8x4(0x38, 0x7F, 0x38, 0x38),  # n=5: sfb1 = NaN (dead sb1)
            pack_u8x4(0xFF, 0x38, 0x38, 0x38),  # n=6: sfb0 = 0xff (bit 7 set)
            pack_u8x4(0x38, 0x38, 0x38, 0x38),  # n=7: finite
        ]
        for k in range(64):
            for n in (0, 1, 4, 5, 6, 7):
                Bn[n][k] = 0x2 if k == 0 else 0x0  # non-zero in sb0 only
            for n in (2, 3):
                Bn[n][k] = 0x0  # all zero B
        # r=0: sfa0=0x7f (NaN), non-zero A=1.0, C=1.0
        row_sfa_n[0] = pack_u8x4(0x7F, 0x38, 0x38, 0x38)
        An[0][0] = 0x2
        for n in range(8):
            Cn[0][n] = f32_pow2_u32(0)
        # r=1: sfa0=0x7f (NaN), ZERO A=0.0, C=1.0
        row_sfa_n[1] = pack_u8x4(0x7F, 0x38, 0x38, 0x38)
        for n in range(8):
            Cn[1][n] = f32_pow2_u32(0)
        # r=2: sfa1=0x7f (NaN on dead sb1 where A=B=0), sb0 finite 1.0, C=1.0
        row_sfa_n[2] = pack_u8x4(0x38, 0x7F, 0x38, 0x38)
        An[2][0] = 0x2
        for n in range(8):
            Cn[2][n] = f32_pow2_u32(0)
        # r=3: sfa0=0x00 (0.0) with sfb0=0x7f (on n=1,3), A=1.0, C=1.0
        row_sfa_n[3] = pack_u8x4(0x00, 0x38, 0x38, 0x38)
        An[3][0] = 0x2
        for n in range(8):
            Cn[3][n] = f32_pow2_u32(0)
        # r=4: sfa0=0x7f with sfb0=0x00 (on n=4), A=1.0, C=1.0
        row_sfa_n[4] = pack_u8x4(0x7F, 0x38, 0x38, 0x38)
        An[4][0] = 0x2
        for n in range(8):
            Cn[4][n] = f32_pow2_u32(0)
        # r=5: sfa0=0xff (bit 7 set on ue4m3!), A=1.0, C=1.0
        row_sfa_n[5] = pack_u8x4(0xFF, 0x38, 0x38, 0x38)
        An[5][0] = 0x2
        for n in range(8):
            Cn[5][n] = f32_pow2_u32(0)
        # r=6: finite A=0, B=0, C=qNaN (0x7fc01234)
        for n in range(8):
            Cn[6][n] = 0x7FC01234
        # r=7: finite A=1, B=1, C=+Inf / -Inf
        An[7][0] = 0x2
        Cn[7][0] = 0x7F800000
        Cn[7][1] = 0xFF800000
        Cn[7][7] = 0x7F800000
        sfa_n, sfb_n = make_nvfp4_scale_lanes(row_sfa_n, col_sfb_n)
        nvfp4_lanes = pack_mma_tile_lanes("nvfp4", An, Bn, Cn, sfa_n, sfb_n)

        return build_dual_mxfp8_nvfp4_ptx(
            "mma_mxfp8_nvfp4_nan_scales",
            mxfp8_lanes,
            nvfp4_lanes,
            "MXFP8 (ue8m0=0xff, e4m3=0x7f) and NVFP4 (ue4m3=0x7f/0xff) NaN scale/data with zero & non-zero A/B",
        )

    for builder in (
        mk_bf16_hpec_neab_rz,
        mk_bf16_hpec_k_group_c_order,
        mk_bf16_hpec_sticky_align,
        mk_bf16_min_exp_and_specials,
        mk_f16_hpec_neab_rz,
        mk_f16_hpec_k_group_c_order,
        mk_f16_hpec_sticky_and_min_exp,
        mk_f16_out_f16_rne,
        mk_mxfp8_hpec_neab_rz,
        mk_mxfp8_hpec_cancel_c_mode,
        mk_mxfp8_hpec_sticky_and_signed_zero,
        mk_mxfp8_extreme_ue8m0_subnormal,
        mk_nvfp4_hpec_neab_rz,
        mk_nvfp4_hpec_intra_inter_cancel,
        mk_nvfp4_hpec_sticky_and_signed_zero,
        mk_mxfp8_nvfp4_nan_scales,
    ):
        ptx = builder()
        m = re.search(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(", ptx)
        assert m is not None
        out[m.group(1)] = ptx

    return out


HPEC_STANDALONE_KERNELS: dict[str, str] = _build_hpec_standalone_kernels()

# Combined standalone KERNELS dict: original 7 first (verbatim), followed by 16 new HPEC diagnostics.
KERNELS: dict[str, str] = {**ORIGINAL_KERNELS, **HPEC_STANDALONE_KERNELS}

OUT_BYTES: dict[str, int] = {
    "mma_bf16_asym": 32 * 16,
    "mma_mxfp8_sel_0_0": 32 * 16,
    "mma_mxfp8_sel_1_2_ue8m0_zero": 32 * 16,
    "mma_nvfp4_asym_0_0": 32 * 16,
    "mma_nvfp4_sel_0_2": 32 * 16,
    "ldmatrix_x4_both": 32 * 32,
    "shfl_subwarp_and_cp_async": 32 * 8,
    **{name: 32 * 16 for name in HPEC_STANDALONE_KERNELS},
}


# ---------------------------------------------------------------------------
# 4 Table-driven batch HPEC probe PTX modules (one per MmaKind)
# ---------------------------------------------------------------------------


def _make_batch_mma_ptx(entry: str, mma_inst: str, load_scales: bool) -> str:
    sf_load = "    ld.global.v2.b32 {%r9, %r10}, [%rd3 + 40];\n" if load_scales else ""
    return (
        f".version 8.7\n.target sm_120a\n.address_size 64\n\n"
        f".visible .entry {entry}(\n"
        f"    .param .u64 in_ptr,\n"
        f"    .param .u64 out_ptr\n"
        f")\n{{\n"
        f"    .reg .b32 %r<14>;\n"
        f"    .reg .f32 %f<8>;\n"
        f"    .reg .u64 %rd<6>;\n\n"
        f"    ld.param.u64 %rd0, [in_ptr];\n"
        f"    ld.param.u64 %rd1, [out_ptr];\n"
        f"    mov.u32 %r0, %ctaid.x;\n"
        f"    mov.u32 %r1, %laneid;\n"
        f"    mad.lo.u32 %r2, %r0, 32, %r1;\n\n"
        f"    // Per-lane input struct (48 B): {{a0..a3, b0..b1, c0..c3, sfa, sfb}}\n"
        f"    mul.wide.u32 %rd2, %r2, 48;\n"
        f"    add.u64 %rd3, %rd0, %rd2;\n"
        f"    ld.global.v4.b32 {{%r3, %r4, %r5, %r6}}, [%rd3];\n"
        f"    ld.global.v2.b32 {{%r7, %r8}}, [%rd3 + 16];\n"
        f"    ld.global.v2.f32 {{%f0, %f1}}, [%rd3 + 24];\n"
        f"    ld.global.v2.f32 {{%f2, %f3}}, [%rd3 + 32];\n"
        f"{sf_load}\n"
        f"{mma_inst}\n\n"
        f"    // Per-lane output struct (16 B): {{d0..d3}}\n"
        f"    mul.wide.u32 %rd4, %r2, 16;\n"
        f"    add.u64 %rd5, %rd1, %rd4;\n"
        f"    st.global.v4.f32 [%rd5], {{%f4, %f5, %f6, %f7}};\n"
        f"    ret;\n"
        f"}}\n"
    )


BATCH_PTX: dict[str, str] = {
    "batch_mma_bf16": _make_batch_mma_ptx(
        "batch_mma_bf16",
        "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n"
        "        {%f4, %f5, %f6, %f7},\n"
        "        {%r3, %r4, %r5, %r6},\n"
        "        {%r7, %r8},\n"
        "        {%f0, %f1, %f2, %f3};",
        load_scales=False,
    ),
    "batch_mma_f16": _make_batch_mma_ptx(
        "batch_mma_f16",
        "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n"
        "        {%f4, %f5, %f6, %f7},\n"
        "        {%r3, %r4, %r5, %r6},\n"
        "        {%r7, %r8},\n"
        "        {%f0, %f1, %f2, %f3};",
        load_scales=False,
    ),
    "batch_mma_mxfp8": _make_batch_mma_ptx(
        "batch_mma_mxfp8",
        "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n"
        "        {%f4, %f5, %f6, %f7},\n"
        "        {%r3, %r4, %r5, %r6},\n"
        "        {%r7, %r8},\n"
        "        {%f0, %f1, %f2, %f3},\n"
        "        %r9, {0, 0},\n"
        "        %r10, {0, 0};",
        load_scales=True,
    ),
    "batch_mma_nvfp4": _make_batch_mma_ptx(
        "batch_mma_nvfp4",
        "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n"
        "        {%f4, %f5, %f6, %f7},\n"
        "        {%r3, %r4, %r5, %r6},\n"
        "        {%r7, %r8},\n"
        "        {%f0, %f1, %f2, %f3},\n"
        "        %r9, {0, 0},\n"
        "        %r10, {0, 0};",
        load_scales=True,
    ),
}

MMA_KINDS = ("bf16", "f16", "mxfp8", "nvfp4")

# ---------------------------------------------------------------------------
# 1 Standalone 11-entry SFU sweep PTX module
# ---------------------------------------------------------------------------

SFU_OPS: list[tuple[str, str]] = [
    ("sfu_ex2", "ex2.approx.f32"),
    ("sfu_ex2_ftz", "ex2.approx.ftz.f32"),
    ("sfu_lg2", "lg2.approx.f32"),
    ("sfu_lg2_ftz", "lg2.approx.ftz.f32"),
    ("sfu_rsqrt", "rsqrt.approx.f32"),
    ("sfu_rsqrt_ftz", "rsqrt.approx.ftz.f32"),
    ("sfu_rcp", "rcp.approx.f32"),
    ("sfu_rcp_ftz", "rcp.approx.ftz.f32"),
    ("sfu_tanh", "tanh.approx.f32"),
    ("sfu_sin", "sin.approx.f32"),
    ("sfu_cos", "cos.approx.f32"),
]


def _build_sfu_sweep_ptx() -> str:
    parts = [".version 8.7\n.target sm_120a\n.address_size 64\n"]
    for entry, op_inst in SFU_OPS:
        parts.append(
            f"\n.visible .entry {entry}(\n"
            f"    .param .u64 in_ptr,\n"
            f"    .param .u64 out_ptr,\n"
            f"    .param .u32 count\n"
            f")\n{{\n"
            f"    .reg .u32 %r<6>;\n"
            f"    .reg .u64 %rd<6>;\n"
            f"    .reg .f32 %f<2>;\n"
            f"    .reg .pred %p0;\n\n"
            f"    ld.param.u64 %rd0, [in_ptr];\n"
            f"    ld.param.u64 %rd1, [out_ptr];\n"
            f"    ld.param.u32 %r0, [count];\n"
            f"    mov.u32 %r1, %ctaid.x;\n"
            f"    mov.u32 %r2, %ntid.x;\n"
            f"    mov.u32 %r3, %tid.x;\n"
            f"    mad.lo.u32 %r4, %r1, %r2, %r3;\n"
            f"    setp.ge.u32 %p0, %r4, %r0;\n"
            f"    @%p0 bra {entry}_done;\n\n"
            f"    mul.wide.u32 %rd2, %r4, 4;\n"
            f"    add.u64 %rd3, %rd0, %rd2;\n"
            f"    add.u64 %rd4, %rd1, %rd2;\n"
            f"    ld.global.f32 %f0, [%rd3];\n"
            f"    {op_inst} %f1, %f0;\n"
            f"    st.global.f32 [%rd4], %f1;\n"
            f"{entry}_done:\n"
            f"    ret;\n"
            f"}}\n"
        )
    return "".join(parts)


SFU_SWEEP_PTX: str = _build_sfu_sweep_ptx()


# ---------------------------------------------------------------------------
# Batch HPEC Discriminator & Stress Case Builders
# ---------------------------------------------------------------------------


def _pack_quad0_case(
    kind: str,
    a_vec: list[int],
    b_vec: list[int],
    c0_u32: int = 0,
    sfa0: int = 0,
    sfb0: int = 0,
) -> list[list[int]]:
    """Pack a single D[0][0] dot-product case into 32 lanes x 12 u32 words."""
    lanes = [[0] * 12 for _ in range(32)]
    if kind in ("bf16", "f16"):
        assert len(a_vec) == 16 and len(b_vec) == 16
        for t in range(4):
            lanes[t][0] = (a_vec[2 * t] & 0xFFFF) | ((a_vec[2 * t + 1] & 0xFFFF) << 16)
            lanes[t][2] = (a_vec[8 + 2 * t] & 0xFFFF) | ((a_vec[8 + 2 * t + 1] & 0xFFFF) << 16)
            lanes[t][4] = (b_vec[2 * t] & 0xFFFF) | ((b_vec[2 * t + 1] & 0xFFFF) << 16)
            lanes[t][5] = (b_vec[8 + 2 * t] & 0xFFFF) | ((b_vec[8 + 2 * t + 1] & 0xFFFF) << 16)
    elif kind == "mxfp8":
        assert len(a_vec) == 32 and len(b_vec) == 32
        for t in range(4):
            a0 = a2 = b0 = b1 = 0
            for b in range(4):
                a0 |= (a_vec[t * 4 + b] & 0xFF) << (8 * b)
                a2 |= (a_vec[16 + t * 4 + b] & 0xFF) << (8 * b)
                b0 |= (b_vec[t * 4 + b] & 0xFF) << (8 * b)
                b1 |= (b_vec[16 + t * 4 + b] & 0xFF) << (8 * b)
            lanes[t][0] = a0
            lanes[t][2] = a2
            lanes[t][4] = b0
            lanes[t][5] = b1
        lanes[0][10] = sfa0 & 0xFFFFFFFF
        lanes[0][11] = sfb0 & 0xFFFFFFFF
    elif kind == "nvfp4":
        assert len(a_vec) == 64 and len(b_vec) == 64
        for t in range(4):
            a0 = a2 = b0 = b1 = 0
            for nib in range(8):
                a0 |= (a_vec[t * 8 + nib] & 0xF) << (4 * nib)
                a2 |= (a_vec[32 + t * 8 + nib] & 0xF) << (4 * nib)
                b0 |= (b_vec[t * 8 + nib] & 0xF) << (4 * nib)
                b1 |= (b_vec[32 + t * 8 + nib] & 0xF) << (4 * nib)
            lanes[t][0] = a0
            lanes[t][2] = a2
            lanes[t][4] = b0
            lanes[t][5] = b1
        lanes[0][10] = sfa0 & 0xFFFFFFFF
        lanes[0][11] = sfb0 & 0xFFFFFFFF
    else:
        raise ValueError(f"unknown kind {kind}")
    lanes[0][6] = c0_u32 & 0xFFFFFFFF
    return lanes


def _build_bf16_or_f16_discriminators(kind: str) -> list[tuple[str, list[list[int]]]]:
    """Build structured HPEC discriminators (a1)..(d) for BF16 or F16 (f32 accum)."""
    cases: list[tuple[str, list[list[int]]]] = []
    is_f16 = kind == "f16"

    def factor_p2(exp: int, neg: bool = False) -> tuple[int, int]:
        if is_f16:
            return factor_f16_pow2_normal(exp, neg=neg)
        return bf16_pow2(exp, neg=neg), bf16_pow2(0)

    def factor_1p5_p2(exp: int, neg: bool = False) -> tuple[int, int]:
        if is_f16:
            return factor_f16_1p5_pow2_normal(exp, neg=neg)
        return bf16_1p5_pow2(exp, neg=neg), bf16_pow2(0)

    # For F16, shift exponents by +4 so 2^{4-30} = 2^-26 is still exact product of two NORMAL f16s!
    base_e = 4 if is_f16 else 0
    one_tok = f16_pow2(0) if is_f16 else bf16_pow2(0)

    def add_case(name: str, terms: list[tuple[int, int, int]], c0_u32: int = 0) -> None:
        a = [0] * 16
        b = [0] * 16
        for k, av, bv in terms:
            a[k] = av
            b[k] = bv
        cases.append((name, _pack_quad0_case(kind, a, b, c0_u32)))

    # (a1) neab sweep s=23..30: geometric ladder + equal terms + sub probe + under-p2 sub + tie break
    for s in range(23, 31):
        # Geometric exact-1-ULP ladder: 2^base_e + sum_{j=24..s-1} 2^{base_e-j} + 2*2^{base_e-s}
        terms: list[tuple[int, int, int]] = [(0, *factor_p2(base_e))]
        if s == 23:
            terms.append((1, *factor_p2(base_e - 23)))
        else:
            pos = 1
            for j in range(24, s):
                terms.append((pos, *factor_p2(base_e - j)))
                pos += 1
            terms.append((pos, *factor_p2(base_e - s)))
            terms.append((pos + 1, *factor_p2(base_e - s)))
        add_case(f"a1_neab_ladder_s{s}", terms)

        # Subtraction sticky/neab probe: (2^base_e + 2^{base_e-23}) - 2^{base_e-s}
        add_case(
            f"a1_neab_sub_s{s}",
            [
                (0, *factor_p2(base_e)),
                (1, *factor_p2(base_e - 23)),
                (2, *factor_p2(base_e - s, neg=True)),
            ],
        )

        # Power-of-2 under-boundary subtraction: 2^base_e - 2^{base_e-s}
        if s >= 24:
            add_case(
                f"a1_p2_sub_s{s}",
                [(0, *factor_p2(base_e)), (1, *factor_p2(base_e - s, neg=True))],
            )

        # RNE tie-breaker: 2^base_e + 2^{base_e-24} + 2^{base_e-s}
        if s >= 25:
            add_case(
                f"a1_tie_break_s{s}",
                [
                    (0, *factor_p2(base_e)),
                    (1, *factor_p2(base_e - 24)),
                    (2, *factor_p2(base_e - s)),
                ],
            )

    # Equal-term neab probes s=23..27
    for s, cnt in ((23, 1), (24, 2), (25, 4), (26, 8)):
        terms = [(0, *factor_p2(base_e))] + [(k + 1, *factor_p2(base_e - s)) for k in range(cnt)]
        add_case(f"a1_neab_equal_s{s}", terms)
    add_case(
        "a1_neab_equal_s27_with_c",
        [(k, *factor_p2(base_e - 27)) for k in range(16)],
        c0_u32=f32_pow2_u32(base_e),
    )

    # (a2) denorm_prd: compare anchor 2.0*1.0 (e_a+e_b=base_e+1) vs 1.5*1.5=2.25 (e_a+e_b=base_e, norm=base_e+1)
    # Using base_e=4 for F16: 1.5*2^2 * 1.5*2^2 = 2.25*2^4 (e_a+e_b=4) vs 2.0*2^2 * 1.0*2^2 = 2.0*2^4 (e_a+e_b=5)
    ea_half = base_e // 2
    a_1p5 = f16_1p5_pow2(ea_half) if is_f16 else bf16_1p5_pow2(ea_half)
    a_2p0 = f16_pow2(ea_half + 1) if is_f16 else bf16_pow2(ea_half + 1)
    b_1p0 = f16_pow2(ea_half) if is_f16 else bf16_pow2(ea_half)
    for s in range(23, 30):
        # 1 ULP of 2^{base_e+1} is 2^{base_e-22}; ladder to +1 ULP stops at bit 2^{base_e-s}
        tail: list[tuple[int, int, int]] = []
        pos = 1
        for j in range(23, s):
            tail.append((pos, *factor_p2(base_e - j)))
            pos += 1
        tail.append((pos, *factor_p2(base_e - s)))
        tail.append((pos + 1, *factor_p2(base_e - s)))
        add_case(f"a2_denorm_2p0_s{s}", [(0, a_2p0, b_1p0)] + tail)
        add_case(f"a2_denorm_2p25_s{s}", [(0, a_1p5, a_1p5)] + tail)

    # (b1) Final rounding mode (RZ / RNE / RD / RU) with C = 0
    for sign_name, neg in (("pos", False), ("neg", True)):
        # 2.0*2^base_e + 0.5 ULP (even LSB)
        add_case(
            f"b1_rnd_{sign_name}_2p0_half_even",
            [(0, *factor_p2(base_e + 1, neg=neg)), (1, *factor_p2(base_e - 23, neg=neg))],
        )
        # 2.0*2^base_e + 0.75 ULP = 2.0 + 1.5*2^-23
        add_case(
            f"b1_rnd_{sign_name}_2p0_0p75",
            [
                (0, *factor_p2(base_e + 1, neg=neg)),
                (1, *factor_p2(base_e - 23, neg=neg)),
                (2, *factor_p2(base_e - 24, neg=neg)),
            ],
        )
        # 2.0*2^base_e + 1.5 ULP (odd LSB tie)
        add_case(
            f"b1_rnd_{sign_name}_2p0_half_odd",
            [
                (0, *factor_p2(base_e + 1, neg=neg)),
                (1, *factor_p2(base_e - 22, neg=neg)),
                (2, *factor_p2(base_e - 23, neg=neg)),
            ],
        )
        # 1.0*2^base_e + 0.5 ULP (even LSB)
        add_case(
            f"b1_rnd_{sign_name}_1p0_half_even",
            [(0, *factor_p2(base_e, neg=neg)), (1, *factor_p2(base_e - 24, neg=neg))],
        )
        # 1.0*2^base_e + 1.5 ULP (odd LSB tie)
        add_case(
            f"b1_rnd_{sign_name}_1p0_half_odd",
            [
                (0, *factor_p2(base_e, neg=neg)),
                (1, *factor_p2(base_e - 23, neg=neg)),
                (2, *factor_p2(base_e - 24, neg=neg)),
            ],
        )
        # 1.0*2^base_e + 0.75 ULP
        add_case(
            f"b1_rnd_{sign_name}_1p0_0p75",
            [
                (0, *factor_p2(base_e, neg=neg)),
                (1, *factor_p2(base_e - 24, neg=neg)),
                (2, *factor_p2(base_e - 25, neg=neg)),
            ],
        )

    # (b2) Alignment sticky-bit / RNE vs truncation (extra deep shifts s=31..32 for bf16, multi-term half-step)
    for s in (27, 28, 29, 30):
        add_case(
            f"b2_align_multi_s{s}",
            [(0, *factor_p2(base_e))] + [(k + 1, *factor_p2(base_e - s)) for k in range(15)],
        )
    if not is_f16:
        for s in (31, 32, 36):
            add_case(
                f"b2_sticky_deep_sub_s{s}",
                [(0, *factor_p2(0)), (1, *factor_p2(-23)), (2, *factor_p2(-s, neg=True))],
            )
            add_case(
                f"b2_sticky_deep_tie_s{s}",
                [(0, *factor_p2(0)), (1, *factor_p2(-24)), (2, *factor_p2(-s))],
            )

    # (c1) Pairwise K-grouping equivalence for g = 2, 4, 8
    big_e = 16
    eps_e = -20
    for g in (2, 4, 8):
        # Order 1: +L at 0, -L at 1, eps at g
        add_case(
            f"c1_kgrp_cancel_g{g}_adj",
            [(0, *factor_p2(big_e)), (1, *factor_p2(big_e, neg=True)), (g, *factor_p2(eps_e))],
        )
        # Order 2: +L at 0, -L at g, eps at 1
        add_case(
            f"c1_kgrp_cancel_g{g}_split",
            [(0, *factor_p2(big_e)), (g, *factor_p2(big_e, neg=True)), (1, *factor_p2(eps_e))],
        )
        # Order 3: eps at 0, +L at g, -L at g+1
        add_case(
            f"c1_kgrp_cancel_g{g}_early_eps",
            [(0, *factor_p2(eps_e)), (g, *factor_p2(big_e)), (g + 1, *factor_p2(big_e, neg=True))],
        )
        # Two-step rounding boundary: 2^base_e at 0, 2^{base_e-24} at 1, 2^{base_e-24} at g
        add_case(
            f"c1_kgrp_twostep_g{g}",
            [(0, *factor_p2(base_e)), (1, *factor_p2(base_e - 24)), (g, *factor_p2(base_e - 24))],
        )

    # (c2) C placement and late-C rounding
    add_case(
        "c2_c_cancel_first_half",
        [(0, *factor_p2(big_e)), (1, *factor_p2(big_e, neg=True))],
        c0_u32=f32_pow2_u32(eps_e),
    )
    add_case(
        "c2_c_cancel_second_half",
        [(8, *factor_p2(big_e)), (9, *factor_p2(big_e, neg=True))],
        c0_u32=f32_pow2_u32(eps_e),
    )
    add_case(
        "c2_c_cancels_p0",
        [(0, *factor_p2(big_e)), (1, *factor_p2(eps_e))],
        c0_u32=f32_pow2_u32(big_e, neg=True),
    )
    add_case(
        "c2_c_fused_extrabit",
        [(0, *factor_p2(base_e)), (1, *factor_p2(base_e - 24))],
        c0_u32=f32_pow2_u32(base_e - 24),
    )
    add_case(
        "c2_c_dominant_extrabit",
        [(0, *factor_p2(base_e - 24)), (1, *factor_p2(base_e - 24))],
        c0_u32=f32_pow2_u32(base_e),
    )
    # Late-C rounding probes (unscaled base=2.0 where possible, else 2^{base_e+1})
    add_case(
        "c2_late_c_dot_2p0_plus_half_plus_c_half",
        [(0, *factor_p2(base_e + 1)), (1, *factor_p2(base_e - 23))],
        c0_u32=f32_pow2_u32(base_e - 23),
    )
    add_case(
        "c2_late_c_dot_2p0_odd_plus_c_half",
        [(0, *factor_p2(base_e + 1)), (1, *factor_p2(base_e - 22))],
        c0_u32=f32_pow2_u32(base_e - 23),
    )
    add_case(
        "c2_late_c_pos_2p0_c_0p75",
        [(0, *factor_p2(base_e + 1))],
        c0_u32=f32_to_u32(1.5 * (2.0 ** (base_e - 23))),
    )
    add_case(
        "c2_late_c_neg_2p0_c_0p75",
        [(0, *factor_p2(base_e + 1, neg=True))],
        c0_u32=f32_to_u32(-1.5 * (2.0 ** (base_e - 23))),
    )
    add_case(
        "c2_late_c_pos_2p0_c_half_even",
        [(0, *factor_p2(base_e + 1))],
        c0_u32=f32_pow2_u32(base_e - 23),
    )
    add_case(
        "c2_late_c_neg_2p0_c_half_even",
        [(0, *factor_p2(base_e + 1, neg=True))],
        c0_u32=f32_pow2_u32(base_e - 23, neg=True),
    )

    # (d) Subnormals, min_exp_limit, signed zero, specials
    if is_f16:
        add_case("d_input_subnormal", [(0, 0x0001, f16_pow2(10))])  # 2^-24 * 2^10 = 2^-14
    else:
        add_case("d_input_subnormal", [(0, 0x0040, bf16_pow2(1))])  # 2^-127 * 2 = 2^-126
        for m in range(149, 154):
            ea = -(m // 2)
            eb = -m - ea
            add_case(
                f"d_min_exp_148_sub_m{m}",
                [(0, bf16_pow2(-74), bf16_pow2(-74)), (1, bf16_pow2(ea, neg=True), bf16_pow2(eb))],
            )
        add_case(
            "d_min_exp_149_plus_2x150",
            [
                (0, bf16_pow2(-74), bf16_pow2(-75)),
                (1, bf16_pow2(-75), bf16_pow2(-75)),
                (2, bf16_pow2(-75), bf16_pow2(-75)),
            ],
        )
    add_case("d_c_subnormal_2m127", [], c0_u32=0x00400000)
    add_case("d_c_subnormal_2m149", [], c0_u32=0x00000001)
    add_case("d_sz_pos0_plus_pos0", [(0, 0x0000, one_tok)], c0_u32=0x00000000)
    add_case("d_sz_pos0_plus_neg0", [(0, 0x0000, one_tok)], c0_u32=0x80000000)
    add_case("d_sz_neg0_plus_neg0", [(k, 0x8000, one_tok) for k in range(16)], c0_u32=0x80000000)
    add_case(
        "d_sz_1_minus_1_plus_neg0",
        [(0, one_tok, one_tok), (1, (one_tok | 0x8000), one_tok)],
        c0_u32=0x80000000,
    )
    inf_tok = 0x7C00 if is_f16 else 0x7F80
    ninf_tok = 0xFC00 if is_f16 else 0xFF80
    add_case("d_spec_zero_mul_inf", [(0, 0x0000, inf_tok)], c0_u32=0x00000000)
    add_case("d_spec_inf_minus_inf", [(0, one_tok, inf_tok), (1, one_tok, ninf_tok)], c0_u32=0x00000000)
    add_case("d_spec_inf_plus_c_ninf", [(0, one_tok, inf_tok)], c0_u32=0xFF800000)
    add_case("d_spec_c_qnan", [], c0_u32=0x7FC01234)
    return cases


def _build_mxfp8_discriminators() -> list[tuple[str, list[list[int]]]]:
    """Build structured HPEC discriminators (a1)..(e1) for MXFP8 m16n8k32."""
    cases: list[tuple[str, list[list[int]]]] = []

    def add_case(
        name: str,
        terms: list[tuple[int, int, int]],
        c0_u32: int = 0,
        sfa_byte: int = 127,
        sfb_byte: int = 127,
    ) -> None:
        a = [0] * 32
        b = [0] * 32
        for k, av, bv in terms:
            a[k] = av
            b[k] = bv
        cases.append((name, _pack_quad0_case("mxfp8", a, b, c0_u32, sfa_byte, sfb_byte)))

    # Anchor 1.0 = 2^16 * 2^-16 (sfa=111, sfb=127), allowing exact 2^{-s} down to s=34 (2^-18)!
    sfa_1 = 111
    sfb_1 = 127

    # (a1) neab sweep s=23..30
    for s in range(23, 31):
        terms: list[tuple[int, int, int]] = [(0, *factor_e4m3_pow2(16))]
        if s == 23:
            terms.append((1, *factor_e4m3_pow2(16 - 23)))
        else:
            pos = 1
            for j in range(24, s):
                terms.append((pos, *factor_e4m3_pow2(16 - j)))
                pos += 1
            terms.append((pos, *factor_e4m3_pow2(16 - s)))
            terms.append((pos + 1, *factor_e4m3_pow2(16 - s)))
        add_case(f"a1_neab_ladder_s{s}", terms, sfa_byte=sfa_1, sfb_byte=sfb_1)

        add_case(
            f"a1_neab_sub_s{s}",
            [
                (0, *factor_e4m3_pow2(16)),
                (1, *factor_e4m3_pow2(16 - 23)),
                (2, *factor_e4m3_pow2(16 - s, neg=True)),
            ],
            sfa_byte=sfa_1,
            sfb_byte=sfb_1,
        )
        if s >= 24:
            add_case(
                f"a1_p2_sub_s{s}",
                [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(16 - s, neg=True))],
                sfa_byte=sfa_1,
                sfb_byte=sfb_1,
            )
        if s >= 25:
            add_case(
                f"a1_tie_break_s{s}",
                [
                    (0, *factor_e4m3_pow2(16)),
                    (1, *factor_e4m3_pow2(16 - 24)),
                    (2, *factor_e4m3_pow2(16 - s)),
                ],
                sfa_byte=sfa_1,
                sfb_byte=sfb_1,
            )

    for s, cnt in ((23, 1), (24, 2), (25, 4), (26, 8), (27, 16)):
        terms = [(0, *factor_e4m3_pow2(16))] + [(k + 1, *factor_e4m3_pow2(16 - s)) for k in range(cnt)]
        add_case(f"a1_neab_equal_s{s}", terms, sfa_byte=sfa_1, sfb_byte=sfb_1)

    # (a2) denorm_prd: 2.0*2^15 (e_a+e_b=16? use 2^8*2^7=2^15 vs 1.5*2^7 * 1.5*2^7 = 2.25*2^14!)
    # Scaled by sfa=113 (2^-14), sfb=127: 2.0 = 2^8 * 2^7 * 2^-14 (e_a+e_b=15 -> norm 15),
    # 2.25 = (1.5*2^7) * (1.5*2^7) * 2^-14 (e_a+e_b=14, norm 15)!
    for s in range(23, 30):
        tail: list[tuple[int, int, int]] = []
        pos = 1
        for j in range(23, s):
            tail.append((pos, *factor_e4m3_pow2(14 - j)))
            pos += 1
        tail.append((pos, *factor_e4m3_pow2(14 - s)))
        tail.append((pos + 1, *factor_e4m3_pow2(14 - s)))
        add_case(
            f"a2_denorm_2p0_s{s}",
            [(0, e4m3_pow2(8), e4m3_pow2(7))] + tail,
            sfa_byte=113,
            sfb_byte=127,
        )
        add_case(
            f"a2_denorm_2p25_s{s}",
            [(0, e4m3_1p5_pow2(7), e4m3_1p5_pow2(7))] + tail,
            sfa_byte=113,
            sfb_byte=127,
        )

    # (b1) Final rounding mode (RZ / RNE / RD / RU) with C = 0
    for sign_name, neg in (("pos", False), ("neg", True)):
        # 2.0 (sfa=112 -> 2^-15 so 2^16*2^-15 = 2.0)
        add_case(
            f"b1_rnd_{sign_name}_2p0_half_even",
            [(0, *factor_e4m3_pow2(16, neg=neg)), (1, *factor_e4m3_pow2(-8, neg=neg))],
            sfa_byte=112,
        )
        add_case(
            f"b1_rnd_{sign_name}_2p0_0p75",
            [
                (0, *factor_e4m3_pow2(16, neg=neg)),
                (1, *factor_e4m3_pow2(-8, neg=neg)),
                (2, *factor_e4m3_pow2(-9, neg=neg)),
            ],
            sfa_byte=112,
        )
        add_case(
            f"b1_rnd_{sign_name}_2p0_half_odd",
            [
                (0, *factor_e4m3_pow2(16, neg=neg)),
                (1, *factor_e4m3_pow2(-7, neg=neg)),
                (2, *factor_e4m3_pow2(-8, neg=neg)),
            ],
            sfa_byte=112,
        )
        # 1.0 (sfa=111 -> 2^-16)
        add_case(
            f"b1_rnd_{sign_name}_1p0_half_even",
            [(0, *factor_e4m3_pow2(16, neg=neg)), (1, *factor_e4m3_pow2(-8, neg=neg))],
            sfa_byte=111,
        )
        add_case(
            f"b1_rnd_{sign_name}_1p0_half_odd",
            [
                (0, *factor_e4m3_pow2(16, neg=neg)),
                (1, *factor_e4m3_pow2(-7, neg=neg)),
                (2, *factor_e4m3_pow2(-8, neg=neg)),
            ],
            sfa_byte=111,
        )
        add_case(
            f"b1_rnd_{sign_name}_1p0_0p75",
            [
                (0, *factor_e4m3_pow2(16, neg=neg)),
                (1, *factor_e4m3_pow2(-8, neg=neg)),
                (2, *factor_e4m3_pow2(-9, neg=neg)),
            ],
            sfa_byte=111,
        )

    # (b2) Alignment sticky-bit deep shifts s=31..34
    for s in (31, 32, 33, 34):
        add_case(
            f"b2_sticky_deep_sub_s{s}",
            [
                (0, *factor_e4m3_pow2(16)),
                (1, *factor_e4m3_pow2(16 - 23)),
                (2, *factor_e4m3_pow2(16 - s, neg=True)),
            ],
            sfa_byte=111,
        )
        add_case(
            f"b2_sticky_deep_tie_s{s}",
            [
                (0, *factor_e4m3_pow2(16)),
                (1, *factor_e4m3_pow2(16 - 24)),
                (2, *factor_e4m3_pow2(16 - s)),
            ],
            sfa_byte=111,
        )

    # (c1) Pairwise K-grouping for g = 2, 4, 8, 16
    for g in (2, 4, 8, 16):
        add_case(
            f"c1_kgrp_cancel_g{g}_adj",
            [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(16, neg=True)), (g, *factor_e4m3_pow2(-18))],
        )
        add_case(
            f"c1_kgrp_cancel_g{g}_split",
            [(0, *factor_e4m3_pow2(16)), (g, *factor_e4m3_pow2(16, neg=True)), (1, *factor_e4m3_pow2(-18))],
        )
        add_case(
            f"c1_kgrp_cancel_g{g}_early_eps",
            [(0, *factor_e4m3_pow2(-18)), (g, *factor_e4m3_pow2(16)), (g + 1, *factor_e4m3_pow2(16, neg=True))],
        )
        add_case(
            f"c1_kgrp_twostep_g{g}",
            [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(-8)), (g, *factor_e4m3_pow2(-8))],
            sfa_byte=111,
        )

    # (c2) C placement & late-C rounding
    add_case(
        "c2_c_cancel_first_half",
        [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(16, neg=True))],
        c0_u32=f32_pow2_u32(-18),
    )
    add_case(
        "c2_c_cancel_second_half",
        [(16, *factor_e4m3_pow2(16)), (17, *factor_e4m3_pow2(16, neg=True))],
        c0_u32=f32_pow2_u32(-18),
    )
    add_case(
        "c2_c_cancels_p0",
        [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(-18))],
        c0_u32=f32_pow2_u32(16, neg=True),
    )
    add_case(
        "c2_c_fused_extrabit",
        [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(-8))],
        c0_u32=f32_pow2_u32(-24),
        sfa_byte=111,
    )
    add_case(
        "c2_c_dominant_extrabit",
        [(0, *factor_e4m3_pow2(-8)), (1, *factor_e4m3_pow2(-8))],
        c0_u32=f32_pow2_u32(0),
        sfa_byte=111,
    )
    add_case(
        "c2_late_c_dot_2p0_plus_half_plus_c_half",
        [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(-8))],
        c0_u32=f32_pow2_u32(-23),
        sfa_byte=112,
    )
    add_case(
        "c2_late_c_dot_2p0_odd_plus_c_half",
        [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(-7))],
        c0_u32=f32_pow2_u32(-23),
        sfa_byte=112,
    )
    add_case(
        "c2_late_c_pos_2p0_c_0p75",
        [(0, *factor_e4m3_pow2(16))],
        c0_u32=f32_to_u32(1.5 * (2.0**-23)),
        sfa_byte=112,
    )
    add_case(
        "c2_late_c_neg_2p0_c_0p75",
        [(0, *factor_e4m3_pow2(16, neg=True))],
        c0_u32=f32_to_u32(-1.5 * (2.0**-23)),
        sfa_byte=112,
    )
    add_case(
        "c2_late_c_pos_2p0_c_half_even",
        [(0, *factor_e4m3_pow2(16))],
        c0_u32=f32_pow2_u32(-23),
        sfa_byte=112,
    )
    add_case(
        "c2_late_c_neg_2p0_c_half_even",
        [(0, *factor_e4m3_pow2(16, neg=True))],
        c0_u32=f32_pow2_u32(-23, neg=True),
        sfa_byte=112,
    )

    # (d) Subnormals, min_exp_limit, signed zero, specials
    add_case("d_input_subnormal", [(0, 0x01, 0x38)])  # 2^-9 * 1.0
    for m in range(149, 154):
        # scale = 2^-164 (sfa=0 -> 2^-127, sfb=90 -> 2^-37); 2^16*2^-164 = 2^-148
        add_case(
            f"d_min_exp_148_sub_m{m}",
            [(0, *factor_e4m3_pow2(16)), (1, *factor_e4m3_pow2(16 - (m - 148), neg=True))],
            sfa_byte=0,
            sfb_byte=90,
        )
    add_case("d_c_subnormal_2m127", [], c0_u32=0x00400000)
    add_case("d_c_subnormal_2m149", [], c0_u32=0x00000001)
    add_case("d_sz_pos0_plus_pos0", [(0, 0x00, 0x38)], c0_u32=0x00000000)
    add_case("d_sz_pos0_plus_neg0", [(0, 0x00, 0x38)], c0_u32=0x80000000)
    add_case("d_sz_neg0_plus_neg0", [(k, 0x80, 0x38) for k in range(32)], c0_u32=0x80000000)
    add_case("d_sz_1_minus_1_plus_neg0", [(0, 0x38, 0x38), (1, 0xB8, 0x38)], c0_u32=0x80000000)
    add_case("d_spec_c_qnan", [], c0_u32=0x7FC01234)

    # (e1) MXFP8 ue8m0 staging
    add_case("e1_opposing_254_0", [(0, 0x38, 0x38)], sfa_byte=254, sfb_byte=0)
    add_case("e1_super_fp32_198_198_sub_e4m3", [(0, 0x01, 0x01)], sfa_byte=198, sfb_byte=198)
    add_case("e1_sub_fp32_0_100_448_1term", [(0, 0x7E, 0x7E)], sfa_byte=0, sfb_byte=100)
    add_case("e1_sub_fp32_0_100_448_32terms", [(k, 0x7E, 0x7E) for k in range(32)], sfa_byte=0, sfb_byte=100)
    add_case("e1_super_fp32_zero_dot_c1", [], c0_u32=f32_pow2_u32(0), sfa_byte=200, sfb_byte=200)
    add_case("e1_max_scale_zero_dot_c1", [], c0_u32=f32_pow2_u32(0), sfa_byte=254, sfb_byte=254)
    add_case("e1_min_scale_zero_dot_c1", [], c0_u32=f32_pow2_u32(0), sfa_byte=0, sfb_byte=0)
    add_case("e1_nan_sfa_nonzero_ab", [(0, 0x38, 0x38)], c0_u32=f32_pow2_u32(0), sfa_byte=0xFF, sfb_byte=127)
    add_case("e1_nan_sfa_zero_ab", [], c0_u32=f32_pow2_u32(0), sfa_byte=0xFF, sfb_byte=127)
    add_case("e1_nan_sfb_zero_ab", [], c0_u32=f32_pow2_u32(0), sfa_byte=127, sfb_byte=0xFF)
    add_case("e1_nan_e4m3_nonzero_b", [(0, 0x7F, 0x38)], c0_u32=f32_pow2_u32(0))
    add_case("e1_nan_e4m3_zero_b", [(0, 0x7F, 0x00)], c0_u32=f32_pow2_u32(0))
    return cases


def _build_nvfp4_discriminators() -> list[tuple[str, list[list[int]]]]:
    """Build structured HPEC discriminators (a1)..(e2) for NVFP4 m16n8k64."""
    cases: list[tuple[str, list[list[int]]]] = []

    def add_case(
        name: str,
        sbs: list[tuple[int, list[int], list[int], int, int]],
        c0_u32: int = 0,
    ) -> None:
        """Each item in `sbs` is `(sb_idx, a_nibs_16, b_nibs_16, sfa_u8, sfb_u8)`."""
        a = [0] * 64
        b = [0] * 64
        sfa_b = [0x38, 0x38, 0x38, 0x38]
        sfb_b = [0x38, 0x38, 0x38, 0x38]
        for sb_idx, an, bn, sa, sb in sbs:
            assert len(an) == 16 and len(bn) == 16
            a[sb_idx * 16 : (sb_idx + 1) * 16] = an
            b[sb_idx * 16 : (sb_idx + 1) * 16] = bn
            sfa_b[sb_idx] = sa
            sfb_b[sb_idx] = sb
        cases.append(
            (name, _pack_quad0_case("nvfp4", a, b, c0_u32, pack_u8x4(*sfa_b), pack_u8x4(*sfb_b)))
        )

    def one_term_sb(a_nib: int, b_nib: int) -> tuple[list[int], list[int]]:
        an = [0] * 16
        bn = [0] * 16
        an[0] = a_nib
        bn[0] = b_nib
        return an, bn

    # Anchor 2^16 = sb0 (1*1, sfa0=2^8, sfb0=2^8); tiny subblocks use factor_ue4m3_pow2(16-s) (valid s=0..34!)
    sa_hi, sb_hi = factor_ue4m3_pow2(16)

    # (a1) Inter-subblock neab sweep s=23..30
    for s in range(23, 31):
        if s == 23:
            sa_lo, sb_lo = factor_ue4m3_pow2(16 - 23)
            add_case(
                "a1_neab_ladder_s23",
                [(0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0x2, 0x2), sa_lo, sb_lo)],
            )
        else:
            sa_lo, sb_lo = factor_ue4m3_pow2(16 - s)
            an1, bn1 = nvfp4_subblock_for_int((1 << (s - 23)) - 1)
            an2, bn2 = nvfp4_subblock_for_int(1)
            add_case(
                f"a1_neab_ladder_s{s}",
                [
                    (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
                    (1, an1, bn1, sa_lo, sb_lo),
                    (2, an2, bn2, sa_lo, sb_lo),
                ],
            )
        # Sub probe: (2^16 + 2^{16-23}) - 2^{16-s}
        sa_u, sb_u = factor_ue4m3_pow2(16 - 23)
        sa_s, sb_s = factor_ue4m3_pow2(16 - s)
        add_case(
            f"a1_neab_sub_s{s}",
            [
                (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
                (1, *one_term_sb(0x2, 0x2), sa_u, sb_u),
                (2, *one_term_sb(0xA, 0x2), sa_s, sb_s),
            ],
        )
        if s >= 24:
            add_case(
                f"a1_p2_sub_s{s}",
                [(0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0xA, 0x2), sa_s, sb_s)],
            )
        if s >= 25:
            sa_h, sb_h = factor_ue4m3_pow2(16 - 24)
            add_case(
                f"a1_tie_break_s{s}",
                [
                    (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
                    (1, *one_term_sb(0x2, 0x2), sa_h, sb_h),
                    (2, *one_term_sb(0x2, 0x2), sa_s, sb_s),
                ],
            )

    # Equal-term inter-subblock neab s=23, 24 (2 subblocks), s=25 (3 subblocks: 2+1+1)
    add_case(
        "a1_neab_equal_s23",
        [(0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 23))],
    )
    add_case(
        "a1_neab_equal_s24",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 24)),
            (2, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 24)),
        ],
    )
    add_case(
        "a1_neab_equal_s25",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (1, *one_term_sb(0x4, 0x2), *factor_ue4m3_pow2(16 - 25)),
            (2, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 25)),
            (3, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 25)),
        ],
    )

    # (a2) denorm_prd: 2.0*2^16 (2*1 * 2^16) vs 2.25*2^16 (1.5*1.5 * 2^16)
    for s in range(23, 30):
        sa_lo, sb_lo = factor_ue4m3_pow2(16 - s)
        an1, bn1 = nvfp4_subblock_for_int((1 << (s - 22)) - 1)
        an2, bn2 = nvfp4_subblock_for_int(1)
        add_case(
            f"a2_denorm_2p0_s{s}",
            [(0, *one_term_sb(0x4, 0x2), sa_hi, sb_hi), (1, an1, bn1, sa_lo, sb_lo), (2, an2, bn2, sa_lo, sb_lo)],
        )
        add_case(
            f"a2_denorm_2p25_s{s}",
            [(0, *one_term_sb(0x3, 0x3), sa_hi, sb_hi), (1, an1, bn1, sa_lo, sb_lo), (2, an2, bn2, sa_lo, sb_lo)],
        )

    # (b1) Final rounding mode (RZ / RNE / RD / RU) with C = 0
    for sign_name, neg in (("pos", False), ("neg", True)):
        n1 = 0xA if neg else 0x2
        n2 = 0xC if neg else 0x4
        n1p5 = 0xB if neg else 0x3
        add_case(
            f"b1_rnd_{sign_name}_2p0_half_even",
            [(0, *one_term_sb(n2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(n1, 0x2), *factor_ue4m3_pow2(-7))],
        )
        add_case(
            f"b1_rnd_{sign_name}_2p0_0p75",
            [(0, *one_term_sb(n2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(n1p5, 0x2), *factor_ue4m3_pow2(-7))],
        )
        add_case(
            f"b1_rnd_{sign_name}_2p0_half_odd",
            [(0, *one_term_sb(n2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(n1p5, 0x2), *factor_ue4m3_pow2(-6))],
        )
        add_case(
            f"b1_rnd_{sign_name}_1p0_half_even",
            [(0, *one_term_sb(n1, 0x2), sa_hi, sb_hi), (1, *one_term_sb(n1, 0x2), *factor_ue4m3_pow2(-8))],
        )
        add_case(
            f"b1_rnd_{sign_name}_1p0_half_odd",
            [(0, *one_term_sb(n1, 0x2), sa_hi, sb_hi), (1, *one_term_sb(n1p5, 0x2), *factor_ue4m3_pow2(-7))],
        )
        add_case(
            f"b1_rnd_{sign_name}_1p0_0p75",
            [(0, *one_term_sb(n1, 0x2), sa_hi, sb_hi), (1, *one_term_sb(n1p5, 0x2), *factor_ue4m3_pow2(-8))],
        )

    # (b2) Alignment sticky deep shifts s=31..34
    for s in (31, 32, 33, 34):
        add_case(
            f"b2_sticky_deep_sub_s{s}",
            [
                (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
                (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 23)),
                (2, *one_term_sb(0xA, 0x2), *factor_ue4m3_pow2(16 - s)),
            ],
        )
        add_case(
            f"b2_sticky_deep_tie_s{s}",
            [
                (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
                (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - 24)),
                (2, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(16 - s)),
            ],
        )

    # (c1) & (e2) Intra/Inter subblock grouping & cancellation
    sa_eps, sb_eps = 0x01, 0x01  # 2^-18
    an_cancel = [0x7, 0xF] + [0] * 14
    bn_cancel = [0x7, 0x7] + [0] * 14
    add_case(
        "e2_intra_sb_cancel_sb1",
        [(0, *one_term_sb(0x1, 0x1), 0x01, 0x01), (1, an_cancel, bn_cancel, 0x7E, 0x7E)],
    )
    add_case(
        "e2_intra_sb_cancel_sb0",
        [(0, an_cancel, bn_cancel, 0x7E, 0x7E), (1, *one_term_sb(0x1, 0x1), 0x01, 0x01)],
    )
    add_case(
        "c1_sb_cancel_01_eps2",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (1, *one_term_sb(0xA, 0x2), sa_hi, sb_hi),
            (2, *one_term_sb(0x2, 0x2), sa_eps, sb_eps),
        ],
    )
    add_case(
        "c1_sb_cancel_02_eps1",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (1, *one_term_sb(0x2, 0x2), sa_eps, sb_eps),
            (2, *one_term_sb(0xA, 0x2), sa_hi, sb_hi),
        ],
    )
    add_case(
        "c1_sb_cancel_12_eps0",
        [
            (0, *one_term_sb(0x2, 0x2), sa_eps, sb_eps),
            (1, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (2, *one_term_sb(0xA, 0x2), sa_hi, sb_hi),
        ],
    )
    add_case(
        "c1_sb_cancel_01_eps3",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (1, *one_term_sb(0xA, 0x2), sa_hi, sb_hi),
            (3, *one_term_sb(0x2, 0x2), sa_eps, sb_eps),
        ],
    )
    add_case(
        "c1_sb_twostep_01_2",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8)),
            (2, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8)),
        ],
    )
    add_case(
        "c1_sb_twostep_02_1",
        [
            (0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi),
            (2, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8)),
            (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8)),
        ],
    )

    # (c2) C placement & late-C rounding
    add_case(
        "c2_c_cancel_first_half",
        [(0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0xA, 0x2), sa_hi, sb_hi)],
        c0_u32=f32_pow2_u32(-18),
    )
    add_case(
        "c2_c_cancel_second_half",
        [(2, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (3, *one_term_sb(0xA, 0x2), sa_hi, sb_hi)],
        c0_u32=f32_pow2_u32(-18),
    )
    add_case(
        "c2_c_cancels_p0",
        [(0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0x2, 0x2), sa_eps, sb_eps)],
        c0_u32=f32_pow2_u32(16, neg=True),
    )
    add_case(
        "c2_c_fused_extrabit",
        [(0, *one_term_sb(0x2, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8))],
        c0_u32=f32_pow2_u32(-8),
    )
    add_case(
        "c2_c_dominant_extrabit",
        [
            (0, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8)),
            (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-8)),
        ],
        c0_u32=f32_pow2_u32(16),
    )
    add_case(
        "c2_late_c_dot_2p0_plus_half_plus_c_half",
        [(0, *one_term_sb(0x4, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0x2, 0x2), *factor_ue4m3_pow2(-7))],
        c0_u32=f32_pow2_u32(-7),
    )
    add_case(
        "c2_late_c_dot_2p0_odd_plus_c_half",
        [(0, *one_term_sb(0x4, 0x2), sa_hi, sb_hi), (1, *one_term_sb(0x4, 0x2), *factor_ue4m3_pow2(-7))],
        c0_u32=f32_pow2_u32(-7),
    )
    add_case(
        "c2_late_c_pos_2p0_c_0p75",
        [(0, *one_term_sb(0x4, 0x2), 0x38, 0x38)],
        c0_u32=f32_to_u32(1.5 * (2.0**-23)),
    )
    add_case(
        "c2_late_c_neg_2p0_c_0p75",
        [(0, *one_term_sb(0xC, 0x2), 0x38, 0x38)],
        c0_u32=f32_to_u32(-1.5 * (2.0**-23)),
    )
    add_case(
        "c2_late_c_pos_2p0_c_half_even",
        [(0, *one_term_sb(0x4, 0x2), 0x38, 0x38)],
        c0_u32=f32_pow2_u32(-23),
    )
    add_case(
        "c2_late_c_neg_2p0_c_half_even",
        [(0, *one_term_sb(0xC, 0x2), 0x38, 0x38)],
        c0_u32=f32_pow2_u32(-23, neg=True),
    )

    # (d) & (e2) Subnormals, signed zero, NaN scales
    add_case("d_input_subnormal", [(0, *one_term_sb(0x2, 0x2), 0x01, 0x38)])  # ue4m3 subnormal 2^-9
    add_case("d_c_subnormal_2m127", [], c0_u32=0x00400000)
    add_case("d_c_subnormal_2m149", [], c0_u32=0x00000001)
    add_case("d_sz_pos0_plus_pos0", [(0, *one_term_sb(0x0, 0x2), 0x38, 0x38)], c0_u32=0x00000000)
    add_case("d_sz_pos0_plus_neg0", [(0, *one_term_sb(0x0, 0x2), 0x38, 0x38)], c0_u32=0x80000000)
    add_case(
        "d_sz_neg0_plus_neg0",
        [(sb, [0x8] * 16, [0x2] * 16, 0x38, 0x38) for sb in range(4)],
        c0_u32=0x80000000,
    )
    an_1m1 = [0x2, 0xA] + [0] * 14
    bn_1m1 = [0x2, 0x2] + [0] * 14
    add_case("d_sz_1_minus_1_plus_neg0", [(0, an_1m1, bn_1m1, 0x38, 0x38)], c0_u32=0x80000000)
    add_case("d_spec_c_qnan", [], c0_u32=0x7FC01234)
    add_case("e2_ue4m3_subnormal_2m20", [(0, *one_term_sb(0x1, 0x1), 0x01, 0x01)])
    add_case("e2_ue4m3_zero_scale", [(0, *one_term_sb(0x7, 0x7), 0x00, 0x38)], c0_u32=f32_pow2_u32(0))
    add_case("e2_nan_sfa_nonzero_ab", [(0, *one_term_sb(0x2, 0x2), 0x7F, 0x38)], c0_u32=f32_pow2_u32(0))
    add_case("e2_nan_sfa_zero_ab", [(0, [0] * 16, [0] * 16, 0x7F, 0x38)], c0_u32=f32_pow2_u32(0))
    add_case("e2_nan_sfb_zero_ab", [(0, [0] * 16, [0] * 16, 0x38, 0x7F)], c0_u32=f32_pow2_u32(0))
    add_case(
        "e2_nan_dead_sb1_live_sb0",
        [(0, *one_term_sb(0x2, 0x2), 0x38, 0x38), (1, [0] * 16, [0] * 16, 0x7F, 0x38)],
        c0_u32=f32_pow2_u32(0),
    )
    add_case("e2_nan_sfb_with_zero_sfa", [(0, *one_term_sb(0x2, 0x2), 0x00, 0x7F)], c0_u32=f32_pow2_u32(0))
    add_case("e2_ue4m3_high_bit_0xff", [(0, *one_term_sb(0x2, 0x2), 0xFF, 0x38)], c0_u32=f32_pow2_u32(0))
    return cases


def _build_stress_cases(kind: str, count: int = 1000) -> list[list[list[int]]]:
    """Generate `count` deterministic-seed wide-exponent signed-cancellation stress cases."""
    seed_map = {"bf16": 0x51A0_BF16, "f16": 0x51A0_0F16, "mxfp8": 0x51A0_0E43, "nvfp4": 0x51A0_0E21}
    rng = random.Random(seed_map[kind])
    out: list[list[list[int]]] = []

    def rand_c(anchor_exp: int, mode: int) -> int:
        if mode == 0:
            return 0
        if mode == 1:
            # Close to anchor with fractional bits
            e = max(-126, min(120, anchor_exp + rng.randint(-26, 2)))
            s = rng.choice((0, 0x80000000))
            frac = rng.randint(0, 0x7FFFFF)
            return s | ((e + 127) << 23) | frac
        if mode == 2:
            # Exact canceling C near anchor
            e = max(-126, min(120, anchor_exp))
            s = rng.choice((0, 0x80000000))
            return s | ((e + 127) << 23) | (rng.randint(0, 15) << 19)
        # Tiny or subnormal C
        if rng.random() < 0.25:
            return rng.choice((0x00400000, 0x00000001, 0x80000000, 0x007FFFFF))
        e = max(-126, min(120, anchor_exp - rng.randint(20, 32)))
        return rng.choice((0, 0x80000000)) | ((e + 127) << 23) | rng.randint(0, 0x7FFFFF)

    if kind == "bf16":
        for i in range(count):
            regime = i % 8
            a = [0] * 16
            b = [0] * 16
            anchor = rng.randint(-20, 20)
            if regime in (0, 1, 2):
                # Wide-exponent signed cancellation + tail spanning 22..32 bits
                ea = anchor // 2
                eb = anchor - ea
                m0 = rng.randint(0, 127)
                a0 = ((ea + 127) << 7) | m0
                b0 = ((eb + 127) << 7) | rng.randint(0, 127)
                idx_p, idx_n = rng.sample(range(16), 2)
                a[idx_p], b[idx_p] = a0, b0
                a[idx_n], b[idx_n] = a0 ^ 0x8000, b0
                for k in range(16):
                    if k in (idx_p, idx_n):
                        continue
                    shift = rng.randint(0, 32)
                    e = anchor - shift
                    neg = rng.choice((False, True))
                    a[k] = ((1 if neg else 0) << 15) | ((max(-126, min(126, e // 2)) + 127) << 7) | rng.randint(0, 127)
                    b[k] = ((max(-126, min(126, e - e // 2)) + 127) << 7) | rng.randint(0, 127)
            elif regime in (3, 4):
                # Near-tie rounding & neab stress
                a[0], b[0] = bf16_pow2(anchor), bf16_pow2(0)
                if regime == 4:
                    a[0], b[0] = bf16_1p5_pow2(anchor // 2), bf16_1p5_pow2(anchor - anchor // 2)
                for k in range(1, 16):
                    shift = rng.randint(22, 29)
                    neg = rng.choice((False, True))
                    a[k] = bf16_pow2(anchor - shift, neg=neg)
                    b[k] = bf16_pow2(0)
            elif regime == 5:
                # Subnormal / min_exp_limit cluster
                for k in range(16):
                    if rng.random() < 0.35:
                        a[k] = rng.randint(1, 0x007F) | rng.choice((0, 0x8000))
                        b[k] = bf16_pow2(rng.randint(-4, 6))
                    else:
                        ea = rng.randint(-76, -63)
                        eb = rng.randint(-76, -63)
                        a[k] = bf16_pow2(ea, neg=rng.choice((False, True))) | rng.randint(0, 15)
                        b[k] = bf16_pow2(eb) | rng.randint(0, 15)
                anchor = -140
            else:
                # Dense random mixed-sign multi-scale dot
                for k in range(16):
                    e = anchor - rng.randint(0, 30)
                    neg = rng.choice((False, True))
                    a[k] = ((1 if neg else 0) << 15) | ((max(-126, min(126, e // 2)) + 127) << 7) | rng.randint(0, 127)
                    b[k] = ((max(-126, min(126, e - e // 2)) + 127) << 7) | rng.randint(0, 127)
            c0 = rand_c(anchor, i % 4)
            out.append(_pack_quad0_case("bf16", a, b, c0))

    elif kind == "f16":
        for i in range(count):
            regime = i % 8
            a = [0] * 16
            b = [0] * 16
            anchor = rng.randint(2, 14)
            if regime in (0, 1, 2):
                # Wide-exponent signed cancellation + tail
                ea = max(-14, min(14, anchor // 2))
                eb = max(-14, min(14, anchor - ea))
                a0 = ((ea + 15) << 10) | rng.randint(0, 1023)
                b0 = ((eb + 15) << 10) | rng.randint(0, 1023)
                idx_p, idx_n = rng.sample(range(16), 2)
                a[idx_p], b[idx_p] = a0, b0
                a[idx_n], b[idx_n] = a0 ^ 0x8000, b0
                for k in range(16):
                    if k in (idx_p, idx_n):
                        continue
                    e = max(-28, min(28, anchor - rng.randint(0, 30)))
                    av, bv = factor_f16_pow2_normal(e, neg=rng.choice((False, True)))
                    a[k] = av | rng.randint(0, 1023)
                    b[k] = bv | rng.randint(0, 1023)
            elif regime in (3, 4):
                av0, bv0 = factor_f16_pow2_normal(anchor)
                if regime == 4:
                    av0, bv0 = f16_1p5_pow2(anchor // 2), f16_1p5_pow2(anchor - anchor // 2)
                a[0], b[0] = av0, bv0
                for k in range(1, 16):
                    e = max(-28, anchor - rng.randint(22, 28))
                    a[k], b[k] = factor_f16_pow2_normal(e, neg=rng.choice((False, True)))
            elif regime == 5:
                # Subnormal F16 mixed with normal F16
                for k in range(16):
                    if rng.random() < 0.5:
                        a[k] = rng.randint(1, 0x03FF) | rng.choice((0, 0x8000))
                        b[k] = f16_pow2(rng.randint(-6, 12))
                    else:
                        a[k], b[k] = factor_f16_pow2_normal(rng.randint(-26, 10), neg=rng.choice((False, True)))
            else:
                for k in range(16):
                    e = max(-28, min(28, anchor - rng.randint(0, 29)))
                    av, bv = factor_f16_pow2_normal(e, neg=rng.choice((False, True)))
                    a[k] = av | rng.randint(0, 1023)
                    b[k] = bv | rng.randint(0, 1023)
            c0 = rand_c(anchor, i % 4)
            out.append(_pack_quad0_case("f16", a, b, c0))

    elif kind == "mxfp8":
        valid_e4m3 = [x for x in range(256) if (x & 0x7F) != 0x7F]
        for i in range(count):
            regime = i % 8
            a = [0] * 32
            b = [0] * 32
            sfa_b = rng.randint(100, 150)
            sfb_b = rng.randint(100, 150)
            if regime in (0, 1, 2):
                # Wide-exponent signed cancellation across K=32
                a0 = rng.choice((0x78, 0x7A, 0x7C, 0x7E))
                b0 = rng.choice((0x78, 0x7A, 0x7C, 0x7E))
                idx_p, idx_n = rng.sample(range(32), 2)
                a[idx_p], b[idx_p] = a0, b0
                a[idx_n], b[idx_n] = a0 ^ 0x80, b0
                for k in range(32):
                    if k in (idx_p, idx_n):
                        continue
                    e = rng.randint(-18, 16)
                    av, bv = factor_e4m3_pow2(e, neg=rng.choice((False, True)))
                    a[k] = av
                    b[k] = bv
            elif regime in (3, 4):
                # Near-tie & neab stress
                sfa_b, sfb_b = 111, 127
                a[0], b[0] = (e4m3_1p5_pow2(7), e4m3_1p5_pow2(7)) if regime == 4 else factor_e4m3_pow2(16)
                for k in range(1, 32):
                    e = 16 - rng.randint(22, 32)
                    a[k], b[k] = factor_e4m3_pow2(max(-18, e), neg=rng.choice((False, True)))
            elif regime == 5:
                # Extreme ue8m0 scale pairs (opposing, super-FP32, sub-FP32)
                sub = i % 3
                if sub == 0:
                    sfa_b, sfb_b = rng.randint(220, 254), rng.randint(0, 35)
                elif sub == 1:
                    sfa_b, sfb_b = rng.randint(190, 202), rng.randint(190, 202)
                else:
                    sfa_b, sfb_b = rng.randint(0, 15), rng.randint(95, 115)
                for k in range(32):
                    if sub == 1:
                        a[k] = rng.choice((0x00, 0x01, 0x81, 0x02, 0x82))
                        b[k] = rng.choice((0x00, 0x01, 0x02))
                    else:
                        a[k] = rng.choice(valid_e4m3)
                        b[k] = rng.choice(valid_e4m3)
            else:
                for k in range(32):
                    a[k] = rng.choice(valid_e4m3)
                    b[k] = rng.choice(valid_e4m3)
            eff_exp = (sfa_b - 127) + (sfb_b - 127) + 8
            c0 = rand_c(max(-120, min(115, eff_exp)), i % 4)
            out.append(_pack_quad0_case("mxfp8", a, b, c0, sfa_b, sfb_b))

    elif kind == "nvfp4":
        valid_ue4m3 = list(range(0x00, 0x7F))
        hi_ue4m3 = list(range(0x60, 0x7F))
        lo_ue4m3 = list(range(0x01, 0x20))
        for i in range(count):
            regime = i % 8
            a = [0] * 64
            b = [0] * 64
            sfa_b = [0x38] * 4
            sfb_b = [0x38] * 4
            if regime in (0, 1):
                # Inter-subblock wide-scale cancellation + tiny subblocks
                s_hi_a, s_hi_b = rng.choice(hi_ue4m3), rng.choice(hi_ue4m3)
                sb_p, sb_n = rng.sample(range(4), 2)
                sfa_b[sb_p] = sfa_b[sb_n] = s_hi_a
                sfb_b[sb_p] = sfb_b[sb_n] = s_hi_b
                for j in range(16):
                    na = rng.randint(0, 15)
                    nb = rng.randint(0, 15)
                    a[sb_p * 16 + j] = na
                    b[sb_p * 16 + j] = nb
                    a[sb_n * 16 + j] = na ^ 0x8
                    b[sb_n * 16 + j] = nb
                for sb in range(4):
                    if sb in (sb_p, sb_n):
                        continue
                    sfa_b[sb] = rng.choice(lo_ue4m3)
                    sfb_b[sb] = rng.choice(lo_ue4m3)
                    for j in range(16):
                        a[sb * 16 + j] = rng.randint(0, 15)
                        b[sb * 16 + j] = rng.randint(0, 15)
            elif regime == 2:
                # Intra-subblock exact cancellation at huge scale + tiny remaining subblocks
                sb_c = rng.randint(0, 3)
                sfa_b[sb_c] = rng.choice(hi_ue4m3)
                sfb_b[sb_c] = rng.choice(hi_ue4m3)
                for j in range(0, 16, 2):
                    na = rng.randint(0, 15)
                    nb = rng.randint(0, 15)
                    a[sb_c * 16 + j], b[sb_c * 16 + j] = na, nb
                    a[sb_c * 16 + j + 1], b[sb_c * 16 + j + 1] = na ^ 0x8, nb
                for sb in range(4):
                    if sb == sb_c:
                        continue
                    sfa_b[sb] = rng.choice(lo_ue4m3)
                    sfb_b[sb] = rng.choice(lo_ue4m3)
                    for j in range(16):
                        a[sb * 16 + j] = rng.randint(0, 15)
                        b[sb * 16 + j] = rng.randint(0, 15)
            elif regime in (3, 4):
                # Inter-subblock neab & near-tie rounding stress
                sfa_b[0], sfb_b[0] = factor_ue4m3_pow2(16)
                a[0], b[0] = (0x3, 0x3) if regime == 4 else (0x2, 0x2)
                for sb in range(1, 4):
                    e = 16 - rng.randint(22, 31)
                    sfa_b[sb], sfb_b[sb] = factor_ue4m3_pow2(max(-18, e))
                    for j in range(16):
                        a[sb * 16 + j] = rng.randint(0, 15)
                        b[sb * 16 + j] = rng.randint(0, 15)
            else:
                for sb in range(4):
                    sfa_b[sb] = rng.choice(valid_ue4m3)
                    sfb_b[sb] = rng.choice(valid_ue4m3)
                    for j in range(16):
                        a[sb * 16 + j] = rng.randint(0, 15)
                        b[sb * 16 + j] = rng.randint(0, 15)
            c0 = rand_c(rng.randint(-12, 16), i % 4)
            out.append(_pack_quad0_case("nvfp4", a, b, c0, pack_u8x4(*sfa_b), pack_u8x4(*sfb_b)))

    return out


def build_batch_inputs(kind: str, stress_count: int = 1000) -> tuple[list[str], list[list[list[int]]]]:
    """Return `(disc_names, all_cases)` where `all_cases[:len(disc_names)]` are discriminators
    and `all_cases[len(disc_names):]` are `stress_count` deterministic stress cases.
    """
    if kind in ("bf16", "f16"):
        disc = _build_bf16_or_f16_discriminators(kind)
    elif kind == "mxfp8":
        disc = _build_mxfp8_discriminators()
    elif kind == "nvfp4":
        disc = _build_nvfp4_discriminators()
    else:
        raise ValueError(f"unknown MmaKind `{kind}`")
    disc_names = [n for n, _ in disc]
    disc_cases = [c for _, c in disc]
    stress_cases = _build_stress_cases(kind, count=stress_count)
    return disc_names, disc_cases + stress_cases


def serialize_batch_input_bin(cases: list[list[list[int]]]) -> bytes:
    buf = bytearray(len(cases) * 32 * 48)
    off = 0
    for lanes in cases:
        for lw in lanes:
            struct.pack_into("<12I", buf, off, *lw)
            off += 48
    return bytes(buf)


def parse_batch_d0_outputs(out_bytes: bytes, n_cases: int) -> list[int]:
    """Extract lane-0 `d0` (D[0][0]) raw u32 word for each case in a batch output buffer."""
    assert len(out_bytes) == n_cases * 32 * 16
    return [struct.unpack_from("<I", out_bytes, idx * 512)[0] for idx in range(n_cases)]


def infer_hpec_summary(
    kind: str,
    sass_opcodes: list[str],
    disc_names: list[str],
    disc_d0: list[int],
    stress_total: int,
    stress_captured: int,
) -> dict[str, Any]:
    """Automatically infer Blackwell HPEC parameters from batch discriminator silicon outputs."""
    dmap: dict[str, int] = dict(zip(disc_names, disc_d0))
    dhex: dict[str, str] = {k: u32_hex(v) for k, v in dmap.items()}

    # Anchor f32 bits for 1.0*2^base_e and 2.0*2^base_e used in discriminators
    if kind == "bf16":
        base_e = 0
        one_u = f32_pow2_u32(0)
        two_u = f32_pow2_u32(1)
        m1_u = f32_pow2_u32(0, neg=True)
        m2_u = f32_pow2_u32(1, neg=True)
        two25_u = f32_to_u32(2.25)
        eps_u = f32_pow2_u32(-20)
        late_two_u = two_u
        late_m2_u = m2_u
    elif kind == "f16":
        base_e = 4
        one_u = f32_pow2_u32(4)
        two_u = f32_pow2_u32(5)
        m1_u = f32_pow2_u32(4, neg=True)
        m2_u = f32_pow2_u32(5, neg=True)
        two25_u = f32_to_u32(2.25 * 16.0)
        eps_u = f32_pow2_u32(-20)
        late_two_u = two_u
        late_m2_u = m2_u
    elif kind == "mxfp8":
        base_e = 0
        one_u = f32_pow2_u32(0)
        two_u = f32_pow2_u32(1)
        m1_u = f32_pow2_u32(0, neg=True)
        m2_u = f32_pow2_u32(1, neg=True)
        two25_u = f32_to_u32(2.25)
        eps_u = f32_pow2_u32(-18)
        late_two_u = two_u
        late_m2_u = m2_u
    else:  # nvfp4
        base_e = 16
        one_u = f32_pow2_u32(16)
        two_u = f32_pow2_u32(17)
        m1_u = f32_pow2_u32(16, neg=True)
        m2_u = f32_pow2_u32(17, neg=True)
        two25_u = f32_to_u32(2.25 * 65536.0)
        eps_u = f32_pow2_u32(-18)
        late_two_u = f32_pow2_u32(1)
        late_m2_u = f32_pow2_u32(1, neg=True)

    # (a1) neab inference
    neab_ladder = None
    for s in range(23, 31):
        if dmap.get(f"a1_neab_ladder_s{s}") == one_u + 1:
            neab_ladder = s - 23
    neab_equal = None
    for s in range(23, 28):
        key = f"a1_neab_equal_s{s}" if f"a1_neab_equal_s{s}" in dmap else f"a1_neab_equal_s{s}_with_c"
        if key in dmap and dmap[key] == one_u + 1:
            neab_equal = s - 23
    neab_sub = None
    for s in range(23, 31):
        if dmap.get(f"a1_neab_sub_s{s}") == one_u:
            neab_sub = s - 23

    # (a2) denorm_prd inference
    s_max_2p0 = None
    s_max_2p25 = None
    for s in range(23, 30):
        if dmap.get(f"a2_denorm_2p0_s{s}") == two_u + 1:
            s_max_2p0 = s
        if dmap.get(f"a2_denorm_2p25_s{s}") == two25_u + 1:
            s_max_2p25 = s
    denorm_prd = (
        (s_max_2p25 > s_max_2p0) if (s_max_2p0 is not None and s_max_2p25 is not None) else None
    )

    # (b1) Final rounding mode inference
    p_075 = dmap["b1_rnd_pos_2p0_0p75"]
    n_075 = dmap["b1_rnd_neg_2p0_0p75"]
    p_he = dmap["b1_rnd_pos_1p0_half_even"]
    n_he = dmap["b1_rnd_neg_1p0_half_even"]
    p_ho = dmap["b1_rnd_pos_1p0_half_odd"]
    n_ho = dmap["b1_rnd_neg_1p0_half_odd"]
    if p_075 == two_u and n_075 == m2_u:
        final_rounding = "RZ"
    elif p_075 == two_u + 1 and n_075 == m2_u + 1:
        if p_he == one_u and n_he == m1_u and p_ho == one_u + 2 and n_ho == m1_u + 2:
            final_rounding = "RNE"
        elif p_he == one_u + 1 and n_he == m1_u + 1:
            final_rounding = "RNA"
        else:
            final_rounding = "RN_variant"
    elif p_075 == two_u and n_075 == m2_u + 1:
        final_rounding = "RD"
    elif p_075 == two_u + 1 and n_075 == m2_u:
        final_rounding = "RU"
    else:
        final_rounding = "unknown"

    # (b2) Alignment sticky bit inference
    sticky_detected = False
    if neab_ladder is not None:
        for s in range(23 + neab_ladder + 1, 37):
            sub_k = f"a1_neab_sub_s{s}" if f"a1_neab_sub_s{s}" in dmap else f"b2_sticky_deep_sub_s{s}"
            tie_k = f"a1_tie_break_s{s}" if f"a1_tie_break_s{s}" in dmap else f"b2_sticky_deep_tie_s{s}"
            if sub_k in dmap and dmap[sub_k] == one_u:
                sticky_detected = True
            if tie_k in dmap and dmap[tie_k] == one_u + 1:
                sticky_detected = True

    # (c1) Pairwise K-grouping inference
    k_grouping: dict[str, Any] = {}
    if kind == "nvfp4":
        intra_ok = dmap["e2_intra_sb_cancel_sb1"] == f32_pow2_u32(-20)
        sb01_eps2 = dmap["c1_sb_cancel_01_eps2"] == eps_u
        sb02_eps1 = dmap["c1_sb_cancel_02_eps1"] == eps_u
        sb12_eps0 = dmap["c1_sb_cancel_12_eps0"] == eps_u
        twostep_01_2 = dmap["c1_sb_twostep_01_2"] == one_u + 1
        k_grouping = {
            "intra_subblock_exact_cancel": intra_ok,
            "sb01_cancel_before_sb2": sb01_eps2,
            "sb02_cancel_before_sb1": sb02_eps1,
            "sb12_cancel_before_sb0": sb12_eps0,
            "inter_subblock_twostep_fused": twostep_01_2,
            "inferred": (
                "subblock_16_then_pair_2sb"
                if (intra_ok and sb01_eps2 and not sb02_eps1)
                else ("subblock_16_then_all_4sb" if (intra_ok and not sb01_eps2) else "custom")
            ),
        }
    else:
        boundaries = (2, 4, 8) if kind in ("bf16", "f16") else (2, 4, 8, 16)
        cancel_survived = {str(g): (dmap[f"c1_kgrp_cancel_g{g}_adj"] == eps_u) for g in boundaries}
        twostep_fused = {str(g): (dmap[f"c1_kgrp_twostep_g{g}"] == one_u + 1) for g in boundaries}
        detected_g = next((g for g in boundaries if cancel_survived[str(g)]), None)
        k_grouping = {
            "cancel_survived_at_boundary": cancel_survived,
            "twostep_fused_at_boundary": twostep_fused,
            "inferred_group_size": detected_g if detected_g is not None else "all_at_once",
        }

    # (c2) C placement and late-C rounding inference
    c_survives_first = dmap["c2_c_cancel_first_half"] == eps_u
    c_survives_second = dmap["c2_c_cancel_second_half"] == eps_u
    c_fused_bit = dmap["c2_c_fused_extrabit"] == one_u + 1
    if c_survives_first and c_survives_second and not c_fused_bit:
        c_placement = "late"
    elif not c_survives_first and not c_survives_second and c_fused_bit:
        c_placement = "fused"
    elif not c_survives_first and c_survives_second:
        c_placement = "group_0"
    elif c_survives_first and not c_survives_second:
        c_placement = "group_last"
    else:
        c_placement = "mixed"

    lc_pos_075 = dmap["c2_late_c_pos_2p0_c_0p75"]
    lc_neg_075 = dmap["c2_late_c_neg_2p0_c_0p75"]
    lc_pos_he = dmap["c2_late_c_pos_2p0_c_half_even"]
    lc_neg_he = dmap["c2_late_c_neg_2p0_c_half_even"]
    if lc_pos_075 == late_two_u and lc_neg_075 == late_m2_u:
        c_rounding = "RZ"
    elif lc_pos_075 == late_two_u + 1 and lc_neg_075 == late_m2_u + 1:
        c_rounding = "RNE" if (lc_pos_he == late_two_u and lc_neg_he == late_m2_u) else "RN_variant"
    elif lc_pos_075 == late_two_u and lc_neg_075 == late_m2_u + 1:
        c_rounding = "RD"
    elif lc_pos_075 == late_two_u + 1 and lc_neg_075 == late_m2_u:
        c_rounding = "RU"
    else:
        c_rounding = "unknown"

    # (d) Subnormals, min_exp_limit, signed zero, specials
    min_exp_max_m = None
    for m in range(149, 154):
        k = f"d_min_exp_148_sub_m{m}"
        if k in dmap and dmap[k] == 0x00000001:
            min_exp_max_m = m
    canonical_nans: list[str] = []
    for k in (
        "d_spec_zero_mul_inf",
        "d_spec_inf_minus_inf",
        "d_spec_inf_plus_c_ninf",
        "d_spec_c_qnan",
        "e1_nan_sfa_nonzero_ab",
        "e1_nan_e4m3_nonzero_b",
        "e2_nan_sfa_nonzero_ab",
    ):
        if k in dmap:
            v = dmap[k]
            if (v & 0x7F800000) == 0x7F800000 and (v & 0x007FFFFF) != 0:
                hx = u32_hex(v)
                if hx not in canonical_nans:
                    canonical_nans.append(hx)

    summary: dict[str, Any] = {
        "sass_opcodes": sass_opcodes,
        "neab_exact_ladder": neab_ladder,
        "neab_equal_terms": neab_equal,
        "neab_sub_probe": neab_sub,
        "denorm_prd": denorm_prd,
        "denorm_prd_detail": {"s_max_2p0": s_max_2p0, "s_max_2p25": s_max_2p25},
        "final_rounding": final_rounding,
        "alignment_sticky": sticky_detected,
        "k_grouping": k_grouping,
        "c_placement": c_placement,
        "c_rounding": c_rounding,
        "subnormals_and_specials": {
            "input_subnormal_preserved": dmap["d_input_subnormal"] != 0,
            "input_subnormal_hex": dhex["d_input_subnormal"],
            "c_subnormal_2m127_preserved": dmap["d_c_subnormal_2m127"] == 0x00400000,
            "c_subnormal_2m149_preserved": dmap["d_c_subnormal_2m149"] == 0x00000001,
            "min_exp_limit_max_m": min_exp_max_m,
            "signed_zero_all_neg_hex": dhex["d_sz_neg0_plus_neg0"],
            "signed_zero_1m1_neg0_hex": dhex["d_sz_1_minus_1_plus_neg0"],
            "signed_zero_pos0_neg0_hex": dhex["d_sz_pos0_plus_neg0"],
            "canonical_nan_hexes": canonical_nans,
        },
        "stress_total_executed": stress_total,
        "stress_captured": stress_captured,
        "discriminators": dhex,
    }
    if kind == "mxfp8":
        summary["ue8m0_staging"] = {
            "opposing_254_0_exact_1p0": dmap["e1_opposing_254_0"] == f32_pow2_u32(0),
            "super_fp32_198_198_finite_2p124": dmap["e1_super_fp32_198_198_sub_e4m3"] == f32_pow2_u32(124),
            "sub_fp32_0_100_1term_hex": dhex["e1_sub_fp32_0_100_448_1term"],
            "sub_fp32_0_100_32terms_hex": dhex["e1_sub_fp32_0_100_448_32terms"],
            "super_fp32_zero_dot_yields_1p0": dmap["e1_super_fp32_zero_dot_c1"] == f32_pow2_u32(0),
            "nan_sfa_zero_ab_hex": dhex["e1_nan_sfa_zero_ab"],
            "nan_sfb_zero_ab_hex": dhex["e1_nan_sfb_zero_ab"],
            "nan_e4m3_zero_b_hex": dhex["e1_nan_e4m3_zero_b"],
        }
    elif kind == "nvfp4":
        summary["subblock_staging"] = {
            "intra_sb_cancel_exact": dmap["e2_intra_sb_cancel_sb1"] == f32_pow2_u32(-20),
            "ue4m3_subnormal_2m20_exact": dmap["e2_ue4m3_subnormal_2m20"] == f32_pow2_u32(-20),
            "ue4m3_zero_scale_yields_c1": dmap["e2_ue4m3_zero_scale"] == f32_pow2_u32(0),
            "nan_sfa_zero_ab_hex": dhex["e2_nan_sfa_zero_ab"],
            "nan_sfb_zero_ab_hex": dhex["e2_nan_sfb_zero_ab"],
            "nan_dead_sb1_live_sb0_hex": dhex["e2_nan_dead_sb1_live_sb0"],
            "nan_sfb_with_zero_sfa_hex": dhex["e2_nan_sfb_with_zero_sfa"],
            "ue4m3_high_bit_0xff_hex": dhex["e2_ue4m3_high_bit_0xff"],
        }
    return summary


def extract_compact_stress_cases(
    stress_cases: list[list[list[int]]],
    stress_d0: list[int],
    capture_count: int = 128,
) -> list[dict[str, Any]]:
    """Capture `capture_count` stratified quad-0 D[0][0] stress cases cleanly for CPU replay."""
    n = len(stress_cases)
    assert n == len(stress_d0) and n >= capture_count
    # Uniformly stride across all regimes (each regime repeats every 8 cases, gcd(stride, 8) handled cleanly)
    selected_indices = [int(i * n / capture_count) for i in range(capture_count)]
    compact: list[dict[str, Any]] = []
    for idx in selected_indices:
        lanes = stress_cases[idx]
        compact.append(
            {
                "case_index": idx,
                "a0": [lanes[t][0] for t in range(4)],
                "a2": [lanes[t][2] for t in range(4)],
                "b0": [lanes[t][4] for t in range(4)],
                "b1": [lanes[t][5] for t in range(4)],
                "c0": lanes[0][6],
                "sfa": lanes[0][10],
                "sfb": lanes[0][11],
                "d0": stress_d0[idx],
            }
        )
    return compact


# ---------------------------------------------------------------------------
# SFU Sweep Input Generators & Exact >50-Digit Python Decimal Reference
# ---------------------------------------------------------------------------

SFU_REGIME_NAMES: dict[str, dict[int, str]] = {
    "sfu_ex2": {0: "primary_octave", 1: "normal_domain", 2: "subnormal_output"},
    "sfu_ex2_ftz": {0: "primary_octave", 1: "normal_domain", 2: "subnormal_output"},
    "sfu_lg2": {0: "near_one_0p5_to_2p0", 1: "outside_near_one", 2: "subnormal_inputs"},
    "sfu_lg2_ftz": {0: "near_one_0p5_to_2p0", 1: "outside_near_one", 2: "subnormal_inputs"},
    "sfu_rsqrt": {0: "primary_two_octaves_1_to_4", 1: "normal_domain", 2: "subnormal_inputs"},
    "sfu_rsqrt_ftz": {0: "primary_two_octaves_1_to_4", 1: "normal_domain", 2: "subnormal_inputs"},
    "sfu_rcp": {0: "primary_octave_1_to_2", 1: "normal_domain", 2: "subnormal_output", 3: "subnormal_inputs"},
    "sfu_rcp_ftz": {0: "primary_octave_1_to_2", 1: "normal_domain", 2: "subnormal_output", 3: "subnormal_inputs"},
    "sfu_tanh": {0: "primary_neg10_to_10", 1: "small_linear", 2: "large_finite"},
    "sfu_sin": {0: "primary_2pi", 1: "extended_100pi", 2: "small_subnormal"},
    "sfu_cos": {0: "primary_2pi", 1: "extended_100pi", 2: "small_subnormal"},
}


def build_sfu_inputs(op_name: str) -> tuple[bytes, bytes, int]:
    """Build deterministic `(in_u32_bytes, regime_u8_bytes, count)` for one SFU entry."""
    xs: list[int] = []
    regs: list[int] = []

    def add_u32(bits: int, reg: int) -> None:
        xs.append(bits & 0xFFFFFFFF)
        regs.append(reg)

    def add_f32(val: float, reg: int) -> None:
        add_u32(f32_to_u32(val), reg)

    def add_lin(lo: float, hi: float, n: int, reg: int) -> None:
        span = hi - lo
        inv = span / float(n)
        for i in range(n):
            add_f32(lo + (i + 0.5) * inv, reg)

    def add_bits_range(start_u: int, end_u: int, step: int, reg: int) -> None:
        for b in range(start_u, end_u, step):
            add_u32(b, reg)

    def add_common_specials(extra: list[int]) -> None:
        base = [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x00000001,  # +min_subnormal (2^-149)
            0x80000001,  # -min_subnormal
            0x00400000,  # +2^-127
            0x80400000,  # -2^-127
            0x007FFFFF,  # +max_subnormal
            0x00800000,  # +min_normal (2^-126)
            0x80800000,  # -min_normal
            0x3F800000,  # +1.0
            0xBF800000,  # -1.0
            0x3F000000,  # +0.5
            0x40000000,  # +2.0
            0x7F7FFFFF,  # +FLT_MAX
            0xFF7FFFFF,  # -FLT_MAX
            0x7F800000,  # +Inf
            0xFF800000,  # -Inf
            0x7FC00000,  # canonical qNaN
            0x7FC01234,  # payload qNaN
        ]
        seen: set[int] = set()
        for b in base + extra:
            if b not in seen:
                seen.add(b)
                add_u32(b, 255)

    if op_name in ("sfu_ex2", "sfu_ex2_ftz"):
        # Primary octave [-1, 1): 524,288 points
        add_lin(0.0, 1.0, 262_144, 0)
        add_lin(-1.0, 0.0, 262_144, 0)
        # Normal output domain [-126.0, 127.9999]
        add_lin(-126.0, 127.9999, 65_536, 1)
        for k in range(-126, 128):
            kb = f32_to_u32(float(k))
            for d in (-2, -1, 0, 1, 2):
                if k == 0 and d < 0:
                    continue
                v = u32_to_f32((kb + d) & 0xFFFFFFFF)
                if -126.0 <= v <= 127.9999:
                    add_u32(kb + d, 1)
        # Subnormal output domain [-149.0, -126.0)
        add_lin(-149.0, -126.0001, 16_384, 2)
        add_common_specials(
            [f32_to_u32(v) for v in (-150.0, -149.0, -127.0, -126.0, -0.5, 0.5, 127.0, 128.0)]
        )

    elif op_name in ("sfu_lg2", "sfu_lg2_ftz"):
        # (0.5, 2.0): 524,288 points (exact bit-stride across [0x3f000001, 0x40000000))
        add_bits_range(0x3F000001, 0x3F800000, 32, 0)  # (0.5, 1.0): 262,144 pts
        add_bits_range(0x3F800000, 0x40000000, 32, 0)  # [1.0, 2.0): 262,144 pts
        # Exhaustive neighborhood around 1.0 (+/- 4096 ULPs)
        for d in range(-4096, 4097):
            add_u32(0x3F800000 + d, 0)
        # Outside (0.5, 2.0): all 254 normal exponents x 256 mantissas
        for exp in range(1, 255):
            if exp in (126, 127):
                continue  # covered by near-one
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 15):
                add_u32(base_u | m, 1)
        add_u32(0x3F000000, 1)  # exact 0.5
        add_u32(0x40000000, 1)  # exact 2.0
        add_u32(0x7F7FFFFF, 1)  # FLT_MAX
        # Subnormal inputs
        add_bits_range(0x00000001, 0x00800000, 1024, 2)
        add_u32(0x00000001, 2)
        add_u32(0x007FFFFF, 2)
        add_common_specials([f32_to_u32(v) for v in (0.25, 4.0, -0.5, -2.0)])

    elif op_name in ("sfu_rsqrt", "sfu_rsqrt_ftz"):
        # Primary two octaves [1.0, 4.0): 524,288 points
        add_bits_range(0x3F800000, 0x40000000, 32, 0)  # [1, 2): 262,144 pts
        add_bits_range(0x40000000, 0x40800000, 32, 0)  # [2, 4): 262,144 pts
        # All 254 normal exponents x 256 mantissas
        for exp in range(1, 255):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 15):
                add_u32(base_u | m, 1)
        add_u32(0x7F7FFFFF, 1)
        # Positive subnormals
        add_bits_range(0x00000001, 0x00800000, 1024, 2)
        add_u32(0x00000001, 2)
        add_u32(0x007FFFFF, 2)
        add_common_specials([f32_to_u32(v) for v in (0.25, 4.0, 9.0, 16.0)])

    elif op_name in ("sfu_rcp", "sfu_rcp_ftz"):
        # Primary octave [1.0, 2.0): 524,288 points (stride 16)
        add_bits_range(0x3F800000, 0x40000000, 16, 0)
        # Normal output domain |x| in [2^-126, 2^126]: exponents 1..253 (both signs)
        for exp in range(1, 254):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 16):
                add_u32(base_u | m, 1)
                add_u32(0x80000000 | base_u | m, 1)
        # Subnormal output domain |x| in (2^126, FLT_MAX] (exp == 254, plus 2^126+eps)
        add_bits_range(0x7E800001, 0x7F800000, 1024, 2)
        add_bits_range(0xFE800001, 0xFF800000, 1024, 2)
        # Subnormal inputs
        add_bits_range(0x00000001, 0x00800000, 4096, 3)
        add_bits_range(0x80000001, 0x80800000, 4096, 3)
        add_common_specials([f32_pow2_u32(126), f32_pow2_u32(127), f32_pow2_u32(126, neg=True)])

    elif op_name == "sfu_tanh":
        # Primary range [-10.0, 10.0]: 262,144 uniform points
        add_lin(-10.0, 10.0, 262_144, 0)
        # Saturation fine sweep [7.5, 9.5] at stride-4 (~590K? Wait: 0x40f00000..0x41180000 = 2,621,440 / 8 = 327,680)
        add_bits_range(0x40F00000, 0x41180000, 8, 0)   # +[7.5, 9.5]: 327,680 pts
        add_bits_range(0xC0F00000, 0xC1180000, 16, 0)  # -[7.5, 9.5]: 163,840 pts
        # Exhaustive 1-ULP around classic tanh saturation [8.60, 9.05] (0x4109999a..0x4110cccc = 471,858; stride 2 = 235K)
        add_bits_range(0x4109999A, 0x4110CCCD, 2, 0)
        # Small linear |x| in [2^-126, 0.5]
        for exp in range(1, 126):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 16):
                add_u32(base_u | m, 1)
                add_u32(0x80000000 | base_u | m, 1)
        # Large finite |x| > 10.0
        for exp in range(131, 255):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 19):
                add_u32(base_u | m, 2)
                add_u32(0x80000000 | base_u | m, 2)
        add_common_specials([f32_to_u32(v) for v in (8.0, 8.5, 9.0, 9.5, 10.0, 100.0, -8.0, -9.0, -10.0)])

    elif op_name in ("sfu_sin", "sfu_cos"):
        two_pi = 2.0 * math.pi
        hun_pi = 100.0 * math.pi
        # Primary [-2pi, 2pi]: 262,144 uniform points + critical pi/2 neighborhoods
        add_lin(-two_pi, two_pi, 262_144, 0)
        for k in range(-4, 5):
            cb = f32_to_u32(k * (0.5 * math.pi))
            if cb != 0:
                for d in range(-128, 129):
                    v = u32_to_f32((cb + d) & 0xFFFFFFFF)
                    if -two_pi <= v <= two_pi:
                        add_u32(cb + d, 0)
        # Extended [-100pi, 100pi]: 262,144 uniform points + critical pi/2 neighborhoods
        add_lin(-hun_pi, hun_pi, 262_144, 1)
        for k in range(-200, 201):
            cb = f32_to_u32(k * (0.5 * math.pi))
            if cb != 0:
                for d in range(-8, 9):
                    v = u32_to_f32((cb + d) & 0xFFFFFFFF)
                    if -hun_pi <= v <= hun_pi:
                        add_u32(cb + d, 1)
        # Small & subnormal
        for exp in range(1, 118):
            base_u = exp << 23
            for m in range(0, 1 << 23, 1 << 18):
                add_u32(base_u | m, 2)
                add_u32(0x80000000 | base_u | m, 2)
        add_bits_range(0x00000001, 0x00800000, 8192, 2)
        add_common_specials(
            [f32_to_u32(v) for v in (0.5 * math.pi, -0.5 * math.pi, math.pi, -math.pi, two_pi, -two_pi, hun_pi)]
        )
    else:
        raise ValueError(f"unknown SFU op `{op_name}`")

    n = len(xs)
    assert len(regs) == n and 262_144 <= n <= 1_048_576, f"{op_name} count {n} out of [262144, 1048576]"
    return struct.pack(f"<{n}I", *xs), bytes(regs), n


# Exact 80-digit Python decimal SFU reference (certifies worst-case witnesses at >50 digits)
_DEC_PREC = 80
_PI_80 = decimal.Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986"
)


def _u32_to_exact_decimal(bits: int) -> decimal.Decimal:
    """Decode finite IEEE-754 f32 bits to exact Decimal (at active localcontext precision)."""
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
    """Evaluate (sin(x), cos(x)) to >65 exact decimal digits via exact 80-digit range reduction."""
    two_pi = decimal.Decimal(2) * _PI_80
    k = int((x / two_pi).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
    r = x - decimal.Decimal(k) * two_pi
    # Taylor series for sin(r) and cos(r) on [-pi, pi]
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
    """Return exact >50-digit Decimal reference for finite normal/domain input, or None if non-finite."""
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
            if x == x.to_integral_value():
                y = decimal.Decimal(2) ** int(x)
            else:
                y = (x * ln2).exp()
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


def _score_sfu_pair_decimal(op_name: str, x_bits: int, hw_bits: int) -> tuple[float, float, float, str]:
    """Return `(ulp_err, rel_err, abs_err, ref_str_50d)` using >50-digit exact Decimal."""
    hw_exp = (hw_bits >> 23) & 0xFF
    hw_frac = hw_bits & 0x7FFFFF
    hw_finite = hw_exp != 0xFF
    ref = eval_sfu_exact_decimal(op_name, x_bits)
    if ref is None or not hw_finite:
        # Handle exact overflow/Inf agreement gracefully
        if ref is None and not hw_finite:
            return (0.0, 0.0, 0.0, "non_finite")
        if ref is not None and abs(ref) >= decimal.Decimal(2) ** 128 and not hw_finite and hw_frac == 0:
            return (0.0, 0.0, 0.0, f"{ref:.50e}")
        return (float("inf"), float("inf"), float("inf"), "mismatch_non_finite")

    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_PREC
        hw_dec = _u32_to_exact_decimal(hw_bits)
        abs_err = abs(hw_dec - ref)
        if abs_err == 0:
            return (0.0, 0.0, 0.0, f"{ref:.50e}")
        aref = abs(ref)
        if aref == 0:
            ulp_scale = decimal.Decimal(2) ** -149
            rel_err = float("inf")
        else:
            # Unbiased binary exponent floor(log2(|ref|))
            e_bin = int(math.floor(float(aref.ln() / decimal.Decimal(2).ln())))
            while decimal.Decimal(2) ** (e_bin + 1) <= aref:
                e_bin += 1
            while decimal.Decimal(2) ** e_bin > aref:
                e_bin -= 1
            ulp_exp = max(e_bin, -126) - 23
            ulp_scale = decimal.Decimal(2) ** ulp_exp
            rel_err = float(abs_err / aref)
        ulp_err = float(abs_err / ulp_scale)
        return (ulp_err, rel_err, float(abs_err), f"{ref:.50e}")


def certify_sfu_witnesses(op_name: str, raw_report: dict[str, Any]) -> dict[str, Any]:
    """Certify C++ top-K SFU worst-case candidates using exact >50-digit Python Decimal."""
    reg_names = SFU_REGIME_NAMES[op_name]
    regimes_out: dict[str, Any] = {}
    for reg_id_str, reg_data in raw_report["regimes"].items():
        reg_id = int(reg_id_str)
        rname = reg_names.get(reg_id, f"regime_{reg_id}")
        cands: list[list[int]] = reg_data["candidates"]
        best_ulp = (-1.0, 0, 0, "")
        best_rel = (-1.0, 0, 0, "")
        best_abs = (-1.0, 0, 0, "")
        non_finite_mismatches: list[dict[str, str]] = []
        seen: set[int] = set()
        for x_u, hw_u in cands:
            if x_u in seen:
                continue
            seen.add(x_u)
            ulp_e, rel_e, abs_e, ref_s = _score_sfu_pair_decimal(op_name, x_u, hw_u)
            if not math.isfinite(ulp_e):
                if len(non_finite_mismatches) < 16:
                    non_finite_mismatches.append(
                        {"x_hex": u32_hex(x_u), "hw_hex": u32_hex(hw_u), "ref_50d": ref_s}
                    )
                continue
            if ulp_e > best_ulp[0]:
                best_ulp = (ulp_e, x_u, hw_u, ref_s)
            if math.isfinite(rel_e) and rel_e > best_rel[0]:
                best_rel = (rel_e, x_u, hw_u, ref_s)
            if math.isfinite(abs_e) and abs_e > best_abs[0]:
                best_abs = (abs_e, x_u, hw_u, ref_s)
        reg_entry: dict[str, Any] = {
            "count": reg_data["count"],
            "max_ulp": best_ulp[0] if best_ulp[0] >= 0 else 0.0,
            "max_ulp_x_hex": u32_hex(best_ulp[1]),
            "max_ulp_hw_hex": u32_hex(best_ulp[2]),
            "max_ulp_ref_50d": best_ulp[3],
            "max_rel_err": best_rel[0] if best_rel[0] >= 0 else 0.0,
            "max_rel_x_hex": u32_hex(best_rel[1]),
            "max_rel_hw_hex": u32_hex(best_rel[2]),
            "max_abs_err": best_abs[0] if best_abs[0] >= 0 else 0.0,
            "max_abs_x_hex": u32_hex(best_abs[1]),
            "max_abs_hw_hex": u32_hex(best_abs[2]),
            "worst_x_hex": u32_hex(best_ulp[1]),
            "worst_hw_hex": u32_hex(best_ulp[2]),
        }
        if non_finite_mismatches:
            reg_entry["non_finite_mismatches"] = non_finite_mismatches
        regimes_out[rname] = reg_entry

    specials_out = {u32_hex(x_u): u32_hex(hw_u) for x_u, hw_u in raw_report["specials"]}
    res: dict[str, Any] = {
        "total_tested": raw_report["total_tested"],
        "regimes": regimes_out,
        "specials": specials_out,
    }
    if op_name == "sfu_tanh" and "tanh_saturation" in raw_report:
        ts = raw_report["tanh_saturation"]
        res["saturation_threshold"] = {
            "min_pos_x_giving_one_hex": u32_hex(ts["min_pos_one"]),
            "min_pos_x_giving_one_f32": u32_to_f32(ts["min_pos_one"]),
            "max_pos_x_below_one_hex": u32_hex(ts["max_pos_lt_one"]),
            "max_pos_x_below_one_f32": u32_to_f32(ts["max_pos_lt_one"]),
            "max_neg_x_giving_neg_one_hex": u32_hex(ts["max_neg_mone"]),
            "max_neg_x_giving_neg_one_f32": u32_to_f32(ts["max_neg_mone"]),
            "min_neg_x_above_neg_one_hex": u32_hex(ts["min_neg_gt_mone"]),
            "min_neg_x_above_neg_one_f32": u32_to_f32(ts["min_neg_gt_mone"]),
        }
    return res


def self_check_decimal_ref() -> None:
    """Fast CPU self-check of exact >50-digit Decimal SFU reference on known identities."""
    assert _score_sfu_pair_decimal("sfu_ex2", f32_to_u32(3.0), f32_to_u32(8.0))[0] == 0.0
    assert _score_sfu_pair_decimal("sfu_lg2", f32_to_u32(8.0), f32_to_u32(3.0))[0] == 0.0
    assert _score_sfu_pair_decimal("sfu_rsqrt", f32_to_u32(4.0), f32_to_u32(0.5))[0] == 0.0
    assert _score_sfu_pair_decimal("sfu_rcp", f32_to_u32(4.0), f32_to_u32(0.25))[0] == 0.0
    assert _score_sfu_pair_decimal("sfu_tanh", f32_to_u32(0.0), f32_to_u32(0.0))[0] == 0.0
    assert _score_sfu_pair_decimal("sfu_sin", f32_to_u32(0.0), f32_to_u32(0.0))[0] == 0.0
    assert _score_sfu_pair_decimal("sfu_cos", f32_to_u32(0.0), f32_to_u32(1.0))[0] == 0.0
    ulp_1, _, _, _ = _score_sfu_pair_decimal("sfu_ex2", f32_to_u32(0.0), 0x3F800001)
    assert abs(ulp_1 - 1.0) < 1e-12
    # Non-trivial irrational checks: rounded f32 outputs must be <= 0.5 ULP from 80-digit reference
    assert _score_sfu_pair_decimal("sfu_ex2", f32_to_u32(0.5), f32_to_u32(math.sqrt(2.0)))[0] <= 0.5
    assert _score_sfu_pair_decimal("sfu_sin", f32_to_u32(1.0), f32_to_u32(math.sin(1.0)))[0] <= 0.5
    assert _score_sfu_pair_decimal("sfu_cos", f32_to_u32(1.0), f32_to_u32(math.cos(1.0)))[0] <= 0.5
    assert _score_sfu_pair_decimal("sfu_tanh", f32_to_u32(1.0), f32_to_u32(math.tanh(1.0)))[0] <= 0.5


# ---------------------------------------------------------------------------
# C++ CUDA Driver API Runner (standalone + batch MMA + SFU sweeps)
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
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define CU_CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char* _s = nullptr; \
        cuGetErrorString(_r, &_s); \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_r, _s ? _s : "?", __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        exit(1);
    }
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    }
    return buf;
}

static void write_file_bytes(const std::string& path, const void* data, size_t len) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        fprintf(stderr, "Failed to open %s for writing\n", path.c_str());
        exit(1);
    }
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 32);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

struct TopEntry {
    double score;
    uint32_t x_bits;
    uint32_t hw_bits;
};

struct TopK {
    static constexpr size_t K = 32;
    std::vector<TopEntry> items;

    void push(double score, uint32_t x_bits, uint32_t hw_bits) {
        if (std::isnan(score)) score = 1e300;
        if (items.size() < K) {
            items.push_back({score, x_bits, hw_bits});
            return;
        }
        size_t min_i = 0;
        for (size_t i = 1; i < items.size(); ++i) {
            if (items[i].score < items[min_i].score) min_i = i;
        }
        if (score > items[min_i].score) {
            items[min_i] = {score, x_bits, hw_bits};
        }
    }
};

struct RegimeStats {
    size_t count = 0;
    TopK top_ulp;
    TopK top_rel;
    TopK top_abs;
};

static long double eval_sfu_ld(const std::string& base_op, long double x) {
    if (base_op == "sfu_ex2") return std::exp2(x);
    if (base_op == "sfu_lg2") return std::log2(x);
    if (base_op == "sfu_rsqrt") return 1.0L / std::sqrt(x);
    if (base_op == "sfu_rcp") return 1.0L / x;
    if (base_op == "sfu_tanh") return std::tanh(x);
    if (base_op == "sfu_sin") return std::sin(x);
    if (base_op == "sfu_cos") return std::cos(x);
    return std::numeric_limits<long double>::quiet_NaN();
}

static void run_standalone(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    if (!ifs) return;
    std::string name, cubin_path, out_path;
    size_t out_bytes = 0;
    while (ifs >> name >> out_bytes >> cubin_path >> out_path) {
        auto cubin = read_file_bytes(cubin_path);
        CUmodule mod = nullptr;
        CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleGetFunction(&fn, mod, name.c_str()));

        CUdeviceptr d_out = 0;
        CU_CHECK(cuMemAlloc(&d_out, out_bytes));
        CU_CHECK(cuMemsetD8(d_out, 0, out_bytes));
        void* params[] = { &d_out };
        CU_CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, params, nullptr));
        CU_CHECK(cuCtxSynchronize());

        std::vector<uint8_t> host(out_bytes, 0);
        CU_CHECK(cuMemcpyDtoH(host.data(), d_out, out_bytes));
        CU_CHECK(cuMemFree(d_out));
        CU_CHECK(cuModuleUnload(mod));
        write_file_bytes(out_path, host.data(), host.size());
    }
}

static void run_batches(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    if (!ifs) return;
    std::string entry, cubin_path, in_path, out_path;
    uint32_t n_cases = 0;
    while (ifs >> entry >> cubin_path >> n_cases >> in_path >> out_path) {
        auto cubin = read_file_bytes(cubin_path);
        auto in_bytes = read_file_bytes(in_path);
        size_t expected_in = static_cast<size_t>(n_cases) * 32u * 48u;
        size_t out_size = static_cast<size_t>(n_cases) * 32u * 16u;
        if (in_bytes.size() != expected_in) {
            fprintf(stderr, "Batch %s input size mismatch: %zu vs %zu\n",
                    entry.c_str(), in_bytes.size(), expected_in);
            exit(1);
        }
        CUmodule mod = nullptr;
        CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleGetFunction(&fn, mod, entry.c_str()));

        CUdeviceptr d_in = 0, d_out = 0;
        CU_CHECK(cuMemAlloc(&d_in, in_bytes.size()));
        CU_CHECK(cuMemAlloc(&d_out, out_size));
        CU_CHECK(cuMemcpyHtoD(d_in, in_bytes.data(), in_bytes.size()));
        CU_CHECK(cuMemsetD8(d_out, 0, out_size));

        void* params[] = { &d_in, &d_out };
        CU_CHECK(cuLaunchKernel(fn, n_cases, 1, 1, 32, 1, 1, 0, 0, params, nullptr));
        CU_CHECK(cuCtxSynchronize());

        std::vector<uint8_t> host_out(out_size, 0);
        CU_CHECK(cuMemcpyDtoH(host_out.data(), d_out, out_size));
        CU_CHECK(cuMemFree(d_in));
        CU_CHECK(cuMemFree(d_out));
        CU_CHECK(cuModuleUnload(mod));
        write_file_bytes(out_path, host_out.data(), host_out.size());
    }
}

static void run_sfu_sweeps(const std::string& manifest_path) {
    std::ifstream ifs(manifest_path);
    if (!ifs) return;
    std::string op_name, cubin_path, in_path, reg_path, out_json_path;
    uint32_t count = 0;
    CUmodule mod = nullptr;
    std::string loaded_cubin;

    while (ifs >> op_name >> cubin_path >> count >> in_path >> reg_path >> out_json_path) {
        if (cubin_path != loaded_cubin) {
            if (mod != nullptr) CU_CHECK(cuModuleUnload(mod));
            auto cubin = read_file_bytes(cubin_path);
            CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
            loaded_cubin = cubin_path;
        }
        CUfunction fn = nullptr;
        CU_CHECK(cuModuleGetFunction(&fn, mod, op_name.c_str()));

        auto in_raw = read_file_bytes(in_path);
        auto reg_raw = read_file_bytes(reg_path);
        size_t n_bytes = static_cast<size_t>(count) * 4u;
        if (in_raw.size() != n_bytes || reg_raw.size() != static_cast<size_t>(count)) {
            fprintf(stderr, "SFU %s buffer size mismatch\n", op_name.c_str());
            exit(1);
        }

        CUdeviceptr d_in = 0, d_out = 0;
        CU_CHECK(cuMemAlloc(&d_in, n_bytes));
        CU_CHECK(cuMemAlloc(&d_out, n_bytes));
        CU_CHECK(cuMemcpyHtoD(d_in, in_raw.data(), n_bytes));
        uint32_t grid_x = (count + 255u) / 256u;
        void* params[] = { &d_in, &d_out, &count };
        CU_CHECK(cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, 0, 0, params, nullptr));
        CU_CHECK(cuCtxSynchronize());

        std::vector<uint32_t> x_vec(count), hw_vec(count);
        std::memcpy(x_vec.data(), in_raw.data(), n_bytes);
        CU_CHECK(cuMemcpyDtoH(hw_vec.data(), d_out, n_bytes));
        CU_CHECK(cuMemFree(d_in));
        CU_CHECK(cuMemFree(d_out));

        bool is_ftz = op_name.size() > 4 && op_name.substr(op_name.size() - 4) == "_ftz";
        std::string base_op = is_ftz ? op_name.substr(0, op_name.size() - 4) : op_name;

        std::map<uint8_t, RegimeStats> rmap;
        std::vector<std::pair<uint32_t, uint32_t>> specials;
        uint32_t min_pos_one = 0x7F7FFFFFu;
        uint32_t max_pos_lt_one = 0x00000000u;
        uint32_t max_neg_mone = 0xFF7FFFFFu;
        uint32_t min_neg_gt_mone = 0x80000000u;
        bool has_pos_one = false, has_neg_mone = false;

        const long double min_normal_f32 = std::ldexp(1.0L, -126);
        const long double max_f32_edge = std::ldexp(1.0L, 128);

        for (uint32_t i = 0; i < count; ++i) {
            uint32_t xb = x_vec[i];
            uint32_t hb = hw_vec[i];
            uint8_t reg = reg_raw[i];

            if (op_name == "sfu_tanh" && (xb & 0x7F800000u) != 0x7F800000u) {
                if ((xb & 0x80000000u) == 0) {
                    if (hb == 0x3F800000u) {
                        if (!has_pos_one || xb < min_pos_one) { min_pos_one = xb; has_pos_one = true; }
                    } else if (hb < 0x3F800000u) {
                        if (xb > max_pos_lt_one) max_pos_lt_one = xb;
                    }
                } else {
                    if (hb == 0xBF800000u) {
                        if (!has_neg_mone || xb < max_neg_mone) { max_neg_mone = xb; has_neg_mone = true; }
                    } else if ((hb & 0x7FFFFFFFu) < 0x3F800000u) {
                        if (xb > min_neg_gt_mone) min_neg_gt_mone = xb;
                    }
                }
            }

            if (reg == 255) {
                specials.push_back({xb, hb});
                continue;
            }

            auto& st = rmap[reg];
            st.count += 1;

            uint32_t eff_xb = xb;
            if (is_ftz && (eff_xb & 0x7F800000u) == 0u && (eff_xb & 0x007FFFFFu) != 0u) {
                eff_xb &= 0x80000000u;
            }
            long double x_ld = static_cast<long double>(u32_to_f32(eff_xb));
            long double ref = eval_sfu_ld(base_op, x_ld);
            if (is_ftz && std::isfinite(ref) && std::fabs(ref) < min_normal_f32) {
                ref = 0.0L;
            }

            bool hw_fin = ((hb & 0x7F800000u) != 0x7F800000u);
            bool ref_fin = std::isfinite(ref) && std::fabs(ref) < max_f32_edge;
            double ulp_e = 0.0, rel_e = 0.0, abs_e = 0.0;
            if (hw_fin && ref_fin) {
                long double hw_ld = static_cast<long double>(u32_to_f32(hb));
                long double diff = std::fabs(hw_ld - ref);
                abs_e = static_cast<double>(diff);
                if (diff > 0.0L) {
                    long double aref = std::fabs(ref);
                    if (aref > 0.0L) {
                        int e_bin = 0;
                        std::frexp(aref, &e_bin);
                        int ulp_exp = std::max(e_bin - 1, -126) - 23;
                        ulp_e = static_cast<double>(diff / std::ldexp(1.0L, ulp_exp));
                        rel_e = static_cast<double>(diff / aref);
                    } else {
                        ulp_e = static_cast<double>(diff / std::ldexp(1.0L, -149));
                        rel_e = 0.0;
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
        ofs << "{\n";
        ofs << "  \"total_tested\": " << count << ",\n";
        ofs << "  \"regimes\": {\n";
        size_t r_idx = 0;
        for (const auto& kv : rmap) {
            ofs << "    \"" << static_cast<int>(kv.first) << "\": {\n";
            ofs << "      \"count\": " << kv.second.count << ",\n";
            ofs << "      \"candidates\": [";
            std::vector<std::pair<uint32_t, uint32_t>> merged;
            for (const auto& e : kv.second.top_ulp.items) merged.push_back({e.x_bits, e.hw_bits});
            for (const auto& e : kv.second.top_rel.items) merged.push_back({e.x_bits, e.hw_bits});
            for (const auto& e : kv.second.top_abs.items) merged.push_back({e.x_bits, e.hw_bits});
            for (size_t c = 0; c < merged.size(); ++c) {
                if (c > 0) ofs << ", ";
                ofs << "[" << merged[c].first << ", " << merged[c].second << "]";
            }
            ofs << "]\n    }" << (++r_idx < rmap.size() ? "," : "") << "\n";
        }
        ofs << "  },\n";
        if (op_name == "sfu_tanh") {
            ofs << "  \"tanh_saturation\": {\n";
            ofs << "    \"min_pos_one\": " << min_pos_one << ",\n";
            ofs << "    \"max_pos_lt_one\": " << max_pos_lt_one << ",\n";
            ofs << "    \"max_neg_mone\": " << max_neg_mone << ",\n";
            ofs << "    \"min_neg_gt_mone\": " << min_neg_gt_mone << "\n";
            ofs << "  },\n";
        }
        ofs << "  \"specials\": [";
        for (size_t s = 0; s < specials.size(); ++s) {
            if (s > 0) ofs << ", ";
            ofs << "[" << specials[s].first << ", " << specials[s].second << "]";
        }
        ofs << "]\n}\n";
    }
    if (mod != nullptr) CU_CHECK(cuModuleUnload(mod));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <work_dir>\n", argv[0]);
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

    CUcontext ctx = nullptr;
    CU_CHECK(cuCtxCreate(&ctx, nullptr, 0, dev));

    {
        std::ofstream dev_ofs(dir + "/device_info.json");
        dev_ofs << "{\n";
        dev_ofs << "  \"device_name\": \"" << json_escape(dev_name) << "\",\n";
        dev_ofs << "  \"compute_capability\": \"" << cc_maj << "." << cc_min << "\",\n";
        dev_ofs << "  \"driver_version\": " << drv_ver << "\n";
        dev_ofs << "}\n";
    }

    run_standalone(dir + "/standalone.txt");
    run_batches(dir + "/batches.txt");
    run_sfu_sweeps(dir + "/sfu.txt");

    CU_CHECK(cuCtxDestroy(ctx));
    printf("Executed sm_%d%d HPEC silicon probe suite on %s (driver %d)\n",
           cc_maj, cc_min, dev_name, drv_ver);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# Compilation & Execution Orchestrator
# ---------------------------------------------------------------------------


def write_sources_and_compile(work_dir: Path, compile_only: bool) -> dict[str, Any]:
    """Write all PTX & C++ sources, compile with strict zero-spill checks, and dump MMA SASS."""
    work_dir.mkdir(parents=True, exist_ok=True)
    ptx_dir = work_dir / "ptx"
    cubin_dir = work_dir / "cubins"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    cubin_dir.mkdir(parents=True, exist_ok=True)

    cuda_root = resolve_cuda_root()
    ptxas_ver = run_cmd(["ptxas", "--version"]).stdout.strip().splitlines()[-1]

    # 1. Compile all standalone micro-kernels (original 7 + 16 new HPEC diagnostics)
    standalone_stats: dict[str, dict[str, int]] = {}
    for name, ptx_src in KERNELS.items():
        ptx_path = ptx_dir / f"{name}.ptx"
        cubin_path = cubin_dir / f"{name}.cubin"
        ptx_path.write_text(ptx_src)
        parsed = compile_ptx_strict(ptx_path, cubin_path, [name])
        standalone_stats[name] = parsed[name]

    # 2. Compile all 4 table-driven batch probe PTX modules & extract MMA SASS opcodes
    batch_stats: dict[str, dict[str, int]] = {}
    batch_sass: dict[str, list[str]] = {}
    for entry, ptx_src in BATCH_PTX.items():
        ptx_path = ptx_dir / f"{entry}.ptx"
        cubin_path = cubin_dir / f"{entry}.cubin"
        ptx_path.write_text(ptx_src)
        parsed = compile_ptx_strict(ptx_path, cubin_path, [entry])
        batch_stats[entry] = parsed[entry]
        kind = entry.removeprefix("batch_mma_")
        batch_sass[kind] = extract_mma_sass_opcodes(cubin_path)

    # 3. Compile 11-entry SFU sweep PTX module with strict zero-spill verification
    sfu_ptx = ptx_dir / "sfu_sweep.ptx"
    sfu_cubin = cubin_dir / "sfu_sweep.cubin"
    sfu_ptx.write_text(SFU_SWEEP_PTX)
    sfu_entries = [name for name, _ in SFU_OPS]
    sfu_stats = compile_ptx_strict(sfu_ptx, sfu_cubin, sfu_entries)

    # 4. Compile C++ CUDA Driver API runner binary cleanly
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
    if compile_only or stubs.is_dir():
        if stubs.is_dir():
            link_cmd.append(f"-L{stubs}")
    lib64 = cuda_root / "lib64"
    if lib64.is_dir():
        link_cmd.append(f"-L{lib64}")
    link_cmd.append("-lcuda")
    run_cmd(link_cmd)

    return {
        "ptxas_version": ptxas_ver,
        "standalone_stats": standalone_stats,
        "batch_stats": batch_stats,
        "batch_sass": batch_sass,
        "sfu_stats": sfu_stats,
        "runner_bin": runner_bin,
        "ptx_dir": ptx_dir,
        "cubin_dir": cubin_dir,
    }


def execute_on_silicon(work_dir: Path, compiled: dict[str, Any], out_json: Path) -> None:
    cubin_dir: Path = compiled["cubin_dir"]
    runner_bin: Path = compiled["runner_bin"]

    out_sa_dir = work_dir / "out_standalone"
    batch_io_dir = work_dir / "batch_io"
    sfu_io_dir = work_dir / "sfu_io"
    out_sa_dir.mkdir(parents=True, exist_ok=True)
    batch_io_dir.mkdir(parents=True, exist_ok=True)
    sfu_io_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standalone manifest
    sa_lines = []
    for name in KERNELS:
        sa_lines.append(
            f"{name} {OUT_BYTES[name]} {cubin_dir / f'{name}.cubin'} {out_sa_dir / f'{name}.bin'}"
        )
    (work_dir / "standalone.txt").write_text("\n".join(sa_lines) + "\n")

    # 2. Batch HPEC probes + 1,000 stress cases per MmaKind
    batch_lines = []
    batch_meta: dict[str, tuple[list[str], list[list[list[int]]]]] = {}
    for kind in MMA_KINDS:
        entry = f"batch_mma_{kind}"
        disc_names, all_cases = build_batch_inputs(kind, stress_count=1000)
        batch_meta[kind] = (disc_names, all_cases)
        in_bin = batch_io_dir / f"{entry}.in.bin"
        out_bin = batch_io_dir / f"{entry}.out.bin"
        in_bin.write_bytes(serialize_batch_input_bin(all_cases))
        batch_lines.append(
            f"{entry} {cubin_dir / f'{entry}.cubin'} {len(all_cases)} {in_bin} {out_bin}"
        )
    (work_dir / "batches.txt").write_text("\n".join(batch_lines) + "\n")

    # 3. 11 SFU sweeps
    sfu_lines = []
    sfu_cubin = cubin_dir / "sfu_sweep.cubin"
    for op_name, _ in SFU_OPS:
        in_bytes, reg_bytes, cnt = build_sfu_inputs(op_name)
        in_bin = sfu_io_dir / f"{op_name}.in.bin"
        reg_bin = sfu_io_dir / f"{op_name}.reg.bin"
        w_json = sfu_io_dir / f"{op_name}.witness.json"
        in_bin.write_bytes(in_bytes)
        reg_bin.write_bytes(reg_bytes)
        sfu_lines.append(f"{op_name} {sfu_cubin} {cnt} {in_bin} {reg_bin} {w_json}")
    (work_dir / "sfu.txt").write_text("\n".join(sfu_lines) + "\n")

    # 4. Run on real Blackwell silicon
    run_proc = run_cmd([str(runner_bin), str(work_dir)], capture=False)
    _ = run_proc

    # 5. Collect standalone outputs (preserving exact backward-compatible `cases` schema!)
    dev_info = json.loads((work_dir / "device_info.json").read_text())
    cases_out = []
    for name, ptx_src in KERNELS.items():
        raw = (out_sa_dir / f"{name}.bin").read_bytes()
        assert len(raw) == OUT_BYTES[name]
        words = list(struct.unpack(f"<{len(raw) // 4}I", raw))
        cases_out.append(
            {
                "name": name,
                "out_bytes": OUT_BYTES[name],
                "ptx": ptx_src,
                "u32_words": words,
            }
        )

    # 6. Infer HPEC summary + capture compact 128 stress cases per MmaKind (512 total)
    hpec_summary: dict[str, Any] = {}
    hpec_stress_cases: dict[str, list[dict[str, Any]]] = {}
    for kind in MMA_KINDS:
        entry = f"batch_mma_{kind}"
        disc_names, all_cases = batch_meta[kind]
        out_raw = (batch_io_dir / f"{entry}.out.bin").read_bytes()
        d0_all = parse_batch_d0_outputs(out_raw, len(all_cases))
        n_disc = len(disc_names)
        disc_d0 = d0_all[:n_disc]
        stress_d0 = d0_all[n_disc:]
        stress_cases = all_cases[n_disc:]
        compact = extract_compact_stress_cases(stress_cases, stress_d0, capture_count=128)
        hpec_stress_cases[kind] = compact
        hpec_summary[kind] = infer_hpec_summary(
            kind=kind,
            sass_opcodes=compiled["batch_sass"][kind],
            disc_names=disc_names,
            disc_d0=disc_d0,
            stress_total=len(stress_cases),
            stress_captured=len(compact),
        )

    # 7. Certify SFU worst-case witnesses at >50-digit exact Python Decimal precision
    sfu_bounds: dict[str, Any] = {}
    for op_name, _ in SFU_OPS:
        raw_w = json.loads((sfu_io_dir / f"{op_name}.witness.json").read_text())
        sfu_bounds[op_name] = certify_sfu_witnesses(op_name, raw_w)

    report = {
        "device_name": dev_info["device_name"],
        "compute_capability": dev_info["compute_capability"],
        "driver_version": dev_info["driver_version"],
        "ptxas_version": compiled["ptxas_version"],
        "cases": cases_out,
        "hpec_summary": hpec_summary,
        "hpec_stress_cases": hpec_stress_cases,
        "sfu_bounds": sfu_bounds,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"Wrote sm_{dev_info['compute_capability']} HPEC silicon calibration report -> {out_json} "
        f"({len(cases_out)} standalone cases, 4 batch probes x 1000 stress, {len(sfu_bounds)} SFU sweeps)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="sm_120a HPEC silicon probe & calibration harness")
    ap.add_argument(
        "--work-dir",
        "--out-dir",
        dest="work_dir",
        type=Path,
        default=None,
        help="Working directory for PTX/cubin/runner artifacts (defaults to a cleaned temp dir).",
    )
    ap.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=Path,
        default=None,
        help="Output JSON report path when executing on real sm_120 silicon.",
    )
    ap.add_argument(
        "--compile-only",
        "--compile-check",
        dest="compile_only",
        action="store_true",
        help="Compile all PTX modules (0 spills) and C++ runner without touching any GPU.",
    )
    args = ap.parse_args()

    if not args.compile_only and args.out is None:
        ap.error("either --compile-only or --out <path> is required")

    def run_in_dir(wdir: Path) -> int:
        compiled = write_sources_and_compile(wdir, compile_only=args.compile_only)
        if args.compile_only:
            # Verify discriminator & stress generators and exact >50-digit Decimal reference offline.
            disc_counts = {}
            for kind in MMA_KINDS:
                d_names, all_cases = build_batch_inputs(kind, stress_count=1000)
                assert len(all_cases) == len(d_names) + 1000
                disc_counts[kind] = len(d_names)
            self_check_decimal_ref()
            sass_desc = ", ".join(f"{k}={compiled['batch_sass'][k]}" for k in MMA_KINDS)
            print(
                f"compile-only OK: {len(KERNELS)} standalone sm_120a PTX kernels "
                f"({len(ORIGINAL_KERNELS)} orig + {len(HPEC_STANDALONE_KERNELS)} HPEC) + "
                f"{len(BATCH_PTX)} batch probes ({disc_counts}) + "
                f"{len(SFU_OPS)} SFU sweep entries (0 spills) + runner compiled cleanly; "
                f"SASS: {sass_desc}"
            )
            return 0
        assert args.out is not None
        execute_on_silicon(wdir, compiled, args.out)
        return 0

    if args.work_dir is not None:
        return run_in_dir(args.work_dir)
    with tempfile.TemporaryDirectory(prefix="sm120_hw_harness_") as tmp:
        return run_in_dir(Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
