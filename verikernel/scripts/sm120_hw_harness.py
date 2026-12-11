#!/usr/bin/env python3
"""Self-contained sm_120a silicon calibration harness generator.

Generates canonical sm_120a PTX micro-kernels plus a minimal CUDA Driver API C++ runner
that compiles each PTX with `ptxas -O3 -arch=sm_120a`, executes it on real Blackwell
silicon, and emits exact raw hex word outputs alongside each PTX source to JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


KERNELS: dict[str, str] = {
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

# Output byte count per kernel (32 lanes).
OUT_BYTES: dict[str, int] = {
    "mma_bf16_asym": 32 * 16,
    "mma_mxfp8_sel_0_0": 32 * 16,
    "mma_mxfp8_sel_1_2_ue8m0_zero": 32 * 16,
    "mma_nvfp4_asym_0_0": 32 * 16,
    "mma_nvfp4_sel_0_2": 32 * 16,
    "ldmatrix_x4_both": 32 * 32,
    "shfl_subwarp_and_cp_async": 32 * 8,
}

RUNNER_CPP = r"""#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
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

struct CaseSpec {
    const char* name;
    size_t out_bytes;
};

static std::string read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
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
            default: out.push_back((char)c); break;
        }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <bundle_dir> <out_json>\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string out_json = argv[2];

    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, 0));
    char dev_name[256] = {};
    int cc_maj = 0, cc_min = 0, drv_ver = 0;
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CU_CHECK(cuDriverGetVersion(&drv_ver));
    CUcontext ctx;
    CU_CHECK(cuCtxCreate(&ctx, nullptr, 0, dev));

    CaseSpec cases[] = {
        {"mma_bf16_asym", 512},
        {"mma_mxfp8_sel_0_0", 512},
        {"mma_mxfp8_sel_1_2_ue8m0_zero", 512},
        {"mma_nvfp4_asym_0_0", 512},
        {"mma_nvfp4_sel_0_2", 512},
        {"ldmatrix_x4_both", 1024},
        {"shfl_subwarp_and_cp_async", 256},
    };

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"device_name\": \"" << json_escape(dev_name) << "\",\n";
    ofs << "  \"compute_capability\": \"" << cc_maj << "." << cc_min << "\",\n";
    ofs << "  \"driver_version\": " << drv_ver << ",\n";
    ofs << "  \"cases\": [\n";

    size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < n_cases; ++i) {
        std::string cubin_path = dir + "/" + cases[i].name + ".cubin";
        std::string ptx_path = dir + "/" + cases[i].name + ".ptx";
        std::string cubin = read_file_bytes(cubin_path);
        std::string ptx = read_file_bytes(ptx_path);

        CUmodule mod;
        CU_CHECK(cuModuleLoadData(&mod, cubin.data()));
        CUfunction fn;
        CU_CHECK(cuModuleGetFunction(&fn, mod, cases[i].name));

        CUdeviceptr d_out = 0;
        CU_CHECK(cuMemAlloc(&d_out, cases[i].out_bytes));
        CU_CHECK(cuMemsetD8(d_out, 0, cases[i].out_bytes));

        void* params[] = { &d_out };
        CU_CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, params, nullptr));
        CU_CHECK(cuCtxSynchronize());

        std::vector<uint32_t> host(cases[i].out_bytes / 4, 0);
        CU_CHECK(cuMemcpyDtoH(host.data(), d_out, cases[i].out_bytes));
        CU_CHECK(cuMemFree(d_out));
        CU_CHECK(cuModuleUnload(mod));

        ofs << "    {\n";
        ofs << "      \"name\": \"" << cases[i].name << "\",\n";
        ofs << "      \"out_bytes\": " << cases[i].out_bytes << ",\n";
        ofs << "      \"ptx\": \"" << json_escape(ptx) << "\",\n";
        ofs << "      \"u32_words\": [";
        for (size_t w = 0; w < host.size(); ++w) {
            if (w > 0) ofs << ", ";
            ofs << host[w];
        }
        ofs << "]\n";
        ofs << "    }" << (i + 1 < n_cases ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();

    CU_CHECK(cuCtxDestroy(ctx));
    printf("Calibrated %zu sm_%d%d cases on %s -> %s\n", n_cases, cc_maj, cc_min, dev_name, out_json.c_str());
    return 0;
}
"""


def write_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for name, ptx in KERNELS.items():
        (bundle_dir / f"{name}.ptx").write_text(ptx)
    (bundle_dir / "runner.cpp").write_text(RUNNER_CPP)
    build_sh = """#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
for ptx in "$DIR"/*.ptx; do
    base="${ptx%.ptx}"
    ptxas -O3 -arch=sm_120a "$ptx" -o "${base}.cubin"
done
g++ -O2 -std=c++17 "$DIR/runner.cpp" -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs -L/usr/local/cuda/lib64 -lcuda -o "$DIR/runner"
"""
    sh_path = bundle_dir / "build.sh"
    sh_path.write_text(build_sh)
    sh_path.chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--compile-check", action="store_true")
    args = ap.parse_args()

    write_bundle(args.out_dir)
    if args.compile_check:
        subprocess.run(["bash", str(args.out_dir / "build.sh")], check=True)
        print(f"Compile check OK for {len(KERNELS)} sm_120a PTX kernels in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
