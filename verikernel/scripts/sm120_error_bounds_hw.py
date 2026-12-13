#!/usr/bin/env python3
"""Kernel-neutral Blackwell (sm_120a) silicon batch runner for numerical error-bounds validation.

Architecture:
- All test specifications, input trial synthesis, exact reference computation, and error-bound
  verdicts live strictly in Rust (`verikernel`).
- This script accepts a SHA-256-pinned JSON bundle of PTX kernels and per-kernel trial batches,
  compiles every PTX module with `ptxas -O3 -arch=sm_120a -v --warn-on-spills` (failing closed on
  any stack frame or register spill), extracts relevant hardware SASS mnemonics via
  `cuobjdump --dump-sass`, packs all trials into compact binary batch files, executes every kernel
  and trial inside a single CUDA Driver API (`cuLaunchKernelEx`) C++17 process, and emits a
  provenance-pinned JSON report containing 100% of every `write` and `read_write` output buffer.

Under `--compile-only`, compiles the embedded C++17 batch runner against the CUDA Driver stub
library plus a built-in `sm_120a` smoke PTX kernel and the four adversarial corpus tolerance
`clean.ptx` kernels with strict zero-spill enforcement, self-checks the binary pack codec, and
exits 0 without touching any GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SCHEMA_VERSION = 1

MANIFEST_MAGIC = b"VKEBMAN1"
KERNEL_IN_MAGIC = b"VKEBKIN1"
KERNEL_OUT_MAGIC = b"VKEBOUT1"

PARAM_KIND_CODES: dict[str, int] = {
    "buffer": 0,
    "scalar_u32": 1,
    "scalar_i32": 2,
    "scalar_u64": 3,
    "scalar_f32": 4,
    "scalar_i64": 5,
}

ACCESS_CODES: dict[str, int] = {
    "read": 0,
    "write": 1,
    "read_write": 2,
}

CORPUS_TOLERANCE_CASES: tuple[str, ...] = (
    "gemm_bf16_cancellation_tolerance",
    "rmsnorm_f32_rsqrt_tolerance",
    "rope_trig_domain_tolerance",
    "online_softmax_attn_tolerance",
)

SASS_INST_LINE_RE = re.compile(
    r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P[0-9T]+\s+)?([A-Z][A-Z0-9_.]*)"
)

RELEVANT_SASS_RE = re.compile(
    r"^(?:"
    r"[A-Z]*MMA(?:\.|$)"
    r"|MUFU(?:\.|$)"
    r"|RED[GS]?(?:\.|$)"
    r"|ATOM[GS]?(?:\.|$)"
    r"|LDSM(?:\.|$)"
    r"|LDGSTS(?:\.|$)"
    r"|STAS(?:\.|$)"
    r"|UTMA[A-Z0-9_.]*"
    r"|SYNCS(?:\.|$)"
    r"|UCGABAR_[A-Z0-9_.]*"
    r"|ACQBULK(?:\.|$)"
    r"|PREEXIT(?:\.|$)"
    r"|GRIDDEPCONTROL(?:\.|$)"
    r"|SHFL(?:\.|$)"
    r"|F2FP?(?:\.|$)"
    r"|FFMA(?:\.|$)"
    r"|FADD(?:\.|$)"
    r"|FMUL(?:\.|$)"
    r"|HFMA2(?:\.|$)"
    r"|HADD2(?:\.|$)"
    r"|HMUL2(?:\.|$)"
    r")"
)

SMOKE_ENTRY = "sm120_error_bounds_smoke"
SMOKE_PTX = r""".version 8.7
.target sm_120a
.address_size 64

.visible .entry sm120_error_bounds_smoke(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u32 n_elems,
    .param .f32 eps
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [x_ptr];
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u32 %r0, [n_elems];
    ld.param.f32 %f0, [eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_DONE;

    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    fma.rn.f32 %f2, %f1, %f1, %f0;
    rsqrt.approx.f32 %f3, %f2;
    mul.f32 %f4, %f1, %f3;
    st.global.f32 [%rd4], %f4;
L_DONE:
    ret;
}
"""


RUNNER_CPP = r"""// Generic CUDA Driver API (cuLaunchKernelEx) batch trial runner for sm_120a.
//
// Zero kernel-specific logic, zero JSON parsing, zero input synthesis: reads a compact binary
// suite manifest and per-kernel binary trial packs prepared by sm120_error_bounds_hw.py,
// allocates device buffers once per kernel, refreshes read/read_write inputs and 0xCC-poisons
// write-only buffers before every trial, synchronizes strictly after every launch, and writes
// all write/read_write device outputs back into a compact binary output pack.

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#define CU_CHECK(call)                                                                     \
    do {                                                                                   \
        CUresult _err = (call);                                                            \
        if (_err != CUDA_SUCCESS) {                                                        \
            const char* _name = nullptr;                                                   \
            const char* _desc = nullptr;                                                   \
            cuGetErrorName(_err, &_name);                                                  \
            cuGetErrorString(_err, &_desc);                                                \
            std::fprintf(stderr, "CUDA Driver error %d (%s: %s) at %s:%d\n",               \
                         static_cast<int>(_err), _name ? _name : "?", _desc ? _desc : "?", \
                         __FILE__, __LINE__);                                              \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define CU_CHECK_TRIAL(call, case_id, entry_name, trial_idx)                                   \
    do {                                                                                       \
        CUresult _err = (call);                                                                \
        if (_err != CUDA_SUCCESS) {                                                            \
            const char* _name = nullptr;                                                       \
            const char* _desc = nullptr;                                                       \
            cuGetErrorName(_err, &_name);                                                      \
            cuGetErrorString(_err, &_desc);                                                    \
            std::fprintf(stderr,                                                               \
                         "CUDA Driver error %d (%s: %s) in case `%s` entry `%s` trial %u "     \
                         "at %s:%d\n",                                                         \
                         static_cast<int>(_err), _name ? _name : "?", _desc ? _desc : "?",     \
                         (case_id).c_str(), (entry_name).c_str(),                              \
                         static_cast<unsigned int>(trial_idx), __FILE__, __LINE__);            \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace {

constexpr uint8_t kParamBuffer = 0;
constexpr uint8_t kParamScalarU32 = 1;
constexpr uint8_t kParamScalarI32 = 2;
constexpr uint8_t kParamScalarU64 = 3;
constexpr uint8_t kParamScalarF32 = 4;
constexpr uint8_t kParamScalarI64 = 5;

constexpr uint8_t kAccessRead = 0;
constexpr uint8_t kAccessWrite = 1;
constexpr uint8_t kAccessReadWrite = 2;

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "failed to open input file: %s\n", path.c_str());
        std::exit(1);
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        std::fprintf(stderr, "failed to stat input file: %s\n", path.c_str());
        std::exit(1);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        std::fprintf(stderr, "failed to read input file: %s\n", path.c_str());
        std::exit(1);
    }
    return buf;
}

class BinaryReader {
public:
    BinaryReader(const std::vector<uint8_t>& buf, const std::string& label)
        : data_(buf.data()), size_(buf.size()), pos_(0), label_(label) {}

    void expect_magic(const char expected[8]) {
        const uint8_t* ptr = read_slice(8);
        if (std::memcmp(ptr, expected, 8) != 0) {
            std::fprintf(stderr, "invalid binary magic in %s\n", label_.c_str());
            std::exit(1);
        }
    }

    uint8_t read_u8() {
        const uint8_t* ptr = read_slice(1);
        return ptr[0];
    }

    uint16_t read_u16() {
        const uint8_t* ptr = read_slice(2);
        uint16_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }

    uint32_t read_u32() {
        const uint8_t* ptr = read_slice(4);
        uint32_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }

    uint64_t read_u64() {
        const uint8_t* ptr = read_slice(8);
        uint64_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }

    std::string read_str() {
        const uint32_t len = read_u32();
        const uint8_t* ptr = read_slice(static_cast<size_t>(len));
        return std::string(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
    }

    const uint8_t* read_slice(size_t n) {
        if (n > size_ - pos_) {
            std::fprintf(stderr,
                         "unexpected EOF in %s at offset %zu (need %zu bytes, have %zu)\n",
                         label_.c_str(), pos_, n, size_ - pos_);
            std::exit(1);
        }
        const uint8_t* ptr = data_ + pos_;
        pos_ += n;
        return ptr;
    }

    void expect_eof() const {
        if (pos_ != size_) {
            std::fprintf(stderr, "trailing %zu bytes in %s\n", size_ - pos_, label_.c_str());
            std::exit(1);
        }
    }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
    std::string label_;
};

class BinaryWriter {
public:
    explicit BinaryWriter(const std::string& path)
        : path_(path), ofs_(path, std::ios::binary | std::ios::trunc) {
        if (!ofs_) {
            std::fprintf(stderr, "failed to open output file: %s\n", path_.c_str());
            std::exit(1);
        }
    }

    void write_bytes(const void* data, size_t n) {
        if (n == 0) return;
        ofs_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
        if (!ofs_.good()) {
            std::fprintf(stderr, "failed to write output file: %s\n", path_.c_str());
            std::exit(1);
        }
    }

    void write_u32(uint32_t v) { write_bytes(&v, sizeof(v)); }
    void write_u64(uint64_t v) { write_bytes(&v, sizeof(v)); }

    void flush() {
        ofs_.flush();
        if (!ofs_.good()) {
            std::fprintf(stderr, "failed to flush output file: %s\n", path_.c_str());
            std::exit(1);
        }
    }

private:
    std::string path_;
    std::ofstream ofs_;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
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

struct ParamDesc {
    uint8_t kind = 0;
    uint8_t access = 0;
    uint64_t bytes = 0;
};

struct KernelPackEntry {
    std::string in_pack_path;
    std::string out_pack_path;
};

std::vector<KernelPackEntry> read_manifest(const std::string& path) {
    auto raw = read_file_bytes(path);
    BinaryReader rd(raw, path);
    rd.expect_magic("VKEBMAN1");
    const uint32_t num_kernels = rd.read_u32();
    std::vector<KernelPackEntry> entries;
    entries.reserve(num_kernels);
    for (uint32_t i = 0; i < num_kernels; ++i) {
        KernelPackEntry e;
        e.in_pack_path = rd.read_str();
        e.out_pack_path = rd.read_str();
        entries.push_back(std::move(e));
    }
    rd.expect_eof();
    return entries;
}

uint32_t run_kernel_pack(const KernelPackEntry& entry_paths) {
    auto in_raw = read_file_bytes(entry_paths.in_pack_path);
    BinaryReader rd(in_raw, entry_paths.in_pack_path);
    rd.expect_magic("VKEBKIN1");

    const std::string case_id = rd.read_str();
    const std::string entry = rd.read_str();
    const std::string cubin_path = rd.read_str();

    const uint32_t gx = rd.read_u32();
    const uint32_t gy = rd.read_u32();
    const uint32_t gz = rd.read_u32();
    const uint32_t bx = rd.read_u32();
    const uint32_t by = rd.read_u32();
    const uint32_t bz = rd.read_u32();
    const uint32_t cx = rd.read_u32();
    const uint32_t cy = rd.read_u32();
    const uint32_t cz = rd.read_u32();
    const uint32_t dynamic_smem_bytes = rd.read_u32();
    const uint32_t flags = rd.read_u32();
    const bool pdl = (flags & 1u) != 0u;

    if (gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0 || cx == 0 || cy == 0 ||
        cz == 0) {
        std::fprintf(stderr, "invalid zero launch/cluster dimension in case `%s`\n",
                     case_id.c_str());
        std::exit(1);
    }

    const uint32_t num_params = rd.read_u32();
    std::vector<ParamDesc> params(num_params);
    std::vector<uint32_t> out_param_indices;
    for (uint32_t i = 0; i < num_params; ++i) {
        params[i].kind = rd.read_u8();
        params[i].access = rd.read_u8();
        (void)rd.read_u16();
        params[i].bytes = rd.read_u64();
        if (params[i].kind == kParamBuffer &&
            (params[i].access == kAccessWrite || params[i].access == kAccessReadWrite)) {
            out_param_indices.push_back(i);
        }
    }

    const uint32_t num_trials = rd.read_u32();

    auto cubin_bytes = read_file_bytes(cubin_path);
    CUmodule mod = nullptr;
    CU_CHECK(cuModuleLoadData(&mod, cubin_bytes.data()));
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, mod, entry.c_str()));

    if (dynamic_smem_bytes > 0u) {
        if (dynamic_smem_bytes > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            std::fprintf(stderr, "dynamic_smem_bytes overflow in case `%s`: %u\n", case_id.c_str(),
                         dynamic_smem_bytes);
            std::exit(1);
        }
        CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                    static_cast<int>(dynamic_smem_bytes)));
    }

    const uint64_t cluster_prod =
        static_cast<uint64_t>(cx) * static_cast<uint64_t>(cy) * static_cast<uint64_t>(cz);
    if (cluster_prod > 8u) {
        CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
    }

    bool pass_cluster_attr = false;
    if (cx != 1u || cy != 1u || cz != 1u) {
        int req_w = 0;
        int req_h = 0;
        int req_d = 0;
        CU_CHECK(cuFuncGetAttribute(&req_w, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, fn));
        CU_CHECK(cuFuncGetAttribute(&req_h, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, fn));
        CU_CHECK(cuFuncGetAttribute(&req_d, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH, fn));
        if (req_w == 0 && req_h == 0 && req_d == 0) {
            pass_cluster_attr = true;
        } else if (req_w != static_cast<int>(cx) || req_h != static_cast<int>(cy) ||
                   req_d != static_cast<int>(cz)) {
            std::fprintf(stderr,
                         "compile-time cluster (%d,%d,%d) != requested (%u,%u,%u) in case `%s`\n",
                         req_w, req_h, req_d, cx, cy, cz, case_id.c_str());
            std::exit(1);
        }
    }

    std::vector<CUdeviceptr> d_bufs(num_params, 0);
    std::vector<uint32_t> scalar32(num_params, 0);
    std::vector<uint64_t> scalar64(num_params, 0);
    std::vector<void*> arg_ptrs(num_params, nullptr);

    for (uint32_t i = 0; i < num_params; ++i) {
        const auto& p = params[i];
        if (p.kind == kParamBuffer) {
            const size_t alloc_sz = p.bytes > 0u ? static_cast<size_t>(p.bytes) : 16u;
            CU_CHECK(cuMemAlloc(&d_bufs[i], alloc_sz));
            arg_ptrs[i] = &d_bufs[i];
        } else if (p.kind == kParamScalarU32 || p.kind == kParamScalarI32 ||
                   p.kind == kParamScalarF32) {
            arg_ptrs[i] = &scalar32[i];
        } else if (p.kind == kParamScalarU64 || p.kind == kParamScalarI64) {
            arg_ptrs[i] = &scalar64[i];
        } else {
            std::fprintf(stderr, "unsupported param kind %u in case `%s`\n",
                         static_cast<unsigned int>(p.kind), case_id.c_str());
            std::exit(1);
        }
    }

    CUlaunchAttribute launch_attrs[2]{};
    unsigned int num_launch_attrs = 0;
    if (pass_cluster_attr) {
        launch_attrs[num_launch_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        launch_attrs[num_launch_attrs].value.clusterDim.x = cx;
        launch_attrs[num_launch_attrs].value.clusterDim.y = cy;
        launch_attrs[num_launch_attrs].value.clusterDim.z = cz;
        ++num_launch_attrs;
    }
    if (pdl) {
        launch_attrs[num_launch_attrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        launch_attrs[num_launch_attrs].value.programmaticStreamSerializationAllowed = 1;
        ++num_launch_attrs;
    }

    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = gz;
    cfg.blockDimX = bx;
    cfg.blockDimY = by;
    cfg.blockDimZ = bz;
    cfg.sharedMemBytes = dynamic_smem_bytes;
    cfg.hStream = nullptr;
    cfg.attrs = num_launch_attrs > 0u ? launch_attrs : nullptr;
    cfg.numAttrs = num_launch_attrs;

    BinaryWriter wr(entry_paths.out_pack_path);
    wr.write_bytes("VKEBOUT1", 8);
    wr.write_u32(num_trials);
    wr.write_u32(static_cast<uint32_t>(out_param_indices.size()));
    for (uint32_t p_idx : out_param_indices) {
        wr.write_u32(p_idx);
        wr.write_u64(params[p_idx].bytes);
    }

    size_t max_out_bytes = 0;
    for (uint32_t p_idx : out_param_indices) {
        if (static_cast<size_t>(params[p_idx].bytes) > max_out_bytes) {
            max_out_bytes = static_cast<size_t>(params[p_idx].bytes);
        }
    }
    std::vector<uint8_t> host_out(max_out_bytes);

    for (uint32_t t = 0; t < num_trials; ++t) {
        const uint32_t trial_index = rd.read_u32();
        for (uint32_t i = 0; i < num_params; ++i) {
            const auto& p = params[i];
            if (p.kind == kParamBuffer) {
                const size_t nbytes = static_cast<size_t>(p.bytes);
                if (p.access == kAccessRead || p.access == kAccessReadWrite) {
                    const uint8_t* src = rd.read_slice(nbytes);
                    if (nbytes > 0u) {
                        CU_CHECK_TRIAL(cuMemcpyHtoD(d_bufs[i], src, nbytes), case_id, entry,
                                       trial_index);
                    }
                } else if (p.access == kAccessWrite) {
                    if (nbytes > 0u) {
                        CU_CHECK_TRIAL(cuMemsetD8(d_bufs[i], 0xCCu, nbytes), case_id, entry,
                                       trial_index);
                    }
                } else {
                    std::fprintf(stderr, "invalid buffer access %u in case `%s`\n",
                                 static_cast<unsigned int>(p.access), case_id.c_str());
                    std::exit(1);
                }
            } else if (p.kind == kParamScalarU32 || p.kind == kParamScalarI32 ||
                       p.kind == kParamScalarF32) {
                scalar32[i] = rd.read_u32();
            } else if (p.kind == kParamScalarU64 || p.kind == kParamScalarI64) {
                scalar64[i] = rd.read_u64();
            }
        }

        void** launch_params = num_params > 0u ? arg_ptrs.data() : nullptr;
        CU_CHECK_TRIAL(cuLaunchKernelEx(&cfg, fn, launch_params, nullptr), case_id, entry,
                       trial_index);
        CU_CHECK_TRIAL(cuStreamSynchronize(nullptr), case_id, entry, trial_index);

        wr.write_u32(trial_index);
        for (uint32_t p_idx : out_param_indices) {
            const size_t nbytes = static_cast<size_t>(params[p_idx].bytes);
            if (nbytes > 0u) {
                CU_CHECK_TRIAL(cuMemcpyDtoH(host_out.data(), d_bufs[p_idx], nbytes), case_id, entry,
                               trial_index);
                wr.write_bytes(host_out.data(), nbytes);
            }
        }
    }

    rd.expect_eof();
    wr.flush();

    for (uint32_t i = 0; i < num_params; ++i) {
        if (params[i].kind == kParamBuffer && d_bufs[i] != 0) {
            CU_CHECK(cuMemFree(d_bufs[i]));
        }
    }
    CU_CHECK(cuModuleUnload(mod));
    return num_trials;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <suite_manifest.bin> <device_info.json>\n", argv[0]);
        return 1;
    }

    const std::string manifest_path = argv[1];
    const std::string dev_info_path = argv[2];
    const auto entries = read_manifest(manifest_path);

    CU_CHECK(cuInit(0));
    CUdevice dev = 0;
    CU_CHECK(cuDeviceGet(&dev, 0));

    char dev_name[256] = {};
    int cc_maj = 0;
    int cc_min = 0;
    int drv_ver = 0;
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CU_CHECK(cuDriverGetVersion(&drv_ver));

    CUcontext ctx = nullptr;
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    {
        std::ofstream dev_ofs(dev_info_path, std::ios::trunc);
        if (!dev_ofs) {
            std::fprintf(stderr, "failed to open device info output: %s\n", dev_info_path.c_str());
            return 1;
        }
        dev_ofs << "{\n";
        dev_ofs << "  \"gpu_name\": \"" << json_escape(dev_name) << "\",\n";
        dev_ofs << "  \"compute_capability\": \"" << cc_maj << "." << cc_min << "\",\n";
        dev_ofs << "  \"driver_version\": " << drv_ver << "\n";
        dev_ofs << "}\n";
        dev_ofs.flush();
        if (!dev_ofs.good()) {
            std::fprintf(stderr, "failed to write device info output: %s\n", dev_info_path.c_str());
            return 1;
        }
    }

    uint64_t total_trials = 0;
    for (const auto& e : entries) {
        total_trials += static_cast<uint64_t>(run_kernel_pack(e));
    }

    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
    std::printf("Executed %zu kernels (%llu trials) on %s (sm_%d%d, driver %d)\n", entries.size(),
                static_cast<unsigned long long>(total_trials), dev_name, cc_maj, cc_min, drv_ver);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# Toolchain helpers
# ---------------------------------------------------------------------------


def resolve_cuda_root() -> Path:
    for tool in ("ptxas", "nvcc"):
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


def get_ptxas_version() -> str:
    lines = [ln.strip() for ln in run_cmd(["ptxas", "--version"]).stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("`ptxas --version` produced empty output")
    return lines[-1]


def parse_ptxas_verbose(stderr: str, expected_entries: list[str]) -> dict[str, dict[str, int]]:
    """Strictly parse per-function `ptxas -v` diagnostics; fail closed on missing entry or spill."""
    if not expected_entries:
        raise RuntimeError("expected_entries must be non-empty")
    blocks = re.split(r"(?=ptxas info\s*:\s*Compiling entry function\s+')", stderr)
    stats: dict[str, dict[str, int]] = {}
    for blk in blocks:
        fn_m = re.search(r"Compiling entry function '([^']+)'", blk)
        if not fn_m:
            for spill_m in re.finditer(
                r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
                blk,
            ):
                sf, ss, sl = int(spill_m.group(1)), int(spill_m.group(2)), int(spill_m.group(3))
                if sf > 0 or ss > 0 or sl > 0:
                    raise RuntimeError(
                        f"non-zero stack/spill outside entry block: "
                        f"stack_frame={sf}, spill_stores={ss}, spill_loads={sl}"
                    )
            continue
        fn_name = fn_m.group(1)
        spill_matches = list(
            re.finditer(
                r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
                blk,
            )
        )
        if not spill_matches:
            raise RuntimeError(f"ptxas -v missing stack/spill line for `{fn_name}`:\n{blk}")
        for spill_m in spill_matches:
            sf = int(spill_m.group(1))
            ss = int(spill_m.group(2))
            sl = int(spill_m.group(3))
            if sf > 0 or ss > 0 or sl > 0:
                raise RuntimeError(
                    f"non-zero stack/spill in `{fn_name}`: "
                    f"stack_frame={sf}, spill_stores={ss}, spill_loads={sl}"
                )
        stack_frame = int(spill_matches[0].group(1))
        spill_stores = int(spill_matches[0].group(2))
        spill_loads = int(spill_matches[0].group(3))
        reg_m = re.search(r"Used\s+(\d+)\s+registers", blk)
        if not reg_m:
            raise RuntimeError(f"ptxas -v missing register count for `{fn_name}`:\n{blk}")
        regs = int(reg_m.group(1))
        if regs <= 0:
            raise RuntimeError(f"invalid register count {regs} for `{fn_name}`")
        smem_m = re.search(
            r"Used\s+\d+\s+registers[^\n]*?,\s*(\d+(?:\+\d+)*)\s+bytes\s+smem", blk
        )
        smem_bytes = sum(int(part) for part in smem_m.group(1).split("+")) if smem_m else 0
        stats[fn_name] = {
            "registers": regs,
            "smem_bytes": smem_bytes,
            "stack_frame": stack_frame,
            "spill_stores": spill_stores,
            "spill_loads": spill_loads,
            "spill_bytes": stack_frame + spill_stores + spill_loads,
        }

    for entry in expected_entries:
        if entry not in stats:
            raise RuntimeError(
                f"ptxas -v missing expected entry `{entry}` (found: {sorted(stats)})\n{stderr}"
            )
    return stats


def compile_ptx_strict(
    ptx_path: Path,
    cubin_path: Path,
    expected_entries: list[str],
) -> dict[str, dict[str, int]]:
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


def extract_sass_opcodes(cubin_path: Path) -> list[str]:
    """Run `cuobjdump --dump-sass` and return sorted unique relevant hardware instruction mnemonics."""
    proc = run_cmd(["cuobjdump", "--dump-sass", str(cubin_path)])
    found: set[str] = set()
    for line in proc.stdout.splitlines():
        m = SASS_INST_LINE_RE.search(line)
        if not m:
            continue
        op = m.group(1)
        if RELEVANT_SASS_RE.match(op):
            found.add(op)
    return sorted(found)


def compile_runner(work_dir: Path) -> Path:
    cuda_root = resolve_cuda_root()
    runner_cpp = work_dir / "sm120_error_bounds_runner.cpp"
    runner_bin = work_dir / "sm120_error_bounds_runner"
    runner_cpp.write_text(RUNNER_CPP, encoding="utf-8")

    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("C++ compiler (`g++` or `c++`) not found in PATH")

    cmd = [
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
    if stubs.is_dir():
        cmd.append(f"-L{stubs}")
    lib64 = cuda_root / "lib64"
    if lib64.is_dir():
        cmd.append(f"-L{lib64}")
    cmd.append("-lcuda")
    run_cmd(cmd)
    return runner_bin


# ---------------------------------------------------------------------------
# Binary pack serialization & validation
# ---------------------------------------------------------------------------


def _require_int(val: Any, label: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise RuntimeError(f"{label}: expected integer, got {type(val).__name__}")
    if val < lo or val > hi:
        raise RuntimeError(f"{label}: integer {val} out of range [{lo}, {hi}]")
    return val


def _require_dim3(val: Any, label: str) -> tuple[int, int, int]:
    if not isinstance(val, list) or len(val) != 3:
        raise RuntimeError(f"{label}: expected 3-element integer list, got {val!r}")
    return (
        _require_int(val[0], f"{label}[0]", 1, 0xFFFFFFFF),
        _require_int(val[1], f"{label}[1]", 1, 0xFFFFFFFF),
        _require_int(val[2], f"{label}[2]", 1, 0xFFFFFFFF),
    )


def _pack_str(buf: bytearray, text: str) -> None:
    enc = text.encode("utf-8")
    buf.extend(struct.pack("<I", len(enc)))
    buf.extend(enc)


def _encode_scalar_bytes(
    param: dict[str, Any],
    scalars: dict[str, Any],
    case_id: str,
    trial_index: int,
) -> tuple[bytes, str]:
    """Encode one scalar parameter into raw little-endian bytes and return `(bytes, consumed_key)`."""
    kind = param["kind"]
    name = param["name"]
    ctx = f"case `{case_id}` trial {trial_index} scalar `{name}` ({kind})"

    if kind == "scalar_f32":
        bits_key = f"{name}_bits_u32"
        has_bits = bits_key in scalars
        has_raw = name in scalars
        if has_bits and has_raw:
            raise RuntimeError(f"{ctx}: ambiguous keys `{bits_key}` and `{name}` both present")
        if has_bits:
            bits = _require_int(scalars[bits_key], f"{ctx}[{bits_key}]", 0, 0xFFFFFFFF)
            return struct.pack("<I", bits), bits_key
        if has_raw:
            raw_v = scalars[name]
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                raise RuntimeError(f"{ctx}: expected float/number, got {type(raw_v).__name__}")
            return struct.pack("<f", float(raw_v)), name
        raise RuntimeError(f"{ctx}: missing required key `{bits_key}` (or `{name}`)")

    if name not in scalars:
        raise RuntimeError(f"{ctx}: missing required key `{name}`")

    val = scalars[name]
    if kind == "scalar_u32":
        return struct.pack("<I", _require_int(val, ctx, 0, 0xFFFFFFFF)), name
    if kind == "scalar_i32":
        return struct.pack("<i", _require_int(val, ctx, -(1 << 31), (1 << 31) - 1)), name
    if kind == "scalar_u64":
        return struct.pack("<Q", _require_int(val, ctx, 0, 0xFFFFFFFFFFFFFFFF)), name
    if kind == "scalar_i64":
        return struct.pack("<q", _require_int(val, ctx, -(1 << 63), (1 << 63) - 1)), name
    raise RuntimeError(f"{ctx}: unsupported scalar kind `{kind}`")


def serialize_kernel_input_pack(
    kernel: dict[str, Any],
    cubin_path: Path,
) -> tuple[bytes, list[tuple[int, str, int]]]:
    """Validate a kernel entry and serialize all trials into a compact binary input pack.

    Returns `(pack_bytes, out_buffers)` where `out_buffers` lists `(param_index, name, bytes)` for
    every `write` and `read_write` buffer in parameter order.
    """
    case_id = kernel.get("case_id")
    entry = kernel.get("entry")
    if not isinstance(case_id, str) or not case_id:
        raise RuntimeError(f"kernel missing non-empty `case_id`: {case_id!r}")
    if not isinstance(entry, str) or not entry:
        raise RuntimeError(f"case `{case_id}` missing non-empty `entry`")

    grid = _require_dim3(kernel.get("grid"), f"case `{case_id}` grid")
    block = _require_dim3(kernel.get("block"), f"case `{case_id}` block")
    cluster_raw = kernel.get("cluster", [1, 1, 1])
    cluster = _require_dim3(cluster_raw, f"case `{case_id}` cluster")
    for axis in range(3):
        if grid[axis] % cluster[axis] != 0:
            raise RuntimeError(
                f"case `{case_id}` grid[{axis}]={grid[axis]} is not divisible by "
                f"cluster[{axis}]={cluster[axis]}"
            )

    dyn_smem = _require_int(
        kernel.get("dynamic_smem_bytes", 0),
        f"case `{case_id}` dynamic_smem_bytes",
        0,
        (1 << 31) - 1,
    )
    pdl = kernel.get("pdl", False)
    if not isinstance(pdl, bool):
        raise RuntimeError(f"case `{case_id}` pdl must be boolean, got {type(pdl).__name__}")

    params = kernel.get("params")
    if not isinstance(params, list):
        raise RuntimeError(f"case `{case_id}` params must be a list")

    seen_param_names: set[str] = set()
    buf_param_names: set[str] = set()
    out_buffers: list[tuple[int, str, int]] = []
    parsed_params: list[tuple[int, int, int, dict[str, Any]]] = []

    for p_idx, p in enumerate(params):
        if not isinstance(p, dict):
            raise RuntimeError(f"case `{case_id}` param[{p_idx}] must be an object")
        kind = p.get("kind")
        name = p.get("name")
        if kind not in PARAM_KIND_CODES:
            raise RuntimeError(f"case `{case_id}` param[{p_idx}] unsupported kind `{kind}`")
        if not isinstance(name, str) or not name:
            raise RuntimeError(f"case `{case_id}` param[{p_idx}] missing non-empty `name`")
        if name in seen_param_names:
            raise RuntimeError(f"case `{case_id}` duplicate param name `{name}`")
        seen_param_names.add(name)

        kind_code = PARAM_KIND_CODES[kind]
        if kind == "buffer":
            access = p.get("access")
            if access not in ACCESS_CODES:
                raise RuntimeError(
                    f"case `{case_id}` buffer `{name}` unsupported access `{access}` "
                    f"(expected one of {sorted(ACCESS_CODES)})"
                )
            nbytes = _require_int(p.get("bytes"), f"case `{case_id}` buffer `{name}` bytes", 0, (1 << 40))
            access_code = ACCESS_CODES[access]
            buf_param_names.add(name)
            if access in ("write", "read_write"):
                out_buffers.append((p_idx, name, nbytes))
            parsed_params.append((kind_code, access_code, nbytes, p))
        else:
            nbytes = 8 if kind in ("scalar_u64", "scalar_i64") else 4
            parsed_params.append((kind_code, 0, nbytes, p))

    trials = kernel.get("trials")
    if not isinstance(trials, list):
        raise RuntimeError(f"case `{case_id}` trials must be a list")

    pack = bytearray()
    pack.extend(KERNEL_IN_MAGIC)
    _pack_str(pack, case_id)
    _pack_str(pack, entry)
    _pack_str(pack, str(cubin_path))
    pack.extend(
        struct.pack(
            "<IIIIIIIIIII",
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            cluster[0],
            cluster[1],
            cluster[2],
            dyn_smem,
            1 if pdl else 0,
        )
    )
    pack.extend(struct.pack("<I", len(parsed_params)))
    for kind_code, access_code, nbytes, _ in parsed_params:
        pack.extend(struct.pack("<BBHQ", kind_code, access_code, 0, nbytes))
    pack.extend(struct.pack("<I", len(trials)))

    for t_pos, trial in enumerate(trials):
        if not isinstance(trial, dict):
            raise RuntimeError(f"case `{case_id}` trials[{t_pos}] must be an object")
        trial_index = _require_int(
            trial.get("trial_index"),
            f"case `{case_id}` trials[{t_pos}].trial_index",
            0,
            0xFFFFFFFF,
        )
        tag = trial.get("tag")
        if not isinstance(tag, str):
            raise RuntimeError(f"case `{case_id}` trial {trial_index} missing string `tag`")

        buffers_hex = trial.get("buffers_hex", {})
        scalars = trial.get("scalars", {})
        if not isinstance(buffers_hex, dict):
            raise RuntimeError(f"case `{case_id}` trial {trial_index} `buffers_hex` must be object")
        if not isinstance(scalars, dict):
            raise RuntimeError(f"case `{case_id}` trial {trial_index} `scalars` must be object")

        unknown_bufs = set(buffers_hex.keys()) - buf_param_names
        if unknown_bufs:
            raise RuntimeError(
                f"case `{case_id}` trial {trial_index} unknown buffer keys: {sorted(unknown_bufs)}"
            )

        consumed_scalar_keys: set[str] = set()
        pack.extend(struct.pack("<I", trial_index))

        for kind_code, access_code, nbytes, p in parsed_params:
            pname = p["name"]
            if kind_code == PARAM_KIND_CODES["buffer"]:
                if access_code in (ACCESS_CODES["read"], ACCESS_CODES["read_write"]):
                    if pname not in buffers_hex:
                        raise RuntimeError(
                            f"case `{case_id}` trial {trial_index} missing input buffer `{pname}`"
                        )
                    hex_str = buffers_hex[pname]
                    if not isinstance(hex_str, str):
                        raise RuntimeError(
                            f"case `{case_id}` trial {trial_index} buffer `{pname}` must be hex string"
                        )
                    try:
                        raw = bytes.fromhex(hex_str)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"case `{case_id}` trial {trial_index} buffer `{pname}` invalid hex: {exc}"
                        ) from exc
                    if len(raw) != nbytes:
                        raise RuntimeError(
                            f"case `{case_id}` trial {trial_index} buffer `{pname}` byte length "
                            f"mismatch: expected {nbytes}, got {len(raw)}"
                        )
                    pack.extend(raw)
                elif pname in buffers_hex:
                    # Write-only buffers are poisoned with 0xCC on device; still validate hex length if given.
                    hex_str = buffers_hex[pname]
                    if not isinstance(hex_str, str):
                        raise RuntimeError(
                            f"case `{case_id}` trial {trial_index} write buffer `{pname}` must be hex string"
                        )
                    raw = bytes.fromhex(hex_str)
                    if len(raw) != nbytes:
                        raise RuntimeError(
                            f"case `{case_id}` trial {trial_index} write buffer `{pname}` byte length "
                            f"mismatch: expected {nbytes}, got {len(raw)}"
                        )
            else:
                raw_scalar, used_key = _encode_scalar_bytes(p, scalars, case_id, trial_index)
                consumed_scalar_keys.add(used_key)
                pack.extend(raw_scalar)

        extra_scalars = set(scalars.keys()) - consumed_scalar_keys
        if extra_scalars:
            raise RuntimeError(
                f"case `{case_id}` trial {trial_index} unknown scalar keys: {sorted(extra_scalars)}"
            )

    return bytes(pack), out_buffers


def deserialize_kernel_output_pack(
    out_bytes: bytes,
    case_id: str,
    trials: list[dict[str, Any]],
    expected_out_buffers: list[tuple[int, str, int]],
) -> list[dict[str, Any]]:
    """Parse a kernel binary output pack with strict magic, index, and byte-length checks."""
    pos = 0
    total = len(out_bytes)

    def read_exact(n: int) -> bytes:
        nonlocal pos
        if pos + n > total:
            raise RuntimeError(
                f"case `{case_id}` output pack truncated at {pos} (need {n}, have {total - pos})"
            )
        chunk = out_bytes[pos : pos + n]
        pos += n
        return chunk

    magic = read_exact(8)
    if magic != KERNEL_OUT_MAGIC:
        raise RuntimeError(f"case `{case_id}` output pack bad magic: {magic!r}")

    num_trials, num_out_bufs = struct.unpack("<II", read_exact(8))
    if num_trials != len(trials):
        raise RuntimeError(
            f"case `{case_id}` output pack trial count mismatch: expected {len(trials)}, got {num_trials}"
        )
    if num_out_bufs != len(expected_out_buffers):
        raise RuntimeError(
            f"case `{case_id}` output pack buffer count mismatch: "
            f"expected {len(expected_out_buffers)}, got {num_out_bufs}"
        )

    for exp_idx, exp_name, exp_bytes in expected_out_buffers:
        p_idx, nbytes = struct.unpack("<IQ", read_exact(12))
        if p_idx != exp_idx or nbytes != exp_bytes:
            raise RuntimeError(
                f"case `{case_id}` output pack header mismatch for `{exp_name}`: "
                f"expected (param={exp_idx}, bytes={exp_bytes}), got (param={p_idx}, bytes={nbytes})"
            )

    trial_results: list[dict[str, Any]] = []
    for t_pos, trial in enumerate(trials):
        (out_trial_idx,) = struct.unpack("<I", read_exact(4))
        exp_trial_idx = int(trial["trial_index"])
        if out_trial_idx != exp_trial_idx:
            raise RuntimeError(
                f"case `{case_id}` output pack trial[{t_pos}] index mismatch: "
                f"expected {exp_trial_idx}, got {out_trial_idx}"
            )
        outputs_unsorted: dict[str, str] = {}
        for _, buf_name, nbytes in expected_out_buffers:
            outputs_unsorted[buf_name] = read_exact(nbytes).hex()
        outputs_hex = {k: outputs_unsorted[k] for k in sorted(outputs_unsorted)}
        trial_results.append(
            {
                "trial_index": exp_trial_idx,
                "tag": trial["tag"],
                "outputs_hex": outputs_hex,
            }
        )

    if pos != total:
        raise RuntimeError(f"case `{case_id}` output pack has {total - pos} trailing bytes")
    return trial_results


def serialize_suite_manifest(entries: list[tuple[Path, Path]]) -> bytes:
    buf = bytearray()
    buf.extend(MANIFEST_MAGIC)
    buf.extend(struct.pack("<I", len(entries)))
    for in_pack, out_pack in entries:
        _pack_str(buf, str(in_pack))
        _pack_str(buf, str(out_pack))
    return bytes(buf)


def self_check_pack_codec(work_dir: Path) -> None:
    """Offline round-trip validation of input/output binary pack codecs (zero GPU required)."""
    sample_kernel: dict[str, Any] = {
        "case_id": "codec_self_check",
        "entry": SMOKE_ENTRY,
        "grid": [2, 1, 1],
        "block": [32, 1, 1],
        "cluster": [2, 1, 1],
        "dynamic_smem_bytes": 128,
        "pdl": True,
        "params": [
            {"kind": "buffer", "name": "a", "access": "read", "bytes": 8},
            {"kind": "buffer", "name": "state", "access": "read_write", "bytes": 4},
            {"kind": "buffer", "name": "out", "access": "write", "bytes": 8},
            {"kind": "scalar_u32", "name": "m"},
            {"kind": "scalar_i32", "name": "k"},
            {"kind": "scalar_u64", "name": "n"},
            {"kind": "scalar_f32", "name": "eps"},
        ],
        "trials": [
            {
                "trial_index": 0,
                "tag": "smoke_trial",
                "buffers_hex": {
                    "a": "0000803f00000040",
                    "state": "00004040",
                },
                "scalars": {
                    "m": 32,
                    "k": -7,
                    "n": 1024,
                    "eps_bits_u32": 897988541,
                },
            }
        ],
    }
    in_pack, out_bufs = serialize_kernel_input_pack(sample_kernel, work_dir / "dummy.cubin")
    if not in_pack.startswith(KERNEL_IN_MAGIC):
        raise RuntimeError("input pack self-check bad magic")
    if out_bufs != [(1, "state", 4), (2, "out", 8)]:
        raise RuntimeError(f"unexpected out_bufs in self-check: {out_bufs}")

    fake_out = bytearray()
    fake_out.extend(KERNEL_OUT_MAGIC)
    fake_out.extend(struct.pack("<II", 1, 2))
    fake_out.extend(struct.pack("<IQ", 1, 4))
    fake_out.extend(struct.pack("<IQ", 2, 8))
    fake_out.extend(struct.pack("<I", 0))
    fake_out.extend(bytes.fromhex("deadbeef"))
    fake_out.extend(bytes.fromhex("0123456789abcdef"))

    parsed = deserialize_kernel_output_pack(
        bytes(fake_out),
        "codec_self_check",
        sample_kernel["trials"],
        out_bufs,
    )
    if parsed != [
        {
            "trial_index": 0,
            "tag": "smoke_trial",
            "outputs_hex": {"out": "0123456789abcdef", "state": "deadbeef"},
        }
    ]:
        raise RuntimeError(f"output pack self-check mismatch: {parsed}")


# ---------------------------------------------------------------------------
# Compile-only gate & real silicon batch execution
# ---------------------------------------------------------------------------


def run_compile_only(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    ptx_dir = work_dir / "ptx"
    cubin_dir = work_dir / "cubins"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    cubin_dir.mkdir(parents=True, exist_ok=True)

    _ = get_ptxas_version()
    runner_bin = compile_runner(work_dir)
    if not runner_bin.is_file():
        raise RuntimeError(f"runner binary missing after compilation: {runner_bin}")

    # Compile built-in sm_120a smoke PTX kernel (assert 0 spills, 0 stack frame).
    smoke_ptx_path = ptx_dir / f"{SMOKE_ENTRY}.ptx"
    smoke_cubin_path = cubin_dir / f"{SMOKE_ENTRY}.cubin"
    smoke_ptx_path.write_text(SMOKE_PTX, encoding="utf-8")
    smoke_stats = compile_ptx_strict(smoke_ptx_path, smoke_cubin_path, [SMOKE_ENTRY])[SMOKE_ENTRY]
    smoke_sass = extract_sass_opcodes(smoke_cubin_path)

    # Compile the four adversarial corpus tolerance clean.ptx kernels (assert 0 spills, 0 stack frame).
    verikernel_root = Path(__file__).resolve().parent.parent
    corpus_root = verikernel_root / "corpus/adversarial"
    compiled_summary: list[str] = [
        f"{SMOKE_ENTRY}({smoke_stats['registers']}r/{smoke_stats['smem_bytes']}B,sass={len(smoke_sass)})"
    ]
    for case_name in CORPUS_TOLERANCE_CASES:
        case_dir = corpus_root / case_name
        ptx_path = case_dir / "clean.ptx"
        launch_path = case_dir / "launch_clean.json"
        if not ptx_path.is_file():
            raise RuntimeError(f"missing corpus tolerance PTX: {ptx_path}")
        if not launch_path.is_file():
            raise RuntimeError(f"missing corpus tolerance launch spec: {launch_path}")
        entry = json.loads(launch_path.read_text(encoding="utf-8"))["entry"]
        cubin_path = cubin_dir / f"{case_name}.cubin"
        k_stats = compile_ptx_strict(ptx_path, cubin_path, [entry])[entry]
        k_sass = extract_sass_opcodes(cubin_path)
        compiled_summary.append(
            f"{case_name}({k_stats['registers']}r/{k_stats['smem_bytes']}B,sass={len(k_sass)})"
        )

    self_check_pack_codec(work_dir)
    print(
        "compile-only OK: sm120_error_bounds_runner + 1 smoke PTX + "
        f"{len(CORPUS_TOLERANCE_CASES)} corpus tolerance clean.ptx cubins (0 spills, 0 stack): "
        + ", ".join(compiled_summary)
    )


def execute_bundle(work_dir: Path, bundle_path: Path, out_json_path: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    ptx_dir = work_dir / "ptx"
    cubin_dir = work_dir / "cubins"
    pack_dir = work_dir / "packs"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    cubin_dir.mkdir(parents=True, exist_ok=True)
    pack_dir.mkdir(parents=True, exist_ok=True)

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            f"unsupported bundle schema_version: expected {SCHEMA_VERSION}, "
            f"got {bundle.get('schema_version')!r}"
        )
    suite_sha256 = bundle.get("suite_sha256")
    if not isinstance(suite_sha256, str) or not suite_sha256:
        raise RuntimeError("bundle missing non-empty `suite_sha256`")
    kernels = bundle.get("kernels")
    if not isinstance(kernels, list) or not kernels:
        raise RuntimeError("bundle `kernels` must be a non-empty list")

    ptxas_version = get_ptxas_version()
    runner_bin = compile_runner(work_dir)

    seen_cases: set[str] = set()
    manifest_entries: list[tuple[Path, Path]] = []
    kernel_meta: list[dict[str, Any]] = []

    for idx, k in enumerate(kernels):
        if not isinstance(k, dict):
            raise RuntimeError(f"bundle kernels[{idx}] must be an object")
        case_id = k.get("case_id")
        entry = k.get("entry")
        ptx_src = k.get("ptx")
        if not isinstance(case_id, str) or not case_id:
            raise RuntimeError(f"bundle kernels[{idx}] missing non-empty `case_id`")
        if case_id in seen_cases:
            raise RuntimeError(f"duplicate `case_id` in bundle: `{case_id}`")
        seen_cases.add(case_id)
        if not isinstance(entry, str) or not entry:
            raise RuntimeError(f"case `{case_id}` missing non-empty `entry`")
        if not isinstance(ptx_src, str) or not ptx_src:
            raise RuntimeError(f"case `{case_id}` missing non-empty `ptx`")

        for sha_key in ("ptx_sha256", "spec_sha256", "launch_sha256", "trials_input_sha256"):
            val = k.get(sha_key)
            if not isinstance(val, str) or not val:
                raise RuntimeError(f"case `{case_id}` missing non-empty `{sha_key}`")

        actual_ptx_sha = hashlib.sha256(ptx_src.encode("utf-8")).hexdigest()
        if actual_ptx_sha != k["ptx_sha256"]:
            raise RuntimeError(
                f"case `{case_id}` ptx_sha256 mismatch: bundle={k['ptx_sha256']} "
                f"actual={actual_ptx_sha}"
            )

        safe_stem = f"{idx:03d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', case_id)}"
        ptx_path = ptx_dir / f"{safe_stem}.ptx"
        cubin_path = cubin_dir / f"{safe_stem}.cubin"
        in_pack_path = pack_dir / f"{safe_stem}.in.pack"
        out_pack_path = pack_dir / f"{safe_stem}.out.pack"

        ptx_path.write_text(ptx_src, encoding="utf-8")
        ptx_stats = compile_ptx_strict(ptx_path, cubin_path, [entry])[entry]
        sass_opcodes = extract_sass_opcodes(cubin_path)
        in_pack_bytes, out_buffers = serialize_kernel_input_pack(k, cubin_path)
        in_pack_path.write_bytes(in_pack_bytes)

        manifest_entries.append((in_pack_path, out_pack_path))
        kernel_meta.append(
            {
                "kernel": k,
                "ptx_stats": ptx_stats,
                "sass_opcodes": sass_opcodes,
                "out_buffers": out_buffers,
                "out_pack_path": out_pack_path,
            }
        )

    manifest_path = work_dir / "suite_manifest.bin"
    device_info_path = work_dir / "device_info.json"
    manifest_path.write_bytes(serialize_suite_manifest(manifest_entries))

    run_cmd([str(runner_bin), str(manifest_path), str(device_info_path)], capture=False)

    dev_info = json.loads(device_info_path.read_text(encoding="utf-8"))
    out_kernels: list[dict[str, Any]] = []
    total_trials = 0
    for meta in kernel_meta:
        k = meta["kernel"]
        ptx_stats = meta["ptx_stats"]
        trial_outputs = deserialize_kernel_output_pack(
            meta["out_pack_path"].read_bytes(),
            k["case_id"],
            k["trials"],
            meta["out_buffers"],
        )
        total_trials += len(trial_outputs)
        out_kernels.append(
            {
                "case_id": k["case_id"],
                "entry": k["entry"],
                "ptx_sha256": k["ptx_sha256"],
                "spec_sha256": k["spec_sha256"],
                "launch_sha256": k["launch_sha256"],
                "trials_input_sha256": k["trials_input_sha256"],
                "registers": ptx_stats["registers"],
                "smem_bytes": ptx_stats["smem_bytes"],
                "spill_bytes": ptx_stats["spill_bytes"],
                "sass_opcodes": meta["sass_opcodes"],
                "trials": trial_outputs,
            }
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "gpu_name": dev_info["gpu_name"],
        "compute_capability": dev_info["compute_capability"],
        "driver_version": dev_info["driver_version"],
        "ptxas_version": ptxas_version,
        "suite_sha256": suite_sha256,
        "kernels": out_kernels,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Wrote sm_{dev_info['compute_capability']} error-bounds raw silicon report -> "
        f"{out_json_path} ({len(out_kernels)} kernels, {total_trials} trials)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Blackwell (sm_120a) CUDA Driver API batch runner for numerical error-bounds validation"
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch build directory (created if missing; defaults to a temporary directory).",
    )
    ap.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Path to Rust-exported JSON input bundle.",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Path to write raw silicon execution output JSON.",
    )
    ap.add_argument(
        "--compile-only",
        action="store_true",
        help="Compile the C++17 runner, built-in smoke PTX, and 4 corpus tolerance clean.ptx kernels (0 spills) without touching any GPU.",
    )
    args = ap.parse_args()

    if not args.compile_only and (args.bundle is None or args.out_json is None):
        ap.error("--bundle and --out-json are required unless --compile-only is set")

    def run_in_dir(wdir: Path) -> int:
        if args.compile_only:
            run_compile_only(wdir)
            return 0
        assert args.bundle is not None and args.out_json is not None
        execute_bundle(wdir, args.bundle, args.out_json)
        return 0

    if args.work_dir is not None:
        return run_in_dir(args.work_dir)
    with tempfile.TemporaryDirectory(prefix="sm120_error_bounds_") as tmp:
        return run_in_dir(Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
