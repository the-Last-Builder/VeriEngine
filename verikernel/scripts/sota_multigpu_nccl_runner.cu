// Live 8xH20 (`sm_90a`, NVSwitch NVLS + VMM P2P) multi-GPU collective verification & NCCL 2.x
// benchmark runner.
//
// Compiles cleanly with:
//   nvcc -O3 -std=c++17 -arch=sm_90a sota_multigpu_nccl_runner.cu -o runner -lcuda -lcudart -lnccl
//
// Exercises all 4 certified `verikernel` multi-GPU cubins across 8 GPUs using 1 host thread per
// GPU:
//   1. `nvls_allreduce_bf16_multimem` (`cuMulticast*` NVSwitch multicast buffers + MulticastCounter)
//   2. `p2p_allreduce_bf16_oneshot`   (POSIX-FD exportable CUDA VMM symmetric P2P + PeerMailbox)
//   3. `moe_nvlink_dispatch_bf16`     (POSIX-FD exportable CUDA VMM symmetric P2P + null-slot guard)
//   4. `moe_nvlink_combine_bf16`      (POSIX-FD exportable CUDA VMM symmetric P2P gather-reduce)
//
// For every kernel, validates:
//   - Full 8-rank FP64 reference parity (0 envelope violations);
//   - 1,000-step back-to-back `cudaGraphLaunch` replay (`cudaStreamCaptureModeThreadLocal`,
//     zero host sync inside the loop, verifying `p_epoch` advanced by +2000 on every CTA/rank);
//   - `u32` epoch rollover across `2^32` (preset `0xFFFFFFF8u`, 16 consecutive launches);
//   - Steady-state CUDA event latency & ratio vs tuned `NCCL 2.x` (`K_BURST = 20`, 25 alternating
//     samples after 15 warmup launches).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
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

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _err = (call);                                                           \
        if (_err != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d\n",                    \
                         static_cast<int>(_err), cudaGetErrorString(_err), __FILE__,         \
                         __LINE__);                                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define NCCL_CHECK(call)                                                                    \
    do {                                                                                    \
        ncclResult_t _res = (call);                                                         \
        if (_res != ncclSuccess) {                                                          \
            std::fprintf(stderr, "NCCL error %d (%s) at %s:%d\n", static_cast<int>(_res),   \
                         ncclGetErrorString(_res), __FILE__, __LINE__);                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static constexpr int WORLD_SIZE = 8;
static constexpr int WARMUP_ITERS = 15;
static constexpr int K_BURST = 20;
static constexpr int TIMED_SAMPLES = 25;
static constexpr int GRAPH_REPLAY_STEPS = 1000;
static constexpr int ROLLOVER_STEPS = 16;

// ---------------------------------------------------------------------------
// Reusable C++17 multi-thread host barrier
// ---------------------------------------------------------------------------

class CpuBarrier {
  public:
    explicit CpuBarrier(int count) : count_(count), waiting_(0), generation_(0) {}

    void wait() {
        std::unique_lock<std::mutex> lock(mu_);
        int gen = generation_;
        if (++waiting_ == count_) {
            waiting_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&]() { return generation_ != gen; });
        }
    }

  private:
    int count_;
    int waiting_;
    int generation_;
    std::mutex mu_;
    std::condition_variable cv_;
};

static size_t gcd_sz(size_t a, size_t b) {
    while (b != 0) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

static size_t lcm_sz(size_t a, size_t b) {
    return (a / gcd_sz(a, b)) * b;
}

static size_t round_up_sz(size_t n, size_t align) {
    if (align == 0) return n;
    return ((n + align - 1) / align) * align;
}

static double median_of(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    if (n == 0) return 0.0;
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

static std::vector<char> read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "failed to open cubin: %s\n", path.c_str());
        std::exit(1);
    }
    std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(sz));
    if (!in.read(buf.data(), sz)) {
        std::fprintf(stderr, "failed to read cubin: %s\n", path.c_str());
        std::exit(1);
    }
    return buf;
}

static uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t out = 0;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

static float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16 b;
    std::memcpy(&b, &bits, sizeof(b));
    return __bfloat162float(b);
}

static std::vector<uint16_t> synth_bf16(size_t len, size_t seed) {
    std::vector<uint16_t> out(len);
    for (size_t i = 0; i < len; ++i) {
        float v = static_cast<float>(static_cast<int>((i * 7 + seed * 13) % 17) - 8) * 0.125f;
        out[i] = f32_to_bf16_bits(v);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Vectorized 16B local MoE combine baseline kernel (paired with NCCL all-to-all)
// ---------------------------------------------------------------------------

__global__ void k_local_moe_combine_bf16(
    const uint4* __restrict__ recv_rows,
    const float* __restrict__ weights,
    uint4* __restrict__ out,
    uint32_t t_tokens) {
    constexpr uint32_t H_VEC = 2048 / 8;  // 256 x 16B vectors per token
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tok >= t_tokens || tid >= H_VEC) return;

    const float w0 = weights[tok * 2 + 0];
    const float w1 = weights[tok * 2 + 1];
    // Balanced routing places (tok, 0) and (tok, 1) contiguously in `recv_rows` after NCCL recv.
    const uint4 v0 = recv_rows[(static_cast<size_t>(tok) * 2 + 0) * H_VEC + tid];
    const uint4 v1 = recv_rows[(static_cast<size_t>(tok) * 2 + 1) * H_VEC + tid];

    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    uint32_t res[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b0, b1;
        std::memcpy(&b0, &a0[i], sizeof(b0));
        std::memcpy(&b1, &a1[i], sizeof(b1));
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        float2 s;
        s.x = fmaf(f1.x, w1, f0.x * w0);
        s.y = fmaf(f1.y, w1, f0.y * w0);
        __nv_bfloat162 packed = __float22bfloat162_rn(s);
        std::memcpy(&res[i], &packed, sizeof(res[i]));
    }
    out[static_cast<size_t>(tok) * H_VEC + tid] = make_uint4(res[0], res[1], res[2], res[3]);
}

// ---------------------------------------------------------------------------
// POSIX-FD Exportable CUDA VMM Symmetric P2P Buffer (8 GPUs, all-to-all RW)
// ---------------------------------------------------------------------------

struct SymmetricVmmBuffer {
    size_t aligned_bytes = 0;
    CUmemGenericAllocationHandle phys[WORLD_SIZE]{};
    CUdeviceptr va[WORLD_SIZE]{};
    uint64_t* d_peer_table[WORLD_SIZE]{};

    void allocate(size_t min_bytes, const CUcontext ctxs[WORLD_SIZE]) {
        CUmemAllocationProp base_prop{};
        base_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        base_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        base_prop.location.id = 0;
        base_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

        size_t gran = 0;
        CU_CHECK(cuMemGetAllocationGranularity(&gran, &base_prop,
                                               CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        aligned_bytes = round_up_sz(std::max<size_t>(min_bytes, 4096), gran);

        CUmemAccessDesc access[WORLD_SIZE]{};
        for (int p = 0; p < WORLD_SIZE; ++p) {
            access[p].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access[p].location.id = p;
            access[p].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }

        uint64_t host_ptrs[WORLD_SIZE]{};
        for (int r = 0; r < WORLD_SIZE; ++r) {
            CU_CHECK(cuCtxSetCurrent(ctxs[r]));
            CUmemAllocationProp prop = base_prop;
            prop.location.id = r;
            CU_CHECK(cuMemCreate(&phys[r], aligned_bytes, &prop, 0));

            // Exercise real POSIX-FD shareable handle export (matching multi-process P2P transport).
            int exported_fd = -1;
            CU_CHECK(cuMemExportToShareableHandle(
                &exported_fd, phys[r], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
            if (exported_fd < 0) {
                std::fprintf(stderr, "invalid POSIX FD exported for VMM handle on rank %d\n", r);
                std::exit(1);
            }
            ::close(exported_fd);

            CU_CHECK(cuMemAddressReserve(&va[r], aligned_bytes, gran, 0, 0));
            CU_CHECK(cuMemMap(va[r], aligned_bytes, 0, phys[r], 0));
            CU_CHECK(cuMemSetAccess(va[r], aligned_bytes, access, WORLD_SIZE));
            host_ptrs[r] = static_cast<uint64_t>(va[r]);
        }

        for (int r = 0; r < WORLD_SIZE; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaMalloc(&d_peer_table[r], sizeof(uint64_t) * WORLD_SIZE));
            CUDA_CHECK(cudaMemcpy(d_peer_table[r], host_ptrs, sizeof(uint64_t) * WORLD_SIZE,
                                  cudaMemcpyHostToDevice));
        }
    }

    void destroy(const CUcontext ctxs[WORLD_SIZE]) {
        for (int r = 0; r < WORLD_SIZE; ++r) {
            if (d_peer_table[r]) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaFree(d_peer_table[r]));
                d_peer_table[r] = nullptr;
            }
            if (va[r]) {
                CU_CHECK(cuCtxSetCurrent(ctxs[r]));
                CU_CHECK(cuMemUnmap(va[r], aligned_bytes));
                CU_CHECK(cuMemAddressFree(va[r], aligned_bytes));
                va[r] = 0;
            }
            if (phys[r]) {
                CU_CHECK(cuMemRelease(phys[r]));
                phys[r] = 0;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Hopper NVSwitch Multicast VMM Buffer (`cuMulticast*`, 8 GPUs)
// ---------------------------------------------------------------------------

struct MulticastVmmBuffer {
    size_t aligned_bytes = 0;
    CUmemGenericAllocationHandle mc_handle = 0;
    CUmemGenericAllocationHandle phys[WORLD_SIZE]{};
    CUdeviceptr unicast_va[WORLD_SIZE]{};
    CUdeviceptr mc_va[WORLD_SIZE]{};

    void allocate(size_t min_bytes, const CUdevice devs[WORLD_SIZE], const CUcontext ctxs[WORLD_SIZE]) {
        CUmulticastObjectProp mc_prop{};
        mc_prop.numDevices = WORLD_SIZE;
        mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
        mc_prop.flags = 0;

        size_t mc_gran = 0;
        CU_CHECK(cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED));

        CUmemAllocationProp vmm_prop{};
        vmm_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        vmm_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        vmm_prop.location.id = 0;
        vmm_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
        size_t vmm_gran = 0;
        CU_CHECK(cuMemGetAllocationGranularity(&vmm_gran, &vmm_prop,
                                               CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

        size_t gran = lcm_sz(mc_gran, vmm_gran);
        aligned_bytes = round_up_sz(std::max<size_t>(min_bytes, 4096), gran);
        mc_prop.size = aligned_bytes;

        CU_CHECK(cuMulticastCreate(&mc_handle, &mc_prop));
        for (int r = 0; r < WORLD_SIZE; ++r) {
            CU_CHECK(cuMulticastAddDevice(mc_handle, devs[r]));
        }

        for (int r = 0; r < WORLD_SIZE; ++r) {
            CU_CHECK(cuCtxSetCurrent(ctxs[r]));
            CUmemAllocationProp prop = vmm_prop;
            prop.location.id = r;
            CU_CHECK(cuMemCreate(&phys[r], aligned_bytes, &prop, 0));
            CU_CHECK(cuMulticastBindMem(mc_handle, 0, phys[r], 0, aligned_bytes, 0));

            CUmemAccessDesc acc{};
            acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            acc.location.id = r;
            acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

            CU_CHECK(cuMemAddressReserve(&unicast_va[r], aligned_bytes, gran, 0, 0));
            CU_CHECK(cuMemMap(unicast_va[r], aligned_bytes, 0, phys[r], 0));
            CU_CHECK(cuMemSetAccess(unicast_va[r], aligned_bytes, &acc, 1));

            CU_CHECK(cuMemAddressReserve(&mc_va[r], aligned_bytes, gran, 0, 0));
            CU_CHECK(cuMemMap(mc_va[r], aligned_bytes, 0, mc_handle, 0));
            CU_CHECK(cuMemSetAccess(mc_va[r], aligned_bytes, &acc, 1));
        }
    }

    void destroy(const CUdevice devs[WORLD_SIZE], const CUcontext ctxs[WORLD_SIZE]) {
        for (int r = 0; r < WORLD_SIZE; ++r) {
            CU_CHECK(cuCtxSetCurrent(ctxs[r]));
            if (mc_va[r]) {
                CU_CHECK(cuMemUnmap(mc_va[r], aligned_bytes));
                CU_CHECK(cuMemAddressFree(mc_va[r], aligned_bytes));
                mc_va[r] = 0;
            }
            if (unicast_va[r]) {
                CU_CHECK(cuMemUnmap(unicast_va[r], aligned_bytes));
                CU_CHECK(cuMemAddressFree(unicast_va[r], aligned_bytes));
                unicast_va[r] = 0;
            }
        }
        for (int r = 0; r < WORLD_SIZE; ++r) {
            if (mc_handle) {
                CU_CHECK(cuMulticastUnbind(mc_handle, devs[r], 0, aligned_bytes));
            }
            if (phys[r]) {
                CU_CHECK(cuMemRelease(phys[r]));
                phys[r] = 0;
            }
        }
        if (mc_handle) {
            CU_CHECK(cuMemRelease(mc_handle));
            mc_handle = 0;
        }
    }
};

struct NcclBenchOpts {
    bool registered = false;
    bool graph = false;
};

struct NcclBuf {
    void* ptr = nullptr;
    void* reg_handle = nullptr;
    bool used_nccl_mem = false;
    ncclComm_t comm = nullptr;

    void allocate(size_t bytes, ncclComm_t c, bool register_buf) {
        comm = c;
        if (register_buf) {
            NCCL_CHECK(ncclMemAlloc(&ptr, bytes));
            used_nccl_mem = true;
            NCCL_CHECK(ncclCommRegister(comm, ptr, bytes, &reg_handle));
        } else {
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
        }
    }

    void destroy() {
        if (reg_handle) {
            NCCL_CHECK(ncclCommDeregister(comm, reg_handle));
            reg_handle = nullptr;
        }
        if (ptr) {
            if (used_nccl_mem) {
                NCCL_CHECK(ncclMemFree(ptr));
            } else {
                CUDA_CHECK(cudaFree(ptr));
            }
            ptr = nullptr;
        }
    }
};

struct KernelBenchResult {
    std::string name;
    std::string sota_baseline;
    double vk_median_us = 0.0;
    double sota_median_us = 0.0;
    double sota_ratio = 0.0;
    double vk_bus_gbps = 0.0;
    double sota_bus_gbps = 0.0;
    double max_abs_err = 0.0;
    bool parity_ok = false;
    bool graph_1000_ok = false;
    bool rollover_ok = false;
};

static void emit_result_json(const KernelBenchResult& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "RESULT_JSON {"
       << "\"name\":\"" << r.name << "\","
       << "\"sota_baseline\":\"" << r.sota_baseline << "\","
       << "\"vk_median_us\":" << r.vk_median_us << ","
       << "\"sota_median_us\":" << r.sota_median_us << ","
       << "\"sota_ratio\":" << r.sota_ratio << ","
       << "\"vk_bus_gbps\":" << r.vk_bus_gbps << ","
       << "\"sota_bus_gbps\":" << r.sota_bus_gbps << ","
       << "\"max_abs_err\":" << std::scientific << std::setprecision(6) << r.max_abs_err << ","
       << "\"parity_ok\":" << (r.parity_ok ? "true" : "false") << ","
       << "\"graph_1000_ok\":" << (r.graph_1000_ok ? "true" : "false") << ","
       << "\"rollover_ok\":" << (r.rollover_ok ? "true" : "false")
       << "}\n";
    std::cout << os.str() << std::flush;
}

static void load_kernel_on_all_ranks(
    const std::string& cubin_path,
    const char* entry_name,
    const CUcontext ctxs[WORLD_SIZE],
    CUmodule mods[WORLD_SIZE],
    CUfunction funcs[WORLD_SIZE]) {
    std::vector<char> bytes = read_file_bytes(cubin_path);
    for (int r = 0; r < WORLD_SIZE; ++r) {
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));
        CU_CHECK(cuModuleLoadData(&mods[r], bytes.data()));
        CU_CHECK(cuModuleGetFunction(&funcs[r], mods[r], entry_name));
    }
}

static void unload_modules(const CUcontext ctxs[WORLD_SIZE], CUmodule mods[WORLD_SIZE]) {
    for (int r = 0; r < WORLD_SIZE; ++r) {
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));
        CU_CHECK(cuModuleUnload(mods[r]));
        mods[r] = nullptr;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: `nvls_allreduce_bf16_multimem` (`W=8, N=16,777,216 = 32 MiB/rank`)
// ---------------------------------------------------------------------------

static KernelBenchResult bench_nvls_allreduce(
    const std::string& cubin_dir,
    const CUdevice devs[WORLD_SIZE],
    const CUcontext ctxs[WORLD_SIZE],
    const cudaStream_t streams[WORLD_SIZE],
    const ncclComm_t comms[WORLD_SIZE],
    const NcclBenchOpts& opts) {
    constexpr uint32_t N = 16u * 1024u * 1024u;  // 32 MiB bf16 per rank
    constexpr uint32_t ELEMS_PER_CTA = 131072u;
    constexpr uint32_t GRID_X = N / ELEMS_PER_CTA;  // 128 CTAs
    constexpr uint32_t BLOCK_X = 256u;
    constexpr uint32_t MAX_CTAS = 256u;
    const size_t payload_bytes = static_cast<size_t>(N) * 2;

    CUmodule mods[WORLD_SIZE]{};
    CUfunction funcs[WORLD_SIZE]{};
    load_kernel_on_all_ranks(cubin_dir + "/nvls_allreduce_bf16_multimem.cubin",
                             "k_nvls_allreduce_bf16_multimem", ctxs, mods, funcs);

    MulticastVmmBuffer x_mc, out_mc, cnt_mc;
    x_mc.allocate(payload_bytes, devs, ctxs);
    out_mc.allocate(payload_bytes, devs, ctxs);
    cnt_mc.allocate(MAX_CTAS * sizeof(uint32_t), devs, ctxs);

    uint32_t* d_epoch[WORLD_SIZE]{};
    NcclBuf nccl_in[WORLD_SIZE]{};
    NcclBuf nccl_out[WORLD_SIZE]{};
    std::vector<std::vector<uint16_t>> host_x(WORLD_SIZE);
    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&d_epoch[r], MAX_CTAS * sizeof(uint32_t)));
        nccl_in[r].allocate(payload_bytes, comms[r], opts.registered);
        nccl_out[r].allocate(payload_bytes, comms[r], opts.registered);
        CUDA_CHECK(cudaMemset(d_epoch[r], 0, MAX_CTAS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(cnt_mc.unicast_va[r]), 0,
                              MAX_CTAS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(out_mc.unicast_va[r]), 0, payload_bytes));
        host_x[r] = synth_bf16(N, static_cast<size_t>(r) + 1);
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(x_mc.unicast_va[r]), host_x[r].data(),
                              payload_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(nccl_in[r].ptr, host_x[r].data(), payload_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    auto launch_vk = [&](int r) {
        uint64_t p_x = static_cast<uint64_t>(x_mc.mc_va[r]);
        uint64_t p_out = static_cast<uint64_t>(out_mc.mc_va[r]);
        uint32_t n_arg = N;
        uint32_t rank_arg = static_cast<uint32_t>(r);
        uint64_t p_ep = reinterpret_cast<uint64_t>(d_epoch[r]);
        uint64_t p_mc_c = static_cast<uint64_t>(cnt_mc.mc_va[r]);
        uint64_t p_loc_c = static_cast<uint64_t>(cnt_mc.unicast_va[r]);
        void* params[] = {&p_x, &p_out, &n_arg, &rank_arg, &p_ep, &p_mc_c, &p_loc_c};
        CU_CHECK(cuLaunchKernel(funcs[r], GRID_X, 1, 1, BLOCK_X, 1, 1, 0,
                                reinterpret_cast<CUstream>(streams[r]), params, nullptr));
    };

    // 1. Parity check + 2. 1,000-step cuGraphLaunch + 3. u32 rollover + 4. NCCL timing
    CpuBarrier bar(WORLD_SIZE);
    double vk_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double nccl_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double max_err_rank[WORLD_SIZE]{};
    bool parity_rank[WORLD_SIZE]{};
    bool graph_ok_rank[WORLD_SIZE]{};
    bool rollover_ok_rank[WORLD_SIZE]{};

    std::vector<double> ref_sum(N, 0.0);
    for (int r = 0; r < WORLD_SIZE; ++r) {
        for (size_t i = 0; i < N; ++i) {
            ref_sum[i] += static_cast<double>(bf16_bits_to_f32(host_x[r][i]));
        }
    }

    auto worker = [&](int r) {
        CUDA_CHECK(cudaSetDevice(r));
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));

        // (A) Single-step parity check.
        bar.wait();
        launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint16_t> got(N);
        CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(out_mc.unicast_va[r]),
                              payload_bytes, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        bool ok = true;
        for (size_t i = 0; i < N; ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_sum[i];
            double err = std::fabs(g - e);
            if (!std::isfinite(g) || err > 0.25 + 0.02 * std::fabs(e)) {
                ok = false;
            }
            if (err > max_err) max_err = err;
        }
        max_err_rank[r] = max_err;
        parity_rank[r] = ok;

        // (B) 1,000-step host-free CUDA Graph replay (`cudaStreamCaptureModeThreadLocal`).
        bar.wait();
        std::vector<uint32_t> ep_before(GRID_X);
        CUDA_CHECK(cudaMemcpy(ep_before.data(), d_epoch[r], GRID_X * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        launch_vk(r);
        CUDA_CHECK(cudaStreamEndCapture(streams[r], &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        bar.wait();

        for (int s = 0; s < GRAPH_REPLAY_STEPS; ++s) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, streams[r]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint32_t> ep_after(GRID_X);
        CUDA_CHECK(cudaMemcpy(ep_after.data(), d_epoch[r], GRID_X * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        bool g_ok = true;
        for (uint32_t c = 0; c < GRID_X; ++c) {
            if (ep_after[c] != static_cast<uint32_t>(ep_before[c] + 2u * GRAPH_REPLAY_STEPS)) {
                g_ok = false;
            }
        }
        CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(out_mc.unicast_va[r]),
                              payload_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < N; ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_sum[i];
            if (!std::isfinite(g) || std::fabs(g - e) > 0.25 + 0.02 * std::fabs(e)) g_ok = false;
        }
        graph_ok_rank[r] = g_ok;
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        // (C) u32 wraparound rollover stress test (`0xFFFFFFF8u` -> crosses 2^32).
        bar.wait();
        const uint32_t init_ep = 0xFFFFFFF8u;
        const uint32_t init_cnt = static_cast<uint32_t>(init_ep * static_cast<uint32_t>(WORLD_SIZE));
        std::vector<uint32_t> ep_init(MAX_CTAS, init_ep);
        std::vector<uint32_t> cnt_init(MAX_CTAS, init_cnt);
        CUDA_CHECK(cudaMemcpy(d_epoch[r], ep_init.data(), MAX_CTAS * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(cnt_mc.unicast_va[r]), cnt_init.data(),
                              MAX_CTAS * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(out_mc.unicast_va[r]), 0, payload_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        bar.wait();

        for (int s = 0; s < ROLLOVER_STEPS; ++s) {
            launch_vk(r);
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        CUDA_CHECK(cudaMemcpy(ep_after.data(), d_epoch[r], GRID_X * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        bool r_ok = true;
        const uint32_t expected_ep = static_cast<uint32_t>(init_ep + 2u * ROLLOVER_STEPS);
        for (uint32_t c = 0; c < GRID_X; ++c) {
            if (ep_after[c] != expected_ep) r_ok = false;
        }
        CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(out_mc.unicast_va[r]),
                              payload_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < N; ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_sum[i];
            if (!std::isfinite(g) || std::fabs(g - e) > 0.25 + 0.02 * std::fabs(e)) r_ok = false;
        }
        rollover_ok_rank[r] = r_ok;

        // (D) Alternating steady-state benchmark vs NCCL 2.x.
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const void* nccl_src = opts.registered ? nccl_in[r].ptr
                                               : reinterpret_cast<const void*>(x_mc.unicast_va[r]);

        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) {
            launch_vk(r);
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) {
            NCCL_CHECK(ncclAllReduce(nccl_src, nccl_out[r].ptr, N, ncclBfloat16, ncclSum, comms[r],
                                     streams[r]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));

        cudaGraph_t vk_g = nullptr, nccl_g = nullptr;
        cudaGraphExec_t vk_ge = nullptr, nccl_ge = nullptr;
        if (opts.graph) {
            bar.wait();
            CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < K_BURST; ++k) launch_vk(r);
            CUDA_CHECK(cudaStreamEndCapture(streams[r], &vk_g));
            CUDA_CHECK(cudaGraphInstantiate(&vk_ge, vk_g, nullptr, nullptr, 0));
            bar.wait();
            CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < K_BURST; ++k) {
                NCCL_CHECK(ncclAllReduce(nccl_src, nccl_out[r].ptr, N, ncclBfloat16, ncclSum,
                                         comms[r], streams[r]));
            }
            CUDA_CHECK(cudaStreamEndCapture(streams[r], &nccl_g));
            CUDA_CHECK(cudaGraphInstantiate(&nccl_ge, nccl_g, nullptr, nullptr, 0));
        }

        for (int s = 0; s < TIMED_SAMPLES; ++s) {
            auto run_vk_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                if (opts.graph) {
                    CUDA_CHECK(cudaGraphLaunch(vk_ge, streams[r]));
                } else {
                    for (int k = 0; k < K_BURST; ++k) launch_vk(r);
                }
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                vk_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            auto run_nccl_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                if (opts.graph) {
                    CUDA_CHECK(cudaGraphLaunch(nccl_ge, streams[r]));
                } else {
                    for (int k = 0; k < K_BURST; ++k) {
                        NCCL_CHECK(ncclAllReduce(nccl_src, nccl_out[r].ptr, N, ncclBfloat16,
                                                 ncclSum, comms[r], streams[r]));
                    }
                }
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                nccl_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            if ((s & 1) == 0) {
                run_vk_burst();
                run_nccl_burst();
            } else {
                run_nccl_burst();
                run_vk_burst();
            }
        }
        if (opts.graph) {
            CUDA_CHECK(cudaGraphExecDestroy(vk_ge));
            CUDA_CHECK(cudaGraphDestroy(vk_g));
            CUDA_CHECK(cudaGraphExecDestroy(nccl_ge));
            CUDA_CHECK(cudaGraphDestroy(nccl_g));
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    };

    std::vector<std::thread> threads;
    for (int r = 0; r < WORLD_SIZE; ++r) threads.emplace_back(worker, r);
    for (auto& t : threads) t.join();

    std::vector<double> vk_us(TIMED_SAMPLES), nccl_us(TIMED_SAMPLES);
    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        vk_us[s] = *std::max_element(vk_sample_rank[s], vk_sample_rank[s] + WORLD_SIZE);
        nccl_us[s] = *std::max_element(nccl_sample_rank[s], nccl_sample_rank[s] + WORLD_SIZE);
    }

    KernelBenchResult res;
    res.name = "nvls_allreduce_bf16_multimem";
    res.sota_baseline = "nccl_allreduce_bf16_32mib_8xH20";
    res.vk_median_us = median_of(vk_us);
    res.sota_median_us = median_of(nccl_us);
    res.sota_ratio = res.sota_median_us / res.vk_median_us;
    double bus_factor = 2.0 * static_cast<double>(WORLD_SIZE - 1) / static_cast<double>(WORLD_SIZE);
    res.vk_bus_gbps = (static_cast<double>(payload_bytes) * bus_factor) / (res.vk_median_us * 1e3);
    res.sota_bus_gbps =
        (static_cast<double>(payload_bytes) * bus_factor) / (res.sota_median_us * 1e3);
    res.max_abs_err = *std::max_element(max_err_rank, max_err_rank + WORLD_SIZE);
    res.parity_ok = std::all_of(parity_rank, parity_rank + WORLD_SIZE, [](bool b) { return b; });
    res.graph_1000_ok =
        std::all_of(graph_ok_rank, graph_ok_rank + WORLD_SIZE, [](bool b) { return b; });
    res.rollover_ok =
        std::all_of(rollover_ok_rank, rollover_ok_rank + WORLD_SIZE, [](bool b) { return b; });

    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaFree(d_epoch[r]));
        nccl_in[r].destroy();
        nccl_out[r].destroy();
    }
    cnt_mc.destroy(devs, ctxs);
    out_mc.destroy(devs, ctxs);
    x_mc.destroy(devs, ctxs);
    unload_modules(ctxs, mods);
    return res;
}

// ---------------------------------------------------------------------------
// Kernel 2: `p2p_allreduce_bf16_oneshot` (`W=8, N=32,768 = 64 KiB/rank`)
// ---------------------------------------------------------------------------

static KernelBenchResult bench_p2p_allreduce_oneshot(
    const std::string& cubin_dir,
    const CUcontext ctxs[WORLD_SIZE],
    const cudaStream_t streams[WORLD_SIZE],
    const ncclComm_t comms[WORLD_SIZE]) {
    constexpr uint32_t N = 32768u;  // 64 KiB decode payload per rank
    constexpr uint32_t ELEMS_PER_CTA = 2048u;
    constexpr uint32_t GRID_X = N / ELEMS_PER_CTA;  // 16 CTAs
    constexpr uint32_t BLOCK_X = 256u;
    constexpr uint32_t MAX_CTAS = 128u;
    const size_t payload_bytes = static_cast<size_t>(N) * 2;
    const size_t mb_bytes = static_cast<size_t>(MAX_CTAS) * WORLD_SIZE * sizeof(uint32_t);

    CUmodule mods[WORLD_SIZE]{};
    CUfunction funcs[WORLD_SIZE]{};
    load_kernel_on_all_ranks(cubin_dir + "/p2p_allreduce_bf16_oneshot.cubin",
                             "k_p2p_allreduce_bf16_oneshot", ctxs, mods, funcs);

    SymmetricVmmBuffer x_vmm, mb_vmm;
    x_vmm.allocate(payload_bytes, ctxs);
    mb_vmm.allocate(mb_bytes, ctxs);

    uint16_t* d_out[WORLD_SIZE]{};
    uint16_t* d_nccl_out[WORLD_SIZE]{};
    uint32_t* d_epoch[WORLD_SIZE]{};
    std::vector<std::vector<uint16_t>> host_x(WORLD_SIZE);
    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&d_out[r], payload_bytes));
        CUDA_CHECK(cudaMalloc(&d_nccl_out[r], payload_bytes));
        CUDA_CHECK(cudaMalloc(&d_epoch[r], MAX_CTAS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_out[r], 0, payload_bytes));
        CUDA_CHECK(cudaMemset(d_epoch[r], 0, MAX_CTAS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(mb_vmm.va[r]), 0, mb_bytes));
        host_x[r] = synth_bf16(N, static_cast<size_t>(r) + 17);
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(x_vmm.va[r]), host_x[r].data(),
                              payload_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    auto launch_vk = [&](int r) {
        uint64_t p_x_peers = reinterpret_cast<uint64_t>(x_vmm.d_peer_table[r]);
        uint64_t p_out = reinterpret_cast<uint64_t>(d_out[r]);
        uint32_t n_arg = N;
        uint32_t rank_arg = static_cast<uint32_t>(r);
        uint64_t p_ep = reinterpret_cast<uint64_t>(d_epoch[r]);
        uint64_t p_mb_p = reinterpret_cast<uint64_t>(mb_vmm.d_peer_table[r]);
        uint64_t p_mb_l = static_cast<uint64_t>(mb_vmm.va[r]);
        void* params[] = {&p_x_peers, &p_out, &n_arg, &rank_arg, &p_ep, &p_mb_p, &p_mb_l};
        CU_CHECK(cuLaunchKernel(funcs[r], GRID_X, 1, 1, BLOCK_X, 1, 1, 0,
                                reinterpret_cast<CUstream>(streams[r]), params, nullptr));
    };

    std::vector<double> ref_sum(N, 0.0);
    for (int r = 0; r < WORLD_SIZE; ++r) {
        for (size_t i = 0; i < N; ++i) {
            ref_sum[i] += static_cast<double>(bf16_bits_to_f32(host_x[r][i]));
        }
    }

    CpuBarrier bar(WORLD_SIZE);
    double vk_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double nccl_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double max_err_rank[WORLD_SIZE]{};
    bool parity_rank[WORLD_SIZE]{};
    bool graph_ok_rank[WORLD_SIZE]{};
    bool rollover_ok_rank[WORLD_SIZE]{};

    auto worker = [&](int r) {
        CUDA_CHECK(cudaSetDevice(r));
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));

        // (A) Parity
        bar.wait();
        launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint16_t> got(N);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], payload_bytes, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        bool ok = true;
        for (size_t i = 0; i < N; ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_sum[i];
            double err = std::fabs(g - e);
            if (!std::isfinite(g) || err > 0.25 + 0.02 * std::fabs(e)) ok = false;
            if (err > max_err) max_err = err;
        }
        max_err_rank[r] = max_err;
        parity_rank[r] = ok;

        // (B) 1,000-step CUDA Graph replay
        bar.wait();
        std::vector<uint32_t> ep_before(GRID_X);
        CUDA_CHECK(cudaMemcpy(ep_before.data(), d_epoch[r], GRID_X * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        launch_vk(r);
        CUDA_CHECK(cudaStreamEndCapture(streams[r], &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        bar.wait();

        for (int s = 0; s < GRAPH_REPLAY_STEPS; ++s) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, streams[r]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint32_t> ep_after(GRID_X);
        CUDA_CHECK(cudaMemcpy(ep_after.data(), d_epoch[r], GRID_X * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        bool g_ok = true;
        for (uint32_t c = 0; c < GRID_X; ++c) {
            if (ep_after[c] != static_cast<uint32_t>(ep_before[c] + 2u * GRAPH_REPLAY_STEPS)) {
                g_ok = false;
            }
        }
        CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], payload_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < N; ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_sum[i];
            if (!std::isfinite(g) || std::fabs(g - e) > 0.25 + 0.02 * std::fabs(e)) g_ok = false;
        }
        graph_ok_rank[r] = g_ok;
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        // (C) u32 rollover
        bar.wait();
        const uint32_t init_ep = 0xFFFFFFF8u;
        std::vector<uint32_t> ep_init(MAX_CTAS, init_ep);
        std::vector<uint32_t> mb_init(MAX_CTAS * WORLD_SIZE, init_ep);
        CUDA_CHECK(cudaMemcpy(d_epoch[r], ep_init.data(), MAX_CTAS * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(mb_vmm.va[r]), mb_init.data(), mb_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out[r], 0, payload_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        bar.wait();

        for (int s = 0; s < ROLLOVER_STEPS; ++s) {
            launch_vk(r);
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        CUDA_CHECK(cudaMemcpy(ep_after.data(), d_epoch[r], GRID_X * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        bool r_ok = true;
        const uint32_t expected_ep = static_cast<uint32_t>(init_ep + 2u * ROLLOVER_STEPS);
        for (uint32_t c = 0; c < GRID_X; ++c) {
            if (ep_after[c] != expected_ep) r_ok = false;
        }
        CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], payload_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < N; ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_sum[i];
            if (!std::isfinite(g) || std::fabs(g - e) > 0.25 + 0.02 * std::fabs(e)) r_ok = false;
        }
        rollover_ok_rank[r] = r_ok;

        // (D) Timing vs NCCL 2.x
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) {
            NCCL_CHECK(ncclAllReduce(reinterpret_cast<const void*>(x_vmm.va[r]), d_nccl_out[r], N,
                                     ncclBfloat16, ncclSum, comms[r], streams[r]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));

        for (int s = 0; s < TIMED_SAMPLES; ++s) {
            auto run_vk_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                for (int k = 0; k < K_BURST; ++k) launch_vk(r);
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                vk_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            auto run_nccl_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                for (int k = 0; k < K_BURST; ++k) {
                    NCCL_CHECK(ncclAllReduce(reinterpret_cast<const void*>(x_vmm.va[r]),
                                             d_nccl_out[r], N, ncclBfloat16, ncclSum, comms[r],
                                             streams[r]));
                }
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                nccl_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            if ((s & 1) == 0) {
                run_vk_burst();
                run_nccl_burst();
            } else {
                run_nccl_burst();
                run_vk_burst();
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    };

    std::vector<std::thread> threads;
    for (int r = 0; r < WORLD_SIZE; ++r) threads.emplace_back(worker, r);
    for (auto& t : threads) t.join();

    std::vector<double> vk_us(TIMED_SAMPLES), nccl_us(TIMED_SAMPLES);
    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        vk_us[s] = *std::max_element(vk_sample_rank[s], vk_sample_rank[s] + WORLD_SIZE);
        nccl_us[s] = *std::max_element(nccl_sample_rank[s], nccl_sample_rank[s] + WORLD_SIZE);
    }

    KernelBenchResult res;
    res.name = "p2p_allreduce_bf16_oneshot";
    res.sota_baseline = "nccl_allreduce_bf16_64kib_8xH20";
    res.vk_median_us = median_of(vk_us);
    res.sota_median_us = median_of(nccl_us);
    res.sota_ratio = res.sota_median_us / res.vk_median_us;
    double bus_factor = 2.0 * static_cast<double>(WORLD_SIZE - 1) / static_cast<double>(WORLD_SIZE);
    res.vk_bus_gbps = (static_cast<double>(payload_bytes) * bus_factor) / (res.vk_median_us * 1e3);
    res.sota_bus_gbps =
        (static_cast<double>(payload_bytes) * bus_factor) / (res.sota_median_us * 1e3);
    res.max_abs_err = *std::max_element(max_err_rank, max_err_rank + WORLD_SIZE);
    res.parity_ok = std::all_of(parity_rank, parity_rank + WORLD_SIZE, [](bool b) { return b; });
    res.graph_1000_ok =
        std::all_of(graph_ok_rank, graph_ok_rank + WORLD_SIZE, [](bool b) { return b; });
    res.rollover_ok =
        std::all_of(rollover_ok_rank, rollover_ok_rank + WORLD_SIZE, [](bool b) { return b; });

    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaFree(d_out[r]));
        CUDA_CHECK(cudaFree(d_nccl_out[r]));
        CUDA_CHECK(cudaFree(d_epoch[r]));
    }
    mb_vmm.destroy(ctxs);
    x_vmm.destroy(ctxs);
    unload_modules(ctxs, mods);
    return res;
}

// ---------------------------------------------------------------------------
// Kernel 3: `moe_nvlink_dispatch_bf16` (`W=8, T=128, K=2, H=2048`)
// ---------------------------------------------------------------------------

static KernelBenchResult bench_moe_dispatch(
    const std::string& cubin_dir,
    const CUcontext ctxs[WORLD_SIZE],
    const cudaStream_t streams[WORLD_SIZE],
    const ncclComm_t comms[WORLD_SIZE]) {
    constexpr uint32_t T = 128u;
    constexpr uint32_t K = 2u;
    constexpr uint32_t H = 2048u;
    constexpr uint32_t SLOTS_PER_RANK = 512u;
    constexpr uint32_t BLOCK_X = 256u;
    constexpr uint32_t TOKENS_PER_PEER = (T * K) / WORLD_SIZE;  // 32
    const size_t x_bytes = static_cast<size_t>(T) * H * 2;
    const size_t slot_bytes = static_cast<size_t>(T) * K * sizeof(int32_t);
    const size_t recv_slice_bytes = static_cast<size_t>(SLOTS_PER_RANK) * H * 2;
    const size_t nccl_a2a_bytes = static_cast<size_t>(T) * K * H * 2;  // 1 MiB/rank
    const size_t mb_bytes = static_cast<size_t>(T) * WORLD_SIZE * sizeof(uint32_t);

    CUmodule mods[WORLD_SIZE]{};
    CUfunction funcs[WORLD_SIZE]{};
    load_kernel_on_all_ranks(cubin_dir + "/moe_nvlink_dispatch_bf16.cubin",
                             "k_moe_nvlink_dispatch_bf16", ctxs, mods, funcs);

    SymmetricVmmBuffer recv_vmm, mb_vmm;
    recv_vmm.allocate(recv_slice_bytes, ctxs);
    mb_vmm.allocate(mb_bytes, ctxs);

    uint16_t* d_x[WORLD_SIZE]{};
    int32_t* d_dst_slot[WORLD_SIZE]{};
    uint32_t* d_epoch[WORLD_SIZE]{};
    uint16_t* d_nccl_send[WORLD_SIZE]{};
    uint16_t* d_nccl_recv[WORLD_SIZE]{};

    std::vector<std::vector<uint16_t>> host_x(WORLD_SIZE);
    std::vector<std::vector<uint16_t>> host_recv_init(WORLD_SIZE);
    std::vector<std::vector<int32_t>> host_slots(WORLD_SIZE);
    std::vector<std::vector<uint16_t>> ref_recv(WORLD_SIZE);

    for (int r = 0; r < WORLD_SIZE; ++r) {
        host_x[r] = synth_bf16(static_cast<size_t>(T) * H, static_cast<size_t>(r) + 41);
        host_recv_init[r] =
            synth_bf16(static_cast<size_t>(SLOTS_PER_RANK) * H, static_cast<size_t>(r) + 71);
        ref_recv[r] = host_recv_init[r];
        host_slots[r].resize(T * K);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                if (r == WORLD_SIZE - 1 && t == T - 1 && k == K - 1) {
                    host_slots[r][t * K + k] = -1;  // Exercise null-slot suppression on silicon.
                } else {
                    uint32_t flat = t * K + k;
                    uint32_t dst_rank = flat % WORLD_SIZE;
                    uint32_t local_slot = static_cast<uint32_t>(r) * TOKENS_PER_PEER + (flat / WORLD_SIZE);
                    host_slots[r][t * K + k] = static_cast<int32_t>(dst_rank * SLOTS_PER_RANK + local_slot);
                }
            }
        }
    }
    for (int r = 0; r < WORLD_SIZE; ++r) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                int32_t s = host_slots[r][t * K + k];
                if (s < 0) continue;
                uint32_t dst_rank = static_cast<uint32_t>(s) / SLOTS_PER_RANK;
                uint32_t local_slot = static_cast<uint32_t>(s) % SLOTS_PER_RANK;
                std::memcpy(&ref_recv[dst_rank][static_cast<size_t>(local_slot) * H],
                            &host_x[r][static_cast<size_t>(t) * H], H * sizeof(uint16_t));
            }
        }
    }

    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&d_x[r], x_bytes));
        CUDA_CHECK(cudaMalloc(&d_dst_slot[r], slot_bytes));
        CUDA_CHECK(cudaMalloc(&d_epoch[r], T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_nccl_send[r], nccl_a2a_bytes));
        CUDA_CHECK(cudaMalloc(&d_nccl_recv[r], nccl_a2a_bytes));
        CUDA_CHECK(cudaMemcpy(d_x[r], host_x[r].data(), x_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(d_dst_slot[r], host_slots[r].data(), slot_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(recv_vmm.va[r]), host_recv_init[r].data(),
                              recv_slice_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_epoch[r], 0, T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(mb_vmm.va[r]), 0, mb_bytes));
        CUDA_CHECK(cudaMemset(d_nccl_send[r], 1, nccl_a2a_bytes));
        CUDA_CHECK(cudaMemset(d_nccl_recv[r], 0, nccl_a2a_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    auto launch_vk = [&](int r) {
        uint64_t p_x = reinterpret_cast<uint64_t>(d_x[r]);
        uint64_t p_slot = reinterpret_cast<uint64_t>(d_dst_slot[r]);
        uint64_t p_recv_p = reinterpret_cast<uint64_t>(recv_vmm.d_peer_table[r]);
        uint32_t t_arg = T;
        uint32_t rank_arg = static_cast<uint32_t>(r);
        uint64_t p_ep = reinterpret_cast<uint64_t>(d_epoch[r]);
        uint64_t p_mb_p = reinterpret_cast<uint64_t>(mb_vmm.d_peer_table[r]);
        uint64_t p_mb_l = static_cast<uint64_t>(mb_vmm.va[r]);
        void* params[] = {&p_x, &p_slot, &p_recv_p, &t_arg, &rank_arg, &p_ep, &p_mb_p, &p_mb_l};
        CU_CHECK(cuLaunchKernel(funcs[r], T, 1, 1, BLOCK_X, 1, 1, 0,
                                reinterpret_cast<CUstream>(streams[r]), params, nullptr));
    };

    auto launch_nccl = [&](int r) {
        const size_t chunk_elems = static_cast<size_t>(TOKENS_PER_PEER) * H;
        NCCL_CHECK(ncclGroupStart());
        for (int p = 0; p < WORLD_SIZE; ++p) {
            NCCL_CHECK(ncclSend(d_nccl_send[r] + static_cast<size_t>(p) * chunk_elems, chunk_elems,
                                ncclBfloat16, p, comms[r], streams[r]));
            NCCL_CHECK(ncclRecv(d_nccl_recv[r] + static_cast<size_t>(p) * chunk_elems, chunk_elems,
                                ncclBfloat16, p, comms[r], streams[r]));
        }
        NCCL_CHECK(ncclGroupEnd());
    };

    CpuBarrier bar(WORLD_SIZE);
    double vk_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double nccl_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    bool parity_rank[WORLD_SIZE]{};
    bool graph_ok_rank[WORLD_SIZE]{};
    bool rollover_ok_rank[WORLD_SIZE]{};

    auto worker = [&](int r) {
        CUDA_CHECK(cudaSetDevice(r));
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));

        // (A) Bit-exact parity (including untouched null-slot region).
        bar.wait();
        launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint16_t> got(static_cast<size_t>(SLOTS_PER_RANK) * H);
        CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(recv_vmm.va[r]),
                              recv_slice_bytes, cudaMemcpyDeviceToHost));
        parity_rank[r] = (got == ref_recv[r]);

        // (B) 1,000-step CUDA Graph replay.
        bar.wait();
        std::vector<uint32_t> ep_before(T);
        CUDA_CHECK(
            cudaMemcpy(ep_before.data(), d_epoch[r], T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        launch_vk(r);
        CUDA_CHECK(cudaStreamEndCapture(streams[r], &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        bar.wait();

        for (int s = 0; s < GRAPH_REPLAY_STEPS; ++s) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, streams[r]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint32_t> ep_after(T);
        CUDA_CHECK(
            cudaMemcpy(ep_after.data(), d_epoch[r], T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool g_ok = true;
        for (uint32_t c = 0; c < T; ++c) {
            if (ep_after[c] != static_cast<uint32_t>(ep_before[c] + 2u * GRAPH_REPLAY_STEPS)) {
                g_ok = false;
            }
        }
        CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(recv_vmm.va[r]),
                              recv_slice_bytes, cudaMemcpyDeviceToHost));
        if (got != ref_recv[r]) g_ok = false;
        graph_ok_rank[r] = g_ok;
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        // (C) u32 rollover.
        bar.wait();
        const uint32_t init_ep = 0xFFFFFFF8u;
        std::vector<uint32_t> ep_init(T, init_ep);
        std::vector<uint32_t> mb_init(T * WORLD_SIZE, init_ep);
        CUDA_CHECK(
            cudaMemcpy(d_epoch[r], ep_init.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(mb_vmm.va[r]), mb_init.data(), mb_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(recv_vmm.va[r]), host_recv_init[r].data(),
                              recv_slice_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        bar.wait();

        for (int s = 0; s < ROLLOVER_STEPS; ++s) launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        CUDA_CHECK(
            cudaMemcpy(ep_after.data(), d_epoch[r], T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool r_ok = true;
        const uint32_t expected_ep = static_cast<uint32_t>(init_ep + 2u * ROLLOVER_STEPS);
        for (uint32_t c = 0; c < T; ++c) {
            if (ep_after[c] != expected_ep) r_ok = false;
        }
        CUDA_CHECK(cudaMemcpy(got.data(), reinterpret_cast<void*>(recv_vmm.va[r]),
                              recv_slice_bytes, cudaMemcpyDeviceToHost));
        if (got != ref_recv[r]) r_ok = false;
        rollover_ok_rank[r] = r_ok;

        // (D) Timing vs NCCL 2.x all-to-all.
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) launch_nccl(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));

        for (int s = 0; s < TIMED_SAMPLES; ++s) {
            auto run_vk_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                for (int k = 0; k < K_BURST; ++k) launch_vk(r);
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                vk_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            auto run_nccl_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                for (int k = 0; k < K_BURST; ++k) launch_nccl(r);
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                nccl_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            if ((s & 1) == 0) {
                run_vk_burst();
                run_nccl_burst();
            } else {
                run_nccl_burst();
                run_vk_burst();
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    };

    std::vector<std::thread> threads;
    for (int r = 0; r < WORLD_SIZE; ++r) threads.emplace_back(worker, r);
    for (auto& t : threads) t.join();

    std::vector<double> vk_us(TIMED_SAMPLES), nccl_us(TIMED_SAMPLES);
    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        vk_us[s] = *std::max_element(vk_sample_rank[s], vk_sample_rank[s] + WORLD_SIZE);
        nccl_us[s] = *std::max_element(nccl_sample_rank[s], nccl_sample_rank[s] + WORLD_SIZE);
    }

    KernelBenchResult res;
    res.name = "moe_nvlink_dispatch_bf16";
    res.sota_baseline = "nccl_sendrecv_alltoall_bf16_t128k2h2048_8xH20";
    res.vk_median_us = median_of(vk_us);
    res.sota_median_us = median_of(nccl_us);
    res.sota_ratio = res.sota_median_us / res.vk_median_us;
    double cross_bytes = static_cast<double>(nccl_a2a_bytes) * static_cast<double>(WORLD_SIZE - 1) /
                         static_cast<double>(WORLD_SIZE);
    res.vk_bus_gbps = cross_bytes / (res.vk_median_us * 1e3);
    res.sota_bus_gbps = cross_bytes / (res.sota_median_us * 1e3);
    res.max_abs_err = 0.0;
    res.parity_ok = std::all_of(parity_rank, parity_rank + WORLD_SIZE, [](bool b) { return b; });
    res.graph_1000_ok =
        std::all_of(graph_ok_rank, graph_ok_rank + WORLD_SIZE, [](bool b) { return b; });
    res.rollover_ok =
        std::all_of(rollover_ok_rank, rollover_ok_rank + WORLD_SIZE, [](bool b) { return b; });

    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaFree(d_x[r]));
        CUDA_CHECK(cudaFree(d_dst_slot[r]));
        CUDA_CHECK(cudaFree(d_epoch[r]));
        CUDA_CHECK(cudaFree(d_nccl_send[r]));
        CUDA_CHECK(cudaFree(d_nccl_recv[r]));
    }
    mb_vmm.destroy(ctxs);
    recv_vmm.destroy(ctxs);
    unload_modules(ctxs, mods);
    return res;
}

// ---------------------------------------------------------------------------
// Kernel 4: `moe_nvlink_combine_bf16` (`W=8, T=128, K=2, H=2048`)
// ---------------------------------------------------------------------------

static KernelBenchResult bench_moe_combine(
    const std::string& cubin_dir,
    const CUcontext ctxs[WORLD_SIZE],
    const cudaStream_t streams[WORLD_SIZE],
    const ncclComm_t comms[WORLD_SIZE]) {
    constexpr uint32_t T = 128u;
    constexpr uint32_t K = 2u;
    constexpr uint32_t H = 2048u;
    constexpr uint32_t SLOTS_PER_RANK = 512u;
    constexpr uint32_t BLOCK_X = 256u;
    constexpr uint32_t TOKENS_PER_PEER = (T * K) / WORLD_SIZE;  // 32
    const size_t expert_slice_bytes = static_cast<size_t>(SLOTS_PER_RANK) * H * 2;
    const size_t slot_bytes = static_cast<size_t>(T) * K * sizeof(int32_t);
    const size_t weight_bytes = static_cast<size_t>(T) * K * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(T) * H * 2;
    const size_t nccl_a2a_bytes = static_cast<size_t>(T) * K * H * 2;
    const size_t mb_bytes = static_cast<size_t>(T) * WORLD_SIZE * sizeof(uint32_t);

    CUmodule mods[WORLD_SIZE]{};
    CUfunction funcs[WORLD_SIZE]{};
    load_kernel_on_all_ranks(cubin_dir + "/moe_nvlink_combine_bf16.cubin",
                             "k_moe_nvlink_combine_bf16", ctxs, mods, funcs);

    SymmetricVmmBuffer expert_vmm, mb_vmm;
    expert_vmm.allocate(expert_slice_bytes, ctxs);
    mb_vmm.allocate(mb_bytes, ctxs);

    int32_t* d_src_slot[WORLD_SIZE]{};
    float* d_weights[WORLD_SIZE]{};
    uint16_t* d_out[WORLD_SIZE]{};
    uint32_t* d_epoch[WORLD_SIZE]{};
    uint16_t* d_nccl_send[WORLD_SIZE]{};
    uint16_t* d_nccl_recv[WORLD_SIZE]{};
    uint16_t* d_nccl_out[WORLD_SIZE]{};

    std::vector<std::vector<uint16_t>> host_expert(WORLD_SIZE);
    std::vector<std::vector<int32_t>> host_slots(WORLD_SIZE);
    std::vector<std::vector<float>> host_weights(WORLD_SIZE);
    std::vector<std::vector<double>> ref_out(WORLD_SIZE);

    for (int r = 0; r < WORLD_SIZE; ++r) {
        host_expert[r] =
            synth_bf16(static_cast<size_t>(SLOTS_PER_RANK) * H, static_cast<size_t>(r) + 101);
        host_slots[r].resize(T * K);
        host_weights[r].resize(T * K);
        for (uint32_t t = 0; t < T; ++t) {
            host_weights[r][t * K + 0] = 0.625f;
            host_weights[r][t * K + 1] = 0.375f;
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t flat = t * K + k;
                uint32_t src_rank = flat % WORLD_SIZE;
                uint32_t local_slot =
                    static_cast<uint32_t>(r) * TOKENS_PER_PEER + (flat / WORLD_SIZE);
                host_slots[r][t * K + k] =
                    static_cast<int32_t>(src_rank * SLOTS_PER_RANK + local_slot);
            }
        }
    }
    for (int r = 0; r < WORLD_SIZE; ++r) {
        ref_out[r].assign(static_cast<size_t>(T) * H, 0.0);
        for (uint32_t t = 0; t < T; ++t) {
            int32_t s0 = host_slots[r][t * K + 0];
            int32_t s1 = host_slots[r][t * K + 1];
            uint32_t r0 = static_cast<uint32_t>(s0) / SLOTS_PER_RANK;
            uint32_t l0 = static_cast<uint32_t>(s0) % SLOTS_PER_RANK;
            uint32_t r1 = static_cast<uint32_t>(s1) / SLOTS_PER_RANK;
            uint32_t l1 = static_cast<uint32_t>(s1) % SLOTS_PER_RANK;
            double w0 = static_cast<double>(host_weights[r][t * K + 0]);
            double w1 = static_cast<double>(host_weights[r][t * K + 1]);
            for (uint32_t h = 0; h < H; ++h) {
                double v0 =
                    static_cast<double>(bf16_bits_to_f32(host_expert[r0][static_cast<size_t>(l0) * H + h]));
                double v1 =
                    static_cast<double>(bf16_bits_to_f32(host_expert[r1][static_cast<size_t>(l1) * H + h]));
                ref_out[r][static_cast<size_t>(t) * H + h] = v0 * w0 + v1 * w1;
            }
        }
    }

    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMalloc(&d_src_slot[r], slot_bytes));
        CUDA_CHECK(cudaMalloc(&d_weights[r], weight_bytes));
        CUDA_CHECK(cudaMalloc(&d_out[r], out_bytes));
        CUDA_CHECK(cudaMalloc(&d_epoch[r], T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_nccl_send[r], nccl_a2a_bytes));
        CUDA_CHECK(cudaMalloc(&d_nccl_recv[r], nccl_a2a_bytes));
        CUDA_CHECK(cudaMalloc(&d_nccl_out[r], out_bytes));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(expert_vmm.va[r]), host_expert[r].data(),
                              expert_slice_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(d_src_slot[r], host_slots[r].data(), slot_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights[r], host_weights[r].data(), weight_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out[r], 0, out_bytes));
        CUDA_CHECK(cudaMemset(d_epoch[r], 0, T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(mb_vmm.va[r]), 0, mb_bytes));
        CUDA_CHECK(cudaMemset(d_nccl_send[r], 1, nccl_a2a_bytes));
        CUDA_CHECK(cudaMemset(d_nccl_recv[r], 0, nccl_a2a_bytes));
        CUDA_CHECK(cudaMemset(d_nccl_out[r], 0, out_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    auto launch_vk = [&](int r) {
        uint64_t p_exp_p = reinterpret_cast<uint64_t>(expert_vmm.d_peer_table[r]);
        uint64_t p_slot = reinterpret_cast<uint64_t>(d_src_slot[r]);
        uint64_t p_w = reinterpret_cast<uint64_t>(d_weights[r]);
        uint64_t p_out = reinterpret_cast<uint64_t>(d_out[r]);
        uint32_t t_arg = T;
        uint32_t rank_arg = static_cast<uint32_t>(r);
        uint64_t p_ep = reinterpret_cast<uint64_t>(d_epoch[r]);
        uint64_t p_mb_p = reinterpret_cast<uint64_t>(mb_vmm.d_peer_table[r]);
        uint64_t p_mb_l = static_cast<uint64_t>(mb_vmm.va[r]);
        void* params[] = {&p_exp_p, &p_slot, &p_w, &p_out, &t_arg,
                          &rank_arg, &p_ep, &p_mb_p, &p_mb_l};
        CU_CHECK(cuLaunchKernel(funcs[r], T, 1, 1, BLOCK_X, 1, 1, 0,
                                reinterpret_cast<CUstream>(streams[r]), params, nullptr));
    };

    auto launch_nccl = [&](int r) {
        const size_t chunk_elems = static_cast<size_t>(TOKENS_PER_PEER) * H;
        NCCL_CHECK(ncclGroupStart());
        for (int p = 0; p < WORLD_SIZE; ++p) {
            NCCL_CHECK(ncclSend(d_nccl_send[r] + static_cast<size_t>(p) * chunk_elems, chunk_elems,
                                ncclBfloat16, p, comms[r], streams[r]));
            NCCL_CHECK(ncclRecv(d_nccl_recv[r] + static_cast<size_t>(p) * chunk_elems, chunk_elems,
                                ncclBfloat16, p, comms[r], streams[r]));
        }
        NCCL_CHECK(ncclGroupEnd());
        k_local_moe_combine_bf16<<<T, BLOCK_X, 0, streams[r]>>>(
            reinterpret_cast<const uint4*>(d_nccl_recv[r]), d_weights[r],
            reinterpret_cast<uint4*>(d_nccl_out[r]), T);
    };

    CpuBarrier bar(WORLD_SIZE);
    double vk_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double nccl_sample_rank[TIMED_SAMPLES][WORLD_SIZE]{};
    double max_err_rank[WORLD_SIZE]{};
    bool parity_rank[WORLD_SIZE]{};
    bool graph_ok_rank[WORLD_SIZE]{};
    bool rollover_ok_rank[WORLD_SIZE]{};

    auto worker = [&](int r) {
        CUDA_CHECK(cudaSetDevice(r));
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));

        // (A) Parity
        bar.wait();
        launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint16_t> got(static_cast<size_t>(T) * H);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], out_bytes, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        bool ok = true;
        for (size_t i = 0; i < got.size(); ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_out[r][i];
            double err = std::fabs(g - e);
            if (!std::isfinite(g) || err > 0.125 + 0.02 * std::fabs(e)) ok = false;
            if (err > max_err) max_err = err;
        }
        max_err_rank[r] = max_err;
        parity_rank[r] = ok;

        // (B) 1,000-step CUDA Graph replay
        bar.wait();
        std::vector<uint32_t> ep_before(T);
        CUDA_CHECK(
            cudaMemcpy(ep_before.data(), d_epoch[r], T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        launch_vk(r);
        CUDA_CHECK(cudaStreamEndCapture(streams[r], &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        bar.wait();

        for (int s = 0; s < GRAPH_REPLAY_STEPS; ++s) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, streams[r]));
        }
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        std::vector<uint32_t> ep_after(T);
        CUDA_CHECK(
            cudaMemcpy(ep_after.data(), d_epoch[r], T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool g_ok = true;
        for (uint32_t c = 0; c < T; ++c) {
            if (ep_after[c] != static_cast<uint32_t>(ep_before[c] + 2u * GRAPH_REPLAY_STEPS)) {
                g_ok = false;
            }
        }
        CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], out_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_out[r][i];
            if (!std::isfinite(g) || std::fabs(g - e) > 0.125 + 0.02 * std::fabs(e)) g_ok = false;
        }
        graph_ok_rank[r] = g_ok;
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        // (C) u32 rollover
        bar.wait();
        const uint32_t init_ep = 0xFFFFFFF8u;
        std::vector<uint32_t> ep_init(T, init_ep);
        std::vector<uint32_t> mb_init(T * WORLD_SIZE, init_ep);
        CUDA_CHECK(
            cudaMemcpy(d_epoch[r], ep_init.data(), T * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(mb_vmm.va[r]), mb_init.data(), mb_bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out[r], 0, out_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        bar.wait();

        for (int s = 0; s < ROLLOVER_STEPS; ++s) launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();

        CUDA_CHECK(
            cudaMemcpy(ep_after.data(), d_epoch[r], T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool r_ok = true;
        const uint32_t expected_ep = static_cast<uint32_t>(init_ep + 2u * ROLLOVER_STEPS);
        for (uint32_t c = 0; c < T; ++c) {
            if (ep_after[c] != expected_ep) r_ok = false;
        }
        CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], out_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            double g = static_cast<double>(bf16_bits_to_f32(got[i]));
            double e = ref_out[r][i];
            if (!std::isfinite(g) || std::fabs(g - e) > 0.125 + 0.02 * std::fabs(e)) r_ok = false;
        }
        rollover_ok_rank[r] = r_ok;

        // (D) Timing vs NCCL all-to-all + vectorized local combine
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) launch_vk(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));
        bar.wait();
        for (int w = 0; w < WARMUP_ITERS; ++w) launch_nccl(r);
        CUDA_CHECK(cudaStreamSynchronize(streams[r]));

        for (int s = 0; s < TIMED_SAMPLES; ++s) {
            auto run_vk_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                for (int k = 0; k < K_BURST; ++k) launch_vk(r);
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                vk_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            auto run_nccl_burst = [&]() {
                bar.wait();
                CUDA_CHECK(cudaEventRecord(ev0, streams[r]));
                for (int k = 0; k < K_BURST; ++k) launch_nccl(r);
                CUDA_CHECK(cudaEventRecord(ev1, streams[r]));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                nccl_sample_rank[s][r] = (static_cast<double>(ms) * 1000.0) / K_BURST;
            };
            if ((s & 1) == 0) {
                run_vk_burst();
                run_nccl_burst();
            } else {
                run_nccl_burst();
                run_vk_burst();
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    };

    std::vector<std::thread> threads;
    for (int r = 0; r < WORLD_SIZE; ++r) threads.emplace_back(worker, r);
    for (auto& t : threads) t.join();

    std::vector<double> vk_us(TIMED_SAMPLES), nccl_us(TIMED_SAMPLES);
    for (int s = 0; s < TIMED_SAMPLES; ++s) {
        vk_us[s] = *std::max_element(vk_sample_rank[s], vk_sample_rank[s] + WORLD_SIZE);
        nccl_us[s] = *std::max_element(nccl_sample_rank[s], nccl_sample_rank[s] + WORLD_SIZE);
    }

    KernelBenchResult res;
    res.name = "moe_nvlink_combine_bf16";
    res.sota_baseline = "nccl_sendrecv_plus_local_combine_bf16_t128k2h2048_8xH20";
    res.vk_median_us = median_of(vk_us);
    res.sota_median_us = median_of(nccl_us);
    res.sota_ratio = res.sota_median_us / res.vk_median_us;
    double cross_bytes = static_cast<double>(nccl_a2a_bytes) * static_cast<double>(WORLD_SIZE - 1) /
                         static_cast<double>(WORLD_SIZE);
    res.vk_bus_gbps = cross_bytes / (res.vk_median_us * 1e3);
    res.sota_bus_gbps = cross_bytes / (res.sota_median_us * 1e3);
    res.max_abs_err = *std::max_element(max_err_rank, max_err_rank + WORLD_SIZE);
    res.parity_ok = std::all_of(parity_rank, parity_rank + WORLD_SIZE, [](bool b) { return b; });
    res.graph_1000_ok =
        std::all_of(graph_ok_rank, graph_ok_rank + WORLD_SIZE, [](bool b) { return b; });
    res.rollover_ok =
        std::all_of(rollover_ok_rank, rollover_ok_rank + WORLD_SIZE, [](bool b) { return b; });

    for (int r = 0; r < WORLD_SIZE; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaFree(d_src_slot[r]));
        CUDA_CHECK(cudaFree(d_weights[r]));
        CUDA_CHECK(cudaFree(d_out[r]));
        CUDA_CHECK(cudaFree(d_epoch[r]));
        CUDA_CHECK(cudaFree(d_nccl_send[r]));
        CUDA_CHECK(cudaFree(d_nccl_recv[r]));
        CUDA_CHECK(cudaFree(d_nccl_out[r]));
    }
    mb_vmm.destroy(ctxs);
    expert_vmm.destroy(ctxs);
    unload_modules(ctxs, mods);
    return res;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <cubin_dir> [--nccl-registered] [--nccl-graph]\n",
                     argv[0]);
        return 2;
    }
    std::string cubin_dir = argv[1];
    NcclBenchOpts opts{};
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--nccl-registered") == 0) {
            opts.registered = true;
        } else if (std::strcmp(argv[a], "--nccl-graph") == 0) {
            opts.graph = true;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argv[a]);
            return 2;
        }
    }

    CU_CHECK(cuInit(0));
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count < WORLD_SIZE) {
        std::fprintf(stderr, "expected at least %d GPUs, found %d\n", WORLD_SIZE, dev_count);
        return 1;
    }

    int driver_ver = 0;
    CU_CHECK(cuDriverGetVersion(&driver_ver));
    int nccl_ver = 0;
    NCCL_CHECK(ncclGetVersion(&nccl_ver));

    CUdevice devs[WORLD_SIZE]{};
    CUcontext ctxs[WORLD_SIZE]{};
    cudaStream_t streams[WORLD_SIZE]{};
    int dev_ids[WORLD_SIZE]{};

    cudaDeviceProp prop0{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop0, 0));

    for (int r = 0; r < WORLD_SIZE; ++r) {
        dev_ids[r] = r;
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaFree(nullptr));
        CU_CHECK(cuDeviceGet(&devs[r], r));
        CU_CHECK(cuDevicePrimaryCtxRetain(&ctxs[r], devs[r]));
        CU_CHECK(cuCtxSetCurrent(ctxs[r]));

        int vmm_ok = 0, fd_ok = 0, mc_ok = 0;
        CU_CHECK(cuDeviceGetAttribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                      devs[r]));
        CU_CHECK(cuDeviceGetAttribute(
            &fd_ok, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, devs[r]));
        CU_CHECK(cuDeviceGetAttribute(&mc_ok, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, devs[r]));
        if (!vmm_ok || !fd_ok || !mc_ok) {
            std::fprintf(stderr,
                         "GPU %d missing required VMM/POSIX-FD/Multicast capability "
                         "(vmm=%d fd=%d multicast=%d)\n",
                         r, vmm_ok, fd_ok, mc_ok);
            return 1;
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    }

    ncclComm_t comms[WORLD_SIZE]{};
    NCCL_CHECK(ncclCommInitAll(comms, WORLD_SIZE, dev_ids));

    std::cout << "GPU_NAME=" << prop0.name << "\n"
              << "WORLD_SIZE=" << WORLD_SIZE << "\n"
              << "COMPUTE_CAPABILITY=" << prop0.major << "." << prop0.minor << "\n"
              << "DRIVER_VERSION=" << driver_ver << "\n"
              << "NCCL_VERSION=" << nccl_ver << "\n"
              << std::flush;

    emit_result_json(bench_nvls_allreduce(cubin_dir, devs, ctxs, streams, comms, opts));
    emit_result_json(bench_p2p_allreduce_oneshot(cubin_dir, ctxs, streams, comms));
    emit_result_json(bench_moe_dispatch(cubin_dir, ctxs, streams, comms));
    emit_result_json(bench_moe_combine(cubin_dir, ctxs, streams, comms));

    for (int r = 0; r < WORLD_SIZE; ++r) {
        NCCL_CHECK(ncclCommDestroy(comms[r]));
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamDestroy(streams[r]));
        CU_CHECK(cuDevicePrimaryCtxRelease(devs[r]));
    }
    return 0;
}
