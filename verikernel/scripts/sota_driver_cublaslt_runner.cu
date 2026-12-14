// Production-scale SOTA flagship kernel benchmark & parity runner (`sm_90a` & `sm_120a`).
//
// Compiles cleanly with:
//   nvcc -O3 -std=c++17 -arch={sm_90a|sm_120a} sota_driver_cublaslt_runner.cu -o runner -lcuda -lcublasLt
//
// Benchmarks certified `verikernel` cubins loaded via CUDA Driver API (`cuModuleLoadData` +
// `cuTensorMapEncodeTiled` + `cuLaunchKernelEx`) against autotuned `cuBLASLt` (top-32 heuristic
// selection, 32 MiB workspace) and vectorized `-O3` CUDA C++ (`gated_delta_rule_step`), with
// 40 MiB L2 cache flush, 10 warmup iterations, 30 alternating A-B / B-A CUDA event pairs, and
// full output numerical parity verification.

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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

#define CUBLAS_CHECK(call)                                                                 \
    do {                                                                                   \
        cublasStatus_t _st = (call);                                                       \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                \
            std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", static_cast<int>(_st),    \
                         __FILE__, __LINE__);                                              \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

static constexpr size_t L2_FLUSH_BYTES = 40ull * 1024ull * 1024ull;
static constexpr size_t CUBLASLT_WS_BYTES = 32ull * 1024ull * 1024ull;
static constexpr int WARMUP_ITERS = 10;
static constexpr int TIMED_PAIRS = 30;

// ---------------------------------------------------------------------------
// L2 cache flush & vectorized -O3 CUDA C++ baseline for gated_delta_rule_step
// ---------------------------------------------------------------------------

__global__ void k_l2_flush(uint32_t* __restrict__ buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = buf[i] + 1u;
    }
}

__global__ void k_gated_delta_rule_step_ref(
    float* __restrict__ state,
    const uint32_t* __restrict__ slot_ids,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ out,
    uint32_t num_slots) {
    constexpr uint32_t NUM_HEADS = 32;
    constexpr uint32_t DK = 64;
    constexpr uint32_t DV = 128;

    const uint32_t dv = threadIdx.x;
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;

    const uint32_t slot = slot_ids[b];
    if (slot >= num_slots) return;

    const uint32_t bh = b * NUM_HEADS + h;
    __shared__ float s_k[DK];
    __shared__ float s_q[DK];
    if (dv < DK) {
        s_k[dv] = k[static_cast<size_t>(bh) * DK + dv];
        s_q[dv] = q[static_cast<size_t>(bh) * DK + dv];
    }
    __syncthreads();

    const float decay = expf(g[bh]);
    const float beta_val = beta[bh];
    const float v_val = v[static_cast<size_t>(bh) * DV + dv];

    const size_t base_sh = (static_cast<size_t>(slot) * NUM_HEADS + h) * DK * DV + dv;

    float sk = 0.0f;
#pragma unroll 4
    for (uint32_t dk = 0; dk < DK; ++dk) {
        sk = fmaf(state[base_sh + static_cast<size_t>(dk) * DV], s_k[dk], sk);
    }

    const float delta = beta_val * (v_val - sk);
    const bool nonnull = (slot != 0u);

    float o_acc = 0.0f;
#pragma unroll 4
    for (uint32_t dk = 0; dk < DK; ++dk) {
        const size_t off = base_sh + static_cast<size_t>(dk) * DV;
        const float s_new = fmaf(s_k[dk], delta, decay * state[off]);
        if (nonnull) {
            state[off] = s_new;
        }
        o_acc = fmaf(s_new, s_q[dk], o_acc);
    }
    out[static_cast<size_t>(bh) * DV + dv] = o_acc;
}

// ---------------------------------------------------------------------------
// Driver API & TMA helpers
// ---------------------------------------------------------------------------

static uint32_t read_u32_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "failed to open u32 file: %s\n", path.c_str());
        std::exit(1);
    }
    uint32_t v = 0;
    ifs >> v;
    return v;
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "failed to open file: %s\n", path.c_str());
        std::exit(1);
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        std::fprintf(stderr, "failed to read file: %s\n", path.c_str());
        std::exit(1);
    }
    return buf;
}

static CUfunction load_vk_function(const std::string& cubin_path,
                                   const std::string& entry,
                                   uint32_t dyn_smem_bytes,
                                   CUmodule* out_mod) {
    auto bytes = read_file_bytes(cubin_path);
    CU_CHECK(cuModuleLoadData(out_mod, bytes.data()));
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, *out_mod, entry.c_str()));
    if (dyn_smem_bytes > 0) {
        CU_CHECK(cuFuncSetAttribute(
            fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            static_cast<int>(dyn_smem_bytes)));
    }
    return fn;
}

static CUtensorMap make_tmap_2d(
    void* dev_ptr,
    CUtensorMapDataType dtype,
    uint64_t elem_bytes,
    uint64_t dim_inner,
    uint64_t dim_outer,
    uint32_t box_inner,
    uint32_t box_outer,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    CUtensorMap tmap{};
    cuuint64_t gdims[2] = {dim_inner, dim_outer};
    cuuint64_t gstrides[1] = {dim_inner * elem_bytes};
    cuuint32_t bdims[2] = {box_inner, box_outer};
    cuuint32_t estrides[2] = {1u, 1u};
    CU_CHECK(cuTensorMapEncodeTiled(
        &tmap, dtype, 2, dev_ptr, gdims, gstrides, bdims, estrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tmap;
}

static CUtensorMap make_tmap_3d(void* dev_ptr,
                                CUtensorMapDataType dtype,
                                uint64_t elem_bytes,
                                uint64_t dim0_inner,
                                uint64_t dim1_mid,
                                uint64_t dim2_outer,
                                uint32_t box0,
                                uint32_t box1,
                                uint32_t box2,
                                CUtensorMapSwizzle swizzle) {
    CUtensorMap tmap{};
    cuuint64_t gdims[3] = {dim0_inner, dim1_mid, dim2_outer};
    cuuint64_t gstrides[2] = {dim0_inner * elem_bytes, dim0_inner * dim1_mid * elem_bytes};
    cuuint32_t bdims[3] = {box0, box1, box2};
    cuuint32_t estrides[3] = {1u, 1u, 1u};
    CU_CHECK(cuTensorMapEncodeTiled(
        &tmap, dtype, 3, dev_ptr, gdims, gstrides, bdims, estrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tmap;
}

static void launch_vk(CUfunction fn,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      uint32_t dyn_smem,
                      void** params,
                      cudaStream_t stream) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = gz;
    cfg.blockDimX = bx;
    cfg.blockDimY = by;
    cfg.blockDimZ = bz;
    cfg.sharedMemBytes = dyn_smem;
    cfg.hStream = reinterpret_cast<CUstream>(stream);
    CU_CHECK(cuLaunchKernelEx(&cfg, fn, params, nullptr));
}

struct BenchResult {
    std::string name;
    std::string sota_baseline;
    double vk_median_us = 0.0;
    double sota_median_us = 0.0;
    double sota_ratio = 0.0;
    double max_abs_err = 0.0;
    bool parity_ok = false;
};

static void print_result_json(const BenchResult& r) {
    std::cout << "RESULT_JSON "
              << "{\"name\":\"" << r.name << "\""
              << ",\"sota_baseline\":\"" << r.sota_baseline << "\""
              << ",\"vk_median_us\":" << std::fixed << std::setprecision(4) << r.vk_median_us
              << ",\"sota_median_us\":" << std::fixed << std::setprecision(4) << r.sota_median_us
              << ",\"sota_ratio\":" << std::fixed << std::setprecision(6) << r.sota_ratio
              << ",\"max_abs_err\":" << std::scientific << std::setprecision(6) << r.max_abs_err
              << ",\"parity_ok\":" << (r.parity_ok ? "true" : "false")
              << "}\n";
}

static void flush_l2(uint32_t* d_flush, cudaStream_t stream) {
    size_t n = L2_FLUSH_BYTES / sizeof(uint32_t);
    k_l2_flush<<<256, 256, 0, stream>>>(d_flush, n);
}

template <typename FnA, typename FnB>
static std::pair<double, double> benchmark_interleaved(
    FnA&& fn_vk,
    FnB&& fn_sota,
    uint32_t* d_flush,
    cudaStream_t stream) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int i = 0; i < WARMUP_ITERS; ++i) {
        fn_vk();
        fn_sota();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> vk_us, sota_us;
    vk_us.reserve(TIMED_PAIRS);
    sota_us.reserve(TIMED_PAIRS);

    auto measure = [&](auto&& fn) -> double {
        flush_l2(d_flush, stream);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms) * 1000.0;
    };

    for (int r = 0; r < TIMED_PAIRS; ++r) {
        if ((r & 1) == 0) {
            vk_us.push_back(measure(fn_vk));
            sota_us.push_back(measure(fn_sota));
        } else {
            sota_us.push_back(measure(fn_sota));
            vk_us.push_back(measure(fn_vk));
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    std::sort(vk_us.begin(), vk_us.end());
    std::sort(sota_us.begin(), sota_us.end());
    return {vk_us[vk_us.size() / 2], sota_us[sota_us.size() / 2]};
}

// Autotune top-32 cuBLASLt heuristic algorithms and return the fastest valid algo.
static cublasLtMatmulAlgo_t autotune_cublaslt(
    cublasLtHandle_t lt,
    cublasLtMatmulDesc_t desc,
    const void* alpha,
    const void* d_a, cublasLtMatrixLayout_t layout_a,
    const void* d_b, cublasLtMatrixLayout_t layout_b,
    const void* beta,
    const void* d_c, cublasLtMatrixLayout_t layout_c,
    void* d_d, cublasLtMatrixLayout_t layout_d,
    void* d_ws, size_t ws_bytes,
    cudaStream_t stream) {
    cublasLtMatmulPreference_t pref = nullptr;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    constexpr int MAX_ALGOS = 32;
    cublasLtMatmulHeuristicResult_t results[MAX_ALGOS];
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt, desc, layout_a, layout_b, layout_c, layout_d, pref, MAX_ALGOS, results, &returned));
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));

    if (returned <= 0) {
        std::fprintf(stderr, "cuBLASLt returned 0 heuristic algorithms\n");
        std::exit(1);
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    int best_idx = -1;
    float best_ms = 1e30f;
    for (int i = 0; i < returned; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
        cublasStatus_t st = cublasLtMatmul(
            lt, desc, alpha, d_a, layout_a, d_b, layout_b, beta, d_c, layout_c, d_d, layout_d,
            &results[i].algo, d_ws, ws_bytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS) continue;
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int rep = 0; rep < 5; ++rep) {
            CUBLAS_CHECK(cublasLtMatmul(
                lt, desc, alpha, d_a, layout_a, d_b, layout_b, beta, d_c, layout_c, d_d, layout_d,
                &results[i].algo, d_ws, ws_bytes, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    if (best_idx < 0) {
        std::fprintf(stderr, "no runnable cuBLASLt algorithm found among %d candidates\n", returned);
        std::exit(1);
    }
    return results[best_idx].algo;
}

static double compare_bf16_buffers(const std::vector<__nv_bfloat16>& got,
                                   const std::vector<__nv_bfloat16>& ref) {
    double max_err = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double a = static_cast<double>(__bfloat162float(got[i]));
        double b = static_cast<double>(__bfloat162float(ref[i]));
        if (!std::isfinite(a) || !std::isfinite(b)) return 1e30;
        double d = std::fabs(a - b);
        if (d > max_err) max_err = d;
    }
    return max_err;
}

// ---------------------------------------------------------------------------
// Dense BF16 GEMM (4096 x 4096 x 4096) vs autotuned cuBLASLt
// ---------------------------------------------------------------------------
static BenchResult bench_gemm_bf16(const std::string& name,
                                   const std::string& cubin_path,
                                   const std::string& entry,
                                   uint32_t dyn_smem,
                                   uint32_t tile_m,
                                   uint32_t tile_n,
                                   cublasLtHandle_t lt,
                                   void* d_ws,
                                   uint32_t* d_flush,
                                   cudaStream_t stream) {
    constexpr uint32_t M = 4096, N = 4096, K = 4096;
    std::vector<__nv_bfloat16> h_a(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_b(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < h_a.size(); ++i) {
        float v = static_cast<float>(static_cast<int>((i * 7 + 3) % 9) - 4) * 0.0625f;
        h_a[i] = __float2bfloat16(v);
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
        float v = static_cast<float>(static_cast<int>((i * 11 + 5) % 9) - 4) * 0.0625f;
        h_b[i] = __float2bfloat16(v);
    }

    __nv_bfloat16 *d_a = nullptr, *d_b = nullptr, *d_c_vk = nullptr, *d_c_lt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_c_vk, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_c_lt, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_c_vk, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_c_lt, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

    CUmodule mod = nullptr;
    CUfunction fn = load_vk_function(cubin_path, entry, dyn_smem, &mod);

    const uint32_t a_box_m = (tile_m == 256u) ? 128u : 64u;
    alignas(64) CUtensorMap tmap_a =
        make_tmap_2d(d_a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, M, 64, a_box_m, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(64) CUtensorMap tmap_b =
        make_tmap_2d(d_b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, N, 64, tile_n, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(64) CUtensorMap tmap_c =
        make_tmap_2d(d_c_vk, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
    uint32_t k_dim = K;
    void* vk_params[] = {&tmap_a, &tmap_b, &tmap_c, &k_dim};

    // cuBLASLt TN: C_col[N, M] = B_col[K, N]^T @ A_col[K, M]
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N));
    float alpha = 1.0f, beta = 0.0f;

    cublasLtMatmulAlgo_t algo = autotune_cublaslt(
        lt, desc, &alpha, d_b, la, d_a, lb, &beta, d_c_lt, lc, d_c_lt, lc, d_ws, CUBLASLT_WS_BYTES, stream);

    auto run_vk = [&]() {
        launch_vk(fn, N / tile_n, M / tile_m, 1, 384, 1, 1, dyn_smem, vk_params, stream);
    };
    auto run_lt = [&]() {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, desc, &alpha, d_b, la, d_a, lb, &beta, d_c_lt, lc, d_c_lt, lc,
            &algo, d_ws, CUBLASLT_WS_BYTES, stream));
    };

    // Parity pass.
    run_vk();
    run_lt();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_vk(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> h_lt(static_cast<size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_vk.data(), d_c_vk, h_vk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lt.data(), d_c_lt, h_lt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double max_err = compare_bf16_buffers(h_vk, h_lt);

    auto [vk_med, lt_med] = benchmark_interleaved(run_vk, run_lt, d_flush, stream);

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(la));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lb));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
    CU_CHECK(cuModuleUnload(mod));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c_vk));
    CUDA_CHECK(cudaFree(d_c_lt));

    BenchResult res;
    res.name = name;
    res.sota_baseline = "cublasLt_autotuned_bf16";
    res.vk_median_us = vk_med;
    res.sota_median_us = lt_med;
    res.sota_ratio = lt_med / vk_med;
    res.max_abs_err = max_err;
    res.parity_ok = (max_err <= 0.25);
    return res;
}

// ---------------------------------------------------------------------------
// Hopper (sm_90a) FP8 E4M3 GEMM (4096^3) vs autotuned cuBLASLt FP8
// ---------------------------------------------------------------------------
static BenchResult bench_gemm_fp8(const std::string& cubin_path,
                                  const std::string& entry,
                                  uint32_t dyn_smem,
                                  cublasLtHandle_t lt,
                                  void* d_ws,
                                  uint32_t* d_flush,
                                  cudaStream_t stream) {
    constexpr uint32_t M = 4096, N = 4096, K = 4096;
    static const uint8_t E4M3_CODES[7] = {0xb0, 0xa8, 0xa0, 0x00, 0x20, 0x28, 0x30};
    std::vector<uint8_t> h_a(static_cast<size_t>(M) * K);
    std::vector<uint8_t> h_b(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = E4M3_CODES[(i * 5 + 3) % 7];
    for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = E4M3_CODES[(i * 7 + 1) % 7];

    uint8_t *d_a = nullptr, *d_b = nullptr;
    __nv_bfloat16 *d_c_vk = nullptr, *d_c_lt = nullptr;
    float *d_sa = nullptr, *d_sb = nullptr;
    float h_sa = 0.5f, h_sb = 0.75f;
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size()));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
    CUDA_CHECK(cudaMalloc(&d_c_vk, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_c_lt, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sa, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sb, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sa, &h_sa, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, &h_sb, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_c_vk, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_c_lt, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

    CUmodule mod = nullptr;
    CUfunction fn = load_vk_function(cubin_path, entry, dyn_smem, &mod);

    alignas(64) CUtensorMap tmap_a =
        make_tmap_2d(d_a, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, M, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(64) CUtensorMap tmap_b =
        make_tmap_2d(d_b, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, N, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(64) CUtensorMap tmap_c =
        make_tmap_2d(d_c_vk, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
    uint32_t k_dim = K;
    void* vk_params[] = {&tmap_a, &tmap_b, &tmap_c, &d_sa, &d_sb, &k_dim};

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sb, sizeof(d_sb)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sa, sizeof(d_sa)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N));
    float alpha = 1.0f, beta = 0.0f;

    cublasLtMatmulAlgo_t algo = autotune_cublaslt(
        lt, desc, &alpha, d_b, la, d_a, lb, &beta, d_c_lt, lc, d_c_lt, lc, d_ws, CUBLASLT_WS_BYTES, stream);

    auto run_vk = [&]() {
        launch_vk(fn, N / 64, M / 128, 1, 384, 1, 1, dyn_smem, vk_params, stream);
    };
    auto run_lt = [&]() {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, desc, &alpha, d_b, la, d_a, lb, &beta, d_c_lt, lc, d_c_lt, lc,
            &algo, d_ws, CUBLASLT_WS_BYTES, stream));
    };

    run_vk();
    run_lt();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_vk(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> h_lt(static_cast<size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_vk.data(), d_c_vk, h_vk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lt.data(), d_c_lt, h_lt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double max_err = compare_bf16_buffers(h_vk, h_lt);

    auto [vk_med, lt_med] = benchmark_interleaved(run_vk, run_lt, d_flush, stream);

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(la));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lb));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
    CU_CHECK(cuModuleUnload(mod));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c_vk));
    CUDA_CHECK(cudaFree(d_c_lt));
    CUDA_CHECK(cudaFree(d_sa));
    CUDA_CHECK(cudaFree(d_sb));

    BenchResult res;
    res.name = "tiled_gemm_fp8_wgmma";
    res.sota_baseline = "cublasLt_autotuned_fp8_e4m3";
    res.vk_median_us = vk_med;
    res.sota_median_us = lt_med;
    res.sota_ratio = lt_med / vk_med;
    res.max_abs_err = max_err;
    res.parity_ok = (max_err <= 0.5);
    return res;
}

// ---------------------------------------------------------------------------
// Blackwell (sm_120a) NVFP4 block-scaled GEMM (4096^3) vs cuBLASLt NVFP4
// ---------------------------------------------------------------------------
static std::vector<uint8_t> swizzle_nvfp4_scales_cublaslt(
    const std::vector<uint8_t>& row_major, uint32_t rows, uint32_t k_blocks) {
    // cuBLASLt VEC16_UE4M3 128x4 scale-factor block layout (512 bytes per 128x4 tile).
    const uint32_t tiles_r = (rows + 127u) / 128u;
    const uint32_t tiles_c = (k_blocks + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(tiles_r) * tiles_c * 512u, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t tr = r / 128u;
        const uint32_t r_in = r % 128u;
        const uint32_t r_mod32 = r_in % 32u;
        const uint32_t r_div32 = r_in / 32u;
        for (uint32_t c = 0; c < k_blocks; ++c) {
            const uint32_t tc = c / 4u;
            const uint32_t c_in = c % 4u;
            const size_t dst =
                (static_cast<size_t>(tr) * tiles_c + tc) * 512u + r_mod32 * 16u + r_div32 * 4u + c_in;
            out[dst] = row_major[static_cast<size_t>(r) * k_blocks + c];
        }
    }
    return out;
}

static BenchResult bench_gemm_nvfp4(const std::string& cubin_path,
                                    const std::string& entry,
                                    uint32_t dyn_smem,
                                    cublasLtHandle_t lt,
                                    void* d_ws,
                                    uint32_t* d_flush,
                                    cudaStream_t stream) {
    constexpr uint32_t M = 4096, N = 4096, K = 4096;
    constexpr uint32_t K_BYTES = K / 2;
    constexpr uint32_t K_SCALES = K / 16;
    static const uint8_t NIBS[7] = {0x0b, 0x0a, 0x09, 0x00, 0x01, 0x02, 0x03};
    static const uint8_t SCALES[3] = {0x20, 0x28, 0x30}; // 0.125, 0.25, 0.5

    std::vector<uint8_t> h_ac(static_cast<size_t>(M) * K_BYTES);
    std::vector<uint8_t> h_bc(static_cast<size_t>(N) * K_BYTES);
    std::vector<uint8_t> h_as(static_cast<size_t>(M) * K_SCALES);
    std::vector<uint8_t> h_bs(static_cast<size_t>(N) * K_SCALES);
    for (size_t i = 0; i < h_ac.size(); ++i) {
        h_ac[i] = static_cast<uint8_t>(NIBS[(i * 3 + 1) % 7] | (NIBS[(i * 5 + 2) % 7] << 4));
    }
    for (size_t i = 0; i < h_bc.size(); ++i) {
        h_bc[i] = static_cast<uint8_t>(NIBS[(i * 5 + 4) % 7] | (NIBS[(i * 7 + 3) % 7] << 4));
    }
    for (size_t i = 0; i < h_as.size(); ++i) h_as[i] = SCALES[(i * 7 + 1) % 3];
    for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = SCALES[(i * 11 + 2) % 3];
    auto h_as_swiz = swizzle_nvfp4_scales_cublaslt(h_as, M, K_SCALES);
    auto h_bs_swiz = swizzle_nvfp4_scales_cublaslt(h_bs, N, K_SCALES);
    float h_ts = 0.5f;

    uint8_t *d_ac = nullptr, *d_bc = nullptr, *d_as = nullptr, *d_bs = nullptr;
    uint8_t *d_as_swiz = nullptr, *d_bs_swiz = nullptr;
    float* d_ts = nullptr;
    __nv_bfloat16 *d_c_vk = nullptr, *d_c_lt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ac, h_ac.size()));
    CUDA_CHECK(cudaMalloc(&d_bc, h_bc.size()));
    CUDA_CHECK(cudaMalloc(&d_as, h_as.size()));
    CUDA_CHECK(cudaMalloc(&d_bs, h_bs.size()));
    CUDA_CHECK(cudaMalloc(&d_as_swiz, h_as_swiz.size()));
    CUDA_CHECK(cudaMalloc(&d_bs_swiz, h_bs_swiz.size()));
    CUDA_CHECK(cudaMalloc(&d_ts, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c_vk, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_c_lt, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_ac, h_ac.data(), h_ac.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bc, h_bc.data(), h_bc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_as, h_as.data(), h_as.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_as_swiz, h_as_swiz.data(), h_as_swiz.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bs_swiz, h_bs_swiz.data(), h_bs_swiz.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ts, &h_ts, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_c_vk, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_c_lt, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

    CUmodule mod = nullptr;
    CUfunction fn = load_vk_function(cubin_path, entry, dyn_smem, &mod);

    alignas(64) CUtensorMap tmap_a =
        make_tmap_2d(d_ac, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K_BYTES, M, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    alignas(64) CUtensorMap tmap_b =
        make_tmap_2d(d_bc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K_BYTES, N, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B);
    alignas(64) CUtensorMap tmap_sa = make_tmap_2d(
        d_as, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K_SCALES, M, 16, 128,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    alignas(64) CUtensorMap tmap_sb = make_tmap_2d(
        d_bs, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K_SCALES, N, 16, 128,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    uint32_t n_dim = N;
    uint32_t k_bytes = K_BYTES;
    void* vk_params[] = {&tmap_a, &tmap_b, &tmap_sa, &tmap_sb, &d_c_vk, &d_ts, &n_dim, &k_bytes};

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_bs_swiz, sizeof(d_bs_swiz)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_as_swiz, sizeof(d_as_swiz)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, N));
    float alpha = h_ts, beta = 0.0f;

    cublasLtMatmulAlgo_t algo = autotune_cublaslt(
        lt, desc, &alpha, d_bc, la, d_ac, lb, &beta, d_c_lt, lc, d_c_lt, lc, d_ws, CUBLASLT_WS_BYTES, stream);

    auto run_vk = [&]() {
        launch_vk(fn, N / 128, M / 256, 1, 384, 1, 1, dyn_smem, vk_params, stream);
    };
    auto run_lt = [&]() {
        CUBLAS_CHECK(cublasLtMatmul(
            lt, desc, &alpha, d_bc, la, d_ac, lb, &beta, d_c_lt, lc, d_c_lt, lc,
            &algo, d_ws, CUBLASLT_WS_BYTES, stream));
    };

    run_vk();
    run_lt();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_vk(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> h_lt(static_cast<size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_vk.data(), d_c_vk, h_vk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lt.data(), d_c_lt, h_lt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double max_err = compare_bf16_buffers(h_vk, h_lt);

    auto [vk_med, lt_med] = benchmark_interleaved(run_vk, run_lt, d_flush, stream);

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(la));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lb));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
    CU_CHECK(cuModuleUnload(mod));
    CUDA_CHECK(cudaFree(d_ac));
    CUDA_CHECK(cudaFree(d_bc));
    CUDA_CHECK(cudaFree(d_as));
    CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_as_swiz));
    CUDA_CHECK(cudaFree(d_bs_swiz));
    CUDA_CHECK(cudaFree(d_ts));
    CUDA_CHECK(cudaFree(d_c_vk));
    CUDA_CHECK(cudaFree(d_c_lt));

    BenchResult res;
    res.name = "tiled_gemm_nvfp4_mma";
    res.sota_baseline = "cublasLt_autotuned_nvfp4";
    res.vk_median_us = vk_med;
    res.sota_median_us = lt_med;
    res.sota_ratio = lt_med / vk_med;
    res.max_abs_err = max_err;
    res.parity_ok = (max_err <= 0.5);
    return res;
}

// ---------------------------------------------------------------------------
// Grouped Sparse-MoE BF16 GEMM (E=8, M=4096, N=4096, K=4096) vs sequential
// per-expert autotuned cuBLASLt loop
// ---------------------------------------------------------------------------
static BenchResult bench_grouped_moe_bf16(const std::string& name,
                                          const std::string& cubin_path,
                                          const std::string& entry,
                                          uint32_t dyn_smem,
                                          cublasLtHandle_t lt,
                                          void* d_ws,
                                          uint32_t* d_flush,
                                          cudaStream_t stream) {
    constexpr uint32_t E = 8, M_PER_E = 512, M = E * M_PER_E, N = 4096, K = 4096;
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_w(static_cast<size_t>(E) * N * K);
    std::vector<uint32_t> h_eids(M / 128);
    for (size_t i = 0; i < h_x.size(); ++i) {
        float v = static_cast<float>(static_cast<int>((i * 7 + 2) % 9) - 4) * 0.0625f;
        h_x[i] = __float2bfloat16(v);
    }
    for (size_t i = 0; i < h_w.size(); ++i) {
        float v = static_cast<float>(static_cast<int>((i * 13 + 5) % 9) - 4) * 0.0625f;
        h_w[i] = __float2bfloat16(v);
    }
    for (uint32_t t = 0; t < M / 128; ++t) {
        h_eids[t] = t / (M_PER_E / 128);
    }

    __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_o_vk = nullptr, *d_o_lt = nullptr;
    uint32_t* d_eids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_vk, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o_lt, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_eids, h_eids.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_o_vk, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_o_lt, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

    CUmodule mod = nullptr;
    CUfunction fn = load_vk_function(cubin_path, entry, dyn_smem, &mod);

    alignas(64) CUtensorMap tmap_a =
        make_tmap_2d(d_x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, M, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(64) CUtensorMap tmap_b =
        make_tmap_3d(d_w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, N, E, 64, 128, 1, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(64) CUtensorMap tmap_c =
        make_tmap_2d(d_o_vk, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
    uint32_t k_dim = K;
    void* vk_params[] = {&tmap_a, &tmap_b, &tmap_c, &d_eids, &k_dim};

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M_PER_E, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M_PER_E, N));
    float alpha = 1.0f, beta = 0.0f;

    cublasLtMatmulAlgo_t algo = autotune_cublaslt(
        lt, desc, &alpha, d_w, la, d_x, lb, &beta, d_o_lt, lc, d_o_lt, lc, d_ws, CUBLASLT_WS_BYTES, stream);

    auto run_vk = [&]() {
        launch_vk(fn, N / 128, M / 128, 1, 384, 1, 1, dyn_smem, vk_params, stream);
    };
    auto run_lt = [&]() {
        for (uint32_t e = 0; e < E; ++e) {
            const __nv_bfloat16* we = d_w + static_cast<size_t>(e) * N * K;
            const __nv_bfloat16* xe = d_x + static_cast<size_t>(e) * M_PER_E * K;
            __nv_bfloat16* oe = d_o_lt + static_cast<size_t>(e) * M_PER_E * N;
            CUBLAS_CHECK(cublasLtMatmul(
                lt, desc, &alpha, we, la, xe, lb, &beta, oe, lc, oe, lc,
                &algo, d_ws, CUBLASLT_WS_BYTES, stream));
        }
    };

    run_vk();
    run_lt();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_vk(static_cast<size_t>(M) * N);
    std::vector<__nv_bfloat16> h_lt(static_cast<size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_vk.data(), d_o_vk, h_vk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lt.data(), d_o_lt, h_lt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double max_err = compare_bf16_buffers(h_vk, h_lt);

    auto [vk_med, lt_med] = benchmark_interleaved(run_vk, run_lt, d_flush, stream);

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(la));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lb));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
    CU_CHECK(cuModuleUnload(mod));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_o_vk));
    CUDA_CHECK(cudaFree(d_o_lt));
    CUDA_CHECK(cudaFree(d_eids));

    BenchResult res;
    res.name = name;
    res.sota_baseline = "cublasLt_autotuned_grouped_bf16";
    res.vk_median_us = vk_med;
    res.sota_median_us = lt_med;
    res.sota_ratio = lt_med / vk_med;
    res.max_abs_err = max_err;
    res.parity_ok = (max_err <= 0.25);
    return res;
}

// ---------------------------------------------------------------------------
// Slot-Indexed Gated Delta Rule Step vs -O3 CUDA C++
// ---------------------------------------------------------------------------
static BenchResult bench_gated_delta_rule(const std::string& cubin_path,
                                          const std::string& entry,
                                          uint32_t* d_flush,
                                          cudaStream_t stream) {
    constexpr uint32_t SLOTS = 513, B = 256, H = 32, DK = 64, DV = 128;
    const size_t state_elems = static_cast<size_t>(SLOTS) * H * DK * DV;
    const size_t qk_elems = static_cast<size_t>(B) * H * DK;
    const size_t vo_elems = static_cast<size_t>(B) * H * DV;
    const size_t gb_elems = static_cast<size_t>(B) * H;

    std::vector<float> h_state(state_elems);
    std::vector<uint32_t> h_slots(B);
    std::vector<float> h_q(qk_elems), h_k(qk_elems), h_v(vo_elems), h_g(gb_elems), h_beta(gb_elems);
    for (size_t i = 0; i < state_elems; ++i) h_state[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.04f;
    h_slots[0] = 0u; // Null slot 0 immutability check!
    for (uint32_t b = 1; b < B; ++b) h_slots[b] = b;
    for (size_t i = 0; i < qk_elems; ++i) {
        h_q[i] = static_cast<float>(static_cast<int>((i * 3) % 13) - 6) * 0.05f;
        h_k[i] = static_cast<float>(static_cast<int>((i * 5) % 13) - 6) * 0.05f;
    }
    for (size_t i = 0; i < vo_elems; ++i) h_v[i] = static_cast<float>(static_cast<int>((i * 7) % 13) - 6) * 0.05f;
    for (size_t i = 0; i < gb_elems; ++i) {
        h_g[i] = -0.1f - static_cast<float>(i % 10) * 0.15f;
        h_beta[i] = 0.1f + static_cast<float>(i % 8) * 0.1f;
    }

    float *d_st_vk = nullptr, *d_st_ref = nullptr;
    uint32_t* d_slots = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_beta = nullptr;
    float *d_o_vk = nullptr, *d_o_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st_vk, state_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st_ref, state_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_slots, B * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_q, qk_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, qk_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, vo_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, gb_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, gb_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_vk, vo_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_ref, vo_elems * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_st_vk, h_state.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st_ref, h_state.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qk_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), qk_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), vo_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), gb_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), gb_elems * sizeof(float), cudaMemcpyHostToDevice));

    CUmodule mod = nullptr;
    CUfunction fn = load_vk_function(cubin_path, entry, 0, &mod);
    uint32_t num_slots = SLOTS;
    void* vk_params[] = {&d_st_vk, &d_slots, &d_q, &d_k, &d_v, &d_g, &d_beta, &d_o_vk, &num_slots};

    auto run_vk = [&]() {
        launch_vk(fn, H, B, 1, DV, 1, 1, 0, vk_params, stream);
    };
    auto run_ref = [&]() {
        k_gated_delta_rule_step_ref<<<dim3(H, B, 1), DV, 0, stream>>>(
            d_st_ref, d_slots, d_q, d_k, d_v, d_g, d_beta, d_o_ref, num_slots);
    };

    // Single-step parity check on both `out` and full `state`, plus null-slot-0 immutability.
    run_vk();
    run_ref();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> h_o_vk(vo_elems), h_o_ref(vo_elems);
    std::vector<float> h_st_vk(state_elems), h_st_ref(state_elems);
    CUDA_CHECK(cudaMemcpy(h_o_vk.data(), d_o_vk, vo_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o_ref.data(), d_o_ref, vo_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st_vk.data(), d_st_vk, state_elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st_ref.data(), d_st_ref, state_elems * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (size_t i = 0; i < vo_elems; ++i) {
        double d = std::fabs(static_cast<double>(h_o_vk[i]) - static_cast<double>(h_o_ref[i]));
        if (!std::isfinite(h_o_vk[i]) || d > max_err) max_err = d;
    }
    const size_t slot0_elems = static_cast<size_t>(H) * DK * DV;
    bool slot0_ok = true;
    for (size_t i = 0; i < slot0_elems; ++i) {
        if (h_st_vk[i] != h_state[i]) {
            slot0_ok = false;
            break;
        }
    }
    for (size_t i = 0; i < state_elems; ++i) {
        double d = std::fabs(static_cast<double>(h_st_vk[i]) - static_cast<double>(h_st_ref[i]));
        if (!std::isfinite(h_st_vk[i]) || d > max_err) max_err = d;
    }

    auto [vk_med, ref_med] = benchmark_interleaved(run_vk, run_ref, d_flush, stream);

    CU_CHECK(cuModuleUnload(mod));
    CUDA_CHECK(cudaFree(d_st_vk));
    CUDA_CHECK(cudaFree(d_st_ref));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_o_vk));
    CUDA_CHECK(cudaFree(d_o_ref));

    BenchResult res;
    res.name = "gated_delta_rule_step";
    res.sota_baseline = "nvcc_O3_cuda_cpp";
    res.vk_median_us = vk_med;
    res.sota_median_us = ref_med;
    res.sota_ratio = ref_med / vk_med;
    res.max_abs_err = max_err;
    res.parity_ok = (slot0_ok && max_err <= 1e-3);
    return res;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <arch: sm_90a|sm_120a> <cubin_dir>\n", argv[0]);
        return 1;
    }
    const std::string arch = argv[1];
    const std::string cubin_dir = argv[2];

    CU_CHECK(cuInit(0));
    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int drv_ver = 0;
    CU_CHECK(cuDriverGetVersion(&drv_ver));
    std::cout << "GPU_NAME=" << prop.name << "\n";
    std::cout << "COMPUTE_CAPABILITY=" << prop.major << "." << prop.minor << "\n";
    std::cout << "DRIVER_VERSION=" << drv_ver << "\n";

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublasLtHandle_t lt = nullptr;
    CUBLAS_CHECK(cublasLtCreate(&lt));

    void* d_ws = nullptr;
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, CUBLASLT_WS_BYTES));
    CUDA_CHECK(cudaMalloc(&d_flush, L2_FLUSH_BYTES));
    CUDA_CHECK(cudaMemset(d_flush, 0, L2_FLUSH_BYTES));

    if (arch == "sm_90a") {
        print_result_json(bench_gemm_bf16(
            "tiled_gemm_bf16_wgmma", cubin_dir + "/tiled_gemm_bf16_wgmma.cubin",
            "k_tiled_gemm_bf16_wgmma", read_u32_file(cubin_dir + "/tiled_gemm_bf16_wgmma.dyn_smem"),
            128u, 64u, lt, d_ws, d_flush, stream));
        print_result_json(bench_gemm_fp8(
            cubin_dir + "/tiled_gemm_fp8_wgmma.cubin",
            "k_tiled_gemm_fp8_wgmma", read_u32_file(cubin_dir + "/tiled_gemm_fp8_wgmma.dyn_smem"),
            lt, d_ws, d_flush, stream));
        print_result_json(bench_gated_delta_rule(
            cubin_dir + "/gated_delta_rule_step.cubin",
            "k_gated_delta_rule_step", d_flush, stream));
        print_result_json(bench_grouped_moe_bf16(
            "grouped_moe_gemm_bf16_wgmma", cubin_dir + "/grouped_moe_gemm_bf16_wgmma.cubin",
            "k_grouped_moe_gemm_bf16_wgmma",
            read_u32_file(cubin_dir + "/grouped_moe_gemm_bf16_wgmma.dyn_smem"),
            lt, d_ws, d_flush, stream));
    } else if (arch == "sm_120a") {
        print_result_json(bench_gemm_bf16(
            "tiled_gemm_bf16_mma", cubin_dir + "/tiled_gemm_bf16_mma.cubin",
            "k_tiled_gemm_bf16_mma", read_u32_file(cubin_dir + "/tiled_gemm_bf16_mma.dyn_smem"),
            256u, 128u, lt, d_ws, d_flush, stream));
        print_result_json(bench_gemm_nvfp4(
            cubin_dir + "/tiled_gemm_nvfp4_mma.cubin",
            "k_tiled_gemm_nvfp4_mma", read_u32_file(cubin_dir + "/tiled_gemm_nvfp4_mma.dyn_smem"),
            lt, d_ws, d_flush, stream));
        print_result_json(bench_gated_delta_rule(
            cubin_dir + "/gated_delta_rule_step.cubin",
            "k_gated_delta_rule_step", d_flush, stream));
        print_result_json(bench_grouped_moe_bf16(
            "grouped_moe_gemm_bf16_mma", cubin_dir + "/grouped_moe_gemm_bf16_mma.cubin",
            "k_grouped_moe_gemm_bf16_mma",
            read_u32_file(cubin_dir + "/grouped_moe_gemm_bf16_mma.dyn_smem"),
            lt, d_ws, d_flush, stream));
    } else {
        std::fprintf(stderr, "unsupported arch: %s\n", arch.c_str());
        return 1;
    }

    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_ws));
    CUBLAS_CHECK(cublasLtDestroy(lt));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
