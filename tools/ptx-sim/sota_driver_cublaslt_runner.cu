// Production-scale SOTA flagship kernel benchmark & parity runner (`sm_90a` & `sm_120a`).
//
// Compiles cleanly with:
//   nvcc -O3 -std=c++17 -arch={sm_90a|sm_120a} sota_driver_cublaslt_runner.cu -o runner -lcuda -lcublasLt
//
// Benchmarks certified `verikernel` cubins loaded via CUDA Driver API (`cuModuleLoadData` +
// `cuTensorMapEncodeTiled` + `cuLaunchKernelEx`) against autotuned `cuBLASLt` (top-32 heuristic
// selection, 32 MiB workspace) for dense BF16 GEMM, with
// 40 MiB L2 cache flush, 10 warmup iterations, 30 alternating A-B / B-A CUDA event pairs, and
// full output numerical parity verification.

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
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
// L2 cache flush
// ---------------------------------------------------------------------------

__global__ void k_l2_flush(uint32_t* __restrict__ buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = buf[i] + 1u;
    }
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
    } else if (arch == "sm_120a") {
        print_result_json(bench_gemm_bf16(
            "tiled_gemm_bf16_mma", cubin_dir + "/tiled_gemm_bf16_mma.cubin",
            "k_tiled_gemm_bf16_mma", read_u32_file(cubin_dir + "/tiled_gemm_bf16_mma.dyn_smem"),
            256u, 128u, lt, d_ws, d_flush, stream));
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
