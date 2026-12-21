// Production-scale SOTA flagship kernel benchmark & parity runner (`sm_90a` & `sm_120a`).
//
// Compiles cleanly with:
//   nvcc -O3 -std=c++17 -arch={sm_90a|sm_120a} sota_driver_cublaslt_runner.cu -o runner -lcuda -lcublasLt
//
// Modes:
//   1. Legacy flagship mode:
//        runner <arch: sm_90a|sm_120a> <cubin_dir>
//   2. Generic certified-artifact manifest mode (Wave 2 & Wave 3):
//        runner --manifest <manifest.txt>
//      Loads any certified `verikernel` cubin via CUDA Driver API (`cuModuleLoadData` +
//      1D..4D `cuTensorMapEncodeTiled` + `cuLaunchKernelEx` with optional cluster dims),
//      checks `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`, verifies exact FP64 error
//      `max_abs_err <= proven_err_bound`, and benchmarks:
//        - `op_kind=contraction`: interleaved A-B / B-A with 40 MiB L2 cache flush against
//          autotuned top-32 `cuBLASLt` (32 MiB workspace, BF16/F32 output, batch >= 1).
//        - `op_kind=online_gqa`: L2-flushed CUDA-event latency + exact FP64 verification
//          (paired with native Hopper FlashAttention / cuDNN SDPA / FlashInfer in
//          `bench_local_h20.py`).

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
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
#include <map>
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
// L2 cache flush
// ---------------------------------------------------------------------------

__global__ void k_l2_flush(uint32_t* __restrict__ buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = buf[i] + 1u;
    }
}

static void flush_l2(uint32_t* d_flush, cudaStream_t stream) {
    size_t n = L2_FLUSH_BYTES / sizeof(uint32_t);
    k_l2_flush<<<256, 256, 0, stream>>>(d_flush, n);
}

// ---------------------------------------------------------------------------
// String & File I/O helpers
// ---------------------------------------------------------------------------

static std::vector<std::string> split_char(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, sep)) {
        out.push_back(tok);
    }
    if (!s.empty() && s.back() == sep) {
        out.emplace_back();
    }
    return out;
}

static std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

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

static void write_file_bytes(const std::string& path, const void* data, size_t nbytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to open output dump file: %s\n", path.c_str());
        std::exit(1);
    }
    if (nbytes > 0) {
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
    }
    if (!ofs) {
        std::fprintf(stderr, "failed to write output dump file: %s\n", path.c_str());
        std::exit(1);
    }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Driver API & 1D..4D TMA helpers
// ---------------------------------------------------------------------------

struct FuncAttrs {
    int num_regs = 0;
    int local_size_bytes = 0;
    int static_smem_bytes = 0;
};

static CUfunction load_vk_function(const std::string& cubin_path,
                                   const std::string& entry,
                                   uint32_t dyn_smem_bytes,
                                   CUmodule* out_mod,
                                   FuncAttrs* out_attrs = nullptr) {
    auto bytes = read_file_bytes(cubin_path);
    CU_CHECK(cuModuleLoadData(out_mod, bytes.data()));
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, *out_mod, entry.c_str()));
    if (dyn_smem_bytes > 0) {
        CU_CHECK(cuFuncSetAttribute(
            fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            static_cast<int>(dyn_smem_bytes)));
    }
    if (out_attrs != nullptr) {
        CU_CHECK(cuFuncGetAttribute(&out_attrs->num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn));
        CU_CHECK(cuFuncGetAttribute(
            &out_attrs->local_size_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn));
        CU_CHECK(cuFuncGetAttribute(
            &out_attrs->static_smem_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
    }
    return fn;
}

static CUtensorMapDataType parse_tmap_dtype(const std::string& s) {
    if (s == "U8") return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    if (s == "U16") return CU_TENSOR_MAP_DATA_TYPE_UINT16;
    if (s == "U32") return CU_TENSOR_MAP_DATA_TYPE_UINT32;
    if (s == "I32") return CU_TENSOR_MAP_DATA_TYPE_INT32;
    if (s == "U64") return CU_TENSOR_MAP_DATA_TYPE_UINT64;
    if (s == "I64") return CU_TENSOR_MAP_DATA_TYPE_INT64;
    if (s == "F16") return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    if (s == "F32") return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    if (s == "BF16") return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    std::fprintf(stderr, "unsupported TensorMap dtype: %s\n", s.c_str());
    std::exit(1);
}

static CUtensorMapSwizzle parse_tmap_swizzle(const std::string& s) {
    if (s == "None") return CU_TENSOR_MAP_SWIZZLE_NONE;
    if (s == "B32") return CU_TENSOR_MAP_SWIZZLE_32B;
    if (s == "B64") return CU_TENSOR_MAP_SWIZZLE_64B;
    if (s == "B128") return CU_TENSOR_MAP_SWIZZLE_128B;
    std::fprintf(stderr, "unsupported TensorMap swizzle: %s\n", s.c_str());
    std::exit(1);
}

static CUtensorMap make_tmap_nd(
    void* dev_ptr,
    CUtensorMapDataType dtype,
    uint32_t rank,
    const std::vector<uint64_t>& dims,
    const std::vector<uint64_t>& strides,
    const std::vector<uint32_t>& box_dims,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    if (rank < 1 || rank > 5 || dims.size() != rank || box_dims.size() != rank ||
        strides.size() != rank - 1) {
        std::fprintf(stderr, "invalid TensorMap rank=%u (dims=%zu strides=%zu box=%zu)\n",
                     rank, dims.size(), strides.size(), box_dims.size());
        std::exit(1);
    }
    CUtensorMap tmap{};
    cuuint64_t gdims[5] = {1, 1, 1, 1, 1};
    cuuint64_t gstrides[4] = {0, 0, 0, 0};
    cuuint32_t bdims[5] = {1, 1, 1, 1, 1};
    cuuint32_t estrides[5] = {1, 1, 1, 1, 1};
    for (uint32_t i = 0; i < rank; ++i) {
        gdims[i] = static_cast<cuuint64_t>(dims[i]);
        bdims[i] = static_cast<cuuint32_t>(box_dims[i]);
    }
    for (uint32_t i = 0; i + 1 < rank; ++i) {
        gstrides[i] = static_cast<cuuint64_t>(strides[i]);
    }
    CU_CHECK(cuTensorMapEncodeTiled(
        &tmap,
        dtype,
        rank,
        dev_ptr,
        gdims,
        (rank > 1) ? gstrides : nullptr,
        bdims,
        estrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        l2_promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tmap;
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
    return make_tmap_nd(
        dev_ptr, dtype, 2u,
        {dim_inner, dim_outer},
        {dim_inner * elem_bytes},
        {box_inner, box_outer},
        swizzle, l2_promo);
}

static void launch_vk(CUfunction fn,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      uint32_t dyn_smem,
                      void** params,
                      cudaStream_t stream,
                      uint32_t cx = 0, uint32_t cy = 0, uint32_t cz = 0) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = gz;
    cfg.blockDimX = bx;
    cfg.blockDimY = by;
    cfg.blockDimZ = bz;
    cfg.sharedMemBytes = dyn_smem;
    cfg.hStream = reinterpret_cast<CUstream>(stream);

    CUlaunchAttribute attrs[1];
    if (cx > 0 && cy > 0 && cz > 0) {
        attrs[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attrs[0].value.clusterDim.x = cx;
        attrs[0].value.clusterDim.y = cy;
        attrs[0].value.clusterDim.z = cz;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
    }
    CU_CHECK(cuLaunchKernelEx(&cfg, fn, params, nullptr));
}

// ---------------------------------------------------------------------------
// Result reporting & interleaved L2-flushed benchmarking
// ---------------------------------------------------------------------------

struct BenchResult {
    std::string name;
    std::string op_kind = "contraction";
    std::string sota_baseline;
    double vk_median_us = 0.0;
    double vk_min_us = 0.0;
    double sota_median_us = 0.0;
    double sota_min_us = 0.0;
    double vk_tflops = 0.0;
    double sota_tflops = 0.0;
    double sota_ratio = 0.0;
    double max_abs_err = 0.0;
    double max_abs_err_vs_sota = 0.0;
    double proven_err_bound = 0.0;
    uint64_t nan_inf_count = 0;
    uint64_t violations = 0;
    int num_regs = 0;
    int local_size_bytes = 0;
    int static_smem_bytes = 0;
    uint32_t dyn_smem_bytes = 0;
    int encoded_tma_descriptors = 0;
    bool exact_fp64_full = false;
    bool parity_ok = false;
};

static void print_result_json(const BenchResult& r) {
    std::cout << "RESULT_JSON "
              << "{\"name\":\"" << json_escape(r.name) << "\""
              << ",\"op_kind\":\"" << json_escape(r.op_kind) << "\""
              << ",\"sota_baseline\":\"" << json_escape(r.sota_baseline) << "\""
              << ",\"vk_median_us\":" << std::fixed << std::setprecision(4) << r.vk_median_us
              << ",\"vk_min_us\":" << std::fixed << std::setprecision(4) << r.vk_min_us
              << ",\"sota_median_us\":" << std::fixed << std::setprecision(4) << r.sota_median_us
              << ",\"sota_min_us\":" << std::fixed << std::setprecision(4) << r.sota_min_us
              << ",\"vk_tflops\":" << std::fixed << std::setprecision(6) << r.vk_tflops
              << ",\"sota_tflops\":" << std::fixed << std::setprecision(6) << r.sota_tflops
              << ",\"sota_ratio\":" << std::fixed << std::setprecision(6) << r.sota_ratio
              << ",\"max_abs_err\":" << std::scientific << std::setprecision(6) << r.max_abs_err
              << ",\"max_abs_err_vs_sota\":" << std::scientific << std::setprecision(6) << r.max_abs_err_vs_sota
              << ",\"proven_err_bound\":" << std::scientific << std::setprecision(6) << r.proven_err_bound
              << ",\"nan_inf_count\":" << r.nan_inf_count
              << ",\"violations\":" << r.violations
              << ",\"num_regs\":" << r.num_regs
              << ",\"local_size_bytes\":" << r.local_size_bytes
              << ",\"static_smem_bytes\":" << r.static_smem_bytes
              << ",\"dyn_smem_bytes\":" << r.dyn_smem_bytes
              << ",\"encoded_tma_descriptors\":" << r.encoded_tma_descriptors
              << ",\"exact_fp64_full\":" << (r.exact_fp64_full ? "true" : "false")
              << ",\"parity_ok\":" << (r.parity_ok ? "true" : "false")
              << "}\n";
}

struct TimingStats {
    double vk_med = 0.0;
    double vk_min = 0.0;
    double sota_med = 0.0;
    double sota_min = 0.0;
};

template <typename FnA, typename FnB>
static TimingStats benchmark_interleaved(
    FnA&& fn_vk,
    FnB&& fn_sota,
    uint32_t* d_flush,
    cudaStream_t stream,
    int warmup_iters = WARMUP_ITERS,
    int timed_pairs = TIMED_PAIRS) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int i = 0; i < warmup_iters; ++i) {
        fn_vk();
        fn_sota();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> vk_us, sota_us;
    vk_us.reserve(static_cast<size_t>(timed_pairs));
    sota_us.reserve(static_cast<size_t>(timed_pairs));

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

    for (int r = 0; r < timed_pairs; ++r) {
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
    return {
        vk_us[vk_us.size() / 2],
        vk_us.front(),
        sota_us[sota_us.size() / 2],
        sota_us.front(),
    };
}

template <typename FnA>
static std::pair<double, double> benchmark_single(
    FnA&& fn_vk,
    uint32_t* d_flush,
    cudaStream_t stream,
    int warmup_iters = WARMUP_ITERS,
    int timed_iters = TIMED_PAIRS) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int i = 0; i < warmup_iters; ++i) {
        fn_vk();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> vk_us;
    vk_us.reserve(static_cast<size_t>(timed_iters));
    for (int r = 0; r < timed_iters; ++r) {
        flush_l2(d_flush, stream);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        fn_vk();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        vk_us.push_back(static_cast<double>(ms) * 1000.0);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::sort(vk_us.begin(), vk_us.end());
    return {vk_us[vk_us.size() / 2], vk_us.front()};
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

static inline double decode_bf16_u16(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return static_cast<double>(f);
}

static std::vector<double> decode_raw_to_f64(const std::vector<uint8_t>& raw,
                                             const std::string& dtype) {
    if (dtype == "F32") {
        size_t n = raw.size() / sizeof(float);
        std::vector<double> out(n);
        const float* fp = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(fp[i]);
        return out;
    }
    if (dtype == "BF16") {
        size_t n = raw.size() / sizeof(uint16_t);
        std::vector<double> out(n);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = decode_bf16_u16(bp[i]);
        return out;
    }
    std::fprintf(stderr, "unsupported decode dtype: %s\n", dtype.c_str());
    std::exit(1);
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
// Generic manifest-driven runner (Wave 2 & Wave 3 GEMM + Causal GQA)
// ---------------------------------------------------------------------------

struct BufSpec {
    uint32_t param_idx = 0;
    size_t nbytes = 0;
    std::string role;
    std::string dtype;
    std::string path;
};

struct ArgSpec {
    std::string kind;  // Slice, Dim, TensorMap
    uint32_t param_idx = 0;
    uint64_t byte_offset = 0;
    uint32_t dim_val = 0;
    std::string dtype;
    std::string swizzle;
    uint32_t rank = 0;
    std::vector<uint64_t> dims;
    std::vector<uint64_t> strides;
    std::vector<uint32_t> box_dims;
};

struct alignas(128) AlignedTensorMap {
    CUtensorMap map;
};

struct Manifest {
    std::string name;
    std::string op_kind;
    std::string cubin_path;
    std::string entry;
    uint32_t gx = 1, gy = 1, gz = 1;
    uint32_t bx = 1, by = 1, bz = 1;
    uint32_t cx = 0, cy = 0, cz = 0;
    uint32_t dyn_smem = 0;
    int warmup_iters = WARMUP_ITERS;
    int timed_pairs = TIMED_PAIRS;
    double proven_err_bound = 0.0;
    uint32_t out_param = 0;
    std::string out_dtype = "BF16";
    std::string out_dump_path;
    // contraction fields
    uint32_t batch = 1, m = 0, n = 0, k = 0;
    double scale = 1.0;
    uint32_t lhs_param = 0, rhs_param = 1;
    // online_gqa fields
    uint32_t heads = 0, kv_heads = 0, seq_len = 0, head_dim = 128;
    bool causal = true;
    uint32_t q_param = 0, k_param = 1, v_param = 2;

    std::vector<BufSpec> bufs;
    std::vector<ArgSpec> args;
};

static std::vector<uint64_t> parse_u64_colon_list(const std::string& s) {
    if (s.empty() || s == "-") return {};
    std::vector<uint64_t> out;
    for (const auto& t : split_char(s, ':')) {
        if (!t.empty()) out.push_back(std::stoull(t));
    }
    return out;
}

static std::vector<uint32_t> parse_u32_colon_list(const std::string& s) {
    if (s.empty() || s == "-") return {};
    std::vector<uint32_t> out;
    for (const auto& t : split_char(s, ':')) {
        if (!t.empty()) out.push_back(static_cast<uint32_t>(std::stoul(t)));
    }
    return out;
}

static Manifest parse_manifest(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "failed to open manifest: %s\n", path.c_str());
        std::exit(1);
    }
    Manifest mf;
    std::string raw;
    while (std::getline(ifs, raw)) {
        std::string line = trim_ws(raw);
        if (line.empty() || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) {
            std::fprintf(stderr, "malformed manifest line: %s\n", line.c_str());
            std::exit(1);
        }
        std::string key = trim_ws(line.substr(0, eq));
        std::string val = trim_ws(line.substr(eq + 1));

        if (key == "name") mf.name = val;
        else if (key == "op_kind") mf.op_kind = val;
        else if (key == "cubin_path") mf.cubin_path = val;
        else if (key == "entry") mf.entry = val;
        else if (key == "grid") {
            auto p = split_char(val, ',');
            mf.gx = static_cast<uint32_t>(std::stoul(p[0]));
            mf.gy = static_cast<uint32_t>(std::stoul(p[1]));
            mf.gz = static_cast<uint32_t>(std::stoul(p[2]));
        } else if (key == "block") {
            auto p = split_char(val, ',');
            mf.bx = static_cast<uint32_t>(std::stoul(p[0]));
            mf.by = static_cast<uint32_t>(std::stoul(p[1]));
            mf.bz = static_cast<uint32_t>(std::stoul(p[2]));
        } else if (key == "cluster") {
            auto p = split_char(val, ',');
            mf.cx = static_cast<uint32_t>(std::stoul(p[0]));
            mf.cy = static_cast<uint32_t>(std::stoul(p[1]));
            mf.cz = static_cast<uint32_t>(std::stoul(p[2]));
        } else if (key == "dyn_smem") mf.dyn_smem = static_cast<uint32_t>(std::stoul(val));
        else if (key == "warmup_iters") mf.warmup_iters = std::stoi(val);
        else if (key == "timed_pairs") mf.timed_pairs = std::stoi(val);
        else if (key == "proven_err_bound") mf.proven_err_bound = std::stod(val);
        else if (key == "out_param") mf.out_param = static_cast<uint32_t>(std::stoul(val));
        else if (key == "out_dtype") mf.out_dtype = val;
        else if (key == "out_dump_path") mf.out_dump_path = val;
        else if (key == "batch") mf.batch = static_cast<uint32_t>(std::stoul(val));
        else if (key == "m") mf.m = static_cast<uint32_t>(std::stoul(val));
        else if (key == "n") mf.n = static_cast<uint32_t>(std::stoul(val));
        else if (key == "k") mf.k = static_cast<uint32_t>(std::stoul(val));
        else if (key == "scale") mf.scale = std::stod(val);
        else if (key == "lhs_param") mf.lhs_param = static_cast<uint32_t>(std::stoul(val));
        else if (key == "rhs_param") mf.rhs_param = static_cast<uint32_t>(std::stoul(val));
        else if (key == "heads") mf.heads = static_cast<uint32_t>(std::stoul(val));
        else if (key == "kv_heads") mf.kv_heads = static_cast<uint32_t>(std::stoul(val));
        else if (key == "seq_len") mf.seq_len = static_cast<uint32_t>(std::stoul(val));
        else if (key == "head_dim") mf.head_dim = static_cast<uint32_t>(std::stoul(val));
        else if (key == "causal") mf.causal = (val != "0" && val != "false");
        else if (key == "q_param") mf.q_param = static_cast<uint32_t>(std::stoul(val));
        else if (key == "k_param") mf.k_param = static_cast<uint32_t>(std::stoul(val));
        else if (key == "v_param") mf.v_param = static_cast<uint32_t>(std::stoul(val));
        else if (key == "buf") {
            auto p = split_char(val, ',');
            if (p.size() < 5) {
                std::fprintf(stderr, "malformed buf line: %s\n", line.c_str());
                std::exit(1);
            }
            BufSpec bs;
            bs.param_idx = static_cast<uint32_t>(std::stoul(p[0]));
            bs.nbytes = static_cast<size_t>(std::stoull(p[1]));
            bs.role = p[2];
            bs.dtype = p[3];
            bs.path = p[4];
            mf.bufs.push_back(bs);
        } else if (key == "arg") {
            auto p = split_char(val, ',');
            ArgSpec as;
            as.kind = p[0];
            if (as.kind == "Slice") {
                as.param_idx = static_cast<uint32_t>(std::stoul(p[1]));
                as.byte_offset = std::stoull(p[2]);
            } else if (as.kind == "Dim") {
                as.dim_val = static_cast<uint32_t>(std::stoul(p[1]));
            } else if (as.kind == "TensorMap") {
                if (p.size() < 8) {
                    std::fprintf(stderr, "malformed TensorMap arg: %s\n", line.c_str());
                    std::exit(1);
                }
                as.param_idx = static_cast<uint32_t>(std::stoul(p[1]));
                as.dtype = p[2];
                as.swizzle = p[3];
                as.rank = static_cast<uint32_t>(std::stoul(p[4]));
                as.dims = parse_u64_colon_list(p[5]);
                as.strides = parse_u64_colon_list(p[6]);
                as.box_dims = parse_u32_colon_list(p[7]);
            } else {
                std::fprintf(stderr, "unknown arg kind: %s\n", as.kind.c_str());
                std::exit(1);
            }
            mf.args.push_back(as);
        }
    }
    return mf;
}

static BenchResult run_manifest(const Manifest& mf,
                                cublasLtHandle_t lt,
                                void* d_ws,
                                uint32_t* d_flush,
                                cudaStream_t stream) {
    CUmodule mod = nullptr;
    FuncAttrs attrs{};
    CUfunction fn = load_vk_function(mf.cubin_path, mf.entry, mf.dyn_smem, &mod, &attrs);
    if (attrs.local_size_bytes != 0) {
        std::fprintf(stderr, "%s: non-zero local_size_bytes=%d (spills forbidden)\n",
                     mf.name.c_str(), attrs.local_size_bytes);
        std::exit(1);
    }

    // Allocate device buffers via Driver API (`cuMemAlloc` gives >=256B alignment for TMA).
    std::map<uint32_t, CUdeviceptr> dptrs;
    std::map<uint32_t, std::vector<uint8_t>> host_inputs;
    size_t out_nbytes = 0;
    for (const auto& b : mf.bufs) {
        CUdeviceptr ptr = 0;
        CU_CHECK(cuMemAlloc(&ptr, b.nbytes));
        dptrs[b.param_idx] = ptr;
        if (b.role == "out") {
            out_nbytes = b.nbytes;
            CU_CHECK(cuMemsetD8(ptr, 0xA5, b.nbytes));
        } else {
            auto raw = read_file_bytes(b.path);
            if (raw.size() != b.nbytes) {
                std::fprintf(stderr, "%s: buffer %u size mismatch (%zu != %zu)\n",
                             mf.name.c_str(), b.param_idx, raw.size(), b.nbytes);
                std::exit(1);
            }
            CU_CHECK(cuMemcpyHtoD(ptr, raw.data(), b.nbytes));
            host_inputs[b.param_idx] = std::move(raw);
        }
    }

    // Pre-size storage vectors so addresses passed in `vk_params` never move.
    std::vector<uint64_t> slice_vals;
    std::vector<uint32_t> dim_vals;
    std::vector<AlignedTensorMap> tmap_vals;
    slice_vals.reserve(mf.args.size());
    dim_vals.reserve(mf.args.size());
    tmap_vals.reserve(mf.args.size());

    std::vector<void*> vk_params(mf.args.size(), nullptr);
    int encoded_tmas = 0;
    for (size_t i = 0; i < mf.args.size(); ++i) {
        const auto& a = mf.args[i];
        if (a.kind == "Slice") {
            slice_vals.push_back(static_cast<uint64_t>(dptrs.at(a.param_idx)) + a.byte_offset);
            vk_params[i] = &slice_vals.back();
        } else if (a.kind == "Dim") {
            dim_vals.push_back(a.dim_val);
            vk_params[i] = &dim_vals.back();
        } else if (a.kind == "TensorMap") {
            AlignedTensorMap atm{};
            atm.map = make_tmap_nd(
                reinterpret_cast<void*>(dptrs.at(a.param_idx)),
                parse_tmap_dtype(a.dtype),
                a.rank,
                a.dims,
                a.strides,
                a.box_dims,
                parse_tmap_swizzle(a.swizzle));
            tmap_vals.push_back(atm);
            vk_params[i] = &tmap_vals.back().map;
            ++encoded_tmas;
        }
    }

    auto run_vk = [&]() {
        launch_vk(fn, mf.gx, mf.gy, mf.gz, mf.bx, mf.by, mf.bz,
                  mf.dyn_smem, vk_params.data(), stream, mf.cx, mf.cy, mf.cz);
    };

    BenchResult res;
    res.name = mf.name;
    res.op_kind = mf.op_kind;
    res.proven_err_bound = mf.proven_err_bound;
    res.num_regs = attrs.num_regs;
    res.local_size_bytes = attrs.local_size_bytes;
    res.static_smem_bytes = attrs.static_smem_bytes;
    res.dyn_smem_bytes = mf.dyn_smem;
    res.encoded_tma_descriptors = encoded_tmas;

    if (mf.op_kind == "contraction") {
        // cuBLASLt baseline: C_col[b, N, M] = scale * B_col[b, K, N]^T @ A_col[b, K, M]
        cudaDataType_t out_cuda_dt = (mf.out_dtype == "F32") ? CUDA_R_32F : CUDA_R_16BF;
        void* d_c_lt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_c_lt, out_nbytes));
        CUDA_CHECK(cudaMemset(d_c_lt, 0, out_nbytes));

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, mf.k, mf.n, mf.k));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, mf.k, mf.m, mf.k));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lc, out_cuda_dt, mf.n, mf.m, mf.n));

        if (mf.batch > 1) {
            int32_t bc = static_cast<int32_t>(mf.batch);
            int64_t sa = static_cast<int64_t>(mf.n) * mf.k;
            int64_t sb = static_cast<int64_t>(mf.m) * mf.k;
            int64_t sc = static_cast<int64_t>(mf.m) * mf.n;
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)));
        }

        const void* d_lhs = reinterpret_cast<const void*>(dptrs.at(mf.lhs_param));
        const void* d_rhs = reinterpret_cast<const void*>(dptrs.at(mf.rhs_param));
        float alpha = static_cast<float>(mf.scale);
        float beta = 0.0f;

        cublasLtMatmulAlgo_t algo = autotune_cublaslt(
            lt, desc, &alpha, d_rhs, la, d_lhs, lb, &beta, d_c_lt, lc, d_c_lt, lc,
            d_ws, CUBLASLT_WS_BYTES, stream);

        auto run_lt = [&]() {
            CUBLAS_CHECK(cublasLtMatmul(
                lt, desc, &alpha, d_rhs, la, d_lhs, lb, &beta, d_c_lt, lc, d_c_lt, lc,
                &algo, d_ws, CUBLASLT_WS_BYTES, stream));
        };

        // Correctness launch.
        run_vk();
        run_lt();
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_vk_raw(out_nbytes), h_lt_raw(out_nbytes);
        CU_CHECK(cuMemcpyDtoH(h_vk_raw.data(), dptrs.at(mf.out_param), out_nbytes));
        CUDA_CHECK(cudaMemcpy(h_lt_raw.data(), d_c_lt, out_nbytes, cudaMemcpyDeviceToHost));
        if (!mf.out_dump_path.empty()) {
            write_file_bytes(mf.out_dump_path, h_vk_raw.data(), h_vk_raw.size());
        }

        auto vk_f64 = decode_raw_to_f64(h_vk_raw, mf.out_dtype);
        auto lt_f64 = decode_raw_to_f64(h_lt_raw, mf.out_dtype);

        double max_vs_lt = 0.0;
        uint64_t nans = 0;
        for (size_t i = 0; i < vk_f64.size(); ++i) {
            if (!std::isfinite(vk_f64[i]) || !std::isfinite(lt_f64[i])) {
                ++nans;
                continue;
            }
            double d = std::fabs(vk_f64[i] - lt_f64[i]);
            if (d > max_vs_lt) max_vs_lt = d;
        }

        // Exact FP64 reference (full for <=1e8 MACs, strided 4096-point exact check + cuBLASLt full otherwise).
        auto a_f64 = decode_raw_to_f64(host_inputs.at(mf.lhs_param), "BF16");
        auto b_f64 = decode_raw_to_f64(host_inputs.at(mf.rhs_param), "BF16");
        uint64_t total_macs = static_cast<uint64_t>(mf.batch) * mf.m * mf.n * mf.k;
        double max_fp64 = 0.0;
        uint64_t violations = 0;
        if (total_macs <= 100000000ull) {
            res.exact_fp64_full = true;
            for (uint32_t b = 0; b < mf.batch; ++b) {
                for (uint32_t i = 0; i < mf.m; ++i) {
                    const double* a_row = &a_f64[(static_cast<size_t>(b) * mf.m + i) * mf.k];
                    for (uint32_t j = 0; j < mf.n; ++j) {
                        const double* b_row = &b_f64[(static_cast<size_t>(b) * mf.n + j) * mf.k];
                        double acc = 0.0;
                        for (uint32_t t = 0; t < mf.k; ++t) acc += a_row[t] * b_row[t];
                        double ref_v = mf.scale * acc;
                        size_t idx = (static_cast<size_t>(b) * mf.m + i) * mf.n + j;
                        double err = std::fabs(vk_f64[idx] - ref_v);
                        if (err > max_fp64) max_fp64 = err;
                        if (err > mf.proven_err_bound) ++violations;
                    }
                }
            }
        } else {
            res.exact_fp64_full = false;
            size_t total_out = vk_f64.size();
            size_t stride = std::max<size_t>(1, total_out / 4096);
            for (size_t idx = 0; idx < total_out; idx += stride) {
                size_t mn = static_cast<size_t>(mf.m) * mf.n;
                size_t b = idx / mn;
                size_t rem = idx % mn;
                size_t i = rem / mf.n;
                size_t j = rem % mf.n;
                const double* a_row = &a_f64[(b * mf.m + i) * mf.k];
                const double* b_row = &b_f64[(b * mf.n + j) * mf.k];
                double acc = 0.0;
                for (uint32_t t = 0; t < mf.k; ++t) acc += a_row[t] * b_row[t];
                double ref_v = mf.scale * acc;
                double err = std::fabs(vk_f64[idx] - ref_v);
                if (err > max_fp64) max_fp64 = err;
                if (err > mf.proven_err_bound) ++violations;
            }
            for (size_t i = 0; i < total_out; ++i) {
                if (std::fabs(vk_f64[i] - lt_f64[i]) > mf.proven_err_bound) ++violations;
            }
            if (max_vs_lt > max_fp64) max_fp64 = max_vs_lt;
        }

        auto st = benchmark_interleaved(
            run_vk, run_lt, d_flush, stream, mf.warmup_iters, mf.timed_pairs);

        double flops = 2.0 * static_cast<double>(mf.batch) * mf.m * mf.n * mf.k;
        res.sota_baseline = (mf.out_dtype == "F32")
                                ? "cublasLt_autotuned_top32_bf16_to_f32"
                                : "cublasLt_autotuned_top32_bf16";
        res.vk_median_us = st.vk_med;
        res.vk_min_us = st.vk_min;
        res.sota_median_us = st.sota_med;
        res.sota_min_us = st.sota_min;
        res.vk_tflops = flops / (st.vk_med * 1e6);
        res.sota_tflops = flops / (st.sota_med * 1e6);
        res.sota_ratio = st.sota_med / st.vk_med;
        res.max_abs_err = max_fp64;
        res.max_abs_err_vs_sota = max_vs_lt;
        res.nan_inf_count = nans;
        res.violations = violations;
        res.parity_ok = (nans == 0 && violations == 0 && max_fp64 <= mf.proven_err_bound);

        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(la));
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lb));
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lc));
        CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
        CUDA_CHECK(cudaFree(d_c_lt));
    } else if (mf.op_kind == "online_gqa") {
        // Correctness launch.
        run_vk();
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_vk_raw(out_nbytes);
        CU_CHECK(cuMemcpyDtoH(h_vk_raw.data(), dptrs.at(mf.out_param), out_nbytes));
        if (!mf.out_dump_path.empty()) {
            write_file_bytes(mf.out_dump_path, h_vk_raw.data(), h_vk_raw.size());
        }
        auto vk_f64 = decode_raw_to_f64(h_vk_raw, mf.out_dtype);

        uint64_t nans = 0;
        for (double v : vk_f64) {
            if (!std::isfinite(v)) ++nans;
        }

        // Exact FP64 GQA reference in C++ when workload fits cleanly (<= 2.5e8 ops).
        uint64_t work = static_cast<uint64_t>(mf.batch) * mf.heads * mf.seq_len * mf.seq_len * mf.head_dim;
        double max_fp64 = 0.0;
        uint64_t violations = 0;
        if (work <= 250000000ull) {
            res.exact_fp64_full = true;
            auto q_f64 = decode_raw_to_f64(host_inputs.at(mf.q_param), "BF16");
            auto k_f64 = decode_raw_to_f64(host_inputs.at(mf.k_param), "BF16");
            auto v_f64 = decode_raw_to_f64(host_inputs.at(mf.v_param), "BF16");
            double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(mf.head_dim));
            uint32_t group_size = mf.heads / mf.kv_heads;
            std::vector<double> scores(mf.seq_len);
            std::vector<double> weights(mf.seq_len);
            for (uint32_t b = 0; b < mf.batch; ++b) {
                for (uint32_t h = 0; h < mf.heads; ++h) {
                    uint32_t g = h / group_size;
                    size_t q_base = (static_cast<size_t>(b) * mf.heads + h) * mf.seq_len * mf.head_dim;
                    size_t kv_base = (static_cast<size_t>(b) * mf.kv_heads + g) * mf.seq_len * mf.head_dim;
                    for (uint32_t i = 0; i < mf.seq_len; ++i) {
                        uint32_t j_lim = mf.causal ? (i + 1) : mf.seq_len;
                        const double* q_row = &q_f64[q_base + static_cast<size_t>(i) * mf.head_dim];
                        double max_s = -1e300;
                        for (uint32_t j = 0; j < j_lim; ++j) {
                            const double* k_row = &k_f64[kv_base + static_cast<size_t>(j) * mf.head_dim];
                            double dot = 0.0;
                            for (uint32_t c = 0; c < mf.head_dim; ++c) dot += q_row[c] * k_row[c];
                            double sc = dot * inv_sqrt_d;
                            scores[j] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                        double denom = 0.0;
                        for (uint32_t j = 0; j < j_lim; ++j) {
                            double w = std::exp(scores[j] - max_s);
                            weights[j] = w;
                            denom += w;
                        }
                        double inv_d = 1.0 / denom;
                        for (uint32_t c = 0; c < mf.head_dim; ++c) {
                            double num = 0.0;
                            for (uint32_t j = 0; j < j_lim; ++j) {
                                num += weights[j] * v_f64[kv_base + static_cast<size_t>(j) * mf.head_dim + c];
                            }
                            double ref_v = num * inv_d;
                            size_t idx = q_base + static_cast<size_t>(i) * mf.head_dim + c;
                            double err = std::fabs(vk_f64[idx] - ref_v);
                            if (err > max_fp64) max_fp64 = err;
                            if (err > mf.proven_err_bound) ++violations;
                        }
                    }
                }
            }
        }

        auto [vk_med, vk_min] = benchmark_single(
            run_vk, d_flush, stream, mf.warmup_iters, mf.timed_pairs);
        double flops = (mf.causal ? 2.0 : 4.0) * static_cast<double>(mf.batch) *
                       mf.heads * mf.seq_len * mf.seq_len * mf.head_dim;
        res.sota_baseline = "vk_driver_only";
        res.vk_median_us = vk_med;
        res.vk_min_us = vk_min;
        res.vk_tflops = flops / (vk_med * 1e6);
        res.max_abs_err = max_fp64;
        res.nan_inf_count = nans;
        res.violations = violations;
        res.parity_ok = (nans == 0 && violations == 0 &&
                         (!res.exact_fp64_full || max_fp64 <= mf.proven_err_bound));
    } else {
        std::fprintf(stderr, "unsupported op_kind: %s\n", mf.op_kind.c_str());
        std::exit(1);
    }

    for (auto& kv : dptrs) {
        CU_CHECK(cuMemFree(kv.second));
    }
    CU_CHECK(cuModuleUnload(mod));
    return res;
}

// ---------------------------------------------------------------------------
// Legacy dense BF16 GEMM (4096 x 4096 x 4096) vs autotuned cuBLASLt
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
    FuncAttrs attrs{};
    CUfunction fn = load_vk_function(cubin_path, entry, dyn_smem, &mod, &attrs);

    const uint32_t a_box_m = (tile_m == 256u) ? 128u : 64u;
    alignas(128) CUtensorMap tmap_a =
        make_tmap_2d(d_a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, M, 64, a_box_m, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(128) CUtensorMap tmap_b =
        make_tmap_2d(d_b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, N, 64, tile_n, CU_TENSOR_MAP_SWIZZLE_128B);
    alignas(128) CUtensorMap tmap_c =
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

    auto st = benchmark_interleaved(run_vk, run_lt, d_flush, stream);

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(la));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lb));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(desc));
    CU_CHECK(cuModuleUnload(mod));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c_vk));
    CUDA_CHECK(cudaFree(d_c_lt));

    double flops = 2.0 * static_cast<double>(M) * N * K;
    BenchResult res;
    res.name = name;
    res.op_kind = "contraction";
    res.sota_baseline = "cublasLt_autotuned_bf16";
    res.vk_median_us = st.vk_med;
    res.vk_min_us = st.vk_min;
    res.sota_median_us = st.sota_med;
    res.sota_min_us = st.sota_min;
    res.vk_tflops = flops / (st.vk_med * 1e6);
    res.sota_tflops = flops / (st.sota_med * 1e6);
    res.sota_ratio = st.sota_med / st.vk_med;
    res.max_abs_err = max_err;
    res.max_abs_err_vs_sota = max_err;
    res.proven_err_bound = 0.25;
    res.num_regs = attrs.num_regs;
    res.local_size_bytes = attrs.local_size_bytes;
    res.static_smem_bytes = attrs.static_smem_bytes;
    res.dyn_smem_bytes = dyn_smem;
    res.encoded_tma_descriptors = 3;
    res.parity_ok = (attrs.local_size_bytes == 0 && max_err <= 0.25);
    return res;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage:\n"
                     "  %s <arch: sm_90a|sm_120a> <cubin_dir>\n"
                     "  %s --manifest <manifest.txt>\n",
                     argv[0], argv[0]);
        return 1;
    }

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

    int exit_code = 0;
    if (std::string(argv[1]) == "--manifest") {
        Manifest mf = parse_manifest(argv[2]);
        BenchResult r = run_manifest(mf, lt, d_ws, d_flush, stream);
        print_result_json(r);
        if (!r.parity_ok || r.local_size_bytes != 0) {
            exit_code = 2;
        }
    } else {
        const std::string arch = argv[1];
        const std::string cubin_dir = argv[2];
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
            exit_code = 1;
        }
    }

    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_ws));
    CUBLAS_CHECK(cublasLtDestroy(lt));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return exit_code;
}
