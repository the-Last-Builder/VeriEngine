// Generic CUDA Driver API (`cuLaunchKernelEx`) validation & interleaved timing runner.
//
// Zero kernel-specific logic, zero JSON parsing, zero input synthesis: reads a flat
// `tasks.txt` manifest + raw `.bin` buffer files prepared by `sm120_flagship_bench.py`,
// runs both `verikernel` and `nvcc` cubins through the identical Driver-API launch path,
// writes 100% of every Out/InOut buffer back to `.bin`, and prints alternating A-B/B-A
// median kernel latencies.

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "failed to open input file: %s\n", path.c_str());
        std::exit(1);
    }
    std::streamsize sz = ifs.tellg();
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

static void write_bin(const std::string& path, const std::vector<uint8_t>& buf) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "failed to open output file: %s\n", path.c_str());
        std::exit(1);
    }
    if (!buf.empty()) {
        ofs.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
    }
    ofs.flush();
    if (!ofs.good()) {
        std::fprintf(stderr, "failed to write output file: %s\n", path.c_str());
        std::exit(1);
    }
}

static CUfunction load_cubin_fn(const std::string& path, const std::string& entry,
                                CUmodule* out_mod) {
    auto bytes = read_bin(path);
    CU_CHECK(cuModuleLoadData(out_mod, bytes.data()));
    CUfunction fn = nullptr;
    CU_CHECK(cuModuleGetFunction(&fn, *out_mod, entry.c_str()));
    return fn;
}

static void launch_ex(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                      uint32_t by, uint32_t bz, uint32_t cluster_ctas, bool pdl,
                      uint32_t dyn_smem, void** params, CUstream stream) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = gz;
    cfg.blockDimX = bx;
    cfg.blockDimY = by;
    cfg.blockDimZ = bz;
    cfg.sharedMemBytes = dyn_smem;
    cfg.hStream = stream;

    CUlaunchAttribute attrs[2]{};
    unsigned int num_attrs = 0;
    if (cluster_ctas > 1u) {
        int req_w = 0;
        CU_CHECK(cuFuncGetAttribute(&req_w, CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, fn));
        if (req_w == 0) {
            attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            attrs[num_attrs].value.clusterDim.x = cluster_ctas;
            attrs[num_attrs].value.clusterDim.y = 1u;
            attrs[num_attrs].value.clusterDim.z = 1u;
            ++num_attrs;
        } else if (req_w != static_cast<int>(cluster_ctas)) {
            std::fprintf(stderr, "compile-time cluster width %d != requested %u\n", req_w,
                         cluster_ctas);
            std::exit(1);
        }
    }
    if (pdl) {
        attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attrs[num_attrs].value.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    cfg.attrs = num_attrs > 0 ? attrs : nullptr;
    cfg.numAttrs = num_attrs;
    CU_CHECK(cuLaunchKernelEx(&cfg, fn, params, nullptr));
}

struct ParamSpec {
    bool is_buf = false;
    std::string in_path;
    std::string out_vk_path;
    std::string out_nvcc_path;
    uint32_t u32_val = 0;
};

struct TaskSpec {
    std::string name;
    std::string entry;
    std::string vk_cubin;
    std::string nvcc_cubin;
    uint32_t gx = 1, gy = 1, gz = 1;
    uint32_t bx = 1, by = 1, bz = 1;
    uint32_t cluster_ctas = 1;
    bool pdl = false;
    uint32_t dyn_smem = 0;
    std::vector<ParamSpec> val_params;

    uint32_t bgx = 1, bgy = 1, bgz = 1;
    uint32_t warmup_rounds = 10;
    uint32_t timed_rounds = 40;
    uint32_t batch = 8;
    std::vector<ParamSpec> bench_params;
};

static std::vector<TaskSpec> parse_tasks(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "failed to open tasks manifest: %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<TaskSpec> tasks;
    std::string tok;
    while (ifs >> tok) {
        if (tok != "TASK") {
            std::fprintf(stderr, "unexpected manifest token: %s\n", tok.c_str());
            std::exit(1);
        }
        TaskSpec t;
        uint32_t pdl_flag = 0;
        size_t n_val = 0;
        ifs >> t.name >> t.entry >> t.vk_cubin >> t.nvcc_cubin >> t.gx >> t.gy >> t.gz >> t.bx >>
            t.by >> t.bz >> t.cluster_ctas >> pdl_flag >> t.dyn_smem >> n_val;
        t.pdl = (pdl_flag != 0);
        t.val_params.resize(n_val);
        for (size_t i = 0; i < n_val; ++i) {
            std::string kind;
            ifs >> kind;
            if (kind == "BUF") {
                t.val_params[i].is_buf = true;
                ifs >> t.val_params[i].in_path >> t.val_params[i].out_vk_path >>
                    t.val_params[i].out_nvcc_path;
            } else if (kind == "U32") {
                t.val_params[i].is_buf = false;
                ifs >> t.val_params[i].u32_val;
            } else {
                std::fprintf(stderr, "unknown val param kind: %s\n", kind.c_str());
                std::exit(1);
            }
        }
        std::string bench_hdr;
        size_t n_bench = 0;
        ifs >> bench_hdr >> t.bgx >> t.bgy >> t.bgz >> t.warmup_rounds >> t.timed_rounds >>
            t.batch >> n_bench;
        if (bench_hdr != "BENCH") {
            std::fprintf(stderr, "expected BENCH, got: %s\n", bench_hdr.c_str());
            std::exit(1);
        }
        t.bench_params.resize(n_bench);
        for (size_t i = 0; i < n_bench; ++i) {
            std::string kind;
            ifs >> kind;
            if (kind == "BUF") {
                t.bench_params[i].is_buf = true;
                ifs >> t.bench_params[i].in_path;
            } else if (kind == "U32") {
                t.bench_params[i].is_buf = false;
                ifs >> t.bench_params[i].u32_val;
            } else {
                std::fprintf(stderr, "unknown bench param kind: %s\n", kind.c_str());
                std::exit(1);
            }
        }
        std::string end_tok;
        ifs >> end_tok;
        if (end_tok != "END_TASK") {
            std::fprintf(stderr, "expected END_TASK, got: %s\n", end_tok.c_str());
            std::exit(1);
        }
        tasks.push_back(std::move(t));
    }
    return tasks;
}

static double time_batch_us(CUfunction fn, const TaskSpec& t, void** params, CUstream stream,
                            CUevent ev_start, CUevent ev_stop) {
    CU_CHECK(cuEventRecord(ev_start, stream));
    for (uint32_t b = 0; b < t.batch; ++b) {
        launch_ex(fn, t.bgx, t.bgy, t.bgz, t.bx, t.by, t.bz, t.cluster_ctas, t.pdl, t.dyn_smem,
                  params, stream);
    }
    CU_CHECK(cuEventRecord(ev_stop, stream));
    CU_CHECK(cuEventSynchronize(ev_stop));
    float ms = 0.0f;
    CU_CHECK(cuEventElapsedTime(&ms, ev_start, ev_stop));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(t.batch);
}

static void run_task(const TaskSpec& t, CUstream stream, CUevent ev_start, CUevent ev_stop) {
    CUmodule vk_mod = nullptr;
    CUmodule nv_mod = nullptr;
    CUfunction vk_fn = load_cubin_fn(t.vk_cubin, t.entry, &vk_mod);
    CUfunction nv_fn = load_cubin_fn(t.nvcc_cubin, t.entry, &nv_mod);

    // 1. Validation pass (separate clean device copies for verikernel vs nvcc).
    const size_t nv = t.val_params.size();
    std::vector<CUdeviceptr> d_vk(nv, 0), d_nv(nv, 0);
    std::vector<uint32_t> s_val(nv, 0);
    std::vector<size_t> b_sizes(nv, 0);
    std::vector<void*> p_vk(nv, nullptr), p_nv(nv, nullptr);

    for (size_t i = 0; i < nv; ++i) {
        const auto& ps = t.val_params[i];
        if (ps.is_buf) {
            auto host = read_bin(ps.in_path);
            b_sizes[i] = host.size();
            size_t alloc_sz = host.empty() ? 16 : host.size();
            CU_CHECK(cuMemAlloc(&d_vk[i], alloc_sz));
            CU_CHECK(cuMemAlloc(&d_nv[i], alloc_sz));
            if (!host.empty()) {
                CU_CHECK(cuMemcpyHtoD(d_vk[i], host.data(), host.size()));
                CU_CHECK(cuMemcpyHtoD(d_nv[i], host.data(), host.size()));
            }
            p_vk[i] = &d_vk[i];
            p_nv[i] = &d_nv[i];
        } else {
            s_val[i] = ps.u32_val;
            p_vk[i] = &s_val[i];
            p_nv[i] = &s_val[i];
        }
    }

    launch_ex(vk_fn, t.gx, t.gy, t.gz, t.bx, t.by, t.bz, t.cluster_ctas, t.pdl, t.dyn_smem,
              p_vk.data(), stream);
    CU_CHECK(cuStreamSynchronize(stream));
    launch_ex(nv_fn, t.gx, t.gy, t.gz, t.bx, t.by, t.bz, t.cluster_ctas, t.pdl, t.dyn_smem,
              p_nv.data(), stream);
    CU_CHECK(cuStreamSynchronize(stream));

    for (size_t i = 0; i < nv; ++i) {
        const auto& ps = t.val_params[i];
        if (!ps.is_buf) continue;
        if (ps.out_vk_path != "NONE") {
            std::vector<uint8_t> out(b_sizes[i]);
            if (!out.empty()) {
                CU_CHECK(cuMemcpyDtoH(out.data(), d_vk[i], out.size()));
            }
            write_bin(ps.out_vk_path, out);
        }
        if (ps.out_nvcc_path != "NONE") {
            std::vector<uint8_t> out(b_sizes[i]);
            if (!out.empty()) {
                CU_CHECK(cuMemcpyDtoH(out.data(), d_nv[i], out.size()));
            }
            write_bin(ps.out_nvcc_path, out);
        }
        CU_CHECK(cuMemFree(d_vk[i]));
        CU_CHECK(cuMemFree(d_nv[i]));
    }

    // 2. Alternating A-B / B-A interleaved timing pass.
    const size_t nb = t.bench_params.size();
    std::vector<CUdeviceptr> d_b_vk(nb, 0), d_b_nv(nb, 0);
    std::vector<uint32_t> s_bench(nb, 0);
    std::vector<void*> pb_vk(nb, nullptr), pb_nv(nb, nullptr);
    for (size_t i = 0; i < nb; ++i) {
        const auto& ps = t.bench_params[i];
        if (ps.is_buf) {
            auto host = read_bin(ps.in_path);
            size_t alloc_sz = host.empty() ? 16 : host.size();
            CU_CHECK(cuMemAlloc(&d_b_vk[i], alloc_sz));
            CU_CHECK(cuMemAlloc(&d_b_nv[i], alloc_sz));
            if (!host.empty()) {
                CU_CHECK(cuMemcpyHtoD(d_b_vk[i], host.data(), host.size()));
                CU_CHECK(cuMemcpyHtoD(d_b_nv[i], host.data(), host.size()));
            }
            pb_vk[i] = &d_b_vk[i];
            pb_nv[i] = &d_b_nv[i];
        } else {
            s_bench[i] = ps.u32_val;
            pb_vk[i] = &s_bench[i];
            pb_nv[i] = &s_bench[i];
        }
    }

    for (uint32_t w = 0; w < t.warmup_rounds; ++w) {
        (void)time_batch_us(vk_fn, t, pb_vk.data(), stream, ev_start, ev_stop);
        (void)time_batch_us(nv_fn, t, pb_nv.data(), stream, ev_start, ev_stop);
    }

    std::vector<double> vk_samples, nv_samples;
    vk_samples.reserve(t.timed_rounds);
    nv_samples.reserve(t.timed_rounds);
    for (uint32_t r = 0; r < t.timed_rounds; ++r) {
        if ((r & 1u) == 0u) {
            vk_samples.push_back(time_batch_us(vk_fn, t, pb_vk.data(), stream, ev_start, ev_stop));
            nv_samples.push_back(time_batch_us(nv_fn, t, pb_nv.data(), stream, ev_start, ev_stop));
        } else {
            nv_samples.push_back(time_batch_us(nv_fn, t, pb_nv.data(), stream, ev_start, ev_stop));
            vk_samples.push_back(time_batch_us(vk_fn, t, pb_vk.data(), stream, ev_start, ev_stop));
        }
    }

    std::sort(vk_samples.begin(), vk_samples.end());
    std::sort(nv_samples.begin(), nv_samples.end());
    double vk_med = vk_samples[vk_samples.size() / 2];
    double nv_med = nv_samples[nv_samples.size() / 2];

    for (size_t i = 0; i < nb; ++i) {
        if (t.bench_params[i].is_buf) {
            CU_CHECK(cuMemFree(d_b_vk[i]));
            CU_CHECK(cuMemFree(d_b_nv[i]));
        }
    }
    CU_CHECK(cuModuleUnload(vk_mod));
    CU_CHECK(cuModuleUnload(nv_mod));

    std::cout << "KERNEL " << t.name << " " << std::setprecision(9) << vk_med << " " << nv_med
              << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <tasks.txt>\n", argv[0]);
        return 1;
    }
    auto tasks = parse_tasks(argv[1]);

    CU_CHECK(cuInit(0));
    CUdevice dev = 0;
    CU_CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx = nullptr;
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    char dev_name[256] = {};
    int cc_maj = 0, cc_min = 0, drv_ver = 0;
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU_CHECK(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CU_CHECK(cuDriverGetVersion(&drv_ver));

    std::cout << "GPU_NAME=" << dev_name << "\n";
    std::cout << "COMPUTE_CAPABILITY=" << cc_maj << "." << cc_min << "\n";
    std::cout << "DRIVER_VERSION=" << drv_ver << "\n";

    CUstream stream = nullptr;
    CUevent ev_start = nullptr;
    CUevent ev_stop = nullptr;
    CU_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CU_CHECK(cuEventCreate(&ev_start, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev_stop, CU_EVENT_DEFAULT));

    for (const auto& t : tasks) {
        run_task(t, stream, ev_start, ev_stop);
    }

    CU_CHECK(cuEventDestroy(ev_start));
    CU_CHECK(cuEventDestroy(ev_stop));
    CU_CHECK(cuStreamDestroy(stream));
    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
