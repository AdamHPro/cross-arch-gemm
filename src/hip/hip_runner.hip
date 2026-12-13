#include "hip_kernels.hpp"
#include "validator.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

#define CHECK_HIP(call)                                                         \
    do {                                                                        \
        hipError_t err = (call);                                                \
        if (err != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP error %s at %s:%d\n",                     \
                         hipGetErrorString(err), __FILE__, __LINE__);           \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

#define CHECK_ROCBLAS(call)                                                     \
    do {                                                                        \
        rocblas_status st = (call);                                             \
        if (st != rocblas_status_success) {                                     \
            std::fprintf(stderr, "rocBLAS error %d at %s:%d\n",                 \
                         static_cast<int>(st), __FILE__, __LINE__);             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// Kernel launchers defined in k0..k7 .hip files
void launch_hip_k0_1d(const float* dA, const float* dB, float* dC, int n, int block_x);
void launch_hip_k0_vertical(const float* dA, const float* dB, float* dC, int n, int block_x);
void launch_hip_k1_2d(const float* dA, const float* dB, float* dC, int n, int bx, int by);
void launch_hip_k2_lds_16(const float* dA, const float* dB, float* dC, int n);
void launch_hip_k2_lds_32(const float* dA, const float* dB, float* dC, int n);
void launch_hip_k3_reg1d(const float* dA, const float* dB, float* dC, int n);
void launch_hip_k4_reg2d(const float* dA, const float* dB, float* dC, int n);
void launch_hip_k5_vec_pad(const float* dA, const float* dB, float* dC, int n);
void launch_hip_k6_double_buf(const float* dA, const float* dB, float* dC, int n);
void launch_hip_k7_mfma_fp16(const __half* dA, const __half* dB, float* dC, int n);

namespace {

// Row-major C = A * B via column-major rocBLAS without any explicit transpose:
// C^T = B^T * A^T, and row-major storage IS the transposed column-major matrix.
void launch_rocblas_fp32(rocblas_handle handle,
                         const float* dA, const float* dB, float* dC, int n) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CHECK_ROCBLAS(rocblas_sgemm(handle,
                                rocblas_operation_none, rocblas_operation_none,
                                n, n, n,
                                &alpha,
                                dB, n,
                                dA, n,
                                &beta,
                                dC, n));
}

void launch_rocblas_fp16(rocblas_handle handle,
                         const __half* dA, const __half* dB, float* dC, int n) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CHECK_ROCBLAS(rocblas_gemm_ex(handle,
                                  rocblas_operation_none, rocblas_operation_none,
                                  n, n, n,
                                  &alpha,
                                  dB, rocblas_datatype_f16_r, n,
                                  dA, rocblas_datatype_f16_r, n,
                                  &beta,
                                  dC, rocblas_datatype_f32_r, n,
                                  dC, rocblas_datatype_f32_r, n,
                                  rocblas_datatype_f32_r,
                                  rocblas_gemm_algo_standard,
                                  0, 0));
}

std::string get_hip_device_name() {
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::string name(prop.name);
    for (char& ch : name) {
        if (ch == ' ' || ch == ',') ch = '_';
    }
    return name;
}

} // namespace

std::vector<BenchResult> run_hip_suite(const BenchConfig& cfg) {
    int n = cfg.size;
    size_t elems = static_cast<size_t>(n) * n;
    size_t bytes_f32 = elems * sizeof(float);
    size_t bytes_f16 = elems * sizeof(__half);

    std::string device = get_hip_device_name();
    std::cout << "=== HIP GPU Benchmark (" << device << ", N=" << n
              << ", mode=" << (cfg.metz_mode ? "metz-e2e" : "steady-state") << ") ===\n";

    // Host matrices (register as pinned memory, matching Metz gpuInit)
    std::vector<float> hA, hB;
    if (cfg.uniform_init) {
        init_matrices_uniform(hA, hB, n);
    } else {
        init_matrices_metz(hA, hB, n);
    }
    std::vector<float> hC(elems, 0.0f);
    std::vector<float> hC_ref(elems, 0.0f);

    // Bounded uniform copy for FP16 Matrix Core kernels (Metz values overflow FP16 > 65504)
    std::vector<float> hA_u, hB_u;
    init_matrices_uniform(hA_u, hB_u, n);
    std::vector<__half> hA_f16(elems), hB_f16(elems);
    for (size_t i = 0; i < elems; ++i) {
        hA_f16[i] = __float2half(hA_u[i]);
        hB_f16[i] = __float2half(hB_u[i]);
    }
    std::vector<float> hC_ref_f16(elems, 0.0f);

    CHECK_HIP(hipHostRegister(hA.data(), bytes_f32, hipHostRegisterPortable));
    CHECK_HIP(hipHostRegister(hB.data(), bytes_f32, hipHostRegisterPortable));
    CHECK_HIP(hipHostRegister(hC.data(), bytes_f32, hipHostRegisterPortable));

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    __half *dA16 = nullptr, *dB16 = nullptr;
    CHECK_HIP(hipMalloc(&dA, bytes_f32));
    CHECK_HIP(hipMalloc(&dB, bytes_f32));
    CHECK_HIP(hipMalloc(&dC, bytes_f32));
    CHECK_HIP(hipMalloc(&dA16, bytes_f16));
    CHECK_HIP(hipMalloc(&dB16, bytes_f16));

    CHECK_HIP(hipMemcpy(dA, hA.data(), bytes_f32, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dB, hB.data(), bytes_f32, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dA16, hA_f16.data(), bytes_f16, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dB16, hB_f16.data(), bytes_f16, hipMemcpyHostToDevice));

    rocblas_handle handle;
    CHECK_ROCBLAS(rocblas_create_handle(&handle));

    // Compute rocBLAS reference outputs for fast, exact validation
    if (cfg.check) {
        launch_rocblas_fp32(handle, dA, dB, dC, n);
        CHECK_HIP(hipMemcpy(hC_ref.data(), dC, bytes_f32, hipMemcpyDeviceToHost));

        launch_rocblas_fp16(handle, dA16, dB16, dC, n);
        CHECK_HIP(hipMemcpy(hC_ref_f16.data(), dC, bytes_f32, hipMemcpyDeviceToHost));
    }

    hipEvent_t ev_start, ev_stop;
    CHECK_HIP(hipEventCreate(&ev_start));
    CHECK_HIP(hipEventCreate(&ev_stop));

    struct KernelEntry {
        std::string name;
        std::string precision;
        std::function<void()> run;
    };

    std::vector<KernelEntry> catalog = {
        {"hip_k0_1d_64",        "fp32", [&]() { launch_hip_k0_1d(dA, dB, dC, n, 64); }},
        {"hip_k0_1d_256",       "fp32", [&]() { launch_hip_k0_1d(dA, dB, dC, n, 256); }},
        {"hip_k0_1d_1024",      "fp32", [&]() { launch_hip_k0_1d(dA, dB, dC, n, 1024); }},
        {"hip_k0_vertical_256", "fp32", [&]() { launch_hip_k0_vertical(dA, dB, dC, n, 256); }},
        {"hip_k1_2d_16x16",     "fp32", [&]() { launch_hip_k1_2d(dA, dB, dC, n, 16, 16); }},
        {"hip_k1_2d_32x16",     "fp32", [&]() { launch_hip_k1_2d(dA, dB, dC, n, 32, 16); }},
        {"hip_k1_2d_64x8",      "fp32", [&]() { launch_hip_k1_2d(dA, dB, dC, n, 64, 8); }},
        {"hip_k2_lds_16x16",    "fp32", [&]() { launch_hip_k2_lds_16(dA, dB, dC, n); }},
        {"hip_k2_lds_32x32",    "fp32", [&]() { launch_hip_k2_lds_32(dA, dB, dC, n); }},
        {"hip_k3_reg1d",        "fp32", [&]() { launch_hip_k3_reg1d(dA, dB, dC, n); }},
        {"hip_k4_reg2d",        "fp32", [&]() { launch_hip_k4_reg2d(dA, dB, dC, n); }},
        {"hip_k5_vec_pad",      "fp32", [&]() { launch_hip_k5_vec_pad(dA, dB, dC, n); }},
        {"hip_k6_double_buf",   "fp32", [&]() { launch_hip_k6_double_buf(dA, dB, dC, n); }},
        {"hip_rocblas_fp32",    "fp32", [&]() { launch_rocblas_fp32(handle, dA, dB, dC, n); }},
        {"hip_k7_mfma_fp16",    "fp16", [&]() { launch_hip_k7_mfma_fp16(dA16, dB16, dC, n); }},
        {"hip_rocblas_fp16",    "fp16", [&]() { launch_rocblas_fp16(handle, dA16, dB16, dC, n); }},
    };

    std::vector<BenchResult> results;
    for (const auto& entry : catalog) {
        if (cfg.kernel != "all" && cfg.kernel != entry.name) continue;

        CHECK_HIP(hipMemset(dC, 0, bytes_f32));

        // Warmup run (eliminates first-launch JIT / driver overhead)
        entry.run();
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipDeviceSynchronize());

        // Validate output once
        double max_rel = -1.0;
        bool ok = true;
        if (cfg.check) {
            CHECK_HIP(hipMemcpy(hC.data(), dC, bytes_f32, hipMemcpyDeviceToHost));
            if (entry.precision == "fp16") {
                ok = check_relative_error(hC, hC_ref_f16, 1e-2, max_rel);
            } else {
                ok = check_relative_error(hC, hC_ref, 1e-4, max_rel);
            }
        }

        // Timed runs (best of cfg.runs)
        double best_kernel_s = 1e30;
        double best_total_s = 1e30;
        double best_transfer_s = 0.0;

        for (int r = 0; r < cfg.runs; ++r) {
            if (cfg.metz_mode && entry.precision == "fp32") {
                double t0 = now_seconds();
                CHECK_HIP(hipMemcpy(dA, hA.data(), bytes_f32, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(dB, hB.data(), bytes_f32, hipMemcpyHostToDevice));
                double t1 = now_seconds();

                CHECK_HIP(hipEventRecord(ev_start));
                entry.run();
                CHECK_HIP(hipEventRecord(ev_stop));
                CHECK_HIP(hipEventSynchronize(ev_stop));

                double t2 = now_seconds();
                CHECK_HIP(hipMemcpy(hC.data(), dC, bytes_f32, hipMemcpyDeviceToHost));
                double t3 = now_seconds();

                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, ev_start, ev_stop));
                double dk = ms * 1e-3;
                double dt = (t1 - t0) + (t3 - t2);
                double dkt = dk + dt;

                if (dk < best_kernel_s) {
                    best_kernel_s = dk;
                    best_transfer_s = dt;
                    best_total_s = dkt;
                }
            } else {
                CHECK_HIP(hipEventRecord(ev_start));
                entry.run();
                CHECK_HIP(hipEventRecord(ev_stop));
                CHECK_HIP(hipEventSynchronize(ev_stop));

                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, ev_start, ev_stop));
                double dk = ms * 1e-3;
                if (dk < best_kernel_s) {
                    best_kernel_s = dk;
                    best_total_s = dk;
                }
            }
        }

        BenchResult res;
        res.device = device;
        res.kernel = entry.name;
        res.precision = entry.precision;
        res.size = n;
        res.time_kernel_s = best_kernel_s;
        res.gflops_kernel = compute_gflops(n, best_kernel_s);
        res.time_total_s = best_total_s;
        res.gflops_total = compute_gflops(n, best_total_s);
        res.transfer_bw_gbs = (best_transfer_s > 0.0)
                                  ? (3.0 * static_cast<double>(bytes_f32) / (best_transfer_s * 1e9))
                                  : 0.0;
        res.max_rel_err = max_rel;
        res.passed = ok;

        print_result(res);
        append_csv(cfg.csv_path, res);
        results.push_back(res);
    }

    CHECK_HIP(hipEventDestroy(ev_start));
    CHECK_HIP(hipEventDestroy(ev_stop));
    CHECK_ROCBLAS(rocblas_destroy_handle(handle));
    CHECK_HIP(hipFree(dA));
    CHECK_HIP(hipFree(dB));
    CHECK_HIP(hipFree(dC));
    CHECK_HIP(hipFree(dA16));
    CHECK_HIP(hipFree(dB16));
    CHECK_HIP(hipHostUnregister(hA.data()));
    CHECK_HIP(hipHostUnregister(hB.data()));
    CHECK_HIP(hipHostUnregister(hC.data()));

    return results;
}
