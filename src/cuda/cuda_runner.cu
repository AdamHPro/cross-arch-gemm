#include "cuda_kernels.hpp"
#include "validator.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <functional>

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err), __FILE__, __LINE__);          \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

#define CHECK_CUBLAS(call)                                                      \
    do {                                                                        \
        cublasStatus_t st = (call);                                             \
        if (st != CUBLAS_STATUS_SUCCESS) {                                      \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",                  \
                         static_cast<int>(st), __FILE__, __LINE__);             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// Kernel launchers defined in cuda_kernels.cu
void launch_cuda_k0_1d(const float* dA, const float* dB, float* dC, int n, int bx);
void launch_cuda_k0_vertical(const float* dA, const float* dB, float* dC, int n, int bx);
void launch_cuda_k1_2d(const float* dA, const float* dB, float* dC, int n, int bx, int by);
void launch_cuda_k3_shared_16(const float* dA, const float* dB, float* dC, int n);
void launch_cuda_k3_shared_32(const float* dA, const float* dB, float* dC, int n);

namespace {

// Row-major C = A * B via column-major cuBLAS without transposing:
// C^T = B^T * A^T, and row-major storage is already the transposed column-major view.
void launch_cublas_fp32(cublasHandle_t handle,
                        const float* dA, const float* dB, float* dC, int n) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             n, n, n,
                             &alpha,
                             dB, n,
                             dA, n,
                             &beta,
                             dC, n));
}

// Mixed-precision FP16 inputs -> FP32 accumulation on NVIDIA Tensor Cores.
void launch_cublas_fp16_tc(cublasHandle_t handle,
                           const __half* dA, const __half* dB, float* dC, int n) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(handle,
                              CUBLAS_OP_N, CUBLAS_OP_N,
                              n, n, n,
                              &alpha,
                              dB, CUDA_R_16F, n,
                              dA, CUDA_R_16F, n,
                              &beta,
                              dC, CUDA_R_32F, n,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

std::string get_cuda_device_name() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::string name(prop.name);
    for (char& ch : name) {
        if (ch == ' ' || ch == ',') ch = '_';
    }
    return name;
}

} // namespace

std::vector<BenchResult> run_cuda_suite(const BenchConfig& cfg) {
    int n = cfg.size;
    size_t elems = static_cast<size_t>(n) * n;
    size_t bytes_f32 = elems * sizeof(float);
    size_t bytes_f16 = elems * sizeof(__half);

    std::string device = get_cuda_device_name();
    std::cout << "=== CUDA GPU Benchmark (" << device << ", N=" << n
              << ", mode=" << (cfg.e2e_mode ? "end-to-end" : "steady-state") << ") ===\n";

    // Deterministic FP32 matrices (pinned host memory for fast PCIe transfers)
    std::vector<float> hA, hB;
    if (cfg.uniform_init) {
        init_matrices_uniform(hA, hB, n);
    } else {
        init_matrices_deterministic(hA, hB, n);
    }
    std::vector<float> hC(elems, 0.0f);
    std::vector<float> hC_ref(elems, 0.0f);

    // Bounded uniform [-1, 1] matrices for FP16 Tensor Cores (avoids FP16 > 65504 overflow)
    std::vector<float> hA_u, hB_u;
    init_matrices_uniform(hA_u, hB_u, n);
    std::vector<__half> hA_f16(elems), hB_f16(elems);
    for (size_t i = 0; i < elems; ++i) {
        hA_f16[i] = __float2half(hA_u[i]);
        hB_f16[i] = __float2half(hB_u[i]);
    }
    std::vector<float> hC_ref_u(elems, 0.0f);

    CHECK_CUDA(cudaHostRegister(hA.data(), bytes_f32, cudaHostRegisterPortable));
    CHECK_CUDA(cudaHostRegister(hB.data(), bytes_f32, cudaHostRegisterPortable));
    CHECK_CUDA(cudaHostRegister(hC.data(), bytes_f32, cudaHostRegisterPortable));

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    __half *dA16 = nullptr, *dB16 = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, bytes_f32));
    CHECK_CUDA(cudaMalloc(&dB, bytes_f32));
    CHECK_CUDA(cudaMalloc(&dC, bytes_f32));
    CHECK_CUDA(cudaMalloc(&dA16, bytes_f16));
    CHECK_CUDA(cudaMalloc(&dB16, bytes_f16));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // Reference outputs via FP32 cuBLAS (for both deterministic FP32 and uniform FP16 checks)
    if (cfg.check) {
        CHECK_CUDA(cudaMemcpy(dA, hA_u.data(), bytes_f32, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB_u.data(), bytes_f32, cudaMemcpyHostToDevice));
        launch_cublas_fp32(handle, dA, dB, dC, n);
        CHECK_CUDA(cudaMemcpy(hC_ref_u.data(), dC, bytes_f32, cudaMemcpyDeviceToHost));
    }

    CHECK_CUDA(cudaMemcpy(dA, hA.data(), bytes_f32, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), bytes_f32, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dA16, hA_f16.data(), bytes_f16, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB16, hB_f16.data(), bytes_f16, cudaMemcpyHostToDevice));

    if (cfg.check) {
        launch_cublas_fp32(handle, dA, dB, dC, n);
        CHECK_CUDA(cudaMemcpy(hC_ref.data(), dC, bytes_f32, cudaMemcpyDeviceToHost));
    }

    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    struct KernelEntry {
        std::string name;
        std::string precision;
        std::function<void()> run;
    };

    std::vector<KernelEntry> catalog = {
        {"cuda_k0_1d_32",         "fp32", [&]() { launch_cuda_k0_1d(dA, dB, dC, n, 32); }},
        {"cuda_k0_1d_256",        "fp32", [&]() { launch_cuda_k0_1d(dA, dB, dC, n, 256); }},
        {"cuda_k0_1d_1024",       "fp32", [&]() { launch_cuda_k0_1d(dA, dB, dC, n, 1024); }},
        {"cuda_k0_vertical_1024", "fp32", [&]() { launch_cuda_k0_vertical(dA, dB, dC, n, 1024); }},
        {"cuda_k1_2d_16x16",      "fp32", [&]() { launch_cuda_k1_2d(dA, dB, dC, n, 16, 16); }},
        {"cuda_k1_2d_32x16",      "fp32", [&]() { launch_cuda_k1_2d(dA, dB, dC, n, 32, 16); }},
        {"cuda_k1_2d_64x8",       "fp32", [&]() { launch_cuda_k1_2d(dA, dB, dC, n, 64, 8); }},
        {"cuda_k1_2d_32x32",      "fp32", [&]() { launch_cuda_k1_2d(dA, dB, dC, n, 32, 32); }},
        {"cuda_k3_shared_16x16",  "fp32", [&]() { launch_cuda_k3_shared_16(dA, dB, dC, n); }},
        {"cuda_k3_shared_32x32",  "fp32", [&]() { launch_cuda_k3_shared_32(dA, dB, dC, n); }},
        {"cuda_cublas_fp32",      "fp32", [&]() { launch_cublas_fp32(handle, dA, dB, dC, n); }},
        {"cuda_cublas_fp16_tc",   "fp16", [&]() { launch_cublas_fp16_tc(handle, dA16, dB16, dC, n); }},
    };

    std::vector<BenchResult> results;
    for (const auto& entry : catalog) {
        if (cfg.kernel != "all" && cfg.kernel != entry.name) continue;

        CHECK_CUDA(cudaMemset(dC, 0, bytes_f32));

        // 1 warmup launch
        entry.run();
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        // Validate output
        double err_val = -1.0;
        bool ok = true;
        if (cfg.check) {
            CHECK_CUDA(cudaMemcpy(hC.data(), dC, bytes_f32, cudaMemcpyDeviceToHost));
            if (entry.precision == "fp16") {
                ok = check_l2_relative_error(hC, hC_ref_u, 1e-2, err_val);
            } else {
                ok = check_relative_error(hC, hC_ref, 1e-4, err_val);
            }
        }

        // Timed runs (best of cfg.runs)
        double best_kernel_s = 1e30;
        double best_total_s = 1e30;
        double best_transfer_s = 0.0;

        for (int r = 0; r < cfg.runs; ++r) {
            if (cfg.e2e_mode && entry.precision == "fp32") {
                double t0 = now_seconds();
                CHECK_CUDA(cudaMemcpy(dA, hA.data(), bytes_f32, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(dB, hB.data(), bytes_f32, cudaMemcpyHostToDevice));
                double t1 = now_seconds();

                CHECK_CUDA(cudaEventRecord(ev_start));
                entry.run();
                CHECK_CUDA(cudaEventRecord(ev_stop));
                CHECK_CUDA(cudaEventSynchronize(ev_stop));

                double t2 = now_seconds();
                CHECK_CUDA(cudaMemcpy(hC.data(), dC, bytes_f32, cudaMemcpyDeviceToHost));
                double t3 = now_seconds();

                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
                double dk = ms * 1e-3;
                double dt = (t1 - t0) + (t3 - t2);
                if (dk < best_kernel_s) {
                    best_kernel_s = dk;
                    best_transfer_s = dt;
                    best_total_s = dk + dt;
                }
            } else {
                CHECK_CUDA(cudaEventRecord(ev_start));
                entry.run();
                CHECK_CUDA(cudaEventRecord(ev_stop));
                CHECK_CUDA(cudaEventSynchronize(ev_stop));

                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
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
        res.max_rel_err = err_val;
        res.passed = ok;

        print_result(res);
        append_csv(cfg.csv_path, res);
        results.push_back(res);
    }

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));
    CHECK_CUDA(cudaFree(dA16));
    CHECK_CUDA(cudaFree(dB16));
    CHECK_CUDA(cudaHostUnregister(hA.data()));
    CHECK_CUDA(cudaHostUnregister(hB.data()));
    CHECK_CUDA(cudaHostUnregister(hC.data()));

    return results;
}
