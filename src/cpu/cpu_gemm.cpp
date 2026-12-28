#include "cpu_kernels.hpp"
#include "validator.hpp"

#include <cstring>

// v0: Textbook i-j-k loop. Inner loop walks column-wise through B (stride N),
// causing L1/L2 cache misses on almost every load.
void cpu_gemm_v0_naive(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += A[static_cast<size_t>(i) * n + k] * B[static_cast<size_t>(k) * n + j];
            }
            C[static_cast<size_t>(i) * n + j] = sum;
        }
    }
}

// v1: Loop reorder to i-k-j. Now B[k, :] and C[i, :] are accessed contiguously,
// allowing hardware prefetching and compiler auto-vectorization.
void cpu_gemm_v1_ikj(const float* A, const float* B, float* C, int n) {
    std::memset(C, 0, static_cast<size_t>(n) * n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        float* c_row = C + static_cast<size_t>(i) * n;
        for (int k = 0; k < n; ++k) {
            float a_ik = A[static_cast<size_t>(i) * n + k];
            const float* b_row = B + static_cast<size_t>(k) * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

// v2: Multi-threaded i-k-j across all CPU cores (same baseline as Metz CPU K0).
void cpu_gemm_v2_mt(const float* A, const float* B, float* C, int n, int threads) {
    std::memset(C, 0, static_cast<size_t>(n) * n * sizeof(float));
    parallel_for(0, n, threads, [&](int i) {
        float* c_row = C + static_cast<size_t>(i) * n;
        for (int k = 0; k < n; ++k) {
            float a_ik = A[static_cast<size_t>(i) * n + k];
            const float* b_row = B + static_cast<size_t>(k) * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    });
}

// v3: L1/L2 cache-blocked GEMM + multi-threading across tile rows.
// Keeps working tiles of A, B, and C inside L1/L2 cache instead of streaming from RAM.
void cpu_gemm_v3_tiled(const float* A, const float* B, float* C, int n, int threads) {
    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int BN = 64;

    std::memset(C, 0, static_cast<size_t>(n) * n * sizeof(float));
    int num_i_blocks = (n + BM - 1) / BM;

    parallel_for(0, num_i_blocks, threads, [&](int bi) {
        int i0 = bi * BM;
        int i_end = std::min(i0 + BM, n);

        for (int k0 = 0; k0 < n; k0 += BK) {
            int k_end = std::min(k0 + BK, n);
            for (int j0 = 0; j0 < n; j0 += BN) {
                int j_end = std::min(j0 + BN, n);

                for (int i = i0; i < i_end; ++i) {
                    float* c_row = C + static_cast<size_t>(i) * n;
                    for (int k = k0; k < k_end; ++k) {
                        float a_ik = A[static_cast<size_t>(i) * n + k];
                        const float* b_row = B + static_cast<size_t>(k) * n;
                        for (int j = j0; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    });
}

static std::string detect_cpu_name() {
#if defined(__aarch64__) && defined(__APPLE__)
    return "Apple_M4_Arm64";
#elif defined(__aarch64__)
    return "Linux_Arm64";
#else
    return "x86_64_CPU";
#endif
}

std::vector<BenchResult> run_cpu_suite(const BenchConfig& cfg) {
    int n = cfg.size;
    int threads = (cfg.threads > 0)
                      ? cfg.threads
                      : static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 1;

    std::vector<float> A, B;
    if (cfg.uniform_init) {
        init_matrices_uniform(A, B, n);
    } else {
        init_matrices_deterministic(A, B, n);
    }
    std::vector<float> C(static_cast<size_t>(n) * n, 0.0f);
    std::vector<float> C_ref;

    if (cfg.check) {
        C_ref.resize(static_cast<size_t>(n) * n, 0.0f);
        cpu_blas_sgemm(A.data(), B.data(), C_ref.data(), n);
    }

    std::vector<std::string> kernels;
    if (cfg.kernel == "all") {
        if (n <= 1024) kernels.push_back("cpu_v0_naive");
        kernels.push_back("cpu_v1_ikj");
        kernels.push_back("cpu_v2_mt");
        kernels.push_back("cpu_v3_tiled");
        kernels.push_back("cpu_v4_neon");
        kernels.push_back("cpu_blas");
    } else {
        kernels.push_back(cfg.kernel);
    }

    std::string device = detect_cpu_name();
    std::cout << "=== CPU Benchmark (" << device << ", " << threads
              << " threads, N=" << n << ", FP32) ===\n";

    std::vector<BenchResult> results;
    for (const auto& name : kernels) {
        auto launch = [&]() {
            if (name == "cpu_v0_naive")      cpu_gemm_v0_naive(A.data(), B.data(), C.data(), n);
            else if (name == "cpu_v1_ikj")   cpu_gemm_v1_ikj(A.data(), B.data(), C.data(), n);
            else if (name == "cpu_v2_mt")    cpu_gemm_v2_mt(A.data(), B.data(), C.data(), n, threads);
            else if (name == "cpu_v3_tiled") cpu_gemm_v3_tiled(A.data(), B.data(), C.data(), n, threads);
            else if (name == "cpu_v4_neon")  cpu_gemm_v4_neon(A.data(), B.data(), C.data(), n, threads);
            else if (name == "cpu_blas")     cpu_blas_sgemm(A.data(), B.data(), C.data(), n);
            else {
                std::cerr << "Unknown CPU kernel: " << name << "\n";
                return false;
            }
            return true;
        };

        // 1 warmup run for fast kernels (skip warmup for slow single-threaded baselines at large N)
        bool do_warmup = !(n >= 2048 && (name == "cpu_v0_naive" || name == "cpu_v1_ikj"));
        if (do_warmup && !launch()) continue;

        double best_s = 1e30;
        int iters = (n >= 2048 && (name == "cpu_v0_naive" || name == "cpu_v1_ikj")) ? 1 : cfg.runs;
        for (int r = 0; r < iters; ++r) {
            double t0 = now_seconds();
            if (!launch()) break;
            double dt = now_seconds() - t0;
            if (dt < best_s) best_s = dt;
        }

        BenchResult res;
        res.device = device;
        res.kernel = name;
        res.precision = "fp32";
        res.size = n;
        res.time_kernel_s = best_s;
        res.gflops_kernel = compute_gflops(n, best_s);
        res.time_total_s = best_s;
        res.gflops_total = res.gflops_kernel;

        if (cfg.check) {
            res.passed = check_relative_error(C, C_ref, 1e-4, res.max_rel_err);
        } else {
            res.max_rel_err = -1.0;
        }

        print_result(res);
        append_csv(cfg.csv_path, res);
        results.push_back(res);
    }

    return results;
}
