#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

struct BenchConfig {
    std::string target = "cpu";      // "cpu" or "cuda"
    std::string kernel = "all";      // kernel name or "all"
    int size = 1024;                 // matrix side N (N x N)
    int runs = 3;                    // timed iterations (best is kept)
    int threads = 0;                 // 0 = hardware_concurrency
    bool check = true;               // validate against vendor BLAS
    bool e2e_mode = false;           // include pinned H2D + D2H transfers (GPU)
    bool uniform_init = false;       // use [-1, 1] instead of deterministic init
    std::string csv_path = "";       // optional CSV output path
};

struct BenchResult {
    std::string device;
    std::string kernel;
    std::string precision = "fp32";
    int size = 0;
    double time_kernel_s = 0.0;
    double gflops_kernel = 0.0;
    double time_total_s = 0.0;
    double gflops_total = 0.0;
    double transfer_bw_gbs = 0.0;
    double max_rel_err = 0.0;
    bool passed = true;
};

inline double compute_gflops(int n, double seconds) {
    if (seconds <= 0.0) return 0.0;
    double ops = 2.0 * static_cast<double>(n) * n * n;
    return ops / (seconds * 1e9);
}

inline double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Deterministic initialization used across all CPU and GPU FP32 benchmarks.
inline void init_matrices_deterministic(std::vector<float>& A, std::vector<float>& B, int n) {
    A.resize(static_cast<size_t>(n) * n);
    B.resize(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            A[static_cast<size_t>(i) * n + j] = static_cast<float>(1e-5 * i * n + 2e-6 * j);
            B[static_cast<size_t>(i) * n + j] = static_cast<float>(1e-4 * i * n + 3e-7 * j);
        }
    }
}

// Bounded uniform [-1, 1] init, required for FP16 Tensor Cores to avoid overflow (> 65504).
inline void init_matrices_uniform(std::vector<float>& A, std::vector<float>& B, int n) {
    A.resize(static_cast<size_t>(n) * n);
    B.resize(static_cast<size_t>(n) * n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t idx = 0; idx < A.size(); ++idx) {
        A[idx] = dist(rng);
        B[idx] = dist(rng);
    }
}

// Simple parallel loop: uses OpenMP on Linux, falls back to std::thread on macOS.
template <typename Fn>
inline void parallel_for(int start, int end, int num_threads, Fn&& fn) {
    if (num_threads <= 1 || end - start <= 1) {
        for (int i = start; i < end; ++i) fn(i);
        return;
    }

#ifdef USE_OPENMP
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = start; i < end; ++i) {
        fn(i);
    }
#else
    int total = end - start;
    int workers = std::min(num_threads, total);
    std::vector<std::thread> pool;
    pool.reserve(workers);

    for (int t = 0; t < workers; ++t) {
        int chunk_begin = start + (total * t) / workers;
        int chunk_end = start + (total * (t + 1)) / workers;
        pool.emplace_back([chunk_begin, chunk_end, &fn]() {
            for (int i = chunk_begin; i < chunk_end; ++i) fn(i);
        });
    }
    for (auto& th : pool) th.join();
#endif
}

inline void print_result(const BenchResult& r) {
    std::cout << std::left << std::setw(24) << r.kernel
              << " | N=" << std::setw(4) << r.size
              << " | " << std::setw(4) << r.precision
              << " | kernel: " << std::fixed << std::setprecision(4) << std::setw(7) << r.time_kernel_s << " s"
              << " (" << std::setprecision(1) << std::setw(8) << r.gflops_kernel << " GFLOPS)";
    if (r.transfer_bw_gbs > 0.0) {
        std::cout << " | total: " << std::setprecision(1) << std::setw(8) << r.gflops_total << " GFLOPS"
                  << " | BW: " << std::setprecision(1) << r.transfer_bw_gbs << " GB/s";
    }
    if (r.max_rel_err >= 0.0) {
        std::cout << " | err: " << std::scientific << std::setprecision(2) << r.max_rel_err
                  << (r.passed ? " [OK]" : " [FAIL]");
    }
    std::cout << std::defaultfloat << "\n";
}

inline void append_csv(const std::string& path, const BenchResult& r) {
    if (path.empty()) return;

    bool write_header = false;
    {
        std::ifstream check_file(path);
        write_header = !check_file.good() || check_file.peek() == std::ifstream::traits_type::eof();
    }

    std::ofstream out(path, std::ios::app);
    if (!out) {
        std::cerr << "Warning: could not open CSV file: " << path << "\n";
        return;
    }
    if (write_header) {
        out << "device,kernel,precision,size,time_kernel_s,gflops_kernel,"
               "time_total_s,gflops_total,transfer_bw_gbs,max_rel_err,passed\n";
    }
    out << r.device << ","
        << r.kernel << ","
        << r.precision << ","
        << r.size << ","
        << std::fixed << std::setprecision(6) << r.time_kernel_s << ","
        << std::setprecision(2) << r.gflops_kernel << ","
        << std::setprecision(6) << r.time_total_s << ","
        << std::setprecision(2) << r.gflops_total << ","
        << std::setprecision(2) << r.transfer_bw_gbs << ","
        << std::scientific << std::setprecision(3) << r.max_rel_err << ","
        << (r.passed ? 1 : 0) << "\n";
}
