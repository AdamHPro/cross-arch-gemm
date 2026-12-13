#pragma once

#include <string>
#include <vector>
#include "common.hpp"

void cpu_gemm_v0_naive(const float* A, const float* B, float* C, int n);
void cpu_gemm_v1_ikj(const float* A, const float* B, float* C, int n);
void cpu_gemm_v2_mt(const float* A, const float* B, float* C, int n, int threads);
void cpu_gemm_v3_tiled(const float* A, const float* B, float* C, int n, int threads);
void cpu_gemm_v4_neon(const float* A, const float* B, float* C, int n, int threads);
void cpu_blas_sgemm(const float* A, const float* B, float* C, int n);

std::vector<BenchResult> run_cpu_suite(const BenchConfig& cfg);
