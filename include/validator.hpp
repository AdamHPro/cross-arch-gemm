#pragma once

#include <cmath>
#include <vector>

// Compute vendor BLAS reference: C_ref = A * B (row-major, FP32).
void cpu_blas_sgemm(const float* A, const float* B, float* C, int n);

// Element-wise relative error check (strict FP32 check against deterministic reference).
inline bool check_relative_error(const std::vector<float>& C,
                                 const std::vector<float>& C_ref,
                                 double tol,
                                 double& max_rel_err) {
    max_rel_err = 0.0;
    int bad_cells = 0;

    for (size_t idx = 0; idx < C.size(); ++idx) {
        double diff = std::fabs(static_cast<double>(C[idx]) - static_cast<double>(C_ref[idx]));
        double ref = std::fabs(static_cast<double>(C_ref[idx]));
        double rel = (ref > 1e-6) ? (diff / ref) : diff;
        if (rel > max_rel_err) max_rel_err = rel;
        if (rel > tol) ++bad_cells;
    }
    return bad_cells == 0;
}

// Relative L2 (Frobenius) error check — standard metric for FP16 Tensor Core GEMM
// on signed random inputs where individual entries can cancel near zero.
inline bool check_l2_relative_error(const std::vector<float>& C,
                                    const std::vector<float>& C_ref,
                                    double tol,
                                    double& rel_l2_err) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t idx = 0; idx < C.size(); ++idx) {
        double d = static_cast<double>(C[idx]) - static_cast<double>(C_ref[idx]);
        double r = static_cast<double>(C_ref[idx]);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    rel_l2_err = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return rel_l2_err <= tol;
}
