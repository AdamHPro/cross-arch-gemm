#pragma once

#include <cmath>
#include <vector>

// Compute vendor BLAS reference: C_ref = A * B (row-major, FP32).
void cpu_blas_sgemm(const float* A, const float* B, float* C, int n);

// Compare C against C_ref using the same relative-error criterion as Metz init.cc.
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
