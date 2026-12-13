#include "cpu_kernels.hpp"

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

void cpu_blas_sgemm(const float* A, const float* B, float* C, int n) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n,
                1.0f, A, n,
                B, n,
                0.0f, C, n);
}
