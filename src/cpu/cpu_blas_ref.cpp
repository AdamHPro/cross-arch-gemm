#include "cpu_kernels.hpp"

#if defined(USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
void cpu_blas_sgemm(const float* A, const float* B, float* C, int n) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
}
#elif defined(USE_OPENBLAS)
#include <cblas.h>
void cpu_blas_sgemm(const float* A, const float* B, float* C, int n) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
}
#else
// Fallback for CUDA-only builds (e.g. Google Colab without libopenblas-dev)
void cpu_blas_sgemm(const float* A, const float* B, float* C, int n) {
    cpu_gemm_v2_mt(A, B, C, n, static_cast<int>(std::thread::hardware_concurrency()));
}
#endif
