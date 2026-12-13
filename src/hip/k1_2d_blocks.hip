#include <hip/hip_runtime.h>

// K1: 2D thread blocks (direct port of Metz CUDA K1).
// Grouping threads in 2D improves L1 cache reuse: all rows in the block share
// the same columns of B, and all columns share the same rows of A.
// Note: on CDNA3 (wavefront size = 64), BX >= 64 keeps an entire wavefront
// on a single row for full coalescence.
__global__ void gemm_k1_2d_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += A[static_cast<size_t>(row) * n + k] * B[static_cast<size_t>(k) * n + col];
    }
    C[static_cast<size_t>(row) * n + col] = sum;
}

void launch_hip_k1_2d(const float* dA, const float* dB, float* dC, int n, int bx, int by) {
    dim3 block(bx, by, 1);
    dim3 grid((n + bx - 1) / bx, (n + by - 1) / by, 1);
    hipLaunchKernelGGL(gemm_k1_2d_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
