#include <hip/hip_runtime.h>

// K0: 1D horizontal thread blocks (direct port of Metz CUDA K0).
// Threads in a wavefront share `row` and access consecutive `col`:
//   - B[k, col] and C[row, col] are coalesced
//   - A[row, k] is broadcast across all 64 lanes of the wavefront.
__global__ void gemm_k0_1d_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int n) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += A[static_cast<size_t>(row) * n + k] * B[static_cast<size_t>(k) * n + col];
    }
    C[static_cast<size_t>(row) * n + col] = sum;
}

// K0 vertical anti-pattern (Metz Exercise 2):
// Swapping row and col makes consecutive lanes read stride-N elements of A and C.
// Kept to demonstrate the memory coalescence penalty on AMD CDNA3 (wavefront 64).
__global__ void gemm_k0_vertical_kernel(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += A[static_cast<size_t>(row) * n + k] * B[static_cast<size_t>(k) * n + col];
    }
    C[static_cast<size_t>(row) * n + col] = sum;
}

void launch_hip_k0_1d(const float* dA, const float* dB, float* dC, int n, int block_x) {
    dim3 block(block_x, 1, 1);
    dim3 grid((n + block_x - 1) / block_x, n, 1);
    hipLaunchKernelGGL(gemm_k0_1d_kernel, grid, block, 0, 0, dA, dB, dC, n);
}

void launch_hip_k0_vertical(const float* dA, const float* dB, float* dC, int n, int block_x) {
    dim3 block(block_x, 1, 1);
    dim3 grid((n + block_x - 1) / block_x, n, 1);
    hipLaunchKernelGGL(gemm_k0_vertical_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
