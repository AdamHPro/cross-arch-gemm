#include <hip/hip_runtime.h>

// K2: 2D LDS (Shared Memory) tiled GEMM with zero-padded boundary handling
// (direct port of Metz CUDA K2/K3 Strategy 1).
// Each thread loads 1 element of A and 1 of B into fast on-chip LDS, then
// performs TILE FMAs from LDS — cutting global HBM reads by a factor of TILE.
template <int TILE>
__global__ void gemm_k2_lds_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int n) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    int num_tiles = (n + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] = (row < n && a_col < n)
                                               ? A[static_cast<size_t>(row) * n + a_col]
                                               : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < n && col < n)
                                               ? B[static_cast<size_t>(b_row) * n + col]
                                               : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        C[static_cast<size_t>(row) * n + col] = sum;
    }
}

void launch_hip_k2_lds_16(const float* dA, const float* dB, float* dC, int n) {
    constexpr int TILE = 16;
    dim3 block(TILE, TILE, 1);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE, 1);
    hipLaunchKernelGGL(gemm_k2_lds_kernel<TILE>, grid, block, 0, 0, dA, dB, dC, n);
}

void launch_hip_k2_lds_32(const float* dA, const float* dB, float* dC, int n) {
    constexpr int TILE = 32;
    dim3 block(TILE, TILE, 1);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE, 1);
    hipLaunchKernelGGL(gemm_k2_lds_kernel<TILE>, grid, block, 0, 0, dA, dB, dC, n);
}
