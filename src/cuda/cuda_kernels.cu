#include <cuda_runtime.h>

// K0: 1D horizontal thread blocks — 1 thread computes 1 output C[row, col].
// All 32 threads in a warp share the same row and read consecutive columns:
//   - B[k, col] and C[row, col] are coalesced
//   - A[row, k] is broadcast to the whole warp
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

// K0 vertical anti-pattern: swapping row and col breaks memory coalescence.
// Consecutive threads in a warp now read stride-N rows of A and write stride-N to C.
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

// K1: 2D thread blocks for better L1 cache reuse across rows and columns.
// Keeping blockDim.x >= 32 preserves full warp coalescence on NVIDIA GPUs.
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

// K3: 2D shared-memory tiled GEMM with zero-padded boundary handling.
// Each thread loads 1 element of A and 1 of B into fast on-chip shared memory,
// then computes TILE FMAs from shared memory — cutting global reads by TILEx.
// Out-of-bounds threads still participate in __syncthreads() to avoid deadlocks.
template <int TILE>
__global__ void gemm_k3_shared_kernel(const float* __restrict__ A,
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

void launch_cuda_k0_1d(const float* dA, const float* dB, float* dC, int n, int bx) {
    dim3 block(bx, 1);
    dim3 grid((n + bx - 1) / bx, n);
    gemm_k0_1d_kernel<<<grid, block>>>(dA, dB, dC, n);
}

void launch_cuda_k0_vertical(const float* dA, const float* dB, float* dC, int n, int bx) {
    dim3 block(bx, 1);
    dim3 grid((n + bx - 1) / bx, n);
    gemm_k0_vertical_kernel<<<grid, block>>>(dA, dB, dC, n);
}

void launch_cuda_k1_2d(const float* dA, const float* dB, float* dC, int n, int bx, int by) {
    dim3 block(bx, by);
    dim3 grid((n + bx - 1) / bx, (n + by - 1) / by);
    gemm_k1_2d_kernel<<<grid, block>>>(dA, dB, dC, n);
}

void launch_cuda_k3_shared_16(const float* dA, const float* dB, float* dC, int n) {
    constexpr int TILE = 16;
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    gemm_k3_shared_kernel<TILE><<<grid, block>>>(dA, dB, dC, n);
}

void launch_cuda_k3_shared_32(const float* dA, const float* dB, float* dC, int n) {
    constexpr int TILE = 32;
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    gemm_k3_shared_kernel<TILE><<<grid, block>>>(dA, dB, dC, n);
}
