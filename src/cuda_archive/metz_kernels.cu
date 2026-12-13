// Reference CUDA kernels archived from the Metz cluster experiments
// (NVIDIA RTX 2080 Ti Turing sm_75 and NVIDIA RTX 5080 Blackwell sm_120).
// Kept here as a clean baseline to compare directly with the HIP/ROCm kernels.

#include <cuda_runtime.h>

// K0: 1D horizontal thread blocks, one thread per output element C[row, col].
// Reads of B and writes to C are coalesced; reads of A are broadcast across the warp.
__global__ void gemm_k0_1d(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int N) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// K0 vertical anti-pattern: swapping row and col breaks coalescence on A and C.
// Measured 2.4x to 18x slower on RTX 2080 Ti.
__global__ void gemm_k0_1d_vertical(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// K1: 2D thread blocks for better L1 cache reuse across rows and columns.
__global__ void gemm_k1_2d(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// K2/K3: 2D shared-memory tiled GEMM with zero-padded boundary handling.
// On RTX 5080 (Blackwell), TILE=16 reached 5,056.4 GFLOPS (~9% of FP32 peak),
// beating TILE=32 (4,526.5 GFLOPS) thanks to higher SM occupancy (6 blocks/SM vs 1).
template <int TILE>
__global__ void gemm_k3_shared(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int N) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}
