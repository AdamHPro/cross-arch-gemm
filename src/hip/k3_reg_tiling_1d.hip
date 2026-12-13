#include <hip/hip_runtime.h>

// K3: 1D register tiling (thread coarsening along M).
// In K2, every single FMA required 2 LDS reads. Here, each thread computes
// TM=8 output rows in VGPRs, reusing each loaded element of B across 8 FMAs.
//
// Tile geometry: BM=64, BN=64, BK=8, TM=8 -> 512 threads/block (8 wavefronts).
namespace {
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 8;
constexpr int TM = 8;
} // namespace

__global__ void gemm_k3_reg1d_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C,
                                     int n) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x; // 0 .. 511
    int c_row_base = blockIdx.y * BM;
    int c_col_base = blockIdx.x * BN;

    // Output position owned by this thread: TM consecutive rows, 1 column
    int thread_col = tid % BN;         // 0 .. 63 (coalesced across 64-lane wavefront!)
    int thread_row = (tid / BN) * TM;  // 0, 8, 16, ..., 56

    // Loading coordinates (512 threads == BM*BK == BK*BN)
    int a_row = tid / BK;
    int a_col = tid % BK;
    int b_row = tid / BN;
    int b_col = tid % BN;

    float acc[TM] = {0.0f};

    for (int k0 = 0; k0 < n; k0 += BK) {
        int g_a_row = c_row_base + a_row;
        int g_a_col = k0 + a_col;
        As[a_row][a_col] = (g_a_row < n && g_a_col < n)
                               ? A[static_cast<size_t>(g_a_row) * n + g_a_col]
                               : 0.0f;

        int g_b_row = k0 + b_row;
        int g_b_col = c_col_base + b_col;
        Bs[b_row][b_col] = (g_b_row < n && g_b_col < n)
                               ? B[static_cast<size_t>(g_b_row) * n + g_b_col]
                               : 0.0f;

        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            float b_val = Bs[k][thread_col]; // loaded once, reused TM=8 times
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                acc[r] += As[thread_row + r][k] * b_val;
            }
        }
        __syncthreads();
    }

    int out_col = c_col_base + thread_col;
    if (out_col < n) {
        #pragma unroll
        for (int r = 0; r < TM; ++r) {
            int out_row = c_row_base + thread_row + r;
            if (out_row < n) {
                C[static_cast<size_t>(out_row) * n + out_col] = acc[r];
            }
        }
    }
}

void launch_hip_k3_reg1d(const float* dA, const float* dB, float* dC, int n) {
    dim3 block((BM / TM) * BN, 1, 1); // 512 threads
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM, 1);
    hipLaunchKernelGGL(gemm_k3_reg1d_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
