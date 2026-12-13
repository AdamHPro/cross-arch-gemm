#include <hip/hip_runtime.h>

// K4: 2D register tiling (outer-product accumulation in VGPRs).
// Each thread owns an 8x8 sub-tile of C in 64 registers. For each K-step,
// it loads 8 floats from As and 8 from Bs (16 LDS reads) to compute 64 FMAs —
// an 8x jump in arithmetic intensity over K2.
//
// Tile geometry: BM=128, BN=128, BK=16, TM=8, TN=8 -> 256 threads (4 wavefronts).
namespace {
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
} // namespace

__global__ void gemm_k4_reg2d_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float* __restrict__ C,
                                     int n) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x; // 0 .. 255
    int c_row_base = blockIdx.y * BM;
    int c_col_base = blockIdx.x * BN;

    // 16x16 grid of threads inside the block, each computing an 8x8 tile
    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    // Loading coordinates for 256 threads
    int a_row_start = tid / BK;  // 0 .. 15
    int a_col = tid % BK;        // 0 .. 15
    int b_row_start = tid / BN;  // 0 .. 1
    int b_col = tid % BN;        // 0 .. 127

    float acc[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    for (int k0 = 0; k0 < n; k0 += BK) {
        // Load BM x BK tile of A (8 iterations of 16 rows)
        #pragma unroll
        for (int offset = 0; offset < BM; offset += 16) {
            int r = a_row_start + offset;
            int g_row = c_row_base + r;
            int g_col = k0 + a_col;
            As[r][a_col] = (g_row < n && g_col < n)
                               ? A[static_cast<size_t>(g_row) * n + g_col]
                               : 0.0f;
        }

        // Load BK x BN tile of B (8 iterations of 2 rows)
        #pragma unroll
        for (int offset = 0; offset < BK; offset += 2) {
            int r = b_row_start + offset;
            int g_row = k0 + r;
            int g_col = c_col_base + b_col;
            Bs[r][b_col] = (g_row < n && g_col < n)
                               ? B[static_cast<size_t>(g_row) * n + g_col]
                               : 0.0f;
        }

        __syncthreads();

        // Outer-product accumulation in VGPRs
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                reg_a[r] = As[thread_row + r][k];
            }
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                reg_b[c] = Bs[k][thread_col + c];
            }
            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    acc[r][c] += reg_a[r] * reg_b[c];
                }
            }
        }
        __syncthreads();
    }

    // Store 8x8 sub-tile back to global memory
    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        int out_row = c_row_base + thread_row + r;
        if (out_row < n) {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                int out_col = c_col_base + thread_col + c;
                if (out_col < n) {
                    C[static_cast<size_t>(out_row) * n + out_col] = acc[r][c];
                }
            }
        }
    }
}

void launch_hip_k4_reg2d(const float* dA, const float* dB, float* dC, int n) {
    dim3 block((BM / TM) * (BN / TN), 1, 1); // 256 threads
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM, 1);
    hipLaunchKernelGGL(gemm_k4_reg2d_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
