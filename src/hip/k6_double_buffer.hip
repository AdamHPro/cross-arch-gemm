#include <hip/hip_runtime.h>

// K6: Double-buffered LDS (software pipelining).
// Builds on K5 by using two LDS buffers [2][...]:
//   - While computing on buffer `cur`, we prefetch the next K-tile from HBM3
//     into temporary VGPRs so global memory latency overlaps with FMA compute.
//   - Cuts block barriers from 2 __syncthreads() per tile down to 1.
namespace {
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int PAD = 4;

__device__ inline float4 load_f4_safe(const float* M, int row, int col, int n, bool aligned_n) {
    if (aligned_n && row < n && col + 3 < n) {
        return *reinterpret_cast<const float4*>(&M[static_cast<size_t>(row) * n + col]);
    }
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (row < n) {
        if (col + 0 < n) v.x = M[static_cast<size_t>(row) * n + col + 0];
        if (col + 1 < n) v.y = M[static_cast<size_t>(row) * n + col + 1];
        if (col + 2 < n) v.z = M[static_cast<size_t>(row) * n + col + 2];
        if (col + 3 < n) v.w = M[static_cast<size_t>(row) * n + col + 3];
    }
    return v;
}
} // namespace

__global__ __launch_bounds__(256)
void gemm_k6_double_buf_kernel(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int n) {
    // 2 x (16 * 132 * 4B + 16 * 132 * 4B) = ~33.8 KB (fits in 64 KB LDS)
    __shared__ float As[2][BK][BM + PAD];
    __shared__ float Bs[2][BK][BN + PAD];

    int tid = threadIdx.x;
    int c_row_base = blockIdx.y * BM;
    int c_col_base = blockIdx.x * BN;

    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    int a_row0 = tid / 4;
    int a_col4 = (tid % 4) * 4;
    int b_row0 = tid / 32;
    int b_col4 = (tid % 32) * 4;

    bool aligned_n = (n % 4 == 0);
    int num_tiles = (n + BK - 1) / BK;

    float acc[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    // Prologue: load tile 0 into buffer 0
    {
        float4 a0 = load_f4_safe(A, c_row_base + a_row0, a_col4, n, aligned_n);
        float4 a1 = load_f4_safe(A, c_row_base + a_row0 + 64, a_col4, n, aligned_n);
        float4 b0 = load_f4_safe(B, b_row0, c_col_base + b_col4, n, aligned_n);
        float4 b1 = load_f4_safe(B, b_row0 + 8, c_col_base + b_col4, n, aligned_n);

        As[0][a_col4 + 0][a_row0]      = a0.x; As[0][a_col4 + 1][a_row0]      = a0.y;
        As[0][a_col4 + 2][a_row0]      = a0.z; As[0][a_col4 + 3][a_row0]      = a0.w;
        As[0][a_col4 + 0][a_row0 + 64] = a1.x; As[0][a_col4 + 1][a_row0 + 64] = a1.y;
        As[0][a_col4 + 2][a_row0 + 64] = a1.z; As[0][a_col4 + 3][a_row0 + 64] = a1.w;

        *reinterpret_cast<float4*>(&Bs[0][b_row0][b_col4])     = b0;
        *reinterpret_cast<float4*>(&Bs[0][b_row0 + 8][b_col4]) = b1;
    }
    __syncthreads();

    int cur = 0;
    for (int t = 0; t < num_tiles; ++t) {
        // Issue HBM loads for tile t+1 into registers BEFORE computing tile t
        float4 next_a0, next_a1, next_b0, next_b1;
        if (t + 1 < num_tiles) {
            int k_next = (t + 1) * BK;
            next_a0 = load_f4_safe(A, c_row_base + a_row0, k_next + a_col4, n, aligned_n);
            next_a1 = load_f4_safe(A, c_row_base + a_row0 + 64, k_next + a_col4, n, aligned_n);
            next_b0 = load_f4_safe(B, k_next + b_row0, c_col_base + b_col4, n, aligned_n);
            next_b1 = load_f4_safe(B, k_next + b_row0 + 8, c_col_base + b_col4, n, aligned_n);
        }

        // Compute outer product on current LDS buffer while HBM loads are in flight
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            *reinterpret_cast<float4*>(&reg_a[0]) = *reinterpret_cast<const float4*>(&As[cur][k][thread_row + 0]);
            *reinterpret_cast<float4*>(&reg_a[4]) = *reinterpret_cast<const float4*>(&As[cur][k][thread_row + 4]);
            *reinterpret_cast<float4*>(&reg_b[0]) = *reinterpret_cast<const float4*>(&Bs[cur][k][thread_col + 0]);
            *reinterpret_cast<float4*>(&reg_b[4]) = *reinterpret_cast<const float4*>(&Bs[cur][k][thread_col + 4]);

            #pragma unroll
            for (int r = 0; r < TM; ++r) {
                #pragma unroll
                for (int c = 0; c < TN; ++c) {
                    acc[r][c] += reg_a[r] * reg_b[c];
                }
            }
        }

        // Commit prefetched tile into the alternate LDS buffer with a single barrier
        if (t + 1 < num_tiles) {
            int nxt = cur ^ 1;
            As[nxt][a_col4 + 0][a_row0]      = next_a0.x; As[nxt][a_col4 + 1][a_row0]      = next_a0.y;
            As[nxt][a_col4 + 2][a_row0]      = next_a0.z; As[nxt][a_col4 + 3][a_row0]      = next_a0.w;
            As[nxt][a_col4 + 0][a_row0 + 64] = next_a1.x; As[nxt][a_col4 + 1][a_row0 + 64] = next_a1.y;
            As[nxt][a_col4 + 2][a_row0 + 64] = next_a1.z; As[nxt][a_col4 + 3][a_row0 + 64] = next_a1.w;

            *reinterpret_cast<float4*>(&Bs[nxt][b_row0][b_col4])     = next_b0;
            *reinterpret_cast<float4*>(&Bs[nxt][b_row0 + 8][b_col4]) = next_b1;
            __syncthreads();
            cur = nxt;
        }
    }

    #pragma unroll
    for (int r = 0; r < TM; ++r) {
        int out_row = c_row_base + thread_row + r;
        if (out_row >= n) continue;

        int out_col = c_col_base + thread_col;
        if (aligned_n && out_col + 7 < n) {
            *reinterpret_cast<float4*>(&C[static_cast<size_t>(out_row) * n + out_col + 0]) =
                make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            *reinterpret_cast<float4*>(&C[static_cast<size_t>(out_row) * n + out_col + 4]) =
                make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        } else {
            #pragma unroll
            for (int c = 0; c < TN; ++c) {
                if (out_col + c < n) {
                    C[static_cast<size_t>(out_row) * n + out_col + c] = acc[r][c];
                }
            }
        }
    }
}

void launch_hip_k6_double_buf(const float* dA, const float* dB, float* dC, int n) {
    dim3 block((BM / TM) * (BN / TN), 1, 1); // 256 threads
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM, 1);
    hipLaunchKernelGGL(gemm_k6_double_buf_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
