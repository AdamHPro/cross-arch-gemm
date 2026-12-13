#include <hip/hip_runtime.h>

// K5: Vectorized 128-bit (float4) global loads + transposed/padded LDS.
// Improvements over K4:
//   1. Global loads/stores use float4 (4x fewer memory instructions on aligned tiles).
//   2. As is stored transposed [BK][BM + PAD] so reading reg_a[0..7] is contiguous
//      and vectorized (float4) from LDS with zero bank conflicts.
//   3. Padding (+4) on both As and Bs avoids 32-bank LDS conflicts.
//   4. __launch_bounds__(256) helps the compiler tune VGPR usage for occupancy.
namespace {
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int PAD = 4;
} // namespace

__global__ __launch_bounds__(256)
void gemm_k5_vec_pad_kernel(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int n) {
    __shared__ float As[BK][BM + PAD];
    __shared__ float Bs[BK][BN + PAD];

    int tid = threadIdx.x; // 0 .. 255
    int c_row_base = blockIdx.y * BM;
    int c_col_base = blockIdx.x * BN;

    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    // For float4 loads: A tile has 128x4 = 512 float4s -> 2 per thread
    int a_row0 = tid / 4;        // 0 .. 63
    int a_col4 = (tid % 4) * 4;  // 0, 4, 8, 12

    // B tile has 16x32 = 512 float4s -> 2 per thread
    int b_row0 = tid / 32;       // 0 .. 7
    int b_col4 = (tid % 32) * 4; // 0, 4, ..., 124

    bool aligned_n = (n % 4 == 0);
    float acc[TM][TN] = {{0.0f}};
    float reg_a[TM];
    float reg_b[TN];

    for (int k0 = 0; k0 < n; k0 += BK) {
        // Load A (2 passes of 64 rows) and store transposed into As[k][m]
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = a_row0 + p * 64;
            int g_row = c_row_base + r;
            int g_col = k0 + a_col4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (aligned_n && g_row < n && g_col + 3 < n) {
                v = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(g_row) * n + g_col]);
            } else if (g_row < n) {
                if (g_col + 0 < n) v.x = A[static_cast<size_t>(g_row) * n + g_col + 0];
                if (g_col + 1 < n) v.y = A[static_cast<size_t>(g_row) * n + g_col + 1];
                if (g_col + 2 < n) v.z = A[static_cast<size_t>(g_row) * n + g_col + 2];
                if (g_col + 3 < n) v.w = A[static_cast<size_t>(g_row) * n + g_col + 3];
            }

            As[a_col4 + 0][r] = v.x;
            As[a_col4 + 1][r] = v.y;
            As[a_col4 + 2][r] = v.z;
            As[a_col4 + 3][r] = v.w;
        }

        // Load B (2 passes of 8 rows) directly as float4 into padded Bs[k][n]
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = b_row0 + p * 8;
            int g_row = k0 + r;
            int g_col = c_col_base + b_col4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (aligned_n && g_row < n && g_col + 3 < n) {
                v = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(g_row) * n + g_col]);
            } else if (g_row < n) {
                if (g_col + 0 < n) v.x = B[static_cast<size_t>(g_row) * n + g_col + 0];
                if (g_col + 1 < n) v.y = B[static_cast<size_t>(g_row) * n + g_col + 1];
                if (g_col + 2 < n) v.z = B[static_cast<size_t>(g_row) * n + g_col + 2];
                if (g_col + 3 < n) v.w = B[static_cast<size_t>(g_row) * n + g_col + 3];
            }

            *reinterpret_cast<float4*>(&Bs[r][b_col4]) = v;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            *reinterpret_cast<float4*>(&reg_a[0]) = *reinterpret_cast<const float4*>(&As[k][thread_row + 0]);
            *reinterpret_cast<float4*>(&reg_a[4]) = *reinterpret_cast<const float4*>(&As[k][thread_row + 4]);
            *reinterpret_cast<float4*>(&reg_b[0]) = *reinterpret_cast<const float4*>(&Bs[k][thread_col + 0]);
            *reinterpret_cast<float4*>(&reg_b[4]) = *reinterpret_cast<const float4*>(&Bs[k][thread_col + 4]);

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

    // Vectorized float4 stores when aligned, scalar fallback on boundary tiles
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

void launch_hip_k5_vec_pad(const float* dA, const float* dB, float* dC, int n) {
    dim3 block((BM / TM) * (BN / TN), 1, 1); // 256 threads
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM, 1);
    hipLaunchKernelGGL(gemm_k5_vec_pad_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
