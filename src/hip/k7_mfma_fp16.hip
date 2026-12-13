#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// K7: CDNA3 Matrix Core GEMM using v_mfma_f32_16x16x16f16 (FP16 inputs -> FP32 accum).
//
// Each thread block has 256 threads = 4 wavefronts (64 lanes each), arranged as a
// 2x2 grid of wavefronts. Each wavefront computes a 32x32 output tile via a 2x2 grid
// of 16x16x16 MFMA instructions -> total block tile: BM=64, BN=64, BK=16.
//
// Why this matters on MI300X:
//   FP32 VALU throughput is ~80-160 TFLOPS, whereas FP16 Matrix Cores push past
//   1,300 TFLOPS — unlocking an order of magnitude higher compute ceiling.
namespace {
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int PAD = 4;

using half4_vec = _Float16 __attribute__((ext_vector_type(4)));
using float4_vec = float __attribute__((ext_vector_type(4)));
} // namespace

__global__ __launch_bounds__(256)
void gemm_k7_mfma_fp16_kernel(const __half* __restrict__ A,
                              const __half* __restrict__ B,
                              float* __restrict__ C,
                              int n) {
#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
    defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
    __shared__ _Float16 As[BM][BK + PAD];
    __shared__ _Float16 Bs[BK][BN + PAD];

    int tid = threadIdx.x;          // 0 .. 255
    int wave_id = tid / 64;         // 0 .. 3
    int lane = tid & 63;            // 0 .. 63
    int lane_i = lane % 16;         // 0 .. 15
    int lane_g = lane / 16;         // 0 .. 3 (4 groups of 4 elements)

    int wave_row = (wave_id / 2) * 32; // 0 or 32
    int wave_col = (wave_id % 2) * 32; // 0 or 32

    int c_row_base = blockIdx.y * BM;
    int c_col_base = blockIdx.x * BN;

    // 2x2 grid of 16x16 MFMA accumulators per wavefront (32x32 output per wave)
    float4_vec acc[2][2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc[wm][wn] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Loading coordinates: A tile = 64x16 = 1024 halfs (4/thread), B tile = 16x64 = 1024 halfs (4/thread)
    int a_row = tid / 4;        // 0 .. 63
    int a_col = (tid % 4) * 4;  // 0, 4, 8, 12
    int b_row = tid / 16;       // 0 .. 15
    int b_col = (tid % 16) * 4; // 0, 4, ..., 60

    for (int k0 = 0; k0 < n; k0 += BK) {
        int g_a_row = c_row_base + a_row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int g_a_col = k0 + a_col + i;
            As[a_row][a_col + i] = (g_a_row < n && g_a_col < n)
                                       ? static_cast<_Float16>(A[static_cast<size_t>(g_a_row) * n + g_a_col])
                                       : static_cast<_Float16>(0.0f);
        }

        int g_b_row = k0 + b_row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int g_b_col = c_col_base + b_col + i;
            Bs[b_row][b_col + i] = (g_b_row < n && g_b_col < n)
                                       ? static_cast<_Float16>(B[static_cast<size_t>(g_b_row) * n + g_b_col])
                                       : static_cast<_Float16>(0.0f);
        }

        __syncthreads();

        // Load 2 A fragments and 2 B fragments per wavefront, then run 4 MFMAs
        half4_vec a_frag[2];
        half4_vec b_frag[2];

        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            int r = wave_row + wm * 16 + lane_i;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a_frag[wm][i] = As[r][lane_g * 4 + i];
            }
        }

        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            int c = wave_col + wn * 16 + lane_i;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                b_frag[wn][i] = Bs[lane_g * 4 + i][c];
            }
        }

        // Passing (b_frag, a_frag) gives row-major D[row = lane_i][col = 4*lane_g + i]
        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                acc[wm][wn] = __builtin_amdgcn_mfma_f32_16x16x16f16(
                    b_frag[wn], a_frag[wm], acc[wm][wn], 0, 0, 0);
            }
        }

        __syncthreads();
    }

    // Store row-major 4-element vectors back to C
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        int out_row = c_row_base + wave_row + wm * 16 + lane_i;
        if (out_row >= n) continue;

        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            int out_col_base = c_col_base + wave_col + wn * 16 + lane_g * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (out_col_base + i < n) {
                    C[static_cast<size_t>(out_row) * n + out_col_base + i] = acc[wm][wn][i];
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)n;
#endif
}

void launch_hip_k7_mfma_fp16(const __half* dA, const __half* dB, float* dC, int n) {
    dim3 block(256, 1, 1); // 4 wavefronts
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM, 1);
    hipLaunchKernelGGL(gemm_k7_mfma_fp16_kernel, grid, block, 0, 0, dA, dB, dC, n);
}
