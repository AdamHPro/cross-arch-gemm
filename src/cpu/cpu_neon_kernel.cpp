#include "cpu_kernels.hpp"

#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// v4: BLIS-style cache-blocked GEMM with panel packing and a hand-written
// Arm64 NEON 4x8 register-blocked micro-kernel (8 vector accumulators in v0..v7).
//
// Why this is fast:
//   1. Packing B into contiguous 8-wide strips eliminates strided loads & TLB misses.
//   2. Holding a 4x8 tile of C in 8 NEON registers reuses each loaded A/B element
//      multiple times before writing back to memory.
//   3. Parallelizing over MC-sized row blocks scales cleanly across all Arm64 cores.

namespace {

constexpr int MC = 64;
constexpr int KC = 256;
constexpr int NC = 256;
constexpr int MR = 4;
constexpr int NR = 8;

// Pack a (kb x nb) slice of B into contiguous (kb x NR) micro-panels,
// zero-padding the last panel if nb is not a multiple of NR.
void pack_panel_b(const float* B, int n, int k0, int kb, int j0, int nb, float* dst) {
    for (int j = 0; j < nb; j += NR) {
        int cols = std::min(NR, nb - j);
        for (int k = 0; k < kb; ++k) {
            const float* src = B + static_cast<size_t>(k0 + k) * n + (j0 + j);
            for (int c = 0; c < cols; ++c) dst[c] = src[c];
            for (int c = cols; c < NR; ++c) dst[c] = 0.0f;
            dst += NR;
        }
    }
}

#if defined(__aarch64__)
// Arm64 NEON 4x8 micro-kernel: C[0..3, 0..7] += A[0..3, 0..kb-1] * B_packed[0..kb-1, 0..7]
inline void microkernel_4x8_neon(int kb,
                                 const float* a0, const float* a1,
                                 const float* a2, const float* a3,
                                 const float* bp,
                                 float* C, int n) {
    float32x4_t c00 = vld1q_f32(C + 0 * n);
    float32x4_t c01 = vld1q_f32(C + 0 * n + 4);
    float32x4_t c10 = vld1q_f32(C + 1 * n);
    float32x4_t c11 = vld1q_f32(C + 1 * n + 4);
    float32x4_t c20 = vld1q_f32(C + 2 * n);
    float32x4_t c21 = vld1q_f32(C + 2 * n + 4);
    float32x4_t c30 = vld1q_f32(C + 3 * n);
    float32x4_t c31 = vld1q_f32(C + 3 * n + 4);

    for (int k = 0; k < kb; ++k) {
        float32x4_t b0 = vld1q_f32(bp);
        float32x4_t b1 = vld1q_f32(bp + 4);
        bp += NR;

        c00 = vfmaq_n_f32(c00, b0, a0[k]);
        c01 = vfmaq_n_f32(c01, b1, a0[k]);
        c10 = vfmaq_n_f32(c10, b0, a1[k]);
        c11 = vfmaq_n_f32(c11, b1, a1[k]);
        c20 = vfmaq_n_f32(c20, b0, a2[k]);
        c21 = vfmaq_n_f32(c21, b1, a2[k]);
        c30 = vfmaq_n_f32(c30, b0, a3[k]);
        c31 = vfmaq_n_f32(c31, b1, a3[k]);
    }

    vst1q_f32(C + 0 * n, c00);
    vst1q_f32(C + 0 * n + 4, c01);
    vst1q_f32(C + 1 * n, c10);
    vst1q_f32(C + 1 * n + 4, c11);
    vst1q_f32(C + 2 * n, c20);
    vst1q_f32(C + 2 * n + 4, c21);
    vst1q_f32(C + 3 * n, c30);
    vst1q_f32(C + 3 * n + 4, c31);
}
#endif

// Portable fallback for non-full edge tiles (or x86_64 hosts).
inline void microkernel_edge(int rows, int cols, int kb,
                             const float* A_block, int lda,
                             const float* bp,
                             float* C_block, int ldc) {
    for (int k = 0; k < kb; ++k) {
        const float* b_row = bp + static_cast<size_t>(k) * NR;
        for (int r = 0; r < rows; ++r) {
            float a_val = A_block[static_cast<size_t>(r) * lda + k];
            float* c_row = C_block + static_cast<size_t>(r) * ldc;
            for (int c = 0; c < cols; ++c) {
                c_row[c] += a_val * b_row[c];
            }
        }
    }
}

} // namespace

void cpu_gemm_v4_neon(const float* A, const float* B, float* C, int n, int threads) {
    std::memset(C, 0, static_cast<size_t>(n) * n * sizeof(float));

    int num_ic = (n + MC - 1) / MC;
    std::vector<float> packed_b(static_cast<size_t>(KC) * (NC + NR));

    for (int j0 = 0; j0 < n; j0 += NC) {
        int nb = std::min(NC, n - j0);

        for (int k0 = 0; k0 < n; k0 += KC) {
            int kb = std::min(KC, n - k0);
            pack_panel_b(B, n, k0, kb, j0, nb, packed_b.data());

            parallel_for(0, num_ic, threads, [&](int bi) {
                int i0 = bi * MC;
                int mb = std::min(MC, n - i0);

                for (int jr = 0; jr < nb; jr += NR) {
                    int cols = std::min(NR, nb - jr);
                    const float* bp = packed_b.data() + static_cast<size_t>(jr / NR) * kb * NR;

                    for (int ir = 0; ir < mb; ir += MR) {
                        int rows = std::min(MR, mb - ir);
                        const float* a_ptr = A + static_cast<size_t>(i0 + ir) * n + k0;
                        float* c_ptr = C + static_cast<size_t>(i0 + ir) * n + (j0 + jr);

#if defined(__aarch64__)
                        if (rows == MR && cols == NR) {
                            microkernel_4x8_neon(kb,
                                                 a_ptr + 0 * n, a_ptr + 1 * n,
                                                 a_ptr + 2 * n, a_ptr + 3 * n,
                                                 bp, c_ptr, n);
                        } else {
                            microkernel_edge(rows, cols, kb, a_ptr, n, bp, c_ptr, n);
                        }
#else
                        microkernel_edge(rows, cols, kb, a_ptr, n, bp, c_ptr, n);
#endif
                    }
                }
            });
        }
    }
}
