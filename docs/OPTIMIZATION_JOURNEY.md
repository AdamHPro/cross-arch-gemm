# GEMM Optimization Journey (Why Each Step Works)

Dense matrix multiplication $C = A \times B$ on $N \times N$ matrices performs $2N^3$ FLOPs while touching only $3N^2$ elements. For $N = 4096$ in FP32, that is **137.4 GFLOPs** on **192 MB** of data — an ideal theoretical arithmetic intensity of:

$$I_{\text{ideal}} = \frac{2N^3}{3N^2 \cdot 4\text{ B}} = \frac{N}{6} \approx 683 \text{ FLOP/byte}$$

In practice, naive kernels never come close to 683 FLOP/byte because they reload the same elements from RAM/HBM over and over. Every optimization step in this repository moves the kernel **to the right on the Roofline model** (from memory-bound to compute-bound) and then **upward** toward peak hardware throughput.

---

## Part 1 — GPU Progression (HIP / ROCm on CDNA3)

| Step | Kernel | Bottleneck Addressed | Key Mechanism |
| :--- | :--- | :--- | :--- |
| **K0** | `k0_naive_1d` | Baseline & memory coalescence | Horizontal 1D blocks keep `B` reads and `C` writes contiguous across a wavefront. Swapping row/col (`k0_vertical`) broke coalescence and slowed RTX 2080 Ti by up to **18×**. |
| **K1** | `k1_2d_blocks` | L1 cache locality | 2D blocks (`64×8`) share rows of `A` and columns of `B` across neighboring threads in the same CU/SM, improving L1 hit rate (1.6× over K0 on RTX 5080). |
| **K2** | `k2_lds_tiled` | Global HBM traffic | Loads `TILE×TILE` sub-matrices into fast on-chip LDS/Shared Memory, reducing global reads by `TILE×`. Zero-padding handles arbitrary sizes (`1025`, `4097`) with negligible overhead. |
| **K3** | `k3_reg_tiling_1d` | LDS bandwidth ceiling | In K2, every single FMA still requires 2 LDS loads. Having each thread compute `TM=8` rows in VGPRs reuses each `B` value 8 times in registers. |
| **K4** | `k4_reg_tiling_2d` | Register-level arithmetic intensity | Each thread computes an `8×8` sub-tile in 64 VGPRs (`BM=BN=128, BK=16`). Every `k`-step performs **64 FMAs from only 16 LDS loads** (4 FLOPs per LDS read vs 1 in K2). |
| **K5** | `k5_vec_lds_pad` | Memory instruction count & LDS bank conflicts | Uses 128-bit `float4` global/LDS loads (4× fewer memory instructions), stores `As` transposed `[BK][BM+4]` for unit-stride LDS reads, and pads both tiles (`+4`) to break 32-bank LDS conflicts. |
| **K6** | `k6_double_buffer` | HBM latency & barrier stalls | Allocates two LDS buffers `[2][...]`: issues global `float4` loads for tile `t+1` into registers *before* running the outer product on tile `t`, overlapping HBM latency with FMA and cutting barriers from 2 to 1 per tile. |
| **K7** | `k7_mfma_fp16` | FP32 VALU hardware ceiling | Replaces scalar FMAs with CDNA3 hardware Matrix Cores (`__builtin_amdgcn_mfma_f32_16x16x16f16`, FP16 inputs + FP32 accumulation), jumping from the FP32 vector ceiling (~163 TFLOPS) toward the FP16 Matrix Core ceiling (~1,307 TFLOPS). |

---

## Part 2 — Numerical & Experimental Details Worth Knowing

- **Row-major `rocBLAS` without transposing:** `rocBLAS` assumes column-major storage. Since $C = A \cdot B \iff C^T = B^T \cdot A^T$, and a row-major buffer *is* already its column-major transpose, calling `rocblas_sgemm(..., dB, N, dA, N, ..., dC, N)` computes row-major $A \cdot B$ directly at zero extra cost.
- **Why FP16 uses bounded `[-1, 1]` init instead of Metz init:** The Metz deterministic formula `B[i][j] = 1e-4 * i * N` reaches ~1,677 at $N = 4096$, so dot products exceed $10^7$ and instantly overflow FP16's maximum finite value (`65,504`). We keep exact Metz init for FP32/FP64 parity and use deterministic uniform `[-1, 1]` for FP16 Matrix Core benchmarks.
- **Steady-state vs Metz end-to-end timing:** Metz measured `H2D + Kernel + D2H` via host timers. On a fast datacenter GPU (MI300X), a 4096×4096 FP16 kernel takes less than **0.3 ms** while copying 192 MB over PCIe takes several milliseconds. We therefore report both steady-state `hipEventRecord` kernel time and optional `--metz-mode` end-to-end bandwidth.
