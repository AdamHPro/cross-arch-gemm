# GEMM Optimization Journey (Why Each Step Works)

Dense matrix multiplication $C = A \times B$ on $N \times N$ matrices performs $2N^3$ FLOPs while touching only $3N^2$ elements. For $N = 4096$ in FP32, that is **137.4 GFLOPs** on **192 MB** of data — an ideal theoretical arithmetic intensity of:

$$I_{\text{ideal}} = \frac{2N^3}{3N^2 \cdot 4\text{ B}} = \frac{N}{6} \approx 683 \text{ FLOP/byte}$$

Naive kernels fall far short of this ceiling because they reload the same elements from RAM/VRAM over and over. Each step in this repository removes one concrete hardware bottleneck.

---

## 1. CPU Progression (`src/cpu/`)

| Step | Kernel | Bottleneck Removed | Mechanism |
| :--- | :--- | :--- | :--- |
| **v0** | `cpu_v0_naive` (`i-j-k`) | Baseline | Column-wise traversal of $B$ (stride $N$) triggers L1/L2 cache misses on nearly every load (2.7 GFLOPS at $N=1024$). |
| **v1** | `cpu_v1_ikj` | Strided memory access | Reordering loops to `i-k-j` makes $B[k, :]$ and $C[i, :]$ contiguous, enabling hardware prefetching and compiler auto-vectorization (12× faster). |
| **v2** | `cpu_v2_mt` | Single-core limit | Parallelizes outer row loop across all 10 Arm64 cores. Fast at $N=1024$ (165 GFLOPS), but drops **-45%** at $N=4096$ (91 GFLOPS) when $B$ (64 MB) spills out of L2 cache. |
| **v3** | `cpu_v3_tiled` | L2 cache capacity | Splits loops into `64×64×64` blocks, though without packing or register blocking it barely improves over `v2_mt`. |
| **v4** | `cpu_v4_neon` | Cache thrashing & register reuse | **BLIS-style `MC=64, KC=256, NC=256` blocking + contiguous `NR=8` packing of $B$ + hand-written Arm64 NEON `4×8` micro-kernel** (8 vector accumulators in `v0–v7`). Reaches **288.6 GFLOPS** at $N=4096$ (3.2× over `v2_mt`). |
| **Ref** | `cpu_blas` | Pure SIMD ceiling | Apple Accelerate dispatches to Apple's dedicated **AMX/SME matrix unit** (1,724 GFLOPS). |

---

## 2. NVIDIA CUDA Progression (`src/cuda/`)

| Step | Kernel | Bottleneck Removed | Mechanism |
| :--- | :--- | :--- | :--- |
| **K0 (vert.)** | `cuda_k0_vertical` | Coalescence anti-pattern | Swapping `row` and `col` forces each 32-thread warp to read 32 separate rows of $A$ (stride $N$) — measured **18× slower** on RTX 2080 Ti (17.8 vs 323.8 GFLOPS). |
| **K0** | `cuda_k0_1d` | Memory coalescence | Horizontal 1D blocks keep `B[k, col]` reads and `C[row, col]` writes coalesced, while `A[row, k]` broadcasts across the warp. Performance climbs until `BSX = 32` (one full warp), then plateaus (2.36 TFLOPS on RTX 5080). |
| **K1** | `cuda_k1_2d` | L1 cache locality | 2D blocks (`64×8` keeps `blockDim.x >= 32` for full warp coalescence) share rows of $A$ and columns of $B$ inside L1 (3.84 TFLOPS on RTX 5080, 1.6× over K0). |
| **K3** | `cuda_k3_shared` | Global VRAM traffic | Loads `TILE×TILE` sub-matrices into fast on-chip Shared Memory, cutting global reads by `TILE×`. Zero-padded boundary checks keep all threads hitting `__syncthreads()` safely on arbitrary sizes (`1025`, `4097`). On RTX 5080, **`16×16` (5.06 TFLOPS) beats `32×32` (4.53 TFLOPS)** because 6 smaller blocks fit per SM instead of 1, hiding barrier stalls. |
| **cuBLAS FP32** | `cuda_cublas_fp32` | Hand-tuned register tiling & pipelining | Vendor `cublasSgemm` uses multi-level register tiling, vectorized loads, and software pipelining to approach the FP32 CUDA Core hardware roof. |
| **cuBLAS FP16 TC** | `cuda_cublas_fp16_tc` | FP32 scalar FMA ceiling | `cublasGemmEx` (`CUDA_R_16F` inputs, `CUBLAS_COMPUTE_32F` accumulation, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`) unlocks dedicated **Tensor Cores**, jumping far beyond the FP32 peak. |

---

## 3. Practical Engineering Details

- **Row-major `cuBLAS` with zero transpose:** `cuBLAS` uses column-major storage. Since $C = A \cdot B \iff C^T = B^T \cdot A^T$, and a row-major buffer *is* already its transposed column-major view, calling `cublasSgemm(..., dB, N, dA, N, ..., dC, N)` computes row-major $A \cdot B$ directly.
- **Why FP16 uses bounded `[-1, 1]` initialization:** The deterministic FP32 init (`B[i][j] = 1e-4 * i * N`) grows up to ~1,677 at $N = 4096$, so dot products exceed $10^7$ and immediately overflow FP16's maximum finite value (`65,504`). We therefore validate FP16 Tensor Cores on deterministic uniform `[-1, 1]` matrices using relative L2 error ($\|C - C_{\text{ref}}\|_2 / \|C_{\text{ref}}\|_2 < 10^{-2}$).
- **Steady-state vs end-to-end PCIe timing (`--e2e`):** On fast GPUs, `cublasGemmEx` at $N = 4096$ completes in a few milliseconds, which is comparable to copying 192 MB over PCIe. Reporting both steady-state `cudaEventRecord` kernel time and pinned H2D + Kernel + D2H transfer bandwidth separates compute performance from host-device overhead.
