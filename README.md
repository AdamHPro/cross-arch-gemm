# cross-arch-gemm

[![CI](https://github.com/AdamHPro/cross-arch-gemm/actions/workflows/ci.yml/badge.svg)](https://github.com/AdamHPro/cross-arch-gemm/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![Arm64 NEON](https://img.shields.io/badge/CPU-Arm64%20NEON-0091BD)
![NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%2F%20cuBLAS-76B900)

A clean, self-contained **C++20 + CUDA** benchmark lab optimizing dense matrix multiplication ($C = A \times B$, row-major, $N = 4096$) across **Arm64 CPUs** and **three generations of NVIDIA GPUs** under one unified validation and timing protocol:

- **CPU (Arm64 / Armv9):** Apple M4 (10 cores) — from naive `i-j-k` (**2.7 GFLOPS**) to a hand-written **Arm64 NEON `4×8` packed micro-kernel (288.6 GFLOPS)** vs Apple Accelerate AMX/SME (**1,724 GFLOPS**).
- **GPU (NVIDIA CUDA & cuBLAS):** Hand-written CUDA kernels (`K0` 1D + vertical coalescence collapse, `K1` 2D blocks, `K3` shared memory with zero-padded boundary handling) compared against **`cuBLAS` FP32 (18.45 TFLOPS)** and **`cuBLAS` FP16 Tensor Cores (74.78 TFLOPS)** across **NVIDIA L4 (Ada Lovelace `sm_89`)**, **RTX 5080 (Blackwell `sm_120`)**, and **RTX 2080 Ti (Turing `sm_75`)**.

![Cross-Architecture GEMM Summary](figures/linkedin_gemm_summary.png)

---

## Key Results ($N = 4096$, Row-Major)

### 1. CPU — Apple M4 (Arm64, 10 Cores, FP32)

| Kernel | $N = 1024$ (fits in L2) | $N = 4096$ (spills L2) | Speedup vs `v1_ikj` ($N=4096$) | Max Rel. Error |
| :--- | :---: | :---: | :---: | :---: |
| `cpu_v0_naive` (`i-j-k`) | 2.7 GFLOPS | — | — | `0.00e+00` |
| `cpu_v1_ikj` (loop reorder) | 33.5 GFLOPS | 28.8 GFLOPS | 1.0× | `0.00e+00` |
| `cpu_v2_mt` (10 threads) | 165.2 GFLOPS | 90.9 GFLOPS | 3.2× | `0.00e+00` |
| `cpu_v3_tiled` (64×64 blocks) | 104.9 GFLOPS | 91.7 GFLOPS | 3.2× | `0.00e+00` |
| **`cpu_v4_neon` (4×8 NEON + B-packing)** | **272.5 GFLOPS** | **288.6 GFLOPS** | **10.0×** | **`0.00e+00`** |
| `cpu_blas` (Apple Accelerate AMX/SME) | 1,782.9 GFLOPS | 1,724.2 GFLOPS | 59.9× | reference |

![Apple M4 CPU GEMM Progression](figures/cpu_m4_progression.png)

> **Takeaway:** At $N = 4096$, the 64 MB $B$ matrix overflows the M4 L2 cache, causing multi-threaded `i-k-j` to drop by **-45%** (165 → 91 GFLOPS). Packing $B$ into contiguous 8-wide strips and keeping a `4×8` output tile in 8 NEON registers eliminates cache thrashing and pushes pure Arm64 NEON throughput to **288.6 GFLOPS** (3.2× faster than `cpu_v2_mt`).

---

### 2. GPU — NVIDIA L4 (Ada Lovelace `sm_89`, $N = 4096$)

All kernels passed numerical validation on $N \in \{1024, 1025, 4096, 4097\}$ (`0.00e+00` relative error for FP32, `2.61e-4` L2 relative error for FP16 Tensor Cores):

| Kernel | Precision | Kernel Time | Kernel Perf | Speedup vs `K0` | End-to-End (incl. PCIe) | Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cuda_k0_vertical_1024` | FP32 | 904.2 ms | 152.0 GFLOPS | 0.22× (**4.5× slower**) | — | `0.00e+00` |
| `cuda_k0_1d_1024` | FP32 | 200.9 ms | 684.0 GFLOPS | 1.0× | 586.9 GFLOPS | `0.00e+00` |
| `cuda_k1_2d_32x32` | FP32 | 101.0 ms | 1,360.7 GFLOPS | 2.0× | 1,091.7 GFLOPS (`64×8`) | `0.00e+00` |
| `cuda_k3_shared_16x16` | FP32 | 79.1 ms | 1,737.3 GFLOPS | 2.5× | 1,257.5 GFLOPS | `0.00e+00` |
| `cuda_k3_shared_32x32` | FP32 | 71.1 ms | **1,933.2 GFLOPS** | **2.8×** | — | `0.00e+00` |
| **`cuda_cublas_fp32`** | **FP32** | **7.45 ms** | **18.45 TFLOPS** | **27.0×** | **5.84 TFLOPS** | `0.00e+00` |
| **`cuda_cublas_fp16_tc`** | **FP16→FP32** | **1.84 ms** | **74.78 TFLOPS** | **109.3×** | — | `2.61e-04` |

![NVIDIA L4 CUDA Progression](figures/l4_cuda_progression.png)

![NVIDIA L4 Hierarchical Roofline](figures/roofline_l4.png)

> **Three key takeaways from the L4 measurements:**
> 1. **Shared memory is only the beginning:** `K3` reaches **1.93 TFLOPS** (~10.5% of `cuBLAS` FP32). Reaching **18.45 TFLOPS** requires multi-level register tiling and software pipelining (`cuBLAS`), and **Tensor Cores** jump another **4.05×** to **74.78 TFLOPS** (**1.84 ms**).
> 2. **Ada's 48 MB L2 cache shows up on the Roofline:** `K0` and `K1` exceed the raw 300 GB/s GDDR6 slope because Ada Lovelace's large 48 MB L2 cache absorbs a significant share of matrix reads.
> 3. **PCIe becomes the real bottleneck once compute is fast:** Transferring 192 MB (`A, B, C`) over pinned PCIe takes **16.1 ms** (12.53 GB/s). For `K0` (218 ms) that is negligible, but for `cuBLAS` FP32 (7.44 ms) PCIe accounts for **68% of total runtime**, cutting effective end-to-end throughput from **18.47 → 5.84 TFLOPS**.

---

### 3. Cross-Generation GPU Comparison — Ada Lovelace (L4) vs Blackwell (RTX 5080) & Turing (RTX 2080 Ti)

| Device | Architecture | `K0` (1D) | `K1` (2D) | `K3` (`32×32`) | `K3` (`16×16`) | Best `K3` Tile |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| RTX 2080 Ti | Turing (`sm_75`) | 323.8 GF (17.8 GF vertical, **18× drop**) | — | — | — | — |
| NVIDIA L4 | Ada Lovelace (`sm_89`, 300 GB/s) | 684.0 GF | 1,360.7 GF | **1,933.2 GF** | 1,737.3 GF | **`32×32` (+11.3%)** |
| RTX 5080 | Blackwell (`sm_120`, 960 GB/s) | 2,364.6 GF | 3,835.8 GF | 4,526.5 GF | **5,056.4 GF** | **`16×16` (+11.7%)** |

![Ada Lovelace vs Blackwell Scaling](figures/nvidia_cross_gen.png)

> **Why the optimal tile size flips between L4 and RTX 5080:** On the bandwidth-constrained **L4** (300 GB/s GDDR6), `32×32` cuts global memory reads in half compared to `16×16` (32× reuse vs 16×), which outweighs the lower SM occupancy. On the high-bandwidth **RTX 5080** (~960 GB/s GDDR7), memory bandwidth is much less tight, so `16×16` wins by fitting **6 blocks/SM instead of 1** to hide `__syncthreads()` latency.

![NVIDIA RTX Baselines](figures/nvidia_rtx_baselines.png)

---

## Quick Start

### CPU (macOS Arm64 / Linux)
```bash
make cpu
./build/gemm_cpu --size 1025 --runs 1          # Non-multiple boundary validation
./scripts/run_cpu_bench.sh                     # Full N=1024 and N=4096 suite
```

### GPU (NVIDIA CUDA — L4 `sm_89` or any CUDA GPU via `ARCH=sm_XX`)
```bash
./scripts/run_cuda_l4.sh                       # Build, validate (1024/1025/4097), benchmark (4096)
python3 analysis/plot_benchmarks.py            # Regenerate all benchmark figures
python3 analysis/plot_roofline.py              # Regenerate NVIDIA L4 hierarchical Roofline
```

---

## Technical Notes

- [`docs/OPTIMIZATION_JOURNEY.md`](docs/OPTIMIZATION_JOURNEY.md) — Why each CPU and CUDA optimization step works (coalescence, L1/L2 caches, SM occupancy, shared memory, cuBLAS row-major trick, FP16 Tensor Cores, PCIe bottleneck).
- [`docs/ARM_CPU_OPTIMIZATION.md`](docs/ARM_CPU_OPTIMIZATION.md) — Cache blocking, panel packing, Arm64 NEON `4×8` register layout, and NEON vs AMX/SME.
