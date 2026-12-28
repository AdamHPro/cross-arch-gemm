# cross-arch-gemm

[![CI](https://github.com/AdamHPro/cross-arch-gemm/actions/workflows/ci.yml/badge.svg)](https://github.com/AdamHPro/cross-arch-gemm/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![Arm64 NEON](https://img.shields.io/badge/CPU-Arm64%20NEON-0091BD)
![NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%2F%20cuBLAS-76B900)

A clean, readable **C++20 + CUDA** benchmark lab optimizing dense matrix multiplication ($C = A \times B$, row-major, $N = 4096$) across **Arm64 CPUs** and **NVIDIA GPUs** under one unified validation and timing protocol:

- **CPU (Arm64 / Armv9):** Apple M4 (10 cores) — from naive `i-j-k` to a hand-written **Arm64 NEON `4×8` packed micro-kernel** vs Apple Accelerate / OpenBLAS.
- **GPU (NVIDIA CUDA & cuBLAS):** Hand-written CUDA kernels (`K0` 1D + vertical coalescence collapse, `K1` 2D blocks, `K3` shared memory with zero-padded boundary handling) compared against **`cuBLAS` FP32** and **`cuBLAS` FP16 Tensor Cores**, across **NVIDIA A100 (Ampere `sm_80`, HBM2e)**, **RTX 5080 (Blackwell `sm_120`)**, and **RTX 2080 Ti (Turing `sm_75`)**.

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

### 2. GPU — NVIDIA CUDA Baselines (RTX 5080 Blackwell & RTX 2080 Ti Turing, $N = 4096$, FP32)

| Device | Kernel | Best Block | Kernel GFLOPS | Total GFLOPS (incl. PCIe) | Key Observation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| RTX 2080 Ti | `k0_1d_vertical` | `1024×1` | 17.8 | — | Non-coalesced $A$ + L1 thrashing (**18× slower**) |
| RTX 2080 Ti | `k0_1d_horizontal` | `1024×1` | 323.8 | 301.3 | 7.9× vs Xeon 8-thread OpenMP (40.8 GFLOPS) |
| RTX 5080 | `k0_1d` | `1024×1` | 2,364.6 | 2,083.8 | Full warp plateau begins at `BSX = 32` |
| RTX 5080 | `k1_2d` | `64×8` | 3,835.8 | 3,160.2 | 1.6× over `k0` via L1 cache reuse |
| RTX 5080 | `k3_shm_zero_pad` | `32×32` | 4,526.5 | 3,582.9 | Only 1 block/SM (1,024 threads) stalls on `__syncthreads()` |
| RTX 5080 | `k3_shm_zero_pad` | `16×16` | **5,056.4** | 3,925.3 | Higher SM occupancy (6 blocks/SM) beats `32×32` (+11.7%) |

![NVIDIA RTX CUDA Baselines](figures/nvidia_rtx_baselines.png)

---

### 3. GPU — NVIDIA A100 (Ampere Datacenter `sm_80`, HBM2e) — CUDA vs cuBLAS & Tensor Cores

Run the exact same kernels + vendor libraries (`cublasSgemm` FP32 & `cublasGemmEx` FP16 Tensor Cores — up to 312 TFLOPS dense peak) on an **NVIDIA A100** (e.g. Google Colab A100 runtime) with one command:

```bash
./scripts/run_cuda_a100.sh
python3 analysis/plot_benchmarks.py
python3 analysis/plot_roofline.py
```

This generates `results/nvidia_a100/a100_ampere_4096.csv`, `figures/a100_cuda_progression.png`, `figures/nvidia_cross_gen.png` (Ampere Datacenter vs Blackwell), and `figures/roofline_a100.png`.

---

## Quick Start

### CPU (macOS Arm64 / Linux)
```bash
make cpu
./build/gemm_cpu --size 1025 --runs 1          # Non-multiple boundary validation
./scripts/run_cpu_bench.sh                     # Full N=1024 and N=4096 suite
```

### GPU (NVIDIA CUDA — A100 `sm_80` or any CUDA GPU via `ARCH=sm_XX`)
```bash
make cuda ARCH=sm_80
./build/gemm_cuda --target cuda --size 1025 --runs 1
./build/gemm_cuda --target cuda --size 4096 --runs 5 --csv results/nvidia_a100/a100_ampere_4096.csv
```

---

## Technical Notes

- [`docs/OPTIMIZATION_JOURNEY.md`](docs/OPTIMIZATION_JOURNEY.md) — Why each CPU and CUDA optimization step works (coalescence, L1/L2 caches, SM occupancy, shared memory, cuBLAS row-major trick, FP16 Tensor Cores).
- [`docs/ARM_CPU_OPTIMIZATION.md`](docs/ARM_CPU_OPTIMIZATION.md) — Cache blocking, panel packing, Arm64 NEON `4×8` register layout, and NEON vs AMX/SME.
