# cross-arch-gemm

A self-contained **C++20 / GPU** benchmark lab optimizing dense matrix multiplication ($C = A \times B$) from scratch across three distinct hardware architectures under a single, unified protocol:

- **CPU (Arm64 / Armv9):** Apple M4 (10 cores) — from naive `i-j-k` to a hand-written **Arm64 NEON `4×8` packed micro-kernel** vs Apple Accelerate / OpenBLAS.
- **AMD GPU (CDNA3, Wavefront 64):** AMD Instinct MI300X (**HIP / ROCm**) — from 1D naive kernels (`k0`) through LDS tiling, 2D register tiling, `float4` vectorization, LDS bank-conflict padding, double buffering (`k6`), and **CDNA3 Matrix Cores (`MFMA` FP16, `k7`)**, benchmarked against **`rocBLAS`** and **Triton**.
- **NVIDIA GPU (Archived Baselines, Warp 32):** RTX 5080 (Blackwell `sm_120`) and RTX 2080 Ti (Turing `sm_75`) measured under the exact same $N = 4096$ protocol (`results/metz_cuda_archive/`).

---

## Why This Project Exists

Standard university GPU labs usually stop at basic shared-memory tiling (`k2`/`k3`), which only reaches **~9% of peak hardware throughput** (5.06 TFLOPS on an RTX 5080). This project bridges the gap from textbook kernels to **hardware-aware performance engineering** on both **Arm64 CPUs** and **datacenter AMD GPUs**, keeping every kernel short, readable, and backed by numerical validation and hardware profiling.

---

## Key Results ($N = 4096$, Row-Major)

### 1. Apple M4 (Arm64, 10 Cores, FP32)

| Kernel | $N = 1024$ (fits in L2) | $N = 4096$ (spills L2) | Speedup vs `v1_ikj` ($N=4096$) | Max Rel. Error |
| :--- | :---: | :---: | :---: | :---: |
| `cpu_v0_naive` (`i-j-k`) | 2.7 GFLOPS | — | — | `0.00e+00` |
| `cpu_v1_ikj` (loop reorder) | 33.5 GFLOPS | 28.8 GFLOPS | 1.0× | `0.00e+00` |
| `cpu_v2_mt` (10 threads) | 165.2 GFLOPS | 90.9 GFLOPS | 3.2× | `0.00e+00` |
| `cpu_v3_tiled` (64×64 blocks) | 104.9 GFLOPS | 91.7 GFLOPS | 3.2× | `0.00e+00` |
| **`cpu_v4_neon` (4×8 NEON + B-packing)** | **272.5 GFLOPS** | **288.6 GFLOPS** | **10.0×** | **`0.00e+00`** |
| `cpu_blas` (Apple Accelerate AMX/SME) | 1,782.9 GFLOPS | 1,724.2 GFLOPS | 59.9× | reference |

![Apple M4 CPU GEMM Progression](figures/cpu_m4_progression.png)

> **Key takeaway:** At $N = 4096$, the 64 MB $B$ matrix overflows the M4 L2 cache, causing `cpu_v2_mt` to drop by 45% (165 → 91 GFLOPS). Packing $B$ into contiguous 8-wide strips and holding a `4×8` output tile in 8 NEON vector registers eliminates cache thrashing and **increases** throughput to **288.6 GFLOPS** (~3.2× faster than multi-threaded `i-k-j`).

---

### 2. Archived NVIDIA CUDA Baselines ($N = 4096$, FP32)

Measured on CentraleSupélec Metz cluster nodes (`dani12` RTX 5080 Blackwell & `tx-06` RTX 2080 Ti Turing):

| Device | Kernel | Best Block | Kernel GFLOPS | Total GFLOPS (incl. PCIe) | Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| RTX 2080 Ti | `k0_1d_vertical` | `1024×1` | 17.8 | — | Non-coalesced $A$ + L1 thrashing (**18× slower**) |
| RTX 2080 Ti | `k0_1d_horizontal` | `1024×1` | 323.8 | 301.3 | 7.9× vs Xeon 8-thread OpenMP (40.8 GFLOPS) |
| RTX 5080 | `k0_1d` | `1024×1` | 2,364.6 | 2,083.8 | Full warp plateau starts at `BSX = 32` |
| RTX 5080 | `k1_2d` | `64×8` | 3,835.8 | 3,160.2 | 1.6× over `k0` via L1 cache reuse |
| RTX 5080 | `k3_shm_zero_pad` | `16×16` | **5,056.4** | 3,925.3 | Higher SM occupancy beats `32×32` (4,526.5) |

![Archived Metz CUDA Baselines](figures/metz_cuda_archive.png)

---

### 3. AMD Instinct MI300X (CDNA3, HIP / ROCm, $N = 4096$)

All 8 HIP kernels (`k0` → `k7`), `rocBLAS` baselines, Triton comparison, and `rocprofv3` scripts are implemented and ready to execute on AMD Developer Cloud (`gfx942`). Results will populate `results/amd_mi300x_rocm/` and auto-generate `mi300x_progression.png`, `cross_arch_comparison.png`, and `roofline_mi300x.png`:

| Kernel | Precision | Technique | MI300X TFLOPS | % of `rocBLAS` |
| :--- | :---: | :--- | :---: | :---: |
| `hip_k0_1d_1024` | FP32 | 1D horizontal blocks (Metz K0 port) | *pending MI300X run* | — |
| `hip_k1_2d_64x8` | FP32 | 2D blocks aligned to Wavefront 64 | *pending MI300X run* | — |
| `hip_k2_lds_32x32` | FP32 | LDS tiling + boundary handling | *pending MI300X run* | — |
| `hip_k3_reg1d` | FP32 | 1D thread coarsening (`TM=8`) | *pending MI300X run* | — |
| `hip_k4_reg2d` | FP32 | 2D register tiling (`BM=BN=128, 8×8/thread`) | *pending MI300X run* | — |
| `hip_k5_vec_pad` | FP32 | `float4` loads + transposed/padded LDS | *pending MI300X run* | — |
| `hip_k6_double_buf` | FP32 | Double-buffered LDS software pipelining | *pending MI300X run* | — |
| `triton_fp32` | FP32 | Autotuned Triton DSL baseline | *pending MI300X run* | — |
| `hip_rocblas_fp32` | FP32 | Official AMD `rocBLAS` (`rocblas_sgemm`) | *pending MI300X run* | 100% |
| `hip_k7_mfma_fp16` | FP16→FP32 | CDNA3 Matrix Cores (`v_mfma_f32_16x16x16f16`) | *pending MI300X run* | — |
| `triton_fp16` | FP16→FP32 | Autotuned Triton FP16 baseline | *pending MI300X run* | — |
| `hip_rocblas_fp16` | FP16→FP32 | Official AMD `rocBLAS` (`rocblas_gemm_ex`) | *pending MI300X run* | 100% |

---

## Quick Start

### Run on CPU (macOS Arm64 / Linux x86-64 / Linux Arm64)
```bash
make cpu
./build/gemm_cpu --size 1025 --runs 1          # Boundary correctness test
./scripts/run_cpu_bench.sh                     # Full N=1024 and N=4096 benchmark suite
```

### Run on AMD Instinct MI300X (ROCm / HIP)
```bash
./scripts/run_mi300x_suite.sh                  # Build, validate (1024/1025/4097), benchmark + Triton
./scripts/run_mi300x_profile.sh                # Collect rocprofv3 hardware counters
python3 analysis/plot_benchmarks.py            # Regenerate all benchmark figures
python3 analysis/plot_roofline.py              # Generate MI300X Roofline plot
```

Or build inside the reproducible ROCm container:
```bash
docker build -f Dockerfile.rocm -t cross-arch-gemm .
docker run --device=/dev/kfd --device=/dev/dri --group-add video cross-arch-gemm
```

---

## Deep-Dive Documentation

- [`docs/OPTIMIZATION_JOURNEY.md`](docs/OPTIMIZATION_JOURNEY.md) — Step-by-step math (arithmetic intensity, cache reuse, LDS bank conflicts, double buffering, MFMA).
- [`docs/WARP32_VS_WAVEFRONT64.md`](docs/WARP32_VS_WAVEFRONT64.md) — Concrete architectural differences between NVIDIA Blackwell (RTX 5080) and AMD CDNA3 (MI300X).
- [`docs/ARM_CPU_OPTIMIZATION.md`](docs/ARM_CPU_OPTIMIZATION.md) — Cache hierarchy, panel packing, and Arm64 NEON register blocking (vs AMX/SME).
