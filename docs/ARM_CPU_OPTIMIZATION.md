# Arm64 CPU GEMM Optimization Notes (Apple M4)

This document summarizes the CPU optimization path implemented in `src/cpu/cpu_gemm.cpp` and `src/cpu/cpu_neon_kernel.cpp`, directly applicable to Arm64 / AArch64 HPC processors (such as **Arm Neoverse / SiPearl Rhea** and **Apple Silicon**).

## 1. The L2 Cache Spill Effect ($N = 1024$ vs $N = 4096$)

On the Apple M4 (10 cores), a single $1024 \times 1024$ FP32 matrix takes **4 MB** and fits inside the L2 cache. At $N = 4096$, each matrix takes **64 MB** (192 MB total) and spills into main memory:

- `cpu_v2_mt` (multi-threaded `i-k-j`) achieves **165.2 GFLOPS** at $N = 1024$, then **collapses to 90.9 GFLOPS (-45%)** at $N = 4096$ because all 10 cores continuously re-stream $B$ from DRAM.
- Naive `64×64` loop tiling (`cpu_v3_tiled`) barely recovers (91.7 GFLOPS) because reading un-packed tiles of $B$ still causes strided cache-line evictions and prevents clean register accumulation.

## 2. BLIS-Style Packing + Hand-Written Arm64 NEON `4×8` Micro-Kernel (`cpu_v4_neon`)

To keep the SIMD pipelines fed regardless of matrix size, `cpu_v4_neon` combines three techniques:

1. **Three-level cache blocking (`MC = 64, KC = 256, NC = 256`):** Each `KC × NC` slice of $B$ is only **256 KB**, staying hot in L2 while all threads compute across rows of $A$.
2. **Contiguous panel packing of $B$ (`pack_panel_b`):** Before the inner loop, `B[k0..k0+kb, j0..j0+nb]` is rearranged into contiguous `NR = 8`-wide strips. Inside the hot loop, every `vld1q_f32` load is strictly sequential (zero stride, zero TLB thrashing, hardware prefetcher friendly).
3. **`4×8` NEON register blocking (`microkernel_4x8_neon`):**
   - Arm64 provides **32 128-bit NEON vector registers** (`v0`–`v31`).
   - We pin a `4×8` tile of $C$ in **8 accumulator registers** (`c00..c31`), load 2 vectors of $B$ (`b0`, `b1`), and execute **8 `vfmaq_n_f32` instructions** (32 FLOPs) per `k`-step without touching memory for $C$.
   - Result: throughput jumps to **288.6 GFLOPS at $N = 4096$** — **3.2× faster than `cpu_v2_mt`** and **~107× faster than naive `i-j-k`**, with zero slowdown when scaling from $N=1024$ to $N=4096$.

## 3. Why Apple Accelerate Reaches 1,724 GFLOPS (NEON vs AMX/SME)

Pure Arm64 NEON across the M4's heterogeneous cores (4 Performance + 6 Efficiency cores) tops out around ~300–350 GFLOPS in FP32, meaning `cpu_v4_neon` already extracts **~80%+ of pure NEON hardware throughput**. Apple Accelerate reaches 1,724 GFLOPS because macOS dispatches `cblas_sgemm` to Apple's dedicated **AMX / Arm SME (Scalable Matrix Extension)** matrix engine — the CPU equivalent of AMD Matrix Cores (`MFMA`) and NVIDIA Tensor Cores.
