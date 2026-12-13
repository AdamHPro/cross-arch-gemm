# Cross-Architecture Notes: NVIDIA Blackwell (Warp 32) vs AMD CDNA3 (Wavefront 64)

Running the exact same GEMM kernels on an **NVIDIA RTX 5080 (Blackwell, `sm_120`)** and an **AMD Instinct MI300X (CDNA3, `gfx942`)** highlights concrete microarchitectural differences that directly affect kernel tuning.

| Architectural Property | NVIDIA RTX 5080 (`sm_120`) | AMD Instinct MI300X (`gfx942`) | Impact on GEMM Code |
| :--- | :--- | :--- | :--- |
| **Execution Unit / SIMT Width** | **Warp = 32 lanes** | **Wavefront = 64 lanes** | Full horizontal coalescence requires `blockDim.x >= 32` on NVIDIA, but **`>= 64` on CDNA3**. |
| **Compute Units** | 84 SMs (consumer) | 304 CUs across 8 XCDs (datacenter) | MI300X needs larger grids / wave counts to saturate all 304 CUs. |
| **On-Chip Scratchpad** | Shared Memory (up to 100 KB/SM, 32 banks) | **LDS** (64 KB/CU, 32 banks) | Double-buffered `128×128×16` tiles (~33.8 KB) fit inside 64 KB LDS (1–2 blocks/CU). |
| **Memory Subsystem** | GDDR7 (~960 GB/s) | **192 GB HBM3 (5.3 TB/s)** | Memory-bound kernels (`K0`–`K2`) scale much higher on MI300X thanks to >5× bandwidth. |
| **Matrix Acceleration** | Tensor Cores (`wmma` / `mma.sync`) | **Matrix Cores (`v_mfma_*`)** | CDNA3 `v_mfma_f32_16x16x16f16` operates cooperatively across all **64 lanes** of a wavefront. |
| **Register File** | 64K 32-bit regs / SM | 512 KB VGPR + AGPR / CU (dedicated Accumulator VGPRs) | CDNA3's separate **AGPRs** let MFMA accumulators live outside standard VGPRs, reducing register spilling. |

## Concrete Example from Our Benchmarks

On the RTX 5080 (`K2`/`K3` shared-memory kernel), **`16×16` blocks (256 threads) beat `32×32` blocks (1024 threads)** by +11.7% (5,056 vs 4,526 GFLOPS). Why? Because a Blackwell SM holds at most 1,536 threads:
- With `32×32` (1,024 threads), only **1 block** fits per SM — when it hits `__syncthreads()`, the entire SM stalls.
- With `16×16` (256 threads), **6 blocks** fit per SM — other blocks keep issuing instructions while one block waits at a barrier.

On CDNA3 (Wavefront 64), `16×16` splits each 64-lane wavefront across **4 rows** of the tile (partial coalescence), whereas `32×32` spans only 2 rows and `64×8` keeps an entire wavefront on 1 row. Testing both block geometries directly on MI300X shows how the **occupancy vs coalescence** trade-off shifts when wavefront width doubles from 32 to 64.
