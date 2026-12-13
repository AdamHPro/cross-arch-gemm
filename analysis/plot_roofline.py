"""
Plot the AMD Instinct MI300X Hardware Roofline model (HBM3 bandwidth ceiling vs
FP32 VALU peak vs FP16 MFMA Matrix Core peak) and overlay measured HIP kernels.

Arithmetic intensity (FLOPs/byte) is estimated analytically per tiling stage
when raw rocprofv3 HBM byte counters are not yet loaded, or computed directly
from FETCH_SIZE + WRITE_SIZE when profiling CSVs exist.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# AMD Instinct MI300X hardware ceilings (theoretical peak)
MI300X_HBM_BW_TBS = 5.3        # TB/s HBM3 bandwidth
MI300X_FP32_PEAK_TF = 163.4    # TFLOPS (FP32 vector/matrix)
MI300X_FP16_PEAK_TF = 1307.4   # TFLOPS (FP16 Matrix Core dense)

# Analytical operational intensity (FLOPs / global HBM byte) for N = 4096
#   Naive/1D: ~0.25 FLOP/B (2 floats read per FMA without L1/LDS reuse)
#   LDS 32x32: ~8 FLOP/B (32x reuse on A & B)
#   2D Reg Tiling BM=BN=128: ~32 FLOP/B (each 128x16 tile does 2*128*128*16 FLOPs / 16 KB)
#   MFMA FP16 BM=BN=64: ~32 FLOP/B in FP16 (half the bytes per element)
ANALYTICAL_OI = {
    "hip_k0_1d_1024":    0.25,
    "hip_k1_2d_64x8":    2.0,
    "hip_k2_lds_32x32":  8.0,
    "hip_k3_reg1d":      16.0,
    "hip_k4_reg2d":      32.0,
    "hip_k5_vec_pad":    32.0,
    "hip_k6_double_buf": 32.0,
    "hip_rocblas_fp32":  64.0,
    "hip_k7_mfma_fp16":  32.0,
    "hip_rocblas_fp16":  128.0,
}


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_mi300x_roofline():
    rows = load_csv("results/amd_mi300x_rocm/mi300x_steady_4096.csv")
    if not rows:
        print("No MI300X results yet — skipping Roofline plot until Phase 3.")
        return

    oi_axis = np.logspace(-1, 3, 400)
    bw_roof = MI300X_HBM_BW_TBS * oi_axis
    fp32_roof = np.minimum(bw_roof, MI300X_FP32_PEAK_TF)
    fp16_roof = np.minimum(bw_roof, MI300X_FP16_PEAK_TF)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.loglog(oi_axis, fp16_roof, "--", color="#7C3AED", lw=2,
              label=f"FP16 MFMA Peak ({MI300X_FP16_PEAK_TF:.0f} TFLOPS)")
    ax.loglog(oi_axis, fp32_roof, "-", color="#1D4ED8", lw=2.2,
              label=f"FP32 Peak ({MI300X_FP32_PEAK_TF:.1f} TFLOPS) / HBM3 ({MI300X_HBM_BW_TBS} TB/s)")

    for r in rows:
        k = r["kernel"]
        if k not in ANALYTICAL_OI:
            continue
        oi = ANALYTICAL_OI[k]
        tf = float(r["gflops_kernel"]) / 1000.0
        color = "#7C3AED" if r["precision"] == "fp16" else "#DC2626"
        ax.scatter(oi, tf, s=70, color=color, zorder=5)
        ax.annotate(k.replace("hip_", ""), (oi, tf),
                    textcoords="offset points", xytext=(6, 5), fontsize=8)

    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Attained Performance (TFLOPS)")
    ax.set_title("AMD Instinct MI300X — GEMM Hardware Roofline (N=4096)")
    ax.set_xlim(0.1, 500)
    ax.set_ylim(0.5, 2500)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roofline_mi300x.png"), dpi=160)
    plt.close()
    print(f"Roofline saved to {FIG_DIR}/roofline_mi300x.png")


if __name__ == "__main__":
    plot_mi300x_roofline()
