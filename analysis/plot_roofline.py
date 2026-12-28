"""
Plot the NVIDIA L4 (Ada Lovelace, sm_89) Hardware Roofline model
(300 GB/s GDDR6 bandwidth roof, 30.3 TFLOPS FP32 CUDA Core peak,
121 TFLOPS FP16 dense Tensor Core peak) and overlay measured CUDA kernels.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# NVIDIA L4 (Ada Lovelace, sm_89) theoretical hardware ceilings
L4_BW_TBS = 0.300          # 300 GB/s GDDR6 bandwidth
L4_FP32_PEAK_TF = 30.3     # TFLOPS (FP32 CUDA Cores)
L4_FP16_TC_PEAK_TF = 121.0 # TFLOPS (FP16 dense Tensor Cores, FP32 accum)

# Analytical operational intensity (FLOPs / global memory byte) at N = 4096
ANALYTICAL_OI = {
    "cuda_k0_vertical_1024": 0.12,
    "cuda_k0_1d_1024":       0.25,
    "cuda_k1_2d_64x8":       2.0,
    "cuda_k3_shared_16x16":  4.0,
    "cuda_k3_shared_32x32":  8.0,
    "cuda_cublas_fp32":      128.0,
    "cuda_cublas_fp16_tc":   512.0,
}


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_l4_roofline():
    rows = load_csv("results/nvidia_l4/l4_ada_4096.csv")
    if not rows:
        print("No NVIDIA L4 results yet — run scripts/run_cuda_l4.sh on Colab first.")
        return

    oi_axis = np.logspace(-1, 3.2, 400)
    bw_roof = L4_BW_TBS * oi_axis
    fp32_roof = np.minimum(bw_roof, L4_FP32_PEAK_TF)
    fp16_roof = np.minimum(bw_roof, L4_FP16_TC_PEAK_TF)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.loglog(oi_axis, fp16_roof, "--", color="#7C3AED", lw=2,
              label=f"FP16 Tensor Core Peak ({L4_FP16_TC_PEAK_TF:.0f} TFLOPS)")
    ax.loglog(oi_axis, fp32_roof, "-", color="#1D4ED8", lw=2.2,
              label=f"FP32 Peak ({L4_FP32_PEAK_TF:.1f} TFLOPS) / GDDR6 ({L4_BW_TBS*1000:.0f} GB/s)")

    for r in rows:
        k = r["kernel"]
        if k not in ANALYTICAL_OI:
            continue
        oi = ANALYTICAL_OI[k]
        tf = float(r["gflops_kernel"]) / 1000.0
        color = "#7C3AED" if r["precision"] == "fp16" else ("#0EA5E9" if "cublas" in k else "#16A34A")
        ax.scatter(oi, tf, s=75, color=color, zorder=5)
        ax.annotate(k.replace("cuda_", ""), (oi, tf),
                    textcoords="offset points", xytext=(6, 5), fontsize=8.5)

    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Attained Performance (TFLOPS)")
    ax.set_title("NVIDIA L4 (Ada Lovelace) — GEMM Hardware Roofline (N=4096)")
    ax.set_xlim(0.08, 1200)
    ax.set_ylim(0.05, 220)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roofline_l4.png"), dpi=160)
    plt.close()
    print(f"Roofline saved to {FIG_DIR}/roofline_l4.png")


if __name__ == "__main__":
    plot_l4_roofline()
