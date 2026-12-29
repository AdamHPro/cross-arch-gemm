"""
Plot the NVIDIA L4 (Ada Lovelace, sm_89) Hierarchical Hardware Roofline model:
  - GDDR6 DRAM bandwidth roof:  300 GB/s
  - 48 MB L2 cache roof:       ~3.0 TB/s (Ada Lovelace giant L2)
  - FP32 CUDA Core peak:       30.3 TFLOPS
  - FP16 Dense Tensor Core:    121.0 TFLOPS

Showing both GDDR6 and L2 ceilings illustrates why naive/1D kernels on L4
exceed raw GDDR6 bandwidth thanks to Ada's 48 MB L2 cache.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

L4_DRAM_BW_TBS = 0.300     # 300 GB/s GDDR6
L4_L2_BW_TBS = 3.0         # ~3 TB/s effective 48 MB L2 cache
L4_FP32_PEAK_TF = 30.3     # TFLOPS (FP32 CUDA Cores)
L4_FP16_TC_PEAK_TF = 121.0 # TFLOPS (FP16 dense Tensor Cores, FP32 accum)

# Analytical operational intensity (FLOPs / byte requested from memory/L2) at N = 4096
KERNEL_LAYOUT = {
    "cuda_k0_vertical_1024": (0.12, "k0_vertical",   (10, -6)),
    "cuda_k0_1d_1024":       (0.25, "k0_1d (1024)",  (10, -4)),
    "cuda_k1_2d_32x32":      (2.0,  "k1_2d (32x32)", (-55, 10)),
    "cuda_k3_shared_16x16":  (4.0,  "k3_shm 16x16",  (-12, 14)),
    "cuda_k3_shared_32x32":  (8.0,  "k3_shm 32x32",  (10, -10)),
    "cuda_cublas_fp32":      (128., "cuBLAS FP32",   (-28, -28)),
    "cuda_cublas_fp16_tc":   (512., "cuBLAS FP16 TC", (-78, -28)),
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

    oi_axis = np.logspace(-1.1, 3.2, 400)
    dram_roof = np.minimum(L4_DRAM_BW_TBS * oi_axis, L4_FP32_PEAK_TF)
    l2_fp32_roof = np.minimum(L4_L2_BW_TBS * oi_axis, L4_FP32_PEAK_TF)
    l2_fp16_roof = np.minimum(L4_L2_BW_TBS * oi_axis, L4_FP16_TC_PEAK_TF)

    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    ax.loglog(oi_axis, l2_fp16_roof, "--", color="#7C3AED", lw=2.0,
              label=f"FP16 Tensor Core Peak ({L4_FP16_TC_PEAK_TF:.0f} TFLOPS)")
    ax.loglog(oi_axis, l2_fp32_roof, "-", color="#0EA5E9", lw=2.0,
              label=f"L2 Cache Roof (~{L4_L2_BW_TBS:.0f} TB/s, 48 MB L2) / FP32 ({L4_FP32_PEAK_TF:.1f} TF)")
    ax.loglog(oi_axis, dram_roof, ":", color="#1D4ED8", lw=2.0,
              label=f"GDDR6 DRAM Roof ({L4_DRAM_BW_TBS*1000:.0f} GB/s)")

    for r in rows:
        k = r["kernel"]
        if k not in KERNEL_LAYOUT:
            continue
        oi, label, offset = KERNEL_LAYOUT[k]
        tf = float(r["gflops_kernel"]) / 1000.0
        color = "#EF4444" if "vertical" in k else (
            "#7C3AED" if r["precision"] == "fp16" else (
                "#0EA5E9" if "cublas" in k else "#16A34A"
            )
        )
        ax.scatter(oi, tf, s=75, color=color, zorder=5)
        ax.annotate(f"{label}\n({tf:.2f} TF)", (oi, tf),
                    textcoords="offset points", xytext=offset, fontsize=8.2, fontweight="bold")

    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Attained Performance (TFLOPS)")
    ax.set_title("NVIDIA L4 (Ada Lovelace) — Hierarchical Hardware Roofline (N=4096)")
    ax.set_xlim(0.08, 1200)
    ax.set_ylim(0.08, 220)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "roofline_l4.png"), dpi=160)
    plt.close()
    print(f"Roofline saved to {FIG_DIR}/roofline_l4.png")


if __name__ == "__main__":
    plot_l4_roofline()
