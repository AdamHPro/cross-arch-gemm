"""
Generate clean benchmark charts from CSV results in results/.
Works immediately with local Apple M4 + archived Metz CUDA data, and
automatically adds AMD Instinct MI300X charts once Phase 3 CSVs are present.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_cpu_m4():
    rows = load_csv("results/apple_m4_arm64/m4_arm64_fp32.csv")
    if not rows:
        return

    by_size = {1024: {}, 4096: {}}
    for r in rows:
        n = int(r["size"])
        if n in by_size:
            by_size[n][r["kernel"]] = float(r["gflops_kernel"])

    order = [
        ("cpu_v0_naive", "v0 Naive\n(i-j-k)"),
        ("cpu_v1_ikj",   "v1 Reorder\n(i-k-j)"),
        ("cpu_v2_mt",    "v2 Multi-thread\n(10 cores)"),
        ("cpu_v3_tiled", "v3 Cache-tiled\n(64x64)"),
        ("cpu_v4_neon",  "v4 Arm64 NEON\n4x8 + Packed"),
    ]

    labels = [lbl for _, lbl in order]
    vals_1024 = [by_size[1024].get(k, 0.0) for k, _ in order]
    vals_4096 = [by_size[4096].get(k, 0.0) for k, _ in order]

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - w / 2, vals_1024, w, label="N = 1024 (fits in L2)", color="#60A5FA")
    b2 = ax.bar(x + w / 2, vals_4096, w, label="N = 4096 (spills L2, Metz size)", color="#1D4ED8")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{h:.0f}",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    blas_4096 = by_size[4096].get("cpu_blas", 0.0)
    note = (f"Apple Accelerate BLAS: {blas_4096:.0f} GFLOPS (dedicated AMX/SME matrix unit).\n"
            f"v4_neon (pure Arm64 NEON): {by_size[4096].get('cpu_v4_neon', 0):.0f} GFLOPS at N=4096 (3.2x vs v2_mt).")
    ax.text(0.015, 0.96, note, transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    ax.set_ylabel("Performance (GFLOPS, FP32)")
    ax.set_title("Apple M4 (Arm64, 10 cores) — CPU GEMM Optimization Progression")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(vals_4096 + vals_1024) * 1.38)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80))
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "cpu_m4_progression.png"), dpi=160)
    plt.close()


def plot_metz_archive():
    rows_5080 = load_csv("results/metz_cuda_archive/rtx5080_blackwell_fp32_4096.csv")
    rows_2080 = load_csv("results/metz_cuda_archive/rtx2080ti_turing_fp32_4096.csv")
    if not rows_5080 or not rows_2080:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: RTX 5080 progression K0 -> K3
    best = {}
    for r in rows_5080:
        k = r["kernel"]
        gf = float(r["gflops_kernel"])
        if k not in best or gf > best[k]:
            best[k] = gf

    k_labels = ["K0\n1D (1024x1)", "K1\n2D (64x8)", "K2\nShared (16x16)", "K3\nShared+Bounds"]
    k_vals = [best["k0_1d"], best["k1_2d"], best["k2_shm"], best["k3_shm_zero_pad"]]
    colors = ["#93C5FD", "#60A5FA", "#3B82F6", "#1D4ED8"]
    bars = ax1.bar(k_labels, k_vals, color=colors, width=0.55)
    for bar, v in zip(bars, k_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 120, f"{v:.0f}",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Kernel Performance (GFLOPS, FP32)")
    ax1.set_title("Archived Metz Baseline — RTX 5080 (N=4096)\nK3 reaches only ~9% of FP32 peak")
    ax1.set_ylim(0, max(k_vals) * 1.2)

    # Right: Coalescence collapse on RTX 2080 Ti
    horiz = {int(r["block_x"]): float(r["gflops_kernel"])
             for r in rows_2080 if r["kernel"] == "k0_1d_horizontal"}
    vert = {int(r["block_x"]): float(r["gflops_kernel"])
            for r in rows_2080 if r["kernel"] == "k0_1d_vertical"}
    bsx = sorted(horiz.keys())
    x = np.arange(len(bsx))
    w = 0.35
    ax2.bar(x - w / 2, [horiz[b] for b in bsx], w, label="Horizontal (coalesced B, C)", color="#10B981")
    ax2.bar(x + w / 2, [vert[b] for b in bsx], w, label="Vertical (non-coalesced A, C)", color="#EF4444")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in bsx])
    ax2.set_xlabel("Block Size BSX (threads/block)")
    ax2.set_ylabel("Kernel Performance (GFLOPS, FP32)")
    ax2.set_title("Memory Coalescence Impact — RTX 2080 Ti (N=4096)\nUp to 18x slowdown at BSX=1024")
    ax2.set_ylim(0, 410)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "metz_cuda_archive.png"), dpi=160)
    plt.close()


def plot_mi300x():
    rows = load_csv("results/amd_mi300x_rocm/mi300x_steady_4096.csv")
    if not rows:
        return

    fp32 = {r["kernel"]: float(r["gflops_kernel"]) / 1000.0
            for r in rows if r["precision"] == "fp32"}
    fp16 = {r["kernel"]: float(r["gflops_kernel"]) / 1000.0
            for r in rows if r["precision"] == "fp16"}

    order_32 = [
        ("hip_k0_1d_1024",    "K0\n1D"),
        ("hip_k1_2d_64x8",    "K1\n2D"),
        ("hip_k2_lds_32x32",  "K2\nLDS"),
        ("hip_k3_reg1d",      "K3\nReg 1D"),
        ("hip_k4_reg2d",      "K4\nReg 2D"),
        ("hip_k5_vec_pad",    "K5\nfloat4+Pad"),
        ("hip_k6_double_buf", "K6\nDblBuf"),
        ("triton_fp32",       "Triton\nFP32"),
        ("hip_rocblas_fp32",  "rocBLAS\nFP32"),
    ]
    present_32 = [(k, lbl, fp32[k]) for k, lbl in order_32 if k in fp32]
    ref_32 = fp32.get("hip_rocblas_fp32", 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})

    labels_32 = [lbl for _, lbl, _ in present_32]
    vals_32 = [v for _, _, v in present_32]
    colors_32 = ["#DC2626" if "rocblas" in k else ("#F59E0B" if "triton" in k else "#2563EB")
                 for k, _, _ in present_32]
    bars1 = ax1.bar(labels_32, vals_32, color=colors_32, width=0.6)
    for bar, v in zip(bars1, vals_32):
        pct = f"\n({100*v/ref_32:.0f}%)" if ref_32 > 0 else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, v + max(vals_32) * 0.02,
                 f"{v:.1f}{pct}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_ylabel("Performance (TFLOPS)")
    ax1.set_title("AMD Instinct MI300X — FP32 GEMM Progression (N=4096)")
    ax1.set_ylim(0, max(vals_32) * 1.22)

    order_16 = [
        ("hip_k7_mfma_fp16", "K7\nMFMA FP16"),
        ("triton_fp16",      "Triton\nFP16"),
        ("hip_rocblas_fp16", "rocBLAS\nFP16"),
    ]
    present_16 = [(k, lbl, fp16[k]) for k, lbl in order_16 if k in fp16]
    if present_16:
        ref_16 = fp16.get("hip_rocblas_fp16", 0.0)
        labels_16 = [lbl for _, lbl, _ in present_16]
        vals_16 = [v for _, _, v in present_16]
        colors_16 = ["#DC2626" if "rocblas" in k else ("#F59E0B" if "triton" in k else "#7C3AED")
                     for k, _, _ in present_16]
        bars2 = ax2.bar(labels_16, vals_16, color=colors_16, width=0.55)
        for bar, v in zip(bars2, vals_16):
            pct = f"\n({100*v/ref_16:.0f}%)" if ref_16 > 0 else ""
            ax2.text(bar.get_x() + bar.get_width() / 2, v + max(vals_16) * 0.02,
                     f"{v:.1f}{pct}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_ylabel("Performance (TFLOPS)")
        ax2.set_title("MI300X Matrix Cores — FP16 (N=4096)")
        ax2.set_ylim(0, max(vals_16) * 1.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "mi300x_progression.png"), dpi=160)
    plt.close()


def plot_cross_arch():
    rows_mi = load_csv("results/amd_mi300x_rocm/mi300x_steady_4096.csv")
    rows_5080 = load_csv("results/metz_cuda_archive/rtx5080_blackwell_fp32_4096.csv")
    if not rows_mi or not rows_5080:
        return

    mi = {r["kernel"]: float(r["gflops_kernel"]) for r in rows_mi if r["precision"] == "fp32"}
    r5 = {}
    for r in rows_5080:
        k = r["kernel"]
        gf = float(r["gflops_kernel"])
        if k not in r5 or gf > r5[k]:
            r5[k] = gf

    stages = ["K0 (1D)", "K1 (2D)", "K2/K3 (LDS / Shared)"]
    v_5080 = [r5.get("k0_1d", 0) / 1000, r5.get("k1_2d", 0) / 1000, r5.get("k3_shm_zero_pad", 0) / 1000]
    v_mi = [
        mi.get("hip_k0_1d_1024", 0) / 1000,
        mi.get("hip_k1_2d_64x8", 0) / 1000,
        max(mi.get("hip_k2_lds_16x16", 0), mi.get("hip_k2_lds_32x32", 0)) / 1000,
    ]

    x = np.arange(len(stages))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    b1 = ax.bar(x - w / 2, v_5080, w, label="NVIDIA RTX 5080 (Blackwell, Warp 32)", color="#22C55E")
    b2 = ax.bar(x + w / 2, v_mi, w, label="AMD Instinct MI300X (CDNA3, Wavefront 64)", color="#DC2626")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Kernel Performance (TFLOPS, FP32)")
    ax.set_title("Cross-Architecture Parity: Same K0–K3 Kernels on Blackwell vs CDNA3 (N=4096)")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, max(v_5080 + v_mi) * 1.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "cross_arch_comparison.png"), dpi=160)
    plt.close()


if __name__ == "__main__":
    plot_cpu_m4()
    plot_metz_archive()
    plot_mi300x()
    plot_cross_arch()
    print(f"Charts generated in {FIG_DIR}/")
