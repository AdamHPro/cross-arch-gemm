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
    b2 = ax.bar(x + w / 2, vals_4096, w, label="N = 4096 (spills L2)", color="#1D4ED8")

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
    ax1.set_title("NVIDIA RTX 5080 Blackwell (N=4096)\nK3 reaches only ~9% of FP32 peak")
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


def plot_linkedin_banner():
    """
    Create a single 1x2 landscape visual (1.91:1 LinkedIn Featured ratio) combining:
      - Left:  Apple M4 (Arm64) CPU GEMM optimization (N=1024 vs N=4096)
      - Right: NVIDIA RTX 5080 Blackwell (K0 -> K3 16x16 vs 32x32) + RTX 2080 Ti coalescence inset
    """
    rows_m4 = load_csv("results/apple_m4_arm64/m4_arm64_fp32.csv")
    rows_5080 = load_csv("results/metz_cuda_archive/rtx5080_blackwell_fp32_4096.csv")
    rows_2080 = load_csv("results/metz_cuda_archive/rtx2080ti_turing_fp32_4096.csv")
    if not rows_m4 or not rows_5080 or not rows_2080:
        return

    # Parse Apple M4 data
    by_size = {1024: {}, 4096: {}}
    for r in rows_m4:
        n = int(r["size"])
        if n in by_size:
            by_size[n][r["kernel"]] = float(r["gflops_kernel"])

    # Parse RTX 5080 key points
    r5080 = {}
    for r in rows_5080:
        key = (r["kernel"], int(r["block_x"]), int(r["block_y"]))
        r5080[key] = float(r["gflops_kernel"])

    # Parse RTX 2080 Ti coalescence (BSX=1024)
    c_horiz = next(float(r["gflops_kernel"]) for r in rows_2080
                   if r["kernel"] == "k0_1d_horizontal" and int(r["block_x"]) == 1024)
    c_vert = next(float(r["gflops_kernel"]) for r in rows_2080
                  if r["kernel"] == "k0_1d_vertical" and int(r["block_x"]) == 1024)

    fig = plt.figure(figsize=(13.37, 7.0), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, wspace=0.20, left=0.065, right=0.97, top=0.80, bottom=0.17)
    ax_cpu = fig.add_subplot(gs[0, 0])
    ax_gpu = fig.add_subplot(gs[0, 1])

    # Global banner header
    fig.text(0.065, 0.935, "Cross-Architecture Dense GEMM Optimization (C++20 · Arm64 NEON · CUDA · ROCm HIP)",
             fontsize=15.5, fontweight="bold", color="#0F172A")
    fig.text(0.065, 0.885,
             "Measured FP32 matrix multiplication (N = 4096, 137.4 GFLOPs) across Apple Silicon CPU & NVIDIA GPUs  |  ROCm MI300X kernels ready",
             fontsize=10.5, color="#475569")

    # ---------------- LEFT PANEL: Apple M4 Arm64 CPU ----------------
    cpu_order = [
        ("cpu_v0_naive", "v0 Naive\n(i-j-k)"),
        ("cpu_v1_ikj",   "v1 Reorder\n(i-k-j)"),
        ("cpu_v2_mt",    "v2 Multi-thread\n(10 cores)"),
        ("cpu_v3_tiled", "v3 Cache-tiled\n(64x64)"),
        ("cpu_v4_neon",  "v4 Arm64 NEON\n4x8 + Packed"),
    ]
    c_labels = [lbl for _, lbl in cpu_order]
    v1024 = [by_size[1024].get(k, 0.0) for k, _ in cpu_order]
    v4096 = [by_size[4096].get(k, 0.0) for k, _ in cpu_order]

    x_c = np.arange(len(c_labels))
    w_c = 0.37
    b1 = ax_cpu.bar(x_c - w_c / 2, v1024, w_c, label="N = 1024 (fits in L2)", color="#93C5FD", edgecolor="none")
    b2 = ax_cpu.bar(x_c + w_c / 2, v4096, w_c, label="N = 4096 (spills L2)", color="#1D4ED8", edgecolor="none")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_cpu.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{h:.0f}",
                            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    ax_cpu.set_title("CPU — Apple M4 (Arm64, 10 cores, FP32)", fontsize=12, fontweight="bold",
                     color="#0F172A", pad=10, loc="left")
    ax_cpu.set_ylabel("Performance (GFLOPS)", fontsize=10.5, color="#334155")
    ax_cpu.set_xticks(x_c)
    ax_cpu.set_xticklabels(c_labels, fontsize=9)
    ax_cpu.set_ylim(0, 395)
    ax_cpu.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)

    cpu_note = (
        "L2 spill at N=4096 drops v2_mt by -45% (165 -> 91)\n"
        "NEON 4x8 + B-packing reaches 289 GFLOPS (3.2x vs v2_mt)\n"
        "Ref: Apple Accelerate AMX/SME = 1,724 GFLOPS"
    )
    ax_cpu.text(0.02, 0.77, cpu_note, transform=ax_cpu.transAxes, va="top", fontsize=8.3,
                color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # ---------------- RIGHT PANEL: NVIDIA GPUs (RTX 5080 + RTX 2080 Ti inset) ----------------
    gpu_labels = [
        "K0 1D\n(1024x1)",
        "K1 2D\n(64x8)",
        "K3 Shared\n(32x32)",
        "K3 Shared\n(16x16)",
    ]
    gpu_vals_tf = [
        r5080[("k0_1d", 1024, 1)] / 1000.0,
        r5080[("k1_2d", 64, 8)] / 1000.0,
        r5080[("k3_shm_zero_pad", 32, 32)] / 1000.0,
        r5080[("k3_shm_zero_pad", 16, 16)] / 1000.0,
    ]
    gpu_colors = ["#86EFAC", "#4ADE80", "#16A34A", "#15803D"]

    x_g = np.arange(len(gpu_labels))
    bars_g = ax_gpu.bar(x_g, gpu_vals_tf, width=0.52, color=gpu_colors)
    for bar, v in zip(bars_g, gpu_vals_tf):
        ax_gpu.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f} TF",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")

    # Highlight 16x16 vs 32x32 occupancy insight
    ax_gpu.annotate("Higher SM occupancy\n(6 blocks/SM vs 1)",
                    xy=(3, gpu_vals_tf[3] + 0.45), xytext=(2.60, 6.25),
                    ha="center", fontsize=8.5, fontweight="bold", color="#166534",
                    arrowprops=dict(arrowstyle="->", color="#166534", lw=1.3))

    ax_gpu.set_title("GPU — NVIDIA RTX 5080 Blackwell (CUDA, N=4096)",
                     fontsize=12, fontweight="bold", color="#0F172A", pad=10, loc="left")
    ax_gpu.set_ylabel("Kernel Performance (TFLOPS, FP32)", fontsize=10.5, color="#334155")
    ax_gpu.set_xticks(x_g)
    ax_gpu.set_xticklabels(gpu_labels, fontsize=9.2)
    ax_gpu.set_ylim(0, 7.1)

    # Clean inset card inside top-left of GPU panel (clear of Y-axis) for RTX 2080 Ti coalescence
    inset = ax_gpu.inset_axes([0.04, 0.64, 0.48, 0.30])
    inset.set_facecolor("#F8FAFC")
    y_pos = [1, 0]
    in_vals = [c_horiz, c_vert]
    in_colors = ["#10B981", "#EF4444"]
    in_tags = ["Coalesced: 324 GFLOPS", "Strided: 18 GFLOPS"]
    inset.barh(y_pos, in_vals, height=0.48, color=in_colors)
    inset.set_yticks([])
    inset.set_xticks([])
    inset.set_xlim(0, 480)
    inset.set_ylim(-0.55, 1.55)
    inset.grid(False)
    inset.text(12, 1.0, in_tags[0], va="center", fontsize=8, fontweight="bold", color="#FFFFFF")
    inset.text(c_vert + 12, 0.0, in_tags[1], va="center", fontsize=8, fontweight="bold", color="#991B1B")
    inset.set_title("RTX 2080 Ti Coalescence (18x drop)", fontsize=8.4, fontweight="bold",
                    color="#991B1B", pad=5, loc="left")
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(0.9)

    # Footer
    fig.text(0.065, 0.04,
             "github.com/AdamHPro/cross-arch-gemm   ·   Validated against Accelerate / OpenBLAS (rel. err < 1e-4)   ·   Next: AMD Instinct MI300X (HIP MFMA + Roofline)",
             fontsize=9, color="#64748B")

    out_path = os.path.join(FIG_DIR, "linkedin_gemm_summary.png")
    plt.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close()
    print(f"LinkedIn banner saved to {out_path}")


if __name__ == "__main__":
    plot_cpu_m4()
    plot_metz_archive()
    plot_linkedin_banner()
    plot_mi300x()
    plot_cross_arch()
    print(f"Charts generated in {FIG_DIR}/")
