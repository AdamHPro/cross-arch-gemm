"""
Generate clean benchmark figures from CSV results in results/.
Works immediately with local Apple M4 + NVIDIA RTX CSVs, and automatically
generates NVIDIA A100 progression and cross-generation GPU comparison charts
once results/nvidia_a100/a100_ampere_4096.csv is added from Colab.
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


def plot_nvidia_rtx():
    rows_5080 = load_csv("results/nvidia_rtx/rtx5080_blackwell_fp32_4096.csv")
    rows_2080 = load_csv("results/nvidia_rtx/rtx2080ti_turing_fp32_4096.csv")
    if not rows_5080 or not rows_2080:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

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
    plt.savefig(os.path.join(FIG_DIR, "nvidia_rtx_baselines.png"), dpi=160)
    plt.close()


def plot_nvidia_a100():
    rows = load_csv("results/nvidia_a100/a100_ampere_4096.csv")
    if not rows:
        return

    by_k = {r["kernel"]: float(r["gflops_kernel"]) / 1000.0 for r in rows}

    order = [
        ("cuda_k0_vertical_1024", "K0 Vert.\n(strided)"),
        ("cuda_k0_1d_1024",       "K0 1D\n(1024x1)"),
        ("cuda_k1_2d_64x8",       "K1 2D\n(64x8)"),
        ("cuda_k3_shared_32x32",  "K3 Shared\n(32x32)"),
        ("cuda_k3_shared_16x16",  "K3 Shared\n(16x16)"),
        ("cuda_cublas_fp32",      "cuBLAS\nFP32"),
        ("cuda_cublas_fp16_tc",   "cuBLAS\nFP16 TC"),
    ]
    present = [(k, lbl, by_k[k]) for k, lbl in order if k in by_k]
    if not present:
        return

    labels = [lbl for _, lbl, _ in present]
    vals = [v for _, _, v in present]
    colors = []
    for k, _, _ in present:
        if "vertical" in k:
            colors.append("#EF4444")
        elif "fp16" in k:
            colors.append("#7C3AED")
        elif "cublas" in k:
            colors.append("#0EA5E9")
        else:
            colors.append("#16A34A")

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02,
                f"{v:.2f} TF", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Kernel Performance (TFLOPS)")
    ax.set_title("NVIDIA A100 (Ampere, sm_80, HBM2e) — Hand-Written CUDA vs cuBLAS & Tensor Cores (N=4096)")
    ax.set_ylim(0, max(vals) * 1.22)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "a100_cuda_progression.png"), dpi=160)
    plt.close()


def plot_nvidia_cross_gen():
    rows_a100 = load_csv("results/nvidia_a100/a100_ampere_4096.csv")
    rows_5080 = load_csv("results/nvidia_rtx/rtx5080_blackwell_fp32_4096.csv")
    if not rows_a100 or not rows_5080:
        return

    a100 = {r["kernel"]: float(r["gflops_kernel"]) / 1000.0 for r in rows_a100}
    r5 = {}
    for r in rows_5080:
        k = r["kernel"]
        tf = float(r["gflops_kernel"]) / 1000.0
        if k not in r5 or tf > r5[k]:
            r5[k] = tf

    stages = ["K0 1D (1024x1)", "K1 2D (64x8)", "K3 Shared (32x32)", "K3 Shared (16x16)"]
    v_a100 = [
        a100.get("cuda_k0_1d_1024", 0),
        a100.get("cuda_k1_2d_64x8", 0),
        a100.get("cuda_k3_shared_32x32", 0),
        a100.get("cuda_k3_shared_16x16", 0),
    ]
    v_5080 = [
        r5.get("k0_1d", 0),
        r5.get("k1_2d", 0),
        next((float(r["gflops_kernel"]) / 1000.0 for r in rows_5080
              if r["kernel"] == "k3_shm_zero_pad" and int(r["block_x"]) == 32), 0),
        next((float(r["gflops_kernel"]) / 1000.0 for r in rows_5080
              if r["kernel"] == "k3_shm_zero_pad" and int(r["block_x"]) == 16), 0),
    ]

    x = np.arange(len(stages))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    b1 = ax.bar(x - w / 2, v_a100, w, label="NVIDIA A100 (Ampere, sm_80, HBM2e)", color="#38BDF8")
    b2 = ax.bar(x + w / 2, v_5080, w, label="NVIDIA RTX 5080 (Blackwell, sm_120)", color="#16A34A")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Kernel Performance (TFLOPS, FP32)")
    ax.set_title("Cross-Generation CUDA Scaling: Ampere Datacenter (A100) vs Blackwell (RTX 5080), N=4096")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, max(v_a100 + v_5080) * 1.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "nvidia_cross_gen.png"), dpi=160)
    plt.close()


def plot_linkedin_banner():
    """
    Create a single 1x2 landscape visual (1.91:1 LinkedIn Featured ratio) combining:
      - Left:  Apple M4 (Arm64) CPU GEMM optimization (N=1024 vs N=4096)
      - Right: NVIDIA CUDA GPU results (RTX 5080 Blackwell + RTX 2080 Ti coalescence,
               or NVIDIA A100 + Tensor Cores once a100_ampere_4096.csv is available)
    """
    rows_m4 = load_csv("results/apple_m4_arm64/m4_arm64_fp32.csv")
    rows_5080 = load_csv("results/nvidia_rtx/rtx5080_blackwell_fp32_4096.csv")
    rows_2080 = load_csv("results/nvidia_rtx/rtx2080ti_turing_fp32_4096.csv")
    rows_a100 = load_csv("results/nvidia_a100/a100_ampere_4096.csv")
    if not rows_m4 or not rows_5080 or not rows_2080:
        return

    by_size = {1024: {}, 4096: {}}
    for r in rows_m4:
        n = int(r["size"])
        if n in by_size:
            by_size[n][r["kernel"]] = float(r["gflops_kernel"])

    r5080 = {(r["kernel"], int(r["block_x"]), int(r["block_y"])): float(r["gflops_kernel"])
             for r in rows_5080}
    c_horiz = next(float(r["gflops_kernel"]) for r in rows_2080
                   if r["kernel"] == "k0_1d_horizontal" and int(r["block_x"]) == 1024)
    c_vert = next(float(r["gflops_kernel"]) for r in rows_2080
                  if r["kernel"] == "k0_1d_vertical" and int(r["block_x"]) == 1024)
    a100_map = {r["kernel"]: float(r["gflops_kernel"]) / 1000.0 for r in rows_a100}

    fig = plt.figure(figsize=(13.37, 7.0), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, wspace=0.20, left=0.065, right=0.97, top=0.80, bottom=0.17)
    ax_cpu = fig.add_subplot(gs[0, 0])
    ax_gpu = fig.add_subplot(gs[0, 1])

    subtitle = (
        "Measured GEMM (N = 4096, 137.4 GFLOPs) across Apple M4 Arm64 NEON & NVIDIA CUDA GPUs"
        + (f"  |  A100 cuBLAS FP16 TC: {a100_map['cuda_cublas_fp16_tc']:.1f} TFLOPS"
           if "cuda_cublas_fp16_tc" in a100_map else "  |  cuBLAS FP32 & Tensor Cores FP16")
    )
    fig.text(0.065, 0.935, "Cross-Architecture Dense GEMM Optimization (C++20 · Arm64 NEON · CUDA · cuBLAS)",
             fontsize=15.0, fontweight="bold", color="#0F172A")
    fig.text(0.065, 0.885, subtitle, fontsize=10.5, color="#475569")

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
    b1 = ax_cpu.bar(x_c - w_c / 2, v1024, w_c, label="N = 1024 (fits in L2)", color="#93C5FD")
    b2 = ax_cpu.bar(x_c + w_c / 2, v4096, w_c, label="N = 4096 (spills L2)", color="#1D4ED8")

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

    # ---------------- RIGHT PANEL: NVIDIA CUDA GPUs ----------------
    if "cuda_cublas_fp16_tc" in a100_map:
        gpu_labels = [
            "K0 1D\n(A100)",
            "K1 2D\n(A100)",
            "K3 Shared\n(A100)",
            "cuBLAS\nFP32",
            "cuBLAS\nFP16 TC",
        ]
        k3_best = max(a100_map.get("cuda_k3_shared_16x16", 0), a100_map.get("cuda_k3_shared_32x32", 0))
        gpu_vals_tf = [
            a100_map.get("cuda_k0_1d_1024", 0),
            a100_map.get("cuda_k1_2d_64x8", 0),
            k3_best,
            a100_map.get("cuda_cublas_fp32", 0),
            a100_map.get("cuda_cublas_fp16_tc", 0),
        ]
        gpu_colors = ["#86EFAC", "#4ADE80", "#16A34A", "#0EA5E9", "#7C3AED"]
        x_g = np.arange(len(gpu_labels))
        bars_g = ax_gpu.bar(x_g, gpu_vals_tf, width=0.55, color=gpu_colors)
        for bar, v in zip(bars_g, gpu_vals_tf):
            ax_gpu.text(bar.get_x() + bar.get_width() / 2, v + max(gpu_vals_tf) * 0.02,
                        f"{v:.1f} TF", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
        ax_gpu.set_title("GPU — NVIDIA A100 Ampere (CUDA + cuBLAS, HBM2e, N=4096)",
                         fontsize=12, fontweight="bold", color="#0F172A", pad=10, loc="left")
        ax_gpu.set_ylabel("Kernel Performance (TFLOPS)", fontsize=10.5, color="#334155")
        ax_gpu.set_xticks(x_g)
        ax_gpu.set_xticklabels(gpu_labels, fontsize=9)
        ax_gpu.set_ylim(0, max(gpu_vals_tf) * 1.25)

        a100_note = (
            f"RTX 5080 Blackwell K3 (16x16): {r5080[('k3_shm_zero_pad', 16, 16)]/1000:.2f} TF\n"
            f"RTX 2080 Ti coalescence drop: {c_horiz:.0f} -> {c_vert:.0f} GF (18x)"
        )
        ax_gpu.text(0.03, 0.94, a100_note, transform=ax_gpu.transAxes, va="top", fontsize=8.5,
                    color="#1E293B",
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    else:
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

        inset = ax_gpu.inset_axes([0.04, 0.64, 0.48, 0.30])
        inset.set_facecolor("#F8FAFC")
        y_pos = [1, 0]
        in_vals = [c_horiz, c_vert]
        inset.barh(y_pos, in_vals, height=0.48, color=["#10B981", "#EF4444"])
        inset.set_yticks([])
        inset.set_xticks([])
        inset.set_xlim(0, 480)
        inset.set_ylim(-0.55, 1.55)
        inset.grid(False)
        inset.text(12, 1.0, "Coalesced: 324 GFLOPS", va="center", fontsize=8, fontweight="bold", color="#FFFFFF")
        inset.text(c_vert + 12, 0.0, "Strided: 18 GFLOPS", va="center", fontsize=8, fontweight="bold", color="#991B1B")
        inset.set_title("RTX 2080 Ti Coalescence (18x drop)", fontsize=8.4, fontweight="bold",
                        color="#991B1B", pad=5, loc="left")
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.9)

    fig.text(0.065, 0.04,
             "github.com/AdamHPro/cross-arch-gemm   ·   Validated against Apple Accelerate / cuBLAS (FP32 < 1e-4, FP16 L2 < 1e-2)",
             fontsize=9, color="#64748B")

    out_path = os.path.join(FIG_DIR, "linkedin_gemm_summary.png")
    plt.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close()


if __name__ == "__main__":
    plot_cpu_m4()
    plot_nvidia_rtx()
    plot_nvidia_a100()
    plot_nvidia_cross_gen()
    plot_linkedin_banner()
    print(f"Charts generated in {FIG_DIR}/")
