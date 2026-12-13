"""
Minimal autotuned Triton GEMM benchmark (FP32 and FP16) on AMD ROCm / NVIDIA CUDA.
Appends results in the exact same CSV format as gemm_hip so Triton, hand-tuned HIP,
and rocBLAS can be compared side by side.
"""

import argparse
import csv
import os
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=8),
        triton.Config({"BM": 64,  "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 32, "GROUP_M": 8}, num_stages=2, num_warps=4),
    ],
    key=["N"],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    N,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(N, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(N, BK)):
        k_mask = (k * BK + offs_k) < N
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < N) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask = (offs_m[:, None] < N) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=mask)


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    N = a.shape[0]
    c = torch.empty((N, N), device=a.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(N, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    matmul_kernel[grid](
        a, b, c, N,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
    )
    return c


def benchmark(n: int, dtype: torch.dtype, precision_label: str, csv_path: str):
    torch.manual_seed(42)
    a = torch.empty((n, n), device="cuda", dtype=dtype).uniform_(-1.0, 1.0)
    b = torch.empty((n, n), device="cuda", dtype=dtype).uniform_(-1.0, 1.0)

    out = triton_matmul(a, b)
    ref = torch.matmul(a, b).to(torch.float32)
    rel_err = ((out - ref).abs() / ref.abs().clamp(min=1e-6)).max().item()
    tol = 1e-2 if dtype == torch.float16 else 1e-4
    passed = int(rel_err <= tol)

    ms = triton.testing.do_bench(lambda: triton_matmul(a, b), warmup=10, rep=30)
    sec = ms * 1e-3
    gflops = (2.0 * n * n * n) / (sec * 1e9)
    device = torch.cuda.get_device_name(0).replace(" ", "_").replace(",", "")

    kernel_name = f"triton_{precision_label}"
    print(f"{kernel_name:22s} | N={n} | {precision_label:4s} | {sec:.5f} s ({gflops:8.1f} GFLOPS) | err: {rel_err:.2e} [{'OK' if passed else 'FAIL'}]")

    if csv_path:
        need_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if need_header:
                w.writerow([
                    "device", "kernel", "precision", "size",
                    "time_kernel_s", "gflops_kernel",
                    "time_total_s", "gflops_total", "transfer_bw_gbs",
                    "max_rel_err", "passed",
                ])
            w.writerow([device, kernel_name, precision_label, n,
                        f"{sec:.6f}", f"{gflops:.2f}", f"{sec:.6f}", f"{gflops:.2f}",
                        "0.00", f"{rel_err:.3e}", passed])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--csv", type=str, default="")
    args = parser.parse_args()

    benchmark(args.size, torch.float32, "fp32", args.csv)
    benchmark(args.size, torch.float16, "fp16", args.csv)


if __name__ == "__main__":
    main()
