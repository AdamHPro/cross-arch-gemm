#!/usr/bin/env bash
set -euo pipefail

ARCH="${ARCH:-sm_80}"
OUT_DIR="results/nvidia_a100"
CSV_STEADY="${OUT_DIR}/a100_ampere_4096.csv"
CSV_E2E="${OUT_DIR}/a100_ampere_e2e_4096.csv"

mkdir -p "${OUT_DIR}"
rm -f "${CSV_STEADY}" "${CSV_E2E}"

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader

echo "=== Building CUDA backend (ARCH=${ARCH}) ==="
make cuda ARCH="${ARCH}"

echo "=== Step 1: Boundary validation (N=1024, 1025, 4097) ==="
./build/gemm_cuda --target cuda --size 1024 --runs 1
./build/gemm_cuda --target cuda --size 1025 --runs 1
./build/gemm_cuda --target cuda --kernel cuda_k3_shared_16x16 --size 4097 --runs 1
./build/gemm_cuda --target cuda --kernel cuda_cublas_fp16_tc  --size 4097 --runs 1

echo "=== Step 2: Steady-state benchmark (N=4096, best of 5) ==="
./build/gemm_cuda --target cuda --size 4096 --runs 5 --csv "${CSV_STEADY}"

echo "=== Step 3: End-to-end PCIe + kernel benchmark (N=4096, best of 3) ==="
for k in cuda_k0_1d_1024 cuda_k1_2d_64x8 cuda_k3_shared_16x16 cuda_cublas_fp32; do
    ./build/gemm_cuda --target cuda --kernel "${k}" --size 4096 --runs 3 --e2e --no-check --csv "${CSV_E2E}"
done

echo "Done! Results saved in ${OUT_DIR}/"
