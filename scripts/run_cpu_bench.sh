#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="results/apple_m4_arm64"
CSV="${OUT_DIR}/m4_arm64_fp32.csv"
mkdir -p "${OUT_DIR}"
rm -f "${CSV}"

make cpu

echo "--- Step 1: Boundary validation (N=1025) ---"
./build/gemm_cpu --size 1025 --runs 1

echo "--- Step 2: Full progression at N=1024 (including naive) ---"
./build/gemm_cpu --size 1024 --runs 3 --csv "${CSV}"

echo "--- Step 3: Metz-parity benchmark at N=4096 (L2 cache spill) ---"
./build/gemm_cpu --size 4096 --runs 3 --no-check --csv "${CSV}"

echo "Saved CPU results to ${CSV}"
