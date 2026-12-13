#!/usr/bin/env bash
set -euo pipefail

ARCH="${ARCH:-gfx942}"
OUT_DIR="results/amd_mi300x_rocm"
CSV_STEADY="${OUT_DIR}/mi300x_steady_4096.csv"
CSV_METZ="${OUT_DIR}/mi300x_metz_e2e_4096.csv"

mkdir -p "${OUT_DIR}"
rm -f "${CSV_STEADY}" "${CSV_METZ}"

echo "=== GPU Info ==="
rocminfo | grep -E "Name:|Marketing Name:" | head -n 6 || true

echo "=== Building HIP backend (ARCH=${ARCH}) ==="
make hip ARCH="${ARCH}"

echo "=== Step 1: Boundary validation (N=1024, 1025, 4097) ==="
./build/gemm_hip --target hip --size 1024 --runs 1
./build/gemm_hip --target hip --size 1025 --runs 1
./build/gemm_hip --target hip --size 4097 --runs 1

echo "=== Step 2: Steady-state benchmark (N=4096, best of 10) ==="
./build/gemm_hip --target hip --size 4096 --runs 10 --csv "${CSV_STEADY}"

echo "=== Step 3: Metz-parity end-to-end benchmark (pinned H2D + kernel + D2H, N=4096) ==="
./build/gemm_hip --target hip --size 4096 --runs 3 --metz-mode --no-check --csv "${CSV_METZ}"

echo "=== Step 4: Bonus Triton comparison (if PyTorch + Triton installed) ==="
if python3 -c "import torch, triton" 2>/dev/null; then
    python3 triton/bench_triton_gemm.py --size 4096 --csv "${CSV_STEADY}"
else
    echo "Skipping Triton benchmark (torch/triton not found in current Python env)."
fi

echo "Done! Results saved in ${OUT_DIR}/"
