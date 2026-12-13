#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="results/amd_mi300x_rocm"
mkdir -p "${OUT_DIR}"

KERNELS=(
    "hip_k0_1d_1024"
    "hip_k0_vertical_256"
    "hip_k1_2d_64x8"
    "hip_k2_lds_16x16"
    "hip_k2_lds_32x32"
    "hip_k3_reg1d"
    "hip_k4_reg2d"
    "hip_k5_vec_pad"
    "hip_k6_double_buf"
    "hip_rocblas_fp32"
    "hip_k7_mfma_fp16"
    "hip_rocblas_fp16"
)

# Collect key CDNA3 hardware counters (HBM traffic, L2 hit rate, LDS conflicts, VALU/MFMA)
METRICS="SQ_WAVES,VALUUtilization,L2CacheHit,LDSBankConflict,FETCH_SIZE,WRITE_SIZE"

if command -v rocprofv3 >/dev/null 2>&1; then
    echo "=== Profiling with rocprofv3 ==="
    for k in "${KERNELS[@]}"; do
        echo "--- Profiling ${k} ---"
        rocprofv3 --pmc "${METRICS}" \
            --output-format csv \
            --output-directory "${OUT_DIR}/prof_${k}" \
            -- ./build/gemm_hip --target hip --kernel "${k}" --size 4096 --runs 1 --no-check
    done
elif command -v rocprof >/dev/null 2>&1; then
    echo "=== Profiling with rocprof ==="
    cat > "${OUT_DIR}/pmc_input.txt" <<EOF
pmc : SQ_WAVES VALUUtilization L2CacheHit LDSBankConflict FETCH_SIZE WRITE_SIZE
EOF
    for k in "${KERNELS[@]}"; do
        echo "--- Profiling ${k} ---"
        rocprof -i "${OUT_DIR}/pmc_input.txt" \
            -o "${OUT_DIR}/prof_${k}.csv" \
            ./build/gemm_hip --target hip --kernel "${k}" --size 4096 --runs 1 --no-check
    done
else
    echo "Error: neither rocprofv3 nor rocprof found in PATH."
    exit 1
fi

echo "Profiling complete! CSV traces saved in ${OUT_DIR}/"
