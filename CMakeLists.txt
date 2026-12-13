cmake_minimum_required(VERSION 3.20)
project(cross_arch_gemm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_HIP "Build AMD ROCm/HIP GPU backend" OFF)
option(ENABLE_OPENMP "Use OpenMP if available" ON)

set(CPU_SOURCES
    src/main.cpp
    src/cpu/cpu_gemm.cpp
    src/cpu/cpu_neon_kernel.cpp
    src/cpu/cpu_blas_ref.cpp
)

add_executable(gemm_cpu ${CPU_SOURCES})
target_include_directories(gemm_cpu PRIVATE include)
target_compile_options(gemm_cpu PRIVATE -O3)

if(APPLE)
    target_compile_definitions(gemm_cpu PRIVATE USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(gemm_cpu PRIVATE "-framework Accelerate")
else()
    target_compile_definitions(gemm_cpu PRIVATE USE_OPENBLAS)
    target_link_libraries(gemm_cpu PRIVATE openblas pthread)
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_compile_definitions(gemm_cpu PRIVATE USE_OPENMP)
        target_link_libraries(gemm_cpu PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

if(ENABLE_HIP)
    enable_language(HIP)
    find_package(rocblas REQUIRED)

    set(HIP_SOURCES
        src/main.cpp
        src/cpu/cpu_gemm.cpp
        src/cpu/cpu_neon_kernel.cpp
        src/cpu/cpu_blas_ref.cpp
        src/hip/hip_runner.hip
        src/hip/k0_naive_1d.hip
        src/hip/k1_2d_blocks.hip
        src/hip/k2_lds_tiled.hip
        src/hip/k3_reg_tiling_1d.hip
        src/hip/k4_reg_tiling_2d.hip
        src/hip/k5_vec_lds_pad.hip
        src/hip/k6_double_buffer.hip
        src/hip/k7_mfma_fp16.hip
    )

    add_executable(gemm_hip ${HIP_SOURCES})
    target_include_directories(gemm_hip PRIVATE include)
    target_compile_definitions(gemm_hip PRIVATE ENABLE_HIP USE_OPENBLAS)
    target_compile_options(gemm_hip PRIVATE -O3)
    target_link_libraries(gemm_hip PRIVATE roc::rocblas openblas pthread)
    if(OpenMP_CXX_FOUND)
        target_compile_definitions(gemm_hip PRIVATE USE_OPENMP)
        target_link_libraries(gemm_hip PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
