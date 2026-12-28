cmake_minimum_required(VERSION 3.20)
project(cross_arch_gemm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_CUDA "Build NVIDIA CUDA GPU backend" OFF)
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

if(ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CUDA_SOURCES
        ${CPU_SOURCES}
        src/cuda/cuda_kernels.cu
        src/cuda/cuda_runner.cu
    )

    add_executable(gemm_cuda ${CUDA_SOURCES})
    target_include_directories(gemm_cuda PRIVATE include)
    target_compile_definitions(gemm_cuda PRIVATE ENABLE_CUDA)
    set_target_properties(gemm_cuda PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "80"
    )
    target_link_libraries(gemm_cuda PRIVATE CUDA::cublas pthread)
endif()
