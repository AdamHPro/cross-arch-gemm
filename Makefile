CXX      ?= clang++
NVCC     ?= nvcc
ARCH     ?= sm_89
BUILD    := build

CXXFLAGS := -std=c++20 -O3 -Iinclude -Wall -Wextra

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    CPU_DEFS := -DUSE_ACCELERATE -DACCELERATE_NEW_LAPACK
    CPU_LIBS := -framework Accelerate -lpthread
else
    CPU_DEFS := -DUSE_OPENBLAS -DUSE_OPENMP -fopenmp
    CPU_LIBS := -lopenblas -lpthread -fopenmp
endif

CPU_SRCS := src/main.cpp \
            src/cpu/cpu_gemm.cpp \
            src/cpu/cpu_neon_kernel.cpp \
            src/cpu/cpu_blas_ref.cpp

CUDA_SRCS := $(CPU_SRCS) \
             src/cuda/cuda_kernels.cu \
             src/cuda/cuda_runner.cu

.PHONY: cpu cuda clean

cpu:
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPU_DEFS) $(CPU_SRCS) -o $(BUILD)/gemm_cpu $(CPU_LIBS)

cuda:
	@mkdir -p $(BUILD)
	$(NVCC) -std=c++20 -O3 -arch=$(ARCH) -Iinclude -DENABLE_CUDA \
		$(CUDA_SRCS) -o $(BUILD)/gemm_cuda -lcublas -lpthread

clean:
	rm -rf $(BUILD)
