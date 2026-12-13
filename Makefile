CXX      ?= clang++
HIPCC    ?= hipcc
ARCH     ?= gfx942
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

HIP_SRCS := $(CPU_SRCS) \
            src/hip/hip_runner.hip \
            src/hip/k0_naive_1d.hip \
            src/hip/k1_2d_blocks.hip \
            src/hip/k2_lds_tiled.hip \
            src/hip/k3_reg_tiling_1d.hip \
            src/hip/k4_reg_tiling_2d.hip \
            src/hip/k5_vec_lds_pad.hip \
            src/hip/k6_double_buffer.hip \
            src/hip/k7_mfma_fp16.hip

.PHONY: cpu hip clean

cpu:
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPU_DEFS) $(CPU_SRCS) -o $(BUILD)/gemm_cpu $(CPU_LIBS)

hip:
	@mkdir -p $(BUILD)
	$(HIPCC) -std=c++20 -O3 --offload-arch=$(ARCH) -Iinclude \
		-DENABLE_HIP -DUSE_OPENBLAS -DUSE_OPENMP -fopenmp \
		$(HIP_SRCS) -o $(BUILD)/gemm_hip -lrocblas -lopenblas -lpthread -fopenmp

clean:
	rm -rf $(BUILD)
