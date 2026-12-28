#pragma once

#include <vector>
#include "common.hpp"

#ifdef ENABLE_CUDA
std::vector<BenchResult> run_cuda_suite(const BenchConfig& cfg);
#else
inline std::vector<BenchResult> run_cuda_suite(const BenchConfig&) {
    std::cerr << "Error: CUDA backend was not compiled. Build with 'make cuda' on a CUDA host.\n";
    return {};
}
#endif
