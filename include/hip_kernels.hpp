#pragma once

#include <vector>
#include "common.hpp"

#ifdef ENABLE_HIP
std::vector<BenchResult> run_hip_suite(const BenchConfig& cfg);
#else
inline std::vector<BenchResult> run_hip_suite(const BenchConfig&) {
    std::cerr << "Error: HIP backend was not compiled. Build with 'make hip' on a ROCm host.\n";
    return {};
}
#endif
