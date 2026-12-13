#include "common.hpp"
#include "cpu_kernels.hpp"
#include "hip_kernels.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --target <cpu|hip>     Backend target (default: cpu)\n"
              << "  --kernel <name|all>    Kernel to run (default: all)\n"
              << "  --size <N>             Square matrix size N (default: 1024)\n"
              << "  --runs <K>             Timed runs, best kept (default: 3)\n"
              << "  --threads <T>          CPU threads (default: all cores)\n"
              << "  --metz-mode            Include pinned H2D+D2H transfer timing (GPU)\n"
              << "  --uniform              Use bounded [-1, 1] init (for FP16/BF16)\n"
              << "  --no-check             Skip BLAS numerical validation\n"
              << "  --csv <path>           Append results to CSV file\n"
              << "  --help                 Show this help\n";
}

int main(int argc, char* argv[]) {
    BenchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--target" && i + 1 < argc) {
            cfg.target = argv[++i];
        } else if (arg == "--kernel" && i + 1 < argc) {
            cfg.kernel = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            cfg.size = std::atoi(argv[++i]);
        } else if (arg == "--runs" && i + 1 < argc) {
            cfg.runs = std::atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.threads = std::atoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            cfg.csv_path = argv[++i];
        } else if (arg == "--metz-mode") {
            cfg.metz_mode = true;
        } else if (arg == "--uniform") {
            cfg.uniform_init = true;
        } else if (arg == "--no-check") {
            cfg.check = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    std::vector<BenchResult> results;
    if (cfg.target == "cpu") {
        results = run_cpu_suite(cfg);
    } else if (cfg.target == "hip") {
        results = run_hip_suite(cfg);
    } else {
        std::cerr << "Invalid target: " << cfg.target << " (use 'cpu' or 'hip')\n";
        return 1;
    }

    for (const auto& r : results) {
        if (!r.passed) return 2;
    }
    return 0;
}
