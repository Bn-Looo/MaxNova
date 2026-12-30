#include "basalt/core/start_refusal.hpp"
#include "generate/run.hpp"

#include <cstdio>
#include <cstring>

extern "C" {
int twin_v17_probe_cli(void);
int twin_v17_cost_demo_cli(void);
int twin_v17_has_nvidia_device(void);
}

int main(int argc, char** argv) {
    bool is_help_or_ver = false;
    bool is_mock = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--twin-v17-probe") == 0 || std::strcmp(a, "--twin-v17-selfcheck") == 0) {
            return twin_v17_probe_cli();
        }
        if (std::strcmp(a, "--twin-v17-cost-demo") == 0) {
            return twin_v17_cost_demo_cli();
        }
        if (std::strcmp(a, "--twin-v17-version") == 0) {
            std::printf("basalt-twin-v17 (base: Basalt v0.11.0 MIT + twin-v16 + v17-fusion, CUDA sm_120, HIP gfx1151 ABI 0x00010011)\n");
            return 0;
        }
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0 || std::strcmp(a, "--version") == 0 ||
            std::strcmp(a, "-V") == 0 || std::strcmp(a, "help") == 0 || std::strcmp(a, "config-check") == 0) {
            is_help_or_ver = true;
        }
        if (std::strcmp(a, "--mock-engine") == 0) {
            is_mock = true;
        }
    }
    if (!is_help_or_ver && !is_mock && !twin_v17_has_nvidia_device()) {
        std::fprintf(stderr,
            "{\"engine\":\"basalt-twin-v17\",\"rc\":10,\"error\":\"NO_NVIDIA_DEVICE\",\"message\":\"RTX 5070 Ti / CUDA device not detected. Graceful fallback triggered (exit 10). Run with --twin-v17-probe or connect eGPU dock tomorrow.\"}\n");
        return 10;
    }
    return basalt::core::start_exit_code(basalt::program::generate::run(argc, argv));
}
