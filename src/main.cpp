// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// gratwanderung: stress test for AMD Zen 4 / Zen 5 CPUs and DDR5 memory that finds where stable ends.
#include "common.hpp"
#include "info.hpp"
#include "kernels.hpp"
#include "log.hpp"
#include "options.hpp"
#include "sensors.hpp"
#include "status.hpp"
#include "ui.hpp"
#include "version.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <signal.h>
#include <time.h>
#include <unistd.h>

namespace {

void usage() {
    std::string phases, opt_in;
    for (int i = 0; i < cpu_phase_count(); i++) {
        std::string &to = cpu_phase_opt_in(i) ? opt_in : phases;
        to += std::string(to.empty() ? "" : ", ") + cpu_phase_name(i);
    }
    printf(
        "gratwanderung %s: stress test for Zen 4 / Zen 5 and DDR5 with result checking\n"
        "\n"
        "  gratwanderung cpu  [--duration D] [--cpus LIST] [--phases LIST] [--anchor LIST] [--mix M] [--mem GiB]\n"
        "                     [--seed S]\n"
        "  gratwanderung ram  [--duration D] [--cpus LIST] [--mem GiB] [--seed S] [--dimm-limit C]\n"
        "  gratwanderung selftest\n"
        "  gratwanderung info\n"
        "\n"
        "cpu       load jumps, one core at a time at full boost, storms of short processes, AVX-512 / AVX2 /\n"
        "          scalar switching; every result is checked\n"
        "ram       DRAM test (DDR5): every thread runs memory tests over almost all free memory; run it as\n"
        "          root, so the memory is locked and errors show physical addresses. It stops when a DIMM\n"
        "          gets too hot\n"
        "selftest  checks the error detection with faults made on purpose: exit code 0 = all of them were found\n"
        "info      the CPU, its cores, the sensors, memory and watchdog of this machine: add it to a bug report\n"
        "\n"
        "On a terminal the test shows a full-screen display; q or Ctrl-C stops it.\n"
        "\n"
        "  --duration D     90s, 30m, 8h, 2d; 0 = until Ctrl-C (default)\n"
        "  --cpus LIST      logical CPUs to use, for example 0-5 or 4,10 (default: all)\n"
        "  --phases LIST    cpu: only these phases, separated by commas (default: all; the storms first):\n"
        "                   %s\n"
        "                   only when named (for the tuner's searches): %s\n"
        "  --anchor LIST    cpu, join phase: these CPUs stay busy while the others switch on and off together\n"
        "                   (default: one core after the other)\n"
        "  --mix M          cpu: the same work mix in every phase: heavy, int, mem, isa or light, or one kernel\n"
        "                   alone: gemm, fma, eigen, ntt, fft, bigmul or fftdram\n"
        "  --mem GiB        memory under test (cpu: half of the available memory, at most 16, 0 = none;\n"
        "                   ram: the available memory minus a reserve of max(1.5 GiB, 6 %%))\n"
        "  --seed S         seed of the random sequence (printed at the start, to repeat a run)\n"
        "  --dimm-limit C   ram: stop when a DIMM's temperature sensor reads this many degrees Celsius\n"
        "                   (default: %g, where the normal operating range of DDR5 ends; 0 = never)\n"
        "  --stop-on-error  stop at the first error (within 1 s)\n"
        "  --log FILE       log file (default: a new file in /var/log/gratwanderung as root, else in\n"
        "                   ~/.local/state/gratwanderung)\n"
        "  --status FILE    the state of the test as JSON, rewritten every second (for gratwanderung-tune)\n"
        "  --plain          no full-screen display: plain lines, one heartbeat every 5 s (also used when the\n"
        "                   output is not a terminal; the log gets a heartbeat every second in every case)\n"
        "  --version, --help\n"
        "\n"
        "Exit code: 0 no errors, 1 errors, 2 could not start, 3 stopped before --duration ended,\n"
        "4 the RAM test stopped because a DIMM reached --dimm-limit. After a freeze, read the end of the log.\n",
        GW_VERSION, phases.c_str(), opt_in.c_str(), DIMM_LIMIT_DEFAULT_C);
}

[[noreturn]] void fail(const std::string &msg) {
    fprintf(stderr, "gratwanderung: %s (see --help)\n", msg.c_str());
    exit(EXIT_NO_START);
}

std::string self_path() {
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) {
        perror("gratwanderung: /proc/self/exe");
        exit(EXIT_NO_START);
    }
    exe[n] = 0;
    return exe;
}

// A CPU half that ended early fails the selftest even when the RAM half then finds all of its faults.
int run_selftest(const Options &o, const Sensors &sensors) {
    TestResult cpu = run_cpu_test(o.cpu, sensors);
    if (cpu.exit_code == EXIT_STOPPED || cpu.exit_code == EXIT_NO_START) return cpu.exit_code;
    clear_stop();
    TestResult ram = run_ram_test(o.ram, sensors);
    if (ram.exit_code == EXIT_STOPPED || ram.exit_code == EXIT_NO_START) return ram.exit_code;
    const int cpu_expected = cpu_selftest_faults(), ram_expected = ram_selftest_faults();
    bool ok = selftest_half_ok(cpu_expected, cpu) && selftest_half_ok(ram_expected, ram);
    if (ok)
        logline(true, "selftest OK: all %d faults made on purpose were found and reported correctly", cpu_expected + ram_expected);
    else
        logline(true, "selftest FAILED: CPU test %d of %d faults made, %d reported correctly; RAM test %d of %d made, %d "
                      "reported correctly: the error detection of this build does not work",
                cpu.faults_made, cpu_expected, cpu.faults_found, ram.faults_made, ram_expected, ram.faults_found);
    return ok ? EXIT_OK : EXIT_ERRORS;
}

void status_crash_hook(int sig, int cpu) { StatusFile::write_crashed(sig, cpu); }

}   // namespace

// The CPU was checked before this runs (src/entry.cpp).
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "child")) return child_main(argc, argv);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(); return EXIT_OK; }
        if (!strcmp(argv[i], "--version")) {
#ifdef __clang__
            const char *compiler = "clang " __clang_version__;
#else
            const char *compiler = "GCC " __VERSION__;
#endif
            printf("gratwanderung " GW_VERSION "\nbuilt with %s and Eigen %s\n", compiler, eigen_version());
            return EXIT_OK;
        }
    }
    if (argc < 2) {
        fprintf(stderr, "usage: gratwanderung cpu | ram | selftest | info [options]\n"
                        "       gratwanderung --help for the options\n");
        return EXIT_NO_START;
    }
    if (!strcmp(argv[1], "info")) {
        if (argc > 2) fail("info takes no options");
        return run_info(GW_VERSION);
    }
    if (strcmp(argv[1], "cpu") && strcmp(argv[1], "ram") && strcmp(argv[1], "selftest"))
        fail(std::string("unknown command ") + argv[1]);
    Options o;
    std::string bad;
    if (!parse_options(argc, argv, o, bad)) fail(bad);
    TestOptions &both = o.both;

    // the whole process is restricted to them, so the storm's processes run there too
    std::vector<int> allowed = allowed_cpus();
    if (both.cpus.empty()) both.cpus = allowed;
    for (int c : both.cpus)
        if (!std::binary_search(allowed.begin(), allowed.end(), c))
            fail("CPU " + std::to_string(c) + " of --cpus does not exist or this process may not use it (allowed: "
                 + cpu_list_str(allowed) + ")");
    for (int c : o.cpu.anchor)
        if (!std::binary_search(both.cpus.begin(), both.cpus.end(), c))
            fail("CPU " + std::to_string(c) + " of --anchor is not one of the tested CPUs " + cpu_list_str(both.cpus));
    if (!restrict_to_cpus(both.cpus)) fail("cannot restrict the process to CPUs " + cpu_list_str(both.cpus));

    if (both.seed == 0) both.seed = (uint64_t)time(nullptr) ^ ((uint64_t)getpid() << 32);
    if (both.log_path.empty()) {
        both.log_path = default_log_path(o.test.c_str());
        if (both.log_path.empty()) fail("cannot create the folder for the log; give a file with --log");
    }
    if (!log_open(both.log_path)) {
        perror(("gratwanderung: " + both.log_path).c_str());
        return EXIT_NO_START;
    }

    StatusFile status;
    if (!o.status_path.empty() && !status.open(o.status_path)) {
        perror(("gratwanderung: " + o.status_path).c_str());
        return EXIT_NO_START;
    }

    Sensors sensors;
    sensors.find(both.cpus);
    install_signal_handlers();
    // A program started by one that ignores SIGCHLD ignores it as well. The kernel then removes every ended process itself,
    // and waitpid() never sees one: the storm would wait for its first processes for ever and start no other.
    signal(SIGCHLD, SIG_DFL);
    install_crash_handler("ENGINE");
    crash_stack_for_this_thread();
    add_crash_hook(status_crash_hook);

    both.version = GW_VERSION;
    both.selftest = o.test == "selftest";
    both.status = status.active() ? &status : nullptr;
    Ui ui;
    if (!both.selftest) both.ui = &ui;
    static_cast<TestOptions &>(o.cpu) = static_cast<TestOptions &>(o.ram) = both;
    o.cpu.exe = self_path();

    if (both.selftest) return run_selftest(o, sensors);
    ui.start(o.plain);
    bool dashboard = ui.dashboard();
    int code = o.test == "cpu" ? run_cpu_test(o.cpu, sensors).exit_code : run_ram_test(o.ram, sensors).exit_code;
    ui.stop();
    if (dashboard) printf("log: %s\n", both.log_path.c_str());
    return code;
}
