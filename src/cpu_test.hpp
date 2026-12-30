// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The CPU test (`gratwanderung cpu`): load transients, process storms and checked compute kernels.
#pragma once

#include "common.hpp"
#include "storm.hpp"
#include "test_common.hpp"

#include <string>
#include <vector>

class Sensors;

// Which kernels a busy worker runs. Every kernel family has a mix of its own, so that the loads can be compared.
enum Mix {
    MIX_HEAVY, MIX_ISA, MIX_MEM, MIX_FMA, MIX_GEMM, MIX_EIGEN, MIX_LIGHT,
    MIX_INT,       // the integer kernels: ntt and bigmul
    MIX_NTT, MIX_FFT, MIX_BIGMUL, MIX_FFTDRAM,   // only that kernel
    MIX_COUNT
};
extern const char *const mix_names[MIX_COUNT];
int mix_index(const std::string &name);         // -1 when unknown

int cpu_phase_count();
const char *cpu_phase_name(int i);
bool cpu_phase_opt_in(int i);                   // runs only when --phases names it
int cpu_phase_index(const std::string &name);   // -1 when unknown

struct CpuOptions : TestOptions {
    std::vector<int> phases;    // indices into the phase table; empty = all that are not opt-in
    std::vector<int> anchor;    // join phase: the CPUs that stay busy; empty = walk the cores
    int mix = -1;               // for every phase; -1 = drawn per phase
    double mem_gib = -1;        // memory under test, -1 = half of the available memory, at most 16 GiB
    // Hidden option --storm: fixed storm parameters instead of drawn ones, for measurements (parse_storm_spec()).
    int storm_conc = 0, storm_bg = 0;
    bool storm_short = false;
    // Hidden option --start-fault: a StartFault. One byte, here: it fills a gap, so no other member moves (a new place in
    // the cache lines can change the speed of the workers by a percent).
    unsigned char start_fault = 0;
    StormPlan storm_plan;
    int hang = 0;               // hidden option --hang: a HangOnPurpose
    std::string exe;            // this binary, for the process storm
};

// Hidden option --hang, for trying out the hang detection. worker: the first one spins inside its first unit; cpu:
// the CPUs of the last core look dead to the watch (cpu_watch.hpp) for two seconds, from the second second on.
enum HangOnPurpose { HANG_NONE, HANG_CHILD_SPIN, HANG_CHILD_SLEEP, HANG_WORKER, HANG_CPU };

// Hidden option --start-fault, for the tests: a crash, or a wrong last result, while the reference results are made.
enum StartFault { START_FAULT_NONE, START_FAULT_CRASH, START_FAULT_REFERENCE };

// One look at a worker that finished no unit for `still_s`, used `cpu_s` of CPU time meanwhile, and had the run flag
// RUN or BURST on a look in that time (`busy`). One that only waits for a CPU uses no CPU time and is not stalled.
bool worker_stalled(double still_s, double cpu_s, bool busy, const HangLimits &l);

TestResult run_cpu_test(const CpuOptions &o, const Sensors &sensors);
int cpu_selftest_faults();

// The storm's process: `gratwanderung child KERNEL MILLISECONDS MEBIBYTES REFERENCE LOG_FD LOG_T0 REPORT_FD`.
int child_main(int argc, char **argv);
