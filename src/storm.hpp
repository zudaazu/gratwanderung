// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The process storm. A process that finds an error writes its own line to the log (through the inherited descriptor)
// and sends a ChildReport. The CPU test decides when a storm runs; this class starts, counts and reaps the processes.
#pragma once

#include "common.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <spawn.h>
#include <sys/types.h>

// Exit codes of a storm process.
constexpr int CHILD_ERROR_EXIT = 42;             // it found an error (and reported it)
constexpr int CHILD_NO_MEMORY_EXIT = 43;         // it did not get its memory: no error of the hardware
constexpr int CHILD_CRASH_ON_PURPOSE = 90;       // "kernel" numbers for the selftest and --hang: crash,
constexpr int CHILD_SPIN_ON_PURPOSE = 91;        // spin forever,
constexpr int CHILD_SLEEP_ON_PURPOSE = 92;       // sleep forever

// Sent through the report pipe before the process ends with an error. Smaller than PIPE_BUF, so a write is atomic.
struct ChildReport {
    int32_t pid, kind, cpu, kernel;
    uint64_t got, want;
    // a crash: as in CrashInfo (log.hpp)
    int32_t age_ms, has_addr, ip_in_program;
    uint64_t addr, ip;
    char where[24];                              // "" when unknown
    // every report: ms in the present stage (-1: unknown), and its round of memory and kernel (more than one only
    // with cycles=N)
    int32_t stage_ms, cycle, cycles;
};
enum { REPORT_COMPUTE = 1, REPORT_MEMORY = 2, REPORT_CRASH = 3 };

enum class ChildExit {
    CLEAN,             // exit code 0
    STOPPED,           // SIGINT, SIGTERM, SIGHUP, or SIGKILL while stopping
    KILLED,            // SIGKILL during the test: most likely the out-of-memory killer; no error
    NO_MEMORY,         // no error
    CRASHED,           // any other signal: an error
    COMPUTE_ERROR,     // an error, with kernel and values
    OTHER_ERROR,       // a memory report or none: an error, the details are in the log
    UNEXPECTED_EXIT,   // its control flow went wrong: an error
};
ChildExit classify_child_exit(int wait_status, const ChildReport *report, bool stopping);

// Its kernel time, and 1 ms per MiB of fresh memory (256 MiB took 70 to 80 ms on a 9600X under full load).
double child_plan_s(int ms, int mb);
bool child_overdue(double plan_s, double elapsed_s, const HangLimits &l);
// `prev_cpu_s`: the CPU time at the look before, `since_prev_s` ago (< 0: none). A process that is runnable but
// gets little CPU time waits for a CPU: NONE, as for one that has ended (Z) or was stopped (T).
enum class HangSign { NONE, SPINNING, SLEEPING };
HangSign child_hang_sign(double plan_s, double elapsed_s, const ProcLook &now, double prev_cpu_s, double since_prev_s,
                         const HangLimits &l);

// ALL: the heavy kernels, and for the very short processes every kernel. FROZEN: the lists of the time the draw
// order of --storm was frozen. AVX512: as FROZEN, but the very short processes take AVX-512 kernels only.
enum class StormKernels { ALL, FROZEN, AVX512 };

// The default is the whole process: fresh memory (the short ones), then a kernel.
struct StormPlan {
    StormKernels kernels = StormKernels::ALL;
    int kernel = -1;                                         // -1 = drawn from the lists
    enum Part { WHOLE, COMPUTE, MEMORY } part = WHOLE;       // the short ones: without fresh memory, or that alone
    // --storm ...,mb= ms= cycles=, for the short ones: instead of 0 to 256 MiB and 2 to 300 ms (-1: not given);
    // rounds of both
    int mb_lo = -1, mb_hi = -1, ms_lo = -1, ms_hi = -1;
    int cycles = 1;
};
// --storm's KIND: "classic" (the short ones), "short" (very short, any kernel), "avx512" (very short, AVX-512 only),
// "compute", "memory" (short ones doing only that part), or a kernel's name (short ones). False when there is no such kind.
bool storm_kind(const std::string &kind, StormPlan &plan, bool &very_short);
// PROCESSES,BUSY[,KIND][,KEY=VALUE]... with the keys mb (MiB of fresh memory, 0 to 1024), ms (of kernel, 0 to
// 10000), both N or LO-HI, and cycles (1 to 100), each at most once and only for the short processes. For
// measuring which part of a storm process makes a core fail. False with the reason in `why`.
bool parse_storm_spec(const std::string &spec, int &processes, int &busy, StormPlan &plan, bool &very_short, std::string &why);
// ", mb=8, ms=5-40, cycles=8" for the keys that are given
std::string storm_plan_keys(const StormPlan &plan);

class Storm {
public:
    // Gets every error of a storm process: the kind for the status file, the CPU (-1 = unknown) and the line.
    typedef std::function<void(const char *kind, int cpu, const std::string &text)> ErrorFn;

    // `name` is argv[0] of the processes. They start from /proc/self/exe, even when the file was replaced or deleted
    // since: one built from other code would check its results against reference values that are not its own.
    Storm(const std::string &name, ErrorFn on_error) : name_(name), on_error_(std::move(on_error)) {}
    ~Storm();
    Storm(const Storm &) = delete;
    Storm &operator=(const Storm &) = delete;

    void setup();   // before the first start
    // A process inherits the priority of the thread that starts it: a raised controller drops to base_nice for that moment.
    void set_priority(int base_nice, int raised_nice, bool raised);

    bool spawn(int kernel, int ms, int mb, uint64_t reference, int cycles = 1);
    // The classic process: a heavy kernel for 2 to 300 ms and up to 256 MiB of fresh memory. The very short one: 1
    // to 8 ms of any kernel, no memory. The order of the draws is fixed; the keys mb and ms draw after the fixed
    // ones, for the classic one only.
    bool spawn_random_child(Rng &rng, bool short_child, const uint64_t *reference, const StormPlan &plan);
    void reap(bool block);
    void kill_all();                    // the end of the test: SIGKILL, then reap them all
    // At most every hang_limits.look_every_s; one clock read otherwise. Only a process past its time is read in /proc. A
    // confirmed hang is reported as `child_hung` with the CPU the process last ran on, and the process is killed.
    void watch() {
        double t = now_s();
        if (t >= next_look_) look_at_children(t);
    }
    bool overdue_children(double t) const;   // one that was not killed yet is past its time

    HangLimits hang_limits;
    int next_kernel = -1;               // --hang child-*: for the next process, instead of the drawn one

    void new_budget();                  // a quarter of the memory available now, for all children together
    size_t running() const { return kids_.size(); }
    bool may_spawn() const { return now_s() >= spawn_retry_at_; }   // a failed start waits a second

    int confined_cpu = -1;              // Kid::cpu of the next process
    std::atomic<uint64_t> spawned{0}, child_errors{0}, child_crashes{0}, child_hangs{0};
    std::atomic<uint64_t> spawn_failures{0};
    int last_spawn_error = 0;                  // errno of the last failed start
    double seconds = 0;                 // time spent in storms
    uint64_t storm_spawned = 0;         // processes started in that time

private:
    struct Kid {
        pid_t pid = -1;
        int mb = 0, ms = 0;             // its plan
        int cpu = -1;                   // the first CPU of the core it is confined to, or -1
        int kernel = -1;
        double start = 0, plan_s = 0;   // plan_s: child_plan_s()
        bool hung = false;              // reported and killed
        double prev_cpu_s = -1, prev_t = 0;   // at the last look
        Suspicion suspicion;
    };

    void read_reports();
    void ended(pid_t pid, int wait_status, const Kid &kid, const ChildReport *report);
    void look_at_children(double t);

    std::string name_;
    ErrorFn on_error_;
    std::vector<Kid> kids_;
    std::map<pid_t, ChildReport> reports_;
    int report_pipe_[2] = {-1, -1};
    posix_spawnattr_t spawn_attr_;
    bool spawn_attr_ready_ = false;
    long budget_mb_ = 0, used_mb_ = 0;
    double spawn_retry_at_ = 0;
    double next_look_ = 0;
    int base_nice_ = 0, raised_nice_ = 0;
    bool raised_ = false;
    bool said_spawn_failed_ = false, said_no_memory_ = false, said_killed_ = false;
};
