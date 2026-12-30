// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The inside of the CPU test, shared by cpu_test.cpp (workers, errors, selftest, status, the run) and cpu_phases.cpp.
#pragma once

#include "cpu_test.hpp"
#include "kernels.hpp"
#include "memtest.hpp"
#include "sched.hpp"
#include "status.hpp"
#include "storm.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr size_t MEM_CHUNK = 1u << 20;           // bytes of one memory unit
constexpr size_t CHUNK_LINES = MEM_CHUNK / MEM_LINE;
constexpr int MIX_ONE_KERNEL = MIX_COUNT;        // selftest only: every unit is the kernel in one_kernel_
constexpr int CONTROLLER_NICE = -10;             // as root: the controller thread, so its timers preempt workers

enum { IDLE = 0, RUN = 1, BURST = 2 };   // values of CpuWorker::run
enum { FAULT_NONE = 0, FAULT_FLIP = 1, FAULT_STALL = 2 };   // values of CpuWorker::corrupt_next

struct alignas(64) CpuWorker {
    std::atomic<int> run{IDLE};
    // selftest: FAULT_FLIP flips a bit in the next result; FAULT_STALL spins in the next unit until it is reset
    std::atomic<int> corrupt_next{FAULT_NONE};
    // BURST: busy for burst_on_us, asleep for burst_off_us, again and again
    std::atomic<uint32_t> burst_on_us{0}, burst_off_us{0};
    std::atomic<int> mix_override{-1};  // a Mix for this worker alone, -1 = none
    std::atomic<uint64_t> wakeups{0};   // idle -> busy transitions
    int cpu = 0;
    std::atomic<uint64_t> units[K_COUNT];
    Rng rng;                            // picks the kernels
    unsigned isa_idx = 0;               // for the mixes that run their kernels in turn
    // memory under test, one chunk of 1 MiB per memory unit
    uint64_t *mem = nullptr;
    size_t chunks = 0, chunk = 0;
    std::atomic<uint64_t> pass{0};
    uint64_t seed = 0;
    std::vector<double> written;        // when each chunk was written
    MemCtx ctx;
    MemInject inject;
    std::thread th;
    // for the stall watch: `cpu_clock` (the thread's CPU time) is valid once `ready`, after the first touch of its memory
    clockid_t cpu_clock = 0;
    std::atomic<bool> ready{false}, done{false};
};

// One worker, as the stall watch knows it (monitor thread, or the controller at the end; under stall_mu_).
struct StallWatch {
    bool started = false;
    uint64_t units = 0;                 // the unit counter at its last move
    double moved_at = 0, cpu_at_move = 0;   // at that move: the time, and the thread's CPU time
    bool busy = false;                  // the run flag was RUN or BURST on a look since
    bool reported = false;
    Suspicion suspicion;
};

class CpuTest {
public:
    CpuTest(const CpuOptions &o, const Sensors &sensors)
        : o_(o), sensors_(sensors), rng_(o.seed),
          storm_(o.exe, [this](const char *kind, int cpu, const std::string &text) { record_error(kind, cpu, text); }) {}
    ~CpuTest();
    TestResult run();
    int stuck_workers() const { return stuck_workers_; }   // still running on this object's data after run()

    typedef void (CpuTest::*PhaseFn)(double end);
    struct Phase {
        const char *name;
        int weight;         // share in the random sequence
        int min_s, max_s;   // length of one slice
        PhaseFn fn;
        bool opt_in;        // runs only when --phases names it
    };
    static const Phase phases[];
    static const int phase_count;

private:
    // workers
    void worker_main(CpuWorker *wp);
    void unit(CpuWorker &w, KernelScratch &scratch);
    Kernel pick(CpuWorker &w);
    void mem_unit(CpuWorker &w);
    void set_run(int i, int v);
    void set_all(int v);
    int active_count() const;
    uint64_t total_units() const;

    // errors
    void error(const char *kind, int cpu, std::atomic<uint64_t> &counter, const char *fmt, ...)
        __attribute__((format(printf, 5, 6)));
    void record_error(const char *kind, int cpu, const std::string &text);   // counted by the caller already
    uint64_t all_errors() { return errors_.load() + report_.errors.load(); }

    // phases (cpu_phases.cpp)
    void set_phase(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    std::string phase_text();
    void pick_mix(bool frozen);
    const char *mix_name() const {
        int m = mix_.load();
        return m < MIX_COUNT ? mix_names[m] : "selftest";
    }
    void phase_full(double end);
    void phase_square(double end);
    void phase_stagger(double end);
    void phase_single(double end);
    void phase_ramp(double end);
    void phase_storm(double end);
    void phase_corestorm(double end);
    void storm(double end, int conc, const std::vector<int> &busy, bool short_children, const StormPlan &plan);
    StormPlan storm_plan() const;
    int core_number(int c) const;
    void storm_on_core(int c, double end, int conc, int bg, bool short_children, const StormPlan &plan, int first_busy = 0,
                       int busy_mix = -1);
    void phase_isa(double end);
    void phase_idle(double end);
    void phase_burst(double end);
    void phase_steady(double end);
    void phase_join(double end);
    void phase_stormstart(double end);
    void phase_jump(double end);
    void phase_transition(double end);
    struct TransitionLoad {
        std::vector<int> light, heavy;      // threads (worker indices)
        int after = -1;                     // the thread that goes on with light code
        // a storm: its processes at a time, and whether they only take fresh memory while the heavy threads run fma
        int conc = 0;
        bool very_short = false, beside_fma = false;
        StormPlan plan;
    };
    int one_thread_of(int c);
    TransitionLoad transition_load(const TransitionRound &r);
    std::string transition_text(const TransitionRound &r, const TransitionLoad &l) const;
    uint64_t total_wakeups() const;
    void run_phases(const std::vector<int> &enabled, int force_mix, double t_end);

    // selftest
    bool wait_for(const std::function<bool()> &done, double seconds);
    void selftest(TestResult &res);

    // the parts of run()
    bool make_references();
    bool plan_memory();
    void log_header(const std::vector<int> &enabled, size_t dram_bytes);
    bool make_workers();
    void hang_on_purpose();
    void log_summary(const TestResult &res, const Status &st);

    void monitor_main();
    void watch_main(int cpu, double delay);
    void check_stalls(double t);
    void drain_storm();
    void join_workers();
    void fill_status(Status &st, const SensorValues &now, uint64_t units_per_s, double processes_per_s);

    CpuOptions o_;
    const Sensors &sensors_;
    MemReport report_;                      // errors of the memory units
    int n_ = 0;                             // workers (= logical CPUs)
    std::vector<CpuWorker *> w_;
    std::vector<std::vector<int>> core_workers_;   // physical core -> its worker indices
    std::vector<int> core_numbers_;         // their numbers in the machine (-1 = not known), for the texts
    std::vector<int> anchor_;               // --anchor as worker indices, empty = the join phase walks the cores
    Bag core_walk_;                         // for the single-core phases
    size_t per_worker_ = 0;                 // bytes of memory under test per worker
    bool have_mem_ = false;
    uint64_t gold_[K_COMPUTE] = {0};        // reference results
    std::atomic<int> mix_{MIX_HEAVY};
    std::atomic<int> one_kernel_{K_FMA};
    bool enabled_by_default_ = false;       // no --phases
    bool mix_forced_ = false;               // --mix: the phases must not choose a mix themselves
    double t_start_ = 0, duration_ = 0;
    Rng rng_;                               // controller thread only

    // errors other than the memory units' (in report_) and the storm's (in storm_)
    std::atomic<uint64_t> errors_{0}, compute_errors_{0}, worker_stalls_{0};
    std::mutex err_mu_;
    std::map<int, uint64_t> errors_by_cpu_;
    uint64_t errors_without_cpu_ = 0;
    bool has_first_error_ = false;
    ErrorEvent first_error_, last_error_;

    std::mutex phase_mu_;
    char phase_[256] = "start";

    Storm storm_;                           // controller thread only, except its counters
    Bag storm_walk_;                        // for the storm on one core
    bool storm_failed_ = false;             // a storm slice could not start a single process
    int base_nice_ = 0;                     // the nice value the program was started with
    bool raised_ = false;                   // the controller runs at CONTROLLER_NICE

    HangLimits hang_;                       // for the workers (the storm has its own copy)
    std::mutex stall_mu_;
    std::vector<StallWatch> stall_;         // per worker
    int stuck_workers_ = 0;                 // workers that did not end at the end of the test

    SensorValues sensors_max_;              // monitor thread only
    Status topology_;                       // cores and core_ccd, filled once
    // last, so that no member above moves (a new place in the cache lines can change the speed of the workers by a percent):
    FirstMemoryError first_memory_error_;   // the threads that fill a status, one at a time
    int jumped_to_ = -1;                    // the core the storm of the jump phase is on (-1: none yet)
};
