// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Clock, random numbers, the stop flag, CPU topology, small file readers and option parsing.
#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <time.h>

// ---------------------------------------------------------------- clock (CLOCK_MONOTONIC, seconds)

double now_s();
// "No end": a run until stopped. Compare against it; never convert it to an integer.
static constexpr double NO_END = 1e300;
// A CLOCK_MONOTONIC time as a timespec, clamped to about 30 000 years.
timespec to_timespec(double t);
// False at once when the stop flag is set or gets set. Whoever sets the flag wakes all sleepers, so nothing polls it.
bool sleep_until(double t);
bool sleep_for(double s);
void sleep_plain(double s);       // whatever the stop flag says (for the clean-up after a stop)

// ---------------------------------------------------------------- random numbers

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed ? seed : 1) {}
    uint64_t next() { s += 0x9e3779b97f4a7c15ULL; return mix64(s); }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    int range(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }   // inclusive
    double loguni(double lo, double hi) { return lo * std::pow(hi / lo, uni()); }
};

// ---------------------------------------------------------------- futex and the stop flag

void futex_wait(std::atomic<int> *a, int v);
void futex_wait_for(std::atomic<int> *a, int v, double seconds);   // also returns when the time is over
void futex_wake(std::atomic<int> *a);

enum StopReason { RUNNING = 0, STOP_END = 1, STOP_SIGNAL = 2 };
extern std::atomic<int> g_stop;   // the stop flag of the whole program, set by signals, the q key and the end

inline bool stopping() { return g_stop.load(std::memory_order_relaxed) != RUNNING; }
void request_stop();              // end of the test or --stop-on-error; keeps an earlier signal
void request_user_stop();         // the q key: counts like Ctrl-C (a stop before the end)
bool stopped_by_signal();
void clear_stop();                // between the parts of `selftest`
void install_signal_handlers();   // SIGINT, SIGQUIT, SIGTERM, SIGHUP set the stop flag; SIGPIPE is ignored

// For the calling thread. set_thread_nice() is false when the kernel refuses (below the current value only root may go).
bool set_thread_nice(int nice);
void set_precise_timers();

// ---------------------------------------------------------------- result of a test

// 0 no errors, 1 errors, 2 could not start, 3 stopped before --duration ended, 4 a DIMM reached --dimm-limit
enum ExitCode { EXIT_OK = 0, EXIT_ERRORS = 1, EXIT_NO_START = 2, EXIT_STOPPED = 3, EXIT_TOO_HOT = 4 };

struct TestResult {
    int exit_code = EXIT_OK;
    uint64_t errors = 0;
    uint64_t mem_errors = 0;   // of these: wrong memory words
    int faults_made = 0, faults_found = 0;   // selftest: faults made on purpose, and those reported correctly
};

// One half of `selftest` passed: it made all `expected` faults and reported each of them correctly.
bool selftest_half_ok(int expected, const TestResult &r);

// ---------------------------------------------------------------- files

long read_long(const std::string &path);          // LONG_MIN when the file cannot be read
std::string read_str(const std::string &path);    // first line, without the line end
long meminfo_kb(const char *key);                 // 0 when the key is missing
std::string cpuinfo(const char *key);   // a field of the first CPU in /proc/cpuinfo; "?" without it
// For a public bug report: the values of UUIDs, `cryptdevice=` and `rd.luks.*` become "...".
std::string redact_cmdline(const std::string &cmdline);
// "" on AMD family 19h or 1Ah (Zen 4, Zen 5); otherwise a sentence that the test runs but has not been tested on this CPU.
std::string untested_cpu_note();
bool make_dirs(const std::string &path);          // like mkdir -p

// The time counters of the logical CPUs in /proc/stat, in clock ticks. The kernel accounts the idle time, it does not
// sample it, so short load pulses count.
struct CpuTime {
    uint64_t all = 0, idle = 0;    // idle: also while waiting for I/O
};
std::map<int, CpuTime> cpu_times(const std::string &proc_stat);
std::string read_cpu_lines();      // the lines of the CPUs, "" when /proc/stat cannot be read

// ---------------------------------------------------------------- hang detection
// A marginal core can hang a thread. The storm watches its processes, the monitor the workers. Both use wall time and the
// thread's own CPU time, and count a hang only after several looks, so a thread that only waits for a CPU is not flagged.

struct HangLimits {
    double look_every_s = 1;      // the storm looks at its processes at most this often
    // A storm process is overdue after max(min_wall_s, wall_factor x its planned time).
    double min_wall_s = 2, wall_factor = 20;
    // It spins when it used max(min_cpu_s, cpu_factor x its planned time) of CPU time: enough to end many times over. It
    // sleeps when it is overdue, not runnable, and gained less than half of the time between two looks as CPU time.
    double min_cpu_s = 1, cpu_factor = 5;
    // A worker is stalled when it finished no unit for stall_s (the slowest takes well under 1 ms) but used stall_cpu_s.
    double stall_s = 5, stall_cpu_s = 2;
    // Every hang must hold on at least confirm_looks looks over at least confirm_s.
    double confirm_s = 2;
    int confirm_looks = 3;

    static HangLimits selftest();   // the same rules, scaled down so that the selftest stays short
};

struct Suspicion {
    double since = -1;
    int looks = 0;
    bool look(bool suspect, double t, double span_s, int min_looks) {
        if (!suspect) { since = -1; looks = 0; return false; }
        if (since < 0) since = t;
        ++looks;
        return looks >= min_looks && t - since >= span_s;
    }
};

// From /proc/<pid>/stat or /proc/self/task/<tid>/stat.
struct ProcLook {
    char state = '?';      // R running or runnable, S asleep, D asleep uninterruptibly, Z ended, T stopped ...
    double cpu_s = 0;
    int processor = -1;    // the CPU it last ran on
};
bool parse_proc_stat(const char *text, long ticks_per_s, ProcLook &out);
bool read_proc_stat(const char *path, ProcLook &out);

// ---------------------------------------------------------------- CPUs

void pin_to(int cpu);
std::vector<int> allowed_cpus();
bool restrict_to_cpus(const std::vector<int> &cpus);   // the calling thread; what it starts inherits it
// From sysfs. `root` is put in front of every path ("" = the real /sys; the unit tests give a fake tree).
std::vector<int> thread_siblings(int cpu, const std::string &root = "");   // the logical CPUs of cpu's core, cpu included
// One list of logical CPUs per physical core, in the order of their first CPU.
std::vector<std::vector<int>> cores_of(const std::vector<int> &cpus, const std::string &root = "");
// The numbers of these cores as `gratwanderung-tune` counts them: all physical cores in sysfs by (package,
// core_id), whatever CPUs the test was given. -1 for a core that cannot be placed.
std::vector<int> core_numbers(const std::vector<std::vector<int>> &cores, const std::string &root = "");
size_t l3_bytes(const std::vector<int> &cpus, const std::string &root = "");   // over all L3 caches these CPUs use
int l3_id(int cpu, const std::string &root = "");                            // the L3 cache (= CCD) of a CPU, 0 when unknown
std::string cpu_list_str(const std::vector<int> &cpus);   // "0-5,8"

// ---------------------------------------------------------------- option values
// All reject empty input, trailing text and values out of range.

bool parse_cpu_list(const std::string &s, std::vector<int> &out);   // Linux CPU list: "0-5", "4,10"; sorted, unique
bool parse_duration(const char *s, double &seconds);                // "90", "90s", "30m", "8h", "2d"; 0 is allowed
static constexpr double MAX_DURATION_S = 365.0 * 86400;
bool parse_double(const char *s, double &v);
bool parse_u64(const char *s, uint64_t &v);                         // decimal, 0x hex or 0 octal
