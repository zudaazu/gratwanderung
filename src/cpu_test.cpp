// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The CPU test (docs/METHOD.md). A worker whose run flag is 0 sleeps in a futex, so its core reaches deep C-states
// between load steps. The controller (the thread that calls run()) raises its own priority where the system allows
// it (as root, or with a nice limit for the user), so its timers preempt a worker at once; workers and storm
// processes keep the priority the program was started with (measured: docs/dev/PERFORMANCE.md).
#include "cpu_test_impl.hpp"

#include "cpu_watch.hpp"
#include "log.hpp"
#include "sensors.hpp"
#include "ui.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

const char *const mix_names[MIX_COUNT] = {"heavy", "isa", "mem", "fma", "gemm", "eigen", "light", "int", "ntt", "fft", "bigmul",
                                       "fftdram"};

int mix_index(const std::string &name) {
    for (int i = 0; i < MIX_COUNT; i++)
        if (name == mix_names[i]) return i;
    return -1;
}

CpuTest::~CpuTest() {
    for (CpuWorker *w : w_) {
        if (w->mem) munmap(w->mem, per_worker_);
        delete w;
    }
}

// ---------------------------------------------------------------- errors

// Counts one error and logs it (the first 200). `kind` is the name in the status file.
void CpuTest::error(const char *kind, int cpu, std::atomic<uint64_t> &counter, const char *fmt, ...) {
    char msg[600];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    ++counter;
    record_error(kind, cpu, msg);
}

// The caller has raised the error's own counter.
void CpuTest::record_error(const char *kind, int cpu, const std::string &text) {
    uint64_t n = ++errors_;
    ErrorEvent e;
    e.at_s = now_s() - t_start_;
    e.kind = kind;
    e.cpu = cpu;
    e.phase = phase_text();
    e.text = text;
    {
        std::lock_guard<std::mutex> g(err_mu_);
        if (cpu >= 0) ++errors_by_cpu_[cpu];
        else ++errors_without_cpu_;
        if (!has_first_error_) { has_first_error_ = true; first_error_ = e; }
        last_error_ = e;
    }
    if (n <= 200) logline(true, "!!! %s", text.c_str());
}

// ---------------------------------------------------------------- workers

// Checks one chunk against the pattern written one full pass earlier (so it sat in DRAM), then rewrites it (non-temporal).
void CpuTest::mem_unit(CpuWorker &w) {
    uint64_t *base = w.mem + w.chunk * (MEM_CHUNK / 8);
    uint64_t pass = w.pass.load(std::memory_order_relaxed);
    Pat cur = cycle_pat(pass, w.seed);
    double t = now_s();
    if (pass == 0) {
        mem_fill(w.ctx, base, CHUNK_LINES, cur);
    } else {
        mem_inject_point(w.ctx, T_RETENTION, base, CHUNK_LINES);
        mem_verify_write(w.ctx, base, CHUNK_LINES, cycle_pat(pass - 1, w.seed), cur, T_RETENTION, t - w.written[w.chunk]);
    }
    w.written[w.chunk] = t;
    if (++w.chunk == w.chunks) {
        w.chunk = 0;
        w.pass.store(pass + 1, std::memory_order_relaxed);
    }
}

Kernel CpuTest::pick(CpuWorker &w) {
    int m = w.mix_override.load(std::memory_order_relaxed);
    switch (m >= 0 ? m : mix_.load(std::memory_order_relaxed)) {
    case MIX_ISA: {
        // every unit another kind of code than the one before
        static const Kernel seq[] = {K_SCALAR, K_FMA, K_AVX2, K_NTT, K_BIGMUL, K_GEMM, K_SCALAR, K_FFT, K_AVX2, K_EIGEN};
        return seq[w.isa_idx++ % (sizeof seq / sizeof seq[0])];
    }
    case MIX_MEM: return (have_mem_ && w.rng.uni() < 0.7) ? K_MEM : K_GEMM;
    case MIX_FMA: return K_FMA;
    case MIX_GEMM: return K_GEMM;
    case MIX_EIGEN: return K_EIGEN;
    case MIX_LIGHT: return (Kernel)(K_FIRST_LIGHT + w.isa_idx++ % (unsigned)K_LIGHT_COUNT);
    case MIX_INT: return w.rng.uni() < 0.7 ? K_NTT : K_BIGMUL;
    case MIX_NTT: return K_NTT;
    case MIX_FFT: return K_FFT;
    case MIX_BIGMUL: return K_BIGMUL;
    case MIX_FFTDRAM: return K_FFTDRAM;
    case MIX_ONE_KERNEL: return (Kernel)one_kernel_.load(std::memory_order_relaxed);
    default: {
        double u = w.rng.uni();
        if (u < 0.40) return K_GEMM;
        if (u < 0.65) return K_FMA;
        if (u < 0.85) return K_EIGEN;
        if (u < 0.90) return K_AVX2;
        return have_mem_ ? K_MEM : K_GEMM;
    }
    }
}

__attribute__((noinline, cold)) static void stall_on_purpose(CpuWorker &w) {
    while (w.corrupt_next.load(std::memory_order_relaxed) == FAULT_STALL && !stopping()) __builtin_ia32_pause();
}

inline void CpuTest::unit(CpuWorker &w, KernelScratch &scratch) {
    Kernel k = pick(w);
    crash_note(kernel_names[k]);   // a crash says which kernel it was in
    if (k == K_MEM) {
        mem_unit(w);
    } else {
        uint64_t r = run_kernel(k, scratch);
        if (__builtin_expect(w.corrupt_next.load(std::memory_order_relaxed), 0)) {
            if (w.corrupt_next.load() == FAULT_STALL) {
                stall_on_purpose(w);
            } else {
                w.corrupt_next.store(FAULT_NONE);
                r ^= 1ULL << 20;
            }
        }
        if (__builtin_expect(r != gold_[k], 0))
            error("compute", w.cpu, compute_errors_, "COMPUTE ERROR #%llu worker cpu=%d kernel=%s got=%016llx want=%016llx",
                  (unsigned long long)compute_errors_.load() + 1, w.cpu, kernel_names[k], (unsigned long long)r,
                  (unsigned long long)gold_[k]);
    }
    w.units[k].fetch_add(1, std::memory_order_relaxed);
}

void CpuTest::worker_main(CpuWorker *wp) {
    CpuWorker &w = *wp;
    crash_stack_for_this_thread();
    pin_to(w.cpu);
    set_precise_timers();   // for the sleeps of the burst phase
    KernelScratch scratch;
    if (w.mem) {   // first touch from the owning core
        for (size_t i = 0; i < w.chunks * (MEM_CHUNK / 8); i += 512) w.mem[i] = 0;
    }
    // only now: the first touch above takes seconds of CPU time with much memory
    if (pthread_getcpuclockid(pthread_self(), &w.cpu_clock) == 0) w.ready.store(true, std::memory_order_release);
    while (!stopping()) {
        int mode = w.run.load(std::memory_order_acquire);
        if (mode == IDLE) {
            futex_wait(&w.run, IDLE);   // real idle: lets the core drop into deep C-states
            if (w.run.load(std::memory_order_relaxed) == RUN) w.wakeups.fetch_add(1, std::memory_order_relaxed);
        } else if (mode == RUN) {
            unit(w, scratch);
        } else {
            // busy for the on-time (at least one unit), then asleep; a change of the run flag ends the sleep at once
            w.wakeups.fetch_add(1, std::memory_order_relaxed);
            double until = now_s() + w.burst_on_us.load(std::memory_order_relaxed) * 1e-6;
            do unit(w, scratch);
            while (now_s() < until && w.run.load(std::memory_order_relaxed) == BURST);
            futex_wait_for(&w.run, BURST, w.burst_off_us.load(std::memory_order_relaxed) * 1e-6);
        }
    }
    w.done.store(true, std::memory_order_release);
}

// A worker sleeps on its run flag in IDLE and, between two bursts, in BURST: from RUN to IDLE nobody has to be woken.
void CpuTest::set_run(int i, int v) {
    int old = w_[(size_t)i]->run.exchange(v, std::memory_order_acq_rel);
    if (old != v && (v != IDLE || old == BURST)) futex_wake(&w_[(size_t)i]->run);
}

void CpuTest::set_all(int v) {
    for (int i = 0; i < n_; i++) set_run(i, v);
}

int CpuTest::active_count() const {
    int a = 0;
    for (CpuWorker *w : w_) a += w->run.load(std::memory_order_relaxed) != IDLE;
    return a;
}

uint64_t CpuTest::total_wakeups() const {
    uint64_t s = 0;
    for (CpuWorker *w : w_) s += w->wakeups.load(std::memory_order_relaxed);
    return s;
}

uint64_t CpuTest::total_units() const {
    uint64_t s = 0;
    for (CpuWorker *w : w_)
        for (int k = 0; k < K_COUNT; k++) s += w->units[k].load(std::memory_order_relaxed);
    return s;
}

// ---------------------------------------------------------------- selftest
// One fault per detection path; each must be reported once, for the right CPU.

bool CpuTest::wait_for(const std::function<bool()> &done, double seconds) {
    double end = now_s() + seconds;
    while (!done()) {
        if (now_s() >= end || !sleep_for(0.002)) return false;
        storm_.reap(false);
        storm_.watch();
    }
    return true;
}

void CpuTest::selftest(TestResult &res) {
    CpuWorker &w0 = *w_[0];
    auto step = [&](const char *what, bool ok) {
        res.faults_made++;
        res.faults_found += ok;
        logline(true, "selftest: %-58s %s", what, ok ? "found" : "NOT FOUND");
    };
    auto last = [&]() {
        std::lock_guard<std::mutex> g(err_mu_);
        return last_error_;
    };
    set_phase("selftest");
    logline(true, "selftest: every error line from here on is a fault made on purpose");
    mix_.store(MIX_ONE_KERNEL);

    for (int k = 0; k < K_COMPUTE && !stopping(); k++) {
        one_kernel_.store(k);
        uint64_t before = compute_errors_.load();
        w0.corrupt_next.store(FAULT_FLIP);
        set_run(0, RUN);
        bool ok = wait_for([&] { return compute_errors_.load() > before; }, 5);
        set_run(0, IDLE);
        sleep_plain(0.02);   // let the worker finish its unit and go idle
        ok = ok && compute_errors_.load() == before + 1 && last().cpu == w0.cpu
             && last().text.find(std::string("kernel=") + kernel_names[k] + " ") != std::string::npos;
        char what[80];
        snprintf(what, sizeof what, "wrong result of the %s kernel on cpu %d", kernel_names[k], w0.cpu);
        step(what, ok);
    }

    if (have_mem_ && !stopping()) {
        one_kernel_.store(K_MEM);
        w0.inject.check = T_RETENTION;
        w0.ctx.inject = &w0.inject;
        set_run(0, RUN);
        bool ok = wait_for([&] { return w0.pass.load() >= 1; }, 5);
        w0.inject.armed.store(true);
        ok = ok && wait_for([&] { return report_.errors.load() > 0; }, 5);
        set_run(0, IDLE);
        sleep_plain(0.02);
        std::vector<MemError> errs = report_.first_errors();
        ok = ok && report_.errors.load() == 1 && errs.size() == 1 && errs[0].addr == w0.inject.word
             && (errs[0].want ^ errs[0].got) == 1ULL << w0.inject.bit && errs[0].cpu == w0.cpu && errs[0].check == T_RETENTION;
        step("flipped bit in the memory under test", ok);
    }

    if (!stopping()) {
        uint64_t before = storm_.child_errors.load();
        bool ok = storm_.spawn(K_SCALAR, 1, 0, gold_[K_SCALAR] ^ 1)
                  && wait_for([&] { return storm_.child_errors.load() > before; }, 5);
        ok = ok && storm_.child_errors.load() == before + 1 && last().cpu >= 0 && last().text.find("kernel=scalar ") != std::string::npos;
        step("wrong result in a storm process (kernel and cpu named)", ok);
    }
    if (!stopping()) {
        uint64_t before = storm_.child_crashes.load();
        bool ok = storm_.spawn(CHILD_CRASH_ON_PURPOSE, 1, 0, 0)
                  && wait_for([&] { return storm_.child_crashes.load() > before; }, 5);
        ok = ok && storm_.child_crashes.load() == before + 1 && last().cpu >= 0;
        step("crash of a storm process (signal and cpu named)", ok);
    }

    for (int kind : {CHILD_SPIN_ON_PURPOSE, CHILD_SLEEP_ON_PURPOSE}) {
        if (stopping()) break;
        uint64_t before = storm_.child_hangs.load(), errors_before = errors_.load();
        bool ok = storm_.spawn(kind, 1, 0, 0) && wait_for([&] { return storm_.child_hangs.load() > before; }, 5);
        ok = ok && wait_for([&] { return storm_.running() == 0; }, 5);   // killed and reaped, without a second error
        bool spin = kind == CHILD_SPIN_ON_PURPOSE;
        ok = ok && storm_.child_hangs.load() == before + 1 && errors_.load() == errors_before + 1 && last().cpu >= 0
             && last().kind == "child_hung" && last().text.find(spin ? "spinning" : "asleep") != std::string::npos;
        step(spin ? "storm process that spins and never ends (cpu named)" : "storm process that sleeps and never ends (cpu named)",
             ok);
    }

    if (!stopping()) {
        uint64_t before = worker_stalls_.load();
        one_kernel_.store(K_FIRST_LIGHT);
        w0.corrupt_next.store(FAULT_STALL);
        set_run(0, RUN);
        bool ok = wait_for([&] {
            check_stalls(now_s());
            return worker_stalls_.load() > before;
        }, 5);
        w0.corrupt_next.store(FAULT_NONE);
        set_run(0, IDLE);
        sleep_plain(0.02);
        ok = ok && worker_stalls_.load() == before + 1 && last().cpu == w0.cpu && last().kind == "worker_stalled";
        char what[80];
        snprintf(what, sizeof what, "worker stuck in a unit on cpu %d", w0.cpu);
        step(what, ok);
    }
    mix_.store(MIX_HEAVY);
}

// ---------------------------------------------------------------- heartbeat and status

void CpuTest::fill_status(Status &st, const SensorValues &now, uint64_t units_per_s, double processes_per_s) {
    fill_common_status(st, o_, "cpu", t_start_, duration_, topology_, sensors_, now, sensors_max_);
    st.phase = phase_text();
    st.mix = mix_name();
    st.memory_errors = report_.errors.load();
    st.compute_errors = compute_errors_.load();
    st.child_crashes = storm_.child_crashes.load();
    st.child_errors = storm_.child_errors.load();
    st.child_hangs = storm_.child_hangs.load();
    st.worker_stalls = worker_stalls_.load();
    st.errors = errors_.load() + st.memory_errors;
    st.errors_by_cpu = report_.by_cpu();
    {
        std::lock_guard<std::mutex> g(err_mu_);
        for (auto &e : errors_by_cpu_) st.errors_by_cpu[e.first] += e.second;
        st.errors_without_cpu = errors_without_cpu_;
        st.has_first_error = has_first_error_;
        st.first_error = first_error_;
    }
    first_memory_error_.put(st, report_, t_start_, st.phase);
    st.units_per_s = units_per_s;
    st.processes = storm_.spawned.load();
    st.spawn_failures = storm_.spawn_failures.load();
    st.processes_per_s = processes_per_s;
}

void CpuTest::monitor_main() {
    crash_stack_for_this_thread();
    crash_note("monitor");
    uint64_t last_units = 0, last_procs = 0, last_wakeups = 0;
    int tick = 0;
    double next = now_s() + 1;
    while (sleep_until(next)) {
        next += 1;
        uint64_t u = total_units(), procs = storm_.spawned.load(), wakeups = total_wakeups();
        SensorValues now = sensors_.read();
        sensors_max_.keep_max(now);
        report_.set_dimm_text(now.dimm_text());
        bool dashboard = o_.ui && o_.ui->dashboard();
        ++tick;
        logline(!dashboard && tick % o_.print_every == 0,
                "HB act=%2d/%d units/s=%-7llu wakeups/s=%-6llu procs=%llu procs/s=%-4llu err=%llu mem_err=%llu | %s | %s",
                active_count(), n_, (unsigned long long)(u - last_units), (unsigned long long)(wakeups - last_wakeups),
                (unsigned long long)procs, (unsigned long long)(procs - last_procs), (unsigned long long)all_errors(),
                (unsigned long long)report_.errors.load(), now.text().c_str(), phase_text().c_str());
        check_stalls(now_s());
        publish_second(o_, [&](Status &st) { fill_status(st, now, u - last_units, (double)(procs - last_procs)); });
        last_units = u;
        last_procs = procs;
        last_wakeups = wakeups;
        stop_on_error_check(o_, all_errors());
    }
}

// ---------------------------------------------------------------- a CPU that is dead

// The tuner reads the SILENT line after the reset; on a machine that runs on, the BACK line takes it back. Two
// threads on two cores, because one alone would be blind on the core that dies; each looks 5 times a second, in turn.
void CpuTest::watch_main(int cpu, double delay) {
    crash_stack_for_this_thread();
    crash_note("cpu-watch");
    restrict_to_cpus({cpu});
    set_thread_nice(CONTROLLER_NICE);
    auto list = [](const std::vector<int> &cpus) {
        std::string s;
        for (int c : cpus) s += (s.empty() ? "" : ",") + std::to_string(c);
        return s;
    };
    SilentCpus watched;
    std::map<int, uint64_t> held;                  // --hang cpu: the counters of the last core as they were
    const double t0 = now_s();
    double next = t0 + delay;
    while (sleep_until(next)) {
        const double begin = now_s();
        const std::map<int, CpuTime> times = cpu_times(read_cpu_lines());
        std::map<int, uint64_t> counters;
        for (int c : o_.cpus)
            if (auto it = times.find(c); it != times.end()) counters[c] = it->second.all;
        if (o_.hang == HANG_CPU && begin > t0 + 1 && begin < t0 + 3)
            for (int i : core_workers_.back()) {
                const int c = w_[(size_t)i]->cpu;
                if (!held.count(c)) held[c] = counters[c];
                counters[c] = held[c];
            }
        const SilentCpus::News news = watched.look(counters, now_s());
        if (!news.silent.empty())
            logline(true, "SILENT cpus=%s for %.2f s: their time counters stand still while the other CPUs go on",
                    list(news.silent).c_str(), news.for_s);
        if (!news.back.empty()) logline(true, "BACK cpus=%s: their time counters move again", list(news.back).c_str());
        // with many CPUs a look takes longer: it gets a twentieth of its thread at most
        next = std::max(next + WATCH_EVERY_S, now_s() + 20 * (now_s() - begin));
    }
}

// ---------------------------------------------------------------- stalled workers

bool worker_stalled(double still_s, double cpu_s, bool busy, const HangLimits &l) {
    return busy && still_s >= l.stall_s && cpu_s >= l.stall_cpu_s;
}

// Once a second from the monitor (and from the selftest and the end of the test). One clock read per worker, no file.
void CpuTest::check_stalls(double t) {
    std::lock_guard<std::mutex> g(stall_mu_);
    for (int i = 0; i < n_; i++) {
        CpuWorker &w = *w_[(size_t)i];
        StallWatch &s = stall_[(size_t)i];
        if (!w.ready.load(std::memory_order_acquire)) continue;
        uint64_t u = 0;
        for (int k = 0; k < K_COUNT; k++) u += w.units[k].load(std::memory_order_relaxed);
        timespec ts;
        if (clock_gettime(w.cpu_clock, &ts) != 0) continue;
        double cpu = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
        bool busy = w.run.load(std::memory_order_relaxed) != IDLE;
        if (!s.started || u != s.units) {
            s = StallWatch();
            s.started = true;
            s.units = u;
            s.moved_at = t;
            s.cpu_at_move = cpu;
            s.busy = busy;
            continue;
        }
        s.busy |= busy;
        double still = t - s.moved_at, used = cpu - s.cpu_at_move;
        bool suspect = worker_stalled(still, used, s.busy, hang_);
        if (!s.suspicion.look(suspect, t, hang_.confirm_s, hang_.confirm_looks) || s.reported) continue;
        s.reported = true;
        error("worker_stalled", w.cpu, worker_stalls_,
              "WORKER STALLED #%llu cpu=%d: no unit of work finished for %.1f s while the thread used %.1f s of CPU time",
              (unsigned long long)worker_stalls_.load() + 1, w.cpu, still, used);
    }
}

// A worker stuck in a unit never ends. The wait is bounded by the time the stall watch needs to confirm a stall
// that began just before the end; a worker with a confirmed stall is left running (see run_cpu_test).
void CpuTest::join_workers() {
    auto stalled = [&](size_t i) {
        std::lock_guard<std::mutex> g(stall_mu_);
        return stall_[i].reported;
    };
    const double t0 = now_s(), give_up = t0 + hang_.stall_s + hang_.confirm_s + 3;
    for (;;) {
        bool all = true, pending = false;   // not ended, and no stall confirmed
        for (size_t i = 0; i < w_.size(); i++) {
            bool done = w_[i]->done.load(std::memory_order_acquire);
            all = all && done;
            pending = pending || (!done && !stalled(i));
        }
        double t = now_s();
        if (all || t >= give_up || (!pending && t >= t0 + 1)) break;   // a stalled worker gets a second to come back
        sleep_plain(0.005);
        check_stalls(now_s());
    }
    for (size_t i = 0; i < w_.size(); i++) {
        CpuWorker *w = w_[i];
        if (!w->done.load(std::memory_order_acquire) && stalled(i)) {
            w->th.detach();
            ++stuck_workers_;
            logline(true, "note: the worker on cpu %d did not end: it is stuck inside a unit of work and is left running",
                    w->cpu);
        } else {
            w->th.join();
        }
    }
}

// ---------------------------------------------------------------- the test

// Every kernel's result on two different cores, when there are two. False when they differ: the machine is already
// miscomputing (said and counted).
bool CpuTest::make_references() {
    KernelScratch scratch;
    const std::vector<std::vector<int>> cores = cores_of(o_.cpus);
    std::vector<int> on;
    if (cores.size() >= 2) on = {cores[0][0], cores[cores.size() / 2][0]};
    else on = {cores[0][0], cores[0].back(), cores[0][0]};
    bool same = true;
    int k_bad = 0;
    size_t r_bad = 0;
    for (size_t r = 0; r < on.size(); r++) {
        pin_to(on[r]);
        if (o_.start_fault == START_FAULT_CRASH) raise(SIGSEGV);
        for (int k = 0; k < K_COMPUTE; k++) {
            uint64_t v = run_kernel((Kernel)k, scratch);
            if (o_.start_fault == START_FAULT_REFERENCE && k == 0 && r + 1 == on.size()) v ^= 1;
            if (r == 0) gold_[k] = v;
            else if (v != gold_[k]) { same = false; k_bad = k; r_bad = r; }
        }
    }
    restrict_to_cpus(o_.cpus);
    // Of two cores nothing says which one is wrong: an error without a CPU.
    if (!same)
        error("compute", cores.size() == 1 ? on[r_bad] : -1, compute_errors_,
              "reference results of the %s kernel differ between runs on cpu %d and cpu %d: the machine is already "
              "miscomputing", kernel_names[k_bad], on[0], on[r_bad]);
    return same;
}

// The memory under test per worker. False (said) when --mem asks for more than there is.
bool CpuTest::plan_memory() {
    constexpr double GiB = 1ULL << 30;
    double gib = o_.mem_gib;
    // at least one memory unit per worker, or the selftest cannot make its memory fault
    if (o_.selftest && gib < 0) gib = std::max(0.25, (double)n_ * 2 * MEM_CHUNK / GiB);
    const double available = (double)meminfo_kb("MemAvailable") / 1048576.0;
    if (gib > available) {
        setup_error(o_.ui, "--mem %.1f GiB is more than the available memory (%.1f GiB)", gib, available);
        return false;
    }
    if (gib < 0) gib = std::min(16.0, available * 0.5);
    per_worker_ = (size_t)(gib * GiB / n_) / MEM_CHUNK * MEM_CHUNK;
    have_mem_ = per_worker_ >= MEM_CHUNK;
    return true;
}

void CpuTest::log_header(const std::vector<int> &enabled, size_t dram_bytes) {
    std::string phase_list;
    for (int i : enabled) phase_list += std::string(phase_list.empty() ? "" : ",") + phases[i].name;
    logline(true, "gratwanderung %s  test=cpu%s duration=%s seed=0x%llx cpus=%s (%d threads) phases=%s mix=%s mem=%.1fGiB log=%s",
            o_.version.c_str(), o_.selftest ? " (selftest)" : "",
            duration_ > 0 ? (std::to_string((long)duration_) + "s").c_str() : o_.selftest ? "-" : "until Ctrl-C",
            (unsigned long long)o_.seed, cpu_list_str(o_.cpus).c_str(), n_, o_.selftest ? "-" : phase_list.c_str(),
            o_.mix >= 0 ? mix_names[o_.mix] : "per phase", have_mem_ ? (double)per_worker_ * n_ / (double)(1ULL << 30) : 0.0,
            o_.log_path.c_str());
    logline(true, "cpu: %s", cpuinfo("model name").c_str());
    if (dram_bytes) logline(false, "fftdram kernel: a buffer of %zu MiB, shared by all threads", dram_bytes >> 20);
    else logline(true, "note: no memory for the buffer of the fftdram kernel: it runs on data that stays in the cache");
    log_machine(o_, duration_, sensors_, report_);
}

// False (said) without the memory.
bool CpuTest::make_workers() {
    for (int i = 0; i < n_; i++) {
        CpuWorker *w = new CpuWorker();
        w->cpu = o_.cpus[(size_t)i];
        for (auto &u : w->units) u.store(0);
        w->rng = Rng(o_.seed * 31 + (uint64_t)i + 1);
        w->seed = mix64(o_.seed + 1000 + (uint64_t)i);
        w->ctx.cpu = w->cpu;
        w->ctx.report = &report_;
        w_.push_back(w);
        if (!have_mem_) continue;
        void *p = mmap(nullptr, per_worker_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            setup_error(o_.ui, "cannot map %zu MiB of memory under test: %s", per_worker_ >> 20, strerror(errno));
            return false;
        }
        madvise(p, per_worker_, MADV_HUGEPAGE);
        madvise(p, per_worker_, MADV_DONTDUMP);   // no gigabytes of test patterns in a core dump
        w->mem = (uint64_t *)p;
        w->chunks = per_worker_ / MEM_CHUNK;
        w->written.assign(w->chunks, 0.0);
    }
    stall_.assign((size_t)n_, StallWatch());
    core_workers_ = topology_.cores;        // positions in cpus = worker indices
    core_numbers_ = topology_.core_number;
    for (int c : o_.anchor)
        for (int i = 0; i < n_; i++)
            if (o_.cpus[(size_t)i] == c) anchor_.push_back(i);
    if (core_workers_.size() == 1) storm_.confined_cpu = o_.cpus[0];   // a test of one core: every storm process is on it
    core_walk_ = Bag((int)core_workers_.size());
    storm_walk_ = Bag((int)core_workers_.size());
    return true;
}

// --hang: on purpose, for trying out the hang detection.
void CpuTest::hang_on_purpose() {
    if (o_.hang == HANG_NONE || o_.selftest) return;
    static const char *const what[] = {"", "the first storm process spins forever", "the first storm process sleeps forever",
                                       "the first worker spins inside its first unit",
                                       "the last core looks dead to the watch for two seconds"};
    logline(true, "--hang: %s, on purpose", what[o_.hang]);
    if (o_.hang == HANG_WORKER) w_[0]->corrupt_next.store(FAULT_STALL);
    else if (o_.hang != HANG_CPU) storm_.next_kernel = o_.hang == HANG_CHILD_SPIN ? CHILD_SPIN_ON_PURPOSE : CHILD_SLEEP_ON_PURPOSE;
}

void CpuTest::log_summary(const TestResult &res, const Status &st) {
    auto u = [](uint64_t v) { return (unsigned long long)v; };
    std::string units;
    for (int k = 0; k < K_COUNT; k++) {
        uint64_t s = 0;
        for (CpuWorker *w : w_) s += w->units[k].load();
        units += std::string(" ") + kernel_names[k] + "=" + std::to_string(s);
    }
    uint64_t passes = 0;
    for (CpuWorker *w : w_) passes = std::max<uint64_t>(passes, w->pass.load());
    logline(true, "DONE errors=%llu (compute %llu, memory %llu, process crashes %llu, process errors %llu, hung processes "
                  "%llu, stalled workers %llu) processes=%llu (%.1f/s in %.0f s of storm, %llu failed starts) wakeups=%llu "
                  "(%.0f/s) memory passes=%llu units:%s",
            u(res.errors), u(compute_errors_.load()), u(res.mem_errors), u(storm_.child_crashes.load()),
            u(storm_.child_errors.load()), u(storm_.child_hangs.load()), u(worker_stalls_.load()), u(storm_.spawned.load()),
            storm_.seconds > 0 ? (double)storm_.storm_spawned / storm_.seconds : 0.0, storm_.seconds,
            u(storm_.spawn_failures.load()), u(total_wakeups()), (double)total_wakeups() / std::max(1.0, now_s() - t_start_),
            u(passes), units.c_str());
    log_run_notes(sensors_max_);
    if (res.errors) {
        std::string by;
        for (auto &e : st.errors_by_cpu) by += " cpu" + std::to_string(e.first) + "=" + std::to_string(e.second);
        if (st.errors_without_cpu) by += " unknown=" + std::to_string(st.errors_without_cpu);
        logline(true, "errors by CPU:%s", by.c_str());
    }
    if (storm_.spawn_failures.load())
        logline(true, "note: %llu storm processes could not be started (last error: %s)", u(storm_.spawn_failures.load()),
                strerror(storm_.last_spawn_error));
}

TestResult CpuTest::run() {
    TestResult res;
    crash_note("controller");
    n_ = (int)o_.cpus.size();
    t_start_ = now_s();
    duration_ = o_.selftest ? 0 : o_.duration;
    topology_.cpus = o_.cpus;
    status_set_topology(topology_);
    arm_crash_status(o_, "cpu", t_start_, topology_, sensors_);
    set_precise_timers();
    kernels_init();
    const size_t dram_bytes = kernels_use_dram_buffer(l3_bytes(o_.cpus));

    if (!make_references()) {
        res.errors = 1;
        res.exit_code = EXIT_ERRORS;
        Status st;
        fill_status(st, SensorValues(), 0, 0);
        write_final_status(o_, st, res.exit_code);
        return res;
    }
    std::vector<int> enabled = o_.phases;
    enabled_by_default_ = enabled.empty();
    if (enabled.empty())
        for (int i = 0; i < phase_count; i++)
            if (!phases[i].opt_in) enabled.push_back(i);
    res.exit_code = EXIT_NO_START;          // until the test has run
    if (!plan_memory()) return res;
    log_header(enabled, dram_bytes);

    storm_.setup();
    if (o_.selftest) hang_ = HangLimits::selftest();
    storm_.hang_limits = hang_;
    if (!make_workers()) return res;
    for (CpuWorker *w : w_) w->th = std::thread(&CpuTest::worker_main, this, w);
    {   // A first snapshot at once: a crash in the first second leaves a status file with the workers in it.
        // Before the monitor thread starts, which is the only other reader of the sensors.
        Status st;
        fill_status(st, sensors_.read(), 0, 0);
        if (o_.status) o_.status->write(st, false);
        if (o_.ui) o_.ui->draw(st);
    }
    std::thread mon(&CpuTest::monitor_main, this);
    std::vector<std::thread> watch;         // not in a test of one core: that test names its core
    if (core_workers_.size() > 1 && !o_.selftest)
        for (size_t c = 0; c < 2; c++)
            watch.emplace_back(&CpuTest::watch_main, this, w_[(size_t)core_workers_[c][0]]->cpu, (double)(c + 1) * WATCH_EVERY_S / 2);

    // only now, so the threads above keep the priority the program was started with
    base_nice_ = getpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid));
    raised_ = base_nice_ > CONTROLLER_NICE && set_thread_nice(CONTROLLER_NICE);
    storm_.set_priority(base_nice_, CONTROLLER_NICE, raised_);
    if (raised_) logline(false, "controller thread at nice %d: its timers preempt the workers", CONTROLLER_NICE);
    else logline(false, "controller thread keeps its priority (the system does not let this user raise it; root can): "
                        "load steps below about 1 ms depend on the scheduler");

    const double t_end = duration_ > 0 ? now_s() + duration_ : NO_END;
    hang_on_purpose();
    if (o_.selftest) selftest(res);
    else run_phases(enabled, o_.mix, t_end);
    const bool early = stopped_early(o_, duration_, t_end);

    request_stop();
    set_all(RUN);
    join_workers();
    storm_.kill_all();
    mon.join();
    for (std::thread &t : watch) t.join();
    if (o_.ui) o_.ui->stop();   // back to the normal screen

    res.mem_errors = report_.errors.load();
    res.errors = all_errors();
    Status st;
    fill_status(st, sensors_.read(), 0, 0);
    log_summary(res, st);
    res.exit_code = final_exit_code(o_, early, res);
    if (storm_failed_ && res.exit_code != EXIT_ERRORS) {
        // a run without its storms is not a pass
        logline(true, "test incomplete: a storm could not start a single process in its whole slice (%s); the run "
                      "was ended. Is the binary still there, or is the task limit of this session reached?",
                strerror(storm_.last_spawn_error));
        res.exit_code = EXIT_NO_START;
    }
    st.phase = "done";
    write_final_status(o_, st, res.exit_code);
    return res;
}

int cpu_phase_count() { return CpuTest::phase_count; }
const char *cpu_phase_name(int i) { return CpuTest::phases[i].name; }
bool cpu_phase_opt_in(int i) { return CpuTest::phases[i].opt_in; }
int cpu_phase_index(const std::string &name) {
    for (int i = 0; i < CpuTest::phase_count; i++)
        if (name == CpuTest::phases[i].name) return i;
    return -1;
}

int cpu_selftest_faults() { return K_COMPUTE + 6; }

TestResult run_cpu_test(const CpuOptions &o, const Sensors &sensors) {
    CpuTest *t = new CpuTest(o, sensors);
    TestResult r = t->run();
    // A worker stuck in a unit still runs on the test's data.
    if (!t->stuck_workers()) delete t;
    return r;
}
