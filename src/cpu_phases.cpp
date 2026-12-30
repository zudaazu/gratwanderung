// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The phases of the CPU test: what the controller thread does with the run flags and the storm.
#include "cpu_test_impl.hpp"

#include "log.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>

// The weights favour what has found failures (the storm) and one core at its highest clock.
const CpuTest::Phase CpuTest::phases[] = {
    {"full", 1, 10, 30, &CpuTest::phase_full, false},
    {"square", 2, 10, 30, &CpuTest::phase_square, false},
    {"stagger", 2, 10, 30, &CpuTest::phase_stagger, false},
    {"single", 3, 10, 30, &CpuTest::phase_single, false},
    {"storm", 3, 10, 30, &CpuTest::phase_storm, false},
    {"corestorm", 3, 10, 30, &CpuTest::phase_corestorm, false},
    {"burst", 3, 10, 30, &CpuTest::phase_burst, false},
    {"ramp", 1, 10, 30, &CpuTest::phase_ramp, false},
    {"isa", 1, 10, 30, &CpuTest::phase_isa, false},
    {"idle", 1, 3, 12, &CpuTest::phase_idle, false},
    {"steady", 1, 10, 30, &CpuTest::phase_steady, true},
    {"join", 1, 10, 30, &CpuTest::phase_join, true},
    {"stormstart", 1, 10, 30, &CpuTest::phase_stormstart, true},
    {"jump", 1, 10, 30, &CpuTest::phase_jump, true},
    {"transition", 1, 10, 30, &CpuTest::phase_transition, true},
};
const int CpuTest::phase_count = (int)(sizeof phases / sizeof phases[0]);

// ---------------------------------------------------------------- phases
// Every phase returns at `end` or when the stop flag is set; sleep_until() ends early on a stop.

void CpuTest::set_phase(const char *fmt, ...) {
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    {
        std::lock_guard<std::mutex> g(phase_mu_);
        snprintf(phase_, sizeof phase_, "%s", b);
    }
    logline(false, "PHASE %s", b);
}

std::string CpuTest::phase_text() {
    std::lock_guard<std::mutex> g(phase_mu_);
    return phase_;
}

// The heavy mix is the one most of this test's history was measured with. One draw in every case. `frozen`: see
// run_phases().
void CpuTest::pick_mix(bool frozen) {
    double u = rng_.uni();
    int m;
    if (frozen) m = u < 0.55 ? MIX_HEAVY : u < 0.70 ? MIX_GEMM : u < 0.80 ? MIX_FMA : u < 0.90 ? MIX_EIGEN : MIX_MEM;
    else m = u < 0.50 ? MIX_HEAVY : u < 0.62 ? MIX_INT : u < 0.74 ? MIX_FFT : u < 0.82 ? MIX_GEMM : u < 0.86 ? MIX_FMA
             : u < 0.90 ? MIX_EIGEN : MIX_MEM;
    if (m == MIX_MEM && !have_mem_) m = MIX_HEAVY;
    mix_.store(m);
}

// The largest current steps.
void CpuTest::phase_square(double end) {
    while (now_s() < end && !stopping()) {
        double period = rng_.loguni(0.0005, 4.0), duty = 0.1 + 0.8 * rng_.uni();
        double hold = std::min(end, now_s() + rng_.range(3, 12));
        set_phase("square period=%.1fms duty=%.0f%% mix=%s", period * 1e3, duty * 100, mix_name());
        double t = now_s();
        while (t < hold && !stopping()) {
            set_all(RUN);
            sleep_until(t + period * duty);
            set_all(IDLE);
            t += period;
            sleep_until(t);
        }
    }
    set_all(IDLE);
}

void CpuTest::phase_stagger(double end) {
    set_phase("stagger (each core toggles at random, 1ms..2s) mix=%s", mix_name());
    std::vector<double> next((size_t)n_);
    double t = now_s();
    for (int i = 0; i < n_; i++) { set_run(i, rng_.range(0, 1) ? RUN : IDLE); next[(size_t)i] = t + rng_.loguni(0.001, 2.0); }
    for (;;) {
        double tn = end;
        for (int i = 0; i < n_; i++) tn = std::min(tn, next[(size_t)i]);
        if (!sleep_until(tn)) break;
        t = now_s();
        if (t >= end) break;
        for (int i = 0; i < n_; i++)
            if (next[(size_t)i] <= t) {
                set_run(i, w_[(size_t)i]->run.load() == IDLE ? RUN : IDLE);
                next[(size_t)i] = t + rng_.loguni(0.001, 2.0);
            }
    }
    set_all(IDLE);
}

// The highest boost clock, where a too-negative Curve Optimizer value fails first.
void CpuTest::phase_single(double end) {
    set_all(IDLE);
    const int phase_mix = mix_.load();
    // One slice is shared out so that it covers all cores when it is long enough. The bag goes on across slices.
    const double per_core = std::min(8.0, std::max(1.0, (end - now_s()) / (double)core_workers_.size()));
    while (now_s() < end && !stopping()) {
        const std::vector<int> &core = core_workers_[(size_t)core_walk_.next(rng_)];
        bool both = rng_.uni() < 0.4, toggle = rng_.uni() < 0.5;
        std::vector<int> on = both ? core : std::vector<int>{core[rng_.next() % core.size()]};
        // Light code keeps a single core at its highest clock and lowest voltage; wide vectors pull the clock down.
        if (!mix_forced_) mix_.store(rng_.uni() < 0.6 ? MIX_LIGHT : phase_mix);
        double hold = std::min(end, now_s() + per_core * (0.7 + 0.6 * rng_.uni()));
        double period = rng_.loguni(0.001, 1.0);
        char how[48] = " steady";
        if (toggle) snprintf(how, sizeof how, " toggling period=%dms", (int)(period * 1e3));
        set_phase("single cpu=%d%s%s mix=%s", w_[(size_t)on[0]]->cpu, on.size() > 1 ? " +smt-sibling" : "", how, mix_name());
        if (!toggle) {
            for (int i : on) set_run(i, RUN);
            sleep_until(hold);
        } else {
            double t = now_s();
            while (t < hold && !stopping()) {
                for (int i : on) set_run(i, RUN);
                sleep_until(t + period / 2);
                for (int i : on) set_run(i, IDLE);
                t += period;
                sleep_until(t);
            }
        }
        for (int i : on) set_run(i, IDLE);
    }
    mix_.store(phase_mix);
}

void CpuTest::phase_ramp(double end) {
    while (now_s() < end && !stopping()) {
        double step = rng_.loguni(0.05, 2.0);
        set_phase("ramp step=%.0fms mix=%s", step * 1e3, mix_name());
        std::vector<int> order;   // another order for every staircase
        for (int i = 0; i < n_; i++) order.push_back(i);
        shuffle(order, rng_);
        for (int k = 0; k <= 2 * n_ && now_s() < end && !stopping(); k++) {
            int target = k <= n_ ? k : 2 * n_ - k;
            for (int i = 0; i < n_; i++) set_run(order[(size_t)i], i < target ? RUN : IDLE);
            sleep_for(step);
        }
    }
    set_all(IDLE);
}

void CpuTest::phase_full(double end) {
    set_phase("full (all threads 100%%) mix=%s", mix_name());
    set_all(RUN);
    sleep_until(end);
    set_all(IDLE);
}

void CpuTest::phase_idle(double end) {
    set_phase("idle");
    set_all(IDLE);
    sleep_until(end);
}

void CpuTest::phase_isa(double end) {
    int old = mix_.load();
    mix_.store(MIX_ISA);
    set_phase("isa (scalar/AVX2/AVX-512 switching every unit, floating point and integer, all threads)");
    set_all(RUN);
    sleep_until(end);
    set_all(IDLE);
    mix_.store(old);
}

// Every chosen worker switches on its own timer, with its own two times. That gives far more changes between idle and
// full boost per second than one controller thread that has to wake every worker, and does not depend on its timing.
void CpuTest::phase_burst(double end) {
    const int phase_mix = mix_.load();
    while (now_s() < end && !stopping()) {
        std::vector<int> who;
        double u = rng_.uni();
        if (u < 0.4 || n_ < 2) {
            for (int i = 0; i < n_; i++) who.push_back(i);
        } else if (u < 0.7) {
            who = core_workers_[(size_t)core_walk_.next(rng_)];
        } else {
            for (int i = 0; i < n_; i++)
                if (rng_.next() & 1) who.push_back(i);
            if (who.empty()) who.push_back(rng_.range(0, n_ - 1));
        }
        // short units fit short bursts: mostly the light kernels
        if (!mix_forced_) mix_.store(rng_.uni() < 0.6 ? MIX_LIGHT : phase_mix);
        set_phase("burst (%zu threads, each busy 20us..5ms then asleep 20us..50ms on its own timer) mix=%s", who.size(),
                  mix_name());
        for (int i : who) {
            w_[(size_t)i]->burst_on_us.store((uint32_t)rng_.loguni(20, 5000));
            w_[(size_t)i]->burst_off_us.store((uint32_t)rng_.loguni(20, 50000));
            set_run(i, BURST);
        }
        sleep_until(std::min(end, now_s() + rng_.range(2, 5)));
        set_all(IDLE);
    }
    mix_.store(phase_mix);
}

void CpuTest::phase_steady(double end) {
    set_all(IDLE);
    std::vector<int> order;
    for (int i = 0; i < n_; i++) order.push_back(i);
    shuffle(order, rng_);
    set_phase("steady (threads join one at a time, 1 s apart, light kernels for their first second) mix=%s", mix_name());
    for (int i : order) {
        if (now_s() >= end || stopping()) break;
        w_[(size_t)i]->mix_override.store(MIX_LIGHT);
        set_run(i, RUN);
        sleep_until(std::min(end, now_s() + 1.0));
        w_[(size_t)i]->mix_override.store(-1);
    }
    if (now_s() < end && !stopping()) {
        set_phase("steady (%d threads busy) mix=%s", active_count(), mix_name());
        sleep_until(end);
    }
    for (CpuWorker *w : w_) w->mix_override.store(-1);
    set_all(IDLE);
}

// The step from one loaded core (the anchor: --anchor, or one core after the other) to all cores and back.
void CpuTest::phase_join(double end) {
    while (now_s() < end && !stopping()) {
        const std::vector<int> &anchor = anchor_.empty() ? core_workers_[(size_t)core_walk_.next(rng_)] : anchor_;
        std::vector<int> others, cpus;
        for (int i = 0; i < n_; i++)
            if (std::find(anchor.begin(), anchor.end(), i) == anchor.end()) others.push_back(i);
        for (int i : anchor) cpus.push_back(w_[(size_t)i]->cpu);
        double period = rng_.loguni(0.002, 2.0), duty = 0.2 + 0.6 * rng_.uni();
        double hold = std::min(end, now_s() + rng_.range(3, 8));
        set_phase("join anchor cpus=%s busy, %zu other threads on and off together period=%.1fms duty=%.0f%% mix=%s",
                  cpu_list_str(cpus).c_str(), others.size(), period * 1e3, duty * 100, mix_name());
        set_all(IDLE);
        for (int i : anchor) set_run(i, RUN);
        double t = now_s();
        while (t < hold && !stopping()) {
            for (int i : others) set_run(i, RUN);
            sleep_until(std::min(hold, t + period * duty));
            for (int i : others) set_run(i, IDLE);
            t += period;
            sleep_until(std::min(hold, t));
        }
    }
    set_all(IDLE);
}

// Keeps `conc` storm processes alive until `end`. A storm that cannot start a single process in its whole slice (the
// task limit of the cgroup, no memory) has tested nothing: the run ends, and its exit code says so (see run()).
void CpuTest::storm(double end, int conc, const std::vector<int> &busy, bool short_children, const StormPlan &plan) {
    storm_.new_budget();   // a quarter of what is free now
    double t0 = now_s();
    uint64_t n0 = storm_.spawned.load(), f0 = storm_.spawn_failures.load();
    for (int i = 0; i < n_; i++) set_run(i, std::find(busy.begin(), busy.end(), i) != busy.end() ? RUN : IDLE);
    while (now_s() < end && !stopping()) {
        while ((int)storm_.running() < conc && storm_.may_spawn()
               && storm_.spawn_random_child(rng_, short_children, gold_, plan)) {}
        if (!sleep_for(0.0005)) break;
        storm_.reap(false);
        storm_.watch();   // one clock read; /proc only once a second, and only for overdue processes
    }
    set_all(IDLE);
    storm_.seconds += now_s() - t0;
    storm_.storm_spawned += storm_.spawned.load() - n0;
    // not when it ended before its first try (a few milliseconds were left, or a failed start made it wait a second)
    if (storm_.spawned.load() == n0 && storm_.spawn_failures.load() > f0 && !stopping()) {
        storm_failed_ = true;
        request_stop();
    }
}

// A storm's processes end within their time, so wait at most 5 s. For one past its time (it may hang) wait until
// the hang watch has confirmed or cleared it, but not after a stop and at most 60 s.
void CpuTest::drain_storm() {
    double t0 = now_s();
    while (storm_.running() > 0) {
        double t = now_s();
        if (t >= t0 + 60 || (t >= t0 + 5 && (stopping() || !storm_.overdue_children(t)))) break;
        sleep_plain(0.01);
        storm_.reap(false);
        storm_.watch();
    }
}

// For `storm` and `corestorm`: with --storm its kind, with --mix heavy AVX-512 only.
StormPlan CpuTest::storm_plan() const {
    if (o_.storm_conc > 0) return o_.storm_plan;
    return {mix_forced_ && mix_.load() == MIX_HEAVY ? StormKernels::AVX512 : StormKernels::ALL};
}

void CpuTest::phase_storm(double end) {
    int conc, bg;
    bool short_children;
    if (o_.storm_conc > 0) {
        conc = o_.storm_conc;
        bg = std::min(o_.storm_bg, n_);
        short_children = o_.storm_short;
    } else {
        short_children = rng_.uni() < 0.5;
        conc = rng_.range(2, 3 * n_);
        bg = rng_.range(0, n_ / 2);
    }
    set_phase("storm (%d %s processes at a time, %d pinned threads busy) mix=%s%s", conc,
              short_children ? "very short" : "short", bg, mix_name(), storm_plan_keys(storm_plan()).c_str());
    std::vector<int> busy;
    for (int i = 0; i < bg; i++) busy.push_back(i);
    storm(end, conc, busy, short_children, storm_plan());
    drain_storm();
}

// The core's number in the machine, as `status` and `info` show it: `c` counts only the cores of this test.
int CpuTest::core_number(int c) const {
    return (size_t)c < core_numbers_.size() && core_numbers_[(size_t)c] >= 0 ? core_numbers_[(size_t)c] : c;
}

// One storm on the core core_workers_[c]. Its processes inherit the CPUs of the thread that starts them, so the controller
// moves there for that time. `bg` of its threads are busy, number `first_busy` first, with the mix `busy_mix` if given.
void CpuTest::storm_on_core(int c, double end, int conc, int bg, bool short_children, const StormPlan &plan, int first_busy,
                            int busy_mix) {
    const std::vector<int> &core = core_workers_[(size_t)c];
    std::vector<int> cpus;
    for (int i : core) cpus.push_back(w_[(size_t)i]->cpu);
    // the core's second thread is not the next worker by index
    std::vector<int> busy;
    for (size_t i = 0; i < std::min<size_t>((size_t)bg, core.size()); i++)
        busy.push_back(core[((size_t)first_busy + i) % core.size()]);
    std::string only = (plan.kernel >= 0 ? std::string(", kernel=") + kernel_names[plan.kernel] : "") + storm_plan_keys(plan);
    if (plan.part == StormPlan::MEMORY) only += ", fresh memory only";
    if (plan.part == StormPlan::COMPUTE) only += ", no fresh memory";
    if (busy_mix >= 0 && !busy.empty()) {
        std::vector<int> busy_cpus;
        for (int i : busy) busy_cpus.push_back(w_[(size_t)i]->cpu);
        only += ", busy: cpu " + cpu_list_str(busy_cpus) + " on " + mix_names[busy_mix];
    }
    set_phase("storm on core %d (cpus %s): %d %s processes at a time, %d pinned threads busy, mix=%s%s", core_number(c),
              cpu_list_str(cpus).c_str(), conc, short_children ? "very short" : "short", bg, mix_name(), only.c_str());
    restrict_to_cpus(cpus);
    storm_.confined_cpu = cpus[0];
    if (busy_mix >= 0)
        for (int i : busy) w_[(size_t)i]->mix_override.store(busy_mix);
    storm(end, conc, busy, short_children, plan);
    for (int i : busy) w_[(size_t)i]->mix_override.store(-1);
    storm_.confined_cpu = core_workers_.size() == 1 ? o_.cpus[0] : -1;
    restrict_to_cpus(o_.cpus);
}

// The load that found every Curve Optimizer failure so far, here inside a test of all cores.
void CpuTest::phase_corestorm(double end) {
    const double per_core = std::min(10.0, std::max(2.0, (end - now_s()) / (double)core_workers_.size()));
    while (now_s() < end && !stopping()) {
        int c = storm_walk_.next(rng_);
        bool short_children = o_.storm_conc > 0 ? o_.storm_short : rng_.uni() < 0.5;
        int conc = o_.storm_conc > 0 ? o_.storm_conc : rng_.range(2, 6);
        int bg = o_.storm_conc > 0 ? std::min(o_.storm_bg, (int)core_workers_[(size_t)c].size()) : rng_.range(0, 1);
        storm_on_core(c, std::min(end, now_s() + per_core * (0.7 + 0.6 * rng_.uni())), conc, bg, short_children, storm_plan());
    }
    drain_storm();
}

// The tuner's test of one core (docs/METHOD.md): small storms, each from an idle core, because the first seconds
// of a storm find the most. One thread computes fma; beside it processes, one at a time, take fresh memory. 4
// steps past the limit 11 of 12 tests failed, in a median of 4 s, against 6 of 8 in 14 s for 2 processes at a
// time, each with fresh memory and then fma. With --mix M (but heavy) the busy thread runs M. A core with one
// thread gets 2 whole processes, gemm and fma in turn.
void CpuTest::phase_stormstart(double end) {
    int turn = rng_.range(0, 1);
    while (now_s() < end && !stopping()) {
        int c = storm_walk_.next(rng_), conc = 1, bg = 1;
        int first_busy = rng_.range(0, 1), busy_mix = mix_forced_ && mix_.load() != MIX_HEAVY ? -1 : MIX_FMA;
        bool short_children = false;
        StormPlan plan{StormKernels::FROZEN, -1, StormPlan::MEMORY};
        if (core_workers_[(size_t)c].size() < 2) {
            conc = 2;
            bg = 0;
            busy_mix = -1;
            plan = StormPlan{StormKernels::FROZEN, turn % 2 ? K_FMA : K_GEMM, StormPlan::WHOLE};
        }
        turn++;
        if (o_.storm_conc > 0) {
            conc = o_.storm_conc;
            bg = std::min(o_.storm_bg, (int)core_workers_[(size_t)c].size());
            short_children = o_.storm_short;
            plan = o_.storm_plan;
            first_busy = 0;
            busy_mix = -1;
        }
        storm_on_core(c, std::min(end, now_s() + rng_.loguni(1.5, 6)), conc, bg, short_children, plan, first_busy, busy_mix);
        drain_storm();
        sleep_until(std::min(end, now_s() + rng_.loguni(0.05, 0.8)));   // idle: the clock and the voltage settle
    }
}

// The tuner's test of how the load arrives (docs/METHOD.md): the other cores are idle, so with each jump of the storm the
// supply voltage that all cores share begins to follow another core. The next core is not drawn from a bag: every pair of
// cores comes equally often. Mostly the short processes with fresh memory: all failures seen just after a move were theirs.
void CpuTest::phase_jump(double end) {
    const int cores = (int)core_workers_.size();
    while (now_s() < end && !stopping()) {
        int c = cores > 1 && jumped_to_ >= 0 ? rng_.range(0, cores - 2) : rng_.range(0, cores - 1);
        if (cores > 1 && jumped_to_ >= 0 && c >= jumped_to_) c++;
        jumped_to_ = c;
        const bool fixed = o_.storm_conc > 0;
        bool short_children = fixed ? o_.storm_short : rng_.uni() < 0.25;
        int conc = fixed ? o_.storm_conc : rng_.range(2, 6);
        int bg = fixed ? std::min(o_.storm_bg, (int)core_workers_[(size_t)c].size()) : rng_.range(0, 1);
        storm_on_core(c, std::min(end, now_s() + rng_.loguni(0.2, 3)), conc, bg, short_children, storm_plan());
    }
    drain_storm();
}

int CpuTest::one_thread_of(int c) {
    const std::vector<int> &core = core_workers_[(size_t)c];
    return core[rng_.next() % core.size()];
}

// What the threads of a round of the transition phase do. The order of the draws is part of a seed's sequence.
CpuTest::TransitionLoad CpuTest::transition_load(const TransitionRound &r) {
    TransitionLoad l;
    const bool fixed = o_.storm_conc > 0;
    for (int c : r.light) l.light.push_back(one_thread_of(c));
    bool two_threads = true;
    for (int c : r.heavy) two_threads &= core_workers_[(size_t)c].size() > 1;
    l.beside_fma = r.storm && !fixed && two_threads && rng_.uni() < 0.5;
    l.very_short = r.storm && !l.beside_fma && (fixed ? o_.storm_short : rng_.uni() < 0.25);
    l.plan = l.beside_fma ? StormPlan{StormKernels::FROZEN, -1, StormPlan::MEMORY} : storm_plan();
    l.conc = fixed ? o_.storm_conc : (int)r.heavy.size();
    if (r.storm && !fixed && !l.beside_fma) l.conc *= rng_.range(1, 3);
    for (int c : r.heavy) {
        const std::vector<int> &core = core_workers_[(size_t)c];
        if (l.beside_fma) {
            l.heavy.push_back(one_thread_of(c));
        } else if (!r.storm) {
            // with one thread, a thread with light code goes on beside it
            const bool both = rng_.uni() < 0.7;
            const int first = rng_.range(0, (int)core.size() - 1);
            auto thread = [&](size_t k) { return core[((size_t)first + k) % core.size()]; };
            size_t k = 0;
            while (k + 1 < core.size() && std::find(l.light.begin(), l.light.end(), thread(k)) != l.light.end()) k++;
            if (both) l.heavy.insert(l.heavy.end(), core.begin(), core.end());
            else l.heavy.push_back(thread(k));
        } else if (fixed) {
            for (int i : core)
                if ((int)l.heavy.size() < o_.storm_bg) l.heavy.push_back(i);
        }
    }
    if (r.after >= 0) l.after = one_thread_of(r.after);
    return l;
}

std::string CpuTest::transition_text(const TransitionRound &r, const TransitionLoad &l) const {
    auto on_core = [&](std::vector<int> cores) {
        for (int &c : cores) c = core_number(c);
        std::sort(cores.begin(), cores.end());
        return " on core " + cpu_list_str(cores);
    };
    auto ms = [](double seconds) {
        char b[32];
        snprintf(b, sizeof b, " %.0fms", seconds * 1e3);
        return std::string(b);
    };
    std::string text = "idle" + ms(r.idle_s);
    if (r.light_s > 0) text += ", light" + on_core(r.light) + (r.bursts ? " in bursts" : "") + ms(r.light_s);
    if (r.heavy_s > 0 && r.storm)
        text += ", storm" + on_core(r.heavy) + ms(r.heavy_s) + " (" + std::to_string(l.conc)
                + (l.very_short ? " very short" : "") + " at a time"
                + (l.beside_fma ? ", fresh memory only, beside a busy thread" : "")
                + (o_.storm_conc > 0 ? ", " + std::to_string(l.heavy.size()) + " pinned threads busy" : "")
                + storm_plan_keys(l.plan) + ")";
    else if (r.heavy_s > 0)
        text += ", heavy" + on_core(r.heavy) + ms(r.heavy_s) + " (" + std::to_string(l.heavy.size()) + " threads)";
    if (r.after_s > 0) text += ", light" + on_core({r.after}) + ms(r.after_s);
    return text;
}

// The changes between idle, light code and heavy work (docs/METHOD.md). Light code needs the highest clock and its
// voltage while heavy work on another core pulls on the shared supply. Half of the heavy loads are storms: in
// races on one core storms failed it, and threads that went from light code to heavy work did not, in 64 tests
// four steps past the limits. The PHASE line is written before the round begins: writing it wakes the machine.
void CpuTest::phase_transition(double end) {
    constexpr int OFF = -2, TEST_MIX = -1;           // what a thread runs, or a Mix
    std::vector<int> runs((size_t)n_, OFF);
    // The mixes first, then the run flags, so that all cores change at the same time.
    auto start = [&](bool bursts) {
        for (int i = 0; i < n_; i++)
            if (runs[(size_t)i] != OFF) w_[(size_t)i]->mix_override.store(runs[(size_t)i]);
        for (int i = 0; i < n_; i++) {
            const int r = runs[(size_t)i];
            set_run(i, r == OFF ? IDLE : r == MIX_LIGHT && bursts ? BURST : RUN);
        }
    };
    const int fma = mix_forced_ && mix_.load() != MIX_HEAVY ? TEST_MIX : (int)MIX_FMA;
    while (now_s() < end && !stopping()) {
        const TransitionRound r = transition_round((int)core_workers_.size(), rng_);
        const TransitionLoad l = transition_load(r);
        set_phase("transition %s mix=%s", transition_text(r, l).c_str(), mix_name());

        if (!sleep_until(std::min(end, now_s() + r.idle_s)) || now_s() >= end) break;
        if (r.light_s > 0) {
            for (int i : l.light) {
                runs[(size_t)i] = MIX_LIGHT;
                w_[(size_t)i]->burst_on_us.store((uint32_t)rng_.loguni(20, 1000));
                w_[(size_t)i]->burst_off_us.store((uint32_t)rng_.loguni(50, 20000));
            }
            start(r.bursts);
            sleep_until(std::min(end, now_s() + r.light_s));
        }
        if (r.heavy_s > 0) {
            for (int i : l.heavy) runs[(size_t)i] = l.beside_fma ? fma : TEST_MIX;
            const double until = std::min(end, now_s() + r.heavy_s);
            if (r.storm) {
                // storm() sets the run flags: light code that came in bursts goes on without a pause
                std::vector<int> busy, heavy_cpus;
                for (int i = 0; i < n_; i++) {
                    if (runs[(size_t)i] == OFF) continue;
                    w_[(size_t)i]->mix_override.store(runs[(size_t)i]);
                    busy.push_back(i);
                }
                for (int c : r.heavy)
                    for (int i : core_workers_[(size_t)c]) heavy_cpus.push_back(w_[(size_t)i]->cpu);
                restrict_to_cpus(heavy_cpus);        // the processes inherit the CPUs
                storm_.confined_cpu = r.heavy.size() == 1 ? heavy_cpus[0] : -1;
                storm(until, l.conc, busy, l.very_short, l.plan);
                storm_.confined_cpu = core_workers_.size() == 1 ? o_.cpus[0] : -1;
                restrict_to_cpus(o_.cpus);
            } else {
                start(r.bursts);
                sleep_until(until);
            }
        }
        std::fill(runs.begin(), runs.end(), OFF);
        if (r.after_s > 0 && now_s() < end && !stopping()) {
            runs[(size_t)l.after] = MIX_LIGHT;
            start(false);                            // the heavy work stops on all other threads at once,
            if (r.storm) drain_storm();              // a storm when its last process ends: then this core is alone
            sleep_until(std::min(end, now_s() + r.after_s));
            runs[(size_t)l.after] = OFF;
        }
        set_all(IDLE);
        drain_storm();
    }
    set_all(IDLE);
    for (CpuWorker *w : w_) w->mix_override.store(-1);
    drain_storm();
}

void CpuTest::run_phases(const std::vector<int> &enabled, int force_mix, double t_end) {
    // A run too short for slices of 10 to 30 s gets shorter ones, down to 3 s, so that it still sees every phase.
    // It opens with storms only: in the field data of runs on all cores every failure (25) came in the 182 minutes
    // of storms, none in the 387 minutes of the other phases.
    std::vector<int> weights, storms;
    for (int i : enabled) weights.push_back(phases[i].weight);
    for (const char *name : {"corestorm", "storm"})
        if (std::find(enabled.begin(), enabled.end(), cpu_phase_index(name)) != enabled.end()) storms.push_back(cpu_phase_index(name));
    PhaseBag bag(enabled, weights, storms);
    const bool mixed = !storms.empty() && storms.size() < enabled.size() && o_.storm_conc == 0;
    const double opening = mixed ? storm_opening_s(duration_) : 0, opening_end = now_s() + opening;
    std::vector<int> open_with = storms;
    if (enabled_by_default_) open_with.insert(open_with.begin(), cpu_phase_index("stormstart"));
    if (opening > 0) logline(true, "storms only for the first %.0f s, then all phases", opening);
    mix_forced_ = force_mix >= 0;
    double scale = 1;
    if (duration_ > 0) scale = std::min(1.0, duration_ / ((double)enabled.size() * 20.0));
    // With --storm and only the storm phase the run is one single storm with a frozen order of the draws, so that
    // the rows of tools/bench.py stay comparable across versions (docs/dev/PERFORMANCE.md).
    bool frozen_draws = o_.storm_conc > 0 && enabled.size() == 1 && enabled[0] == cpu_phase_index("storm");
    // The steady phase alone is one ramp and then steady load, not a ramp every slice.
    bool steady_only = enabled.size() == 1 && enabled[0] == cpu_phase_index("steady");
    for (size_t turn = 0; !stopping() && now_s() < t_end; turn++) {
        const bool opens = now_s() < opening_end;
        const Phase *ph = &phases[opens ? open_with[turn % open_with.size()] : bag.next(rng_)];
        if (force_mix >= 0 && !frozen_draws) mix_.store(force_mix);
        else pick_mix(frozen_draws);
        if (force_mix >= 0) mix_.store(force_mix);
        double slice = std::max(3.0, rng_.range(ph->min_s, ph->max_s) * scale);
        if (frozen_draws) {
            rng_.next();   // two draws of the frozen order: the number of processes
            rng_.next();   // and of busy threads, which --storm gives instead
            slice = NO_END;
        }
        if (steady_only) slice = NO_END;
        (this->*ph->fn)(std::min(t_end, now_s() + slice));
        storm_.reap(false);
        storm_.watch();
    }
}
