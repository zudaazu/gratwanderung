// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "storm.hpp"

#include "cpu_test.hpp"
#include "kernels.hpp"
#include "log.hpp"
#include "memtest.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <malloc.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

ChildExit classify_child_exit(int st, const ChildReport *rep, bool stopping) {
    if (WIFSIGNALED(st)) {
        int sig = WTERMSIG(st);
        // the first three reach the children with the stop that ends the test
        if (sig == SIGKILL) return stopping ? ChildExit::STOPPED : ChildExit::KILLED;
        if (sig == SIGINT || sig == SIGTERM || sig == SIGHUP) return ChildExit::STOPPED;
        return ChildExit::CRASHED;
    }
    if (!WIFEXITED(st)) return ChildExit::UNEXPECTED_EXIT;
    switch (WEXITSTATUS(st)) {
    case 0: return ChildExit::CLEAN;
    case CHILD_ERROR_EXIT: return rep && rep->kind == REPORT_COMPUTE ? ChildExit::COMPUTE_ERROR : ChildExit::OTHER_ERROR;
    case CHILD_NO_MEMORY_EXIT: return ChildExit::NO_MEMORY;
    default: return ChildExit::UNEXPECTED_EXIT;   // a healthy storm process only ever ends with 0
    }
}

double child_plan_s(int ms, int mb) { return (ms + mb) * 1e-3; }

bool child_overdue(double plan_s, double elapsed_s, const HangLimits &l) {
    return elapsed_s > std::max(l.min_wall_s, l.wall_factor * plan_s);
}

HangSign child_hang_sign(double plan_s, double elapsed_s, const ProcLook &now, double prev_cpu_s, double since_prev_s,
                         const HangLimits &l) {
    if (!child_overdue(plan_s, elapsed_s, l)) return HangSign::NONE;
    switch (now.state) {
    case 'Z': case 'X': case 'x': case 'T': case 't': return HangSign::NONE;   // ended, or stopped on purpose
    default: break;
    }
    if (now.cpu_s >= std::max(l.min_cpu_s, l.cpu_factor * plan_s)) return HangSign::SPINNING;
    if ((now.state == 'S' || now.state == 'D') && prev_cpu_s >= 0 && since_prev_s > 0
        && now.cpu_s - prev_cpu_s < 0.5 * since_prev_s)
        return HangSign::SLEEPING;
    return HangSign::NONE;
}

Storm::~Storm() {
    for (int fd : report_pipe_)
        if (fd >= 0) close(fd);
    if (spawn_attr_ready_) posix_spawnattr_destroy(&spawn_attr_);
}

void Storm::setup() {
    // not O_CLOEXEC: the processes inherit it
    if (pipe2(report_pipe_, O_NONBLOCK) != 0) report_pipe_[0] = report_pipe_[1] = -1;
    posix_spawnattr_init(&spawn_attr_);
    spawn_attr_ready_ = true;
    sigset_t dfl, none;
    sigemptyset(&dfl);
    sigaddset(&dfl, SIGPIPE);   // ignored here; a child gets the default back
    sigemptyset(&none);
    posix_spawnattr_setsigdefault(&spawn_attr_, &dfl);
    posix_spawnattr_setsigmask(&spawn_attr_, &none);
    posix_spawnattr_setflags(&spawn_attr_, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK);
}

void Storm::set_priority(int base_nice, int raised_nice, bool raised) {
    base_nice_ = base_nice;
    raised_nice_ = raised_nice;
    raised_ = raised;
}

void Storm::new_budget() { budget_mb_ = meminfo_kb("MemAvailable") / 1024 / 4; }

void Storm::read_reports() {
    ChildReport r;
    while (report_pipe_[0] >= 0 && read(report_pipe_[0], &r, sizeof r) == (ssize_t)sizeof r) reports_[r.pid] = r;
}

void Storm::reap(bool block) {
    do {
        int st;
        const pid_t p = waitpid(-1, &st, block ? 0 : WNOHANG);
        if (p <= 0) return;
        Kid kid;
        for (size_t i = 0; i < kids_.size(); i++)
            if (kids_[i].pid == p) {
                kid = kids_[i];
                used_mb_ -= kid.mb;
                kids_[i] = kids_.back();
                kids_.pop_back();
                break;
            }
        read_reports();
        auto it = reports_.find(p);
        // a hung one was reported when it was killed: this is the SIGKILL it got then
        if (!kid.hung) ended(p, st, kid, it == reports_.end() ? nullptr : &it->second);
        if (it != reports_.end()) reports_.erase(it);
    } while (!block);
}

// Counts and reports how a process ended.
void Storm::ended(pid_t pid, int st, const Kid &kid, const ChildReport *rep) {
    const ChildExit how = classify_child_exit(st, rep, stopping());
    if (how == ChildExit::CLEAN || how == ChildExit::STOPPED) return;
    if (how == ChildExit::KILLED || how == ChildExit::NO_MEMORY) {   // said once
        bool &said = how == ChildExit::KILLED ? said_killed_ : said_no_memory_;
        if (!said)
            logline(true, "note: a storm process %s; not counted as an error",
                    how == ChildExit::KILLED ? "was killed (SIGKILL), most likely by the kernel for lack of memory"
                                             : "did not get its memory");
        said = true;
        return;
    }
    // One that died without a word still has a CPU when its storm was confined to one core.
    const int cpu = rep ? rep->cpu : kid.cpu;
    const std::string where = cpu >= 0 ? std::to_string(cpu) : "unknown";
    // age, time in its stage, its round (with cycles), and its plan: MiB of fresh memory, then milliseconds of kernel
    std::string times;
    if (rep && rep->age_ms >= 0) times += " age=" + std::to_string(rep->age_ms) + "ms";
    if (rep && rep->stage_ms >= 0) times += " for=" + std::to_string(rep->stage_ms) + "ms";
    if (rep && rep->stage_ms >= 0 && rep->cycles > 1)
        times += " cycle=" + std::to_string(rep->cycle) + "/" + std::to_string(rep->cycles);
    std::string planned;    // not of a process that this storm did not start
    if (kid.pid > 0) planned = " planned=" + std::to_string(kid.mb) + "MiB+" + std::to_string(kid.ms) + "ms";
    char text[400];
    switch (how) {
    case ChildExit::CRASHED: {
        // without a report it died before its crash handler was in place, or the handler could not run
        std::string detail = " (no word from the process: it died while it started, or its crash handler could not run)";
        if (rep && rep->kind == REPORT_CRASH) {
            char at[80] = "";
            int n = 0;
            if (rep->has_addr) n = snprintf(at, sizeof at, " addr=0x%llx", (unsigned long long)rep->addr);
            if (rep->ip) snprintf(at + n, sizeof at - (size_t)n, " ip=%s0x%llx", rep->ip_in_program ? "+" : "", (unsigned long long)rep->ip);
            // a process that crashed wrote this: its end is not taken for granted
            const std::string in(rep->where, strnlen(rep->where, sizeof rep->where));
            detail = (in.empty() ? "" : " in=" + in) + times + at + planned;
        }
        const int sig = WTERMSIG(st);
        snprintf(text, sizeof text, "CHILD CRASHED #%llu pid=%d signal=%d (%s) cpu=%s%s", (unsigned long long)++child_crashes, pid,
                 sig, strsignal(sig), where.c_str(), detail.c_str());
        on_error_("child_crash", cpu, text);
        return;
    }
    case ChildExit::COMPUTE_ERROR:
        snprintf(text, sizeof text, "CHILD COMPUTE ERROR #%llu pid=%d cpu=%d kernel=%s got=%016llx want=%016llx%s%s",
                 (unsigned long long)++child_errors, pid, cpu,
                 rep->kernel >= 0 && rep->kernel < K_COMPUTE ? kernel_names[rep->kernel] : "?",
                 (unsigned long long)rep->got, (unsigned long long)rep->want, times.c_str(), planned.c_str());
        break;
    case ChildExit::OTHER_ERROR:
        snprintf(text, sizeof text, "CHILD %s ERROR #%llu pid=%d cpu=%s (the process wrote the details to the log)%s%s",
                 rep ? "MEMORY" : "COMPUTE OR MEMORY", (unsigned long long)++child_errors, pid, where.c_str(), times.c_str(),
                 planned.c_str());
        break;
    default:
        snprintf(text, sizeof text, "CHILD ERROR #%llu pid=%d unexpected exit code %d", (unsigned long long)++child_errors, pid,
                 WIFEXITED(st) ? WEXITSTATUS(st) : -1);
        break;
    }
    on_error_("child_error", cpu, text);
}

bool Storm::spawn(int kernel, int ms, int mb, uint64_t reference, int cycles) {
    if (__builtin_expect(next_kernel >= 0, 0)) {
        kernel = next_kernel;
        next_kernel = -1;
    }
    char kbuf[8], msbuf[16], mbbuf[16], gold[24], logfd[16], t0[40], repfd[16], cycbuf[16];
    snprintf(cycbuf, sizeof cycbuf, "%d", cycles);
    snprintf(kbuf, sizeof kbuf, "%d", kernel);
    snprintf(msbuf, sizeof msbuf, "%d", ms);
    snprintf(mbbuf, sizeof mbbuf, "%d", mb);
    snprintf(gold, sizeof gold, "%016llx", (unsigned long long)reference);
    // after 200 errors new processes write no lines of their own: the log must not grow without bound (the parent
    // counts on)
    snprintf(logfd, sizeof logfd, "%d", child_errors.load() + child_crashes.load() >= 200 ? -1 : log_fd());
    snprintf(t0, sizeof t0, "%.6f", log_t0());
    snprintf(repfd, sizeof repfd, "%d", report_pipe_[1]);
    // only a process of several rounds gets their number: the usual command line stays as it always was
    char *argv[] = {(char *)name_.c_str(), (char *)"child", kbuf, msbuf, mbbuf, gold, logfd, t0, repfd,
                    cycles > 1 ? cycbuf : nullptr, nullptr};
    pid_t p;
    if (raised_) set_thread_nice(base_nice_);   // a child inherits it
    int err = posix_spawn(&p, "/proc/self/exe", nullptr, &spawn_attr_, argv, environ);
    if (raised_) set_thread_nice(raised_nice_);
    if (err != 0) {
        ++spawn_failures;
        last_spawn_error = err;
        if (!said_spawn_failed_) {
            said_spawn_failed_ = true;
            logline(true, "note: cannot start a storm process (%s); trying again once a second", strerror(err));
        }
        spawn_retry_at_ = now_s() + 1;
        return false;
    }
    Kid kid;
    kid.pid = p;
    kid.mb = mb;
    kid.ms = ms;
    kid.cpu = confined_cpu;
    kid.kernel = kernel;
    kid.start = now_s();
    kid.plan_s = child_plan_s(ms, mb) * cycles;
    kids_.push_back(kid);
    used_mb_ += mb;
    ++spawned;
    return true;
}

bool storm_kind(const std::string &kind, StormPlan &plan, bool &very_short) {
    plan = StormPlan{StormKernels::FROZEN, -1, StormPlan::WHOLE};
    very_short = kind == "short" || kind == "avx512";
    if (kind == "avx512") plan.kernels = StormKernels::AVX512;
    if (kind == "compute") plan.part = StormPlan::COMPUTE;
    if (kind == "memory") plan.part = StormPlan::MEMORY;
    if (very_short || kind == "classic" || plan.part != StormPlan::WHOLE) return true;
    for (int k = 0; k < K_COMPUTE; k++)
        if (kind == kernel_names[k]) plan.kernel = k;
    return plan.kernel >= 0;
}

namespace {

// "N" or "LO-HI", 0 to `most`
bool storm_range(const std::string &v, int most, int &lo, int &hi) {
    size_t dash = v.find('-');
    uint64_t a = 0, b = 0;
    if (!parse_u64(v.substr(0, dash).c_str(), a)) return false;
    b = a;
    if (dash != std::string::npos && !parse_u64(v.substr(dash + 1).c_str(), b)) return false;
    if (a > b || b > (uint64_t)most) return false;
    lo = (int)a;
    hi = (int)b;
    return true;
}

}   // namespace

bool parse_storm_spec(const std::string &spec, int &processes, int &busy, StormPlan &plan, bool &very_short, std::string &why) {
    std::vector<std::string> part;
    for (size_t at = 0;;) {
        size_t comma = spec.find(',', at);
        part.push_back(spec.substr(at, comma == std::string::npos ? comma : comma - at));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    uint64_t conc = 0, bg = 0;
    if (part.size() < 2 || !parse_u64(part[0].c_str(), conc) || conc < 1 || conc > 1000 || !parse_u64(part[1].c_str(), bg)
        || bg > 1024) {
        why = "PROCESSES (1 to 1000) and BUSY_THREADS (0 to 1024) come first";
        return false;
    }
    size_t i = 2;
    std::string kind = "classic";
    if (i < part.size() && part[i].find('=') == std::string::npos) kind = part[i++];
    StormPlan p;
    bool vs = false;
    if (!storm_kind(kind, p, vs)) {
        why = "no kind `" + kind + "`";
        return false;
    }
    bool has_mb = false, has_ms = false, has_cycles = false;
    for (; i < part.size(); i++) {
        size_t eq = part[i].find('=');
        const std::string key = part[i].substr(0, eq), value = eq == std::string::npos ? "" : part[i].substr(eq + 1);
        int lo = 0, hi = 0;
        if (key == "mb" && !has_mb && storm_range(value, 1024, lo, hi)) {
            has_mb = true;
            p.mb_lo = lo;
            p.mb_hi = hi;
        } else if (key == "ms" && !has_ms && storm_range(value, 10000, lo, hi)) {
            has_ms = true;
            p.ms_lo = lo;
            p.ms_hi = hi;
        } else if (key == "cycles" && !has_cycles && value.find('-') == std::string::npos && storm_range(value, 100, lo, hi)
                   && lo >= 1) {
            has_cycles = true;
            p.cycles = lo;
        } else {
            why = "bad `" + part[i] + "` (mb=N or LO-HI up to 1024, ms=N or LO-HI up to 10000, cycles=1 to 100, each once)";
            return false;
        }
    }
    if (vs && (has_mb || has_ms || has_cycles)) {
        why = "mb, ms and cycles are for the short processes, not for the kind `" + kind + "`";
        return false;
    }
    if ((p.part == StormPlan::COMPUTE && has_mb) || (p.part == StormPlan::MEMORY && has_ms)) {
        why = std::string("the kind `") + kind + "` has no "
              + (p.part == StormPlan::COMPUTE ? "fresh memory to set with mb" : "kernel time to set with ms");
        return false;
    }
    processes = (int)conc;
    busy = (int)bg;
    plan = p;
    very_short = vs;
    return true;
}

std::string storm_plan_keys(const StormPlan &plan) {
    auto range = [](const char *key, int lo, int hi) {
        return std::string(", ") + key + "=" + std::to_string(lo) + (hi > lo ? "-" + std::to_string(hi) : "");
    };
    std::string t;
    if (plan.mb_lo >= 0) t += range("mb", plan.mb_lo, plan.mb_hi);
    if (plan.ms_lo >= 0) t += range("ms", plan.ms_lo, plan.ms_hi);
    if (plan.cycles > 1) t += ", cycles=" + std::to_string(plan.cycles);
    return t;
}

// The storm rows of tools/bench.py (--storm) must start the same processes in every version, so such a run draws from the
// kernels of the time its draw order was frozen, in their order of then: FROZEN_SHORT, and the first 6 of the classic list.
// One draw for the kernel in every case.
bool Storm::spawn_random_child(Rng &rng, bool short_child, const uint64_t *reference, const StormPlan &plan) {
    const bool frozen = plan.kernels != StormKernels::ALL;
    if (short_child && plan.kernels == StormKernels::AVX512) {
        static const Kernel AVX512[] = {K_FMA, K_GEMM, K_EIGEN, K_GEMM, K_NTT, K_FFT};
        Kernel k = AVX512[rng.range(0, 5)];
        return spawn(k, (int)rng.loguni(1, 8.999), 0, reference[k]);
    }
    if (short_child) {
        static const Kernel FROZEN_SHORT[] = {K_FMA, K_AVX2, K_SCALAR, K_GEMM, K_EIGEN, K_INT, K_FPDIV, K_AES, K_CRC, K_CLMUL,
                                              K_BMI2, K_SSE, K_MOVSB, K_CHASE};
        int k = frozen ? FROZEN_SHORT[rng.range(0, 13)] : rng.range(0, K_COMPUTE - 1);
        return spawn(k, (int)rng.loguni(1, 8.999), 0, reference[k]);
    }
    static const Kernel ks[] = {K_FMA, K_GEMM, K_EIGEN, K_AVX2, K_SCALAR, K_GEMM, K_NTT, K_FFT};
    Kernel k = ks[rng.range(0, frozen ? 5 : 7)];
    int ms = (int)rng.loguni(2, 300);
    int mb = rng.range(0, 256);
    if (plan.kernel >= 0) k = (Kernel)plan.kernel;
    // drawn after the usual numbers, so the kernels stay the same draws; log-uniform like the usual time where the
    // range allows
    if (plan.ms_lo >= 0)
        ms = plan.ms_lo >= 1 && plan.ms_hi > plan.ms_lo ? (int)rng.loguni(plan.ms_lo, plan.ms_hi + 0.999)
                                                         : rng.range(plan.ms_lo, plan.ms_hi);
    if (plan.mb_lo >= 0) mb = rng.range(plan.mb_lo, plan.mb_hi);
    if (plan.part == StormPlan::COMPUTE) mb = 0;
    if (plan.part == StormPlan::MEMORY) {   // one unit of the smallest kernel, about 0.05 ms
        k = K_SCALAR;
        ms = 0;
        mb = std::max(mb, 1);
    }
    // the storm must not use up the memory
    mb = (int)std::max(0L, std::min((long)mb, budget_mb_ - used_mb_));
    return spawn(k, ms, mb, reference[k], plan.cycles);
}

void Storm::kill_all() {
    for (const Kid &k : kids_) kill(k.pid, SIGKILL);
    while (!kids_.empty()) reap(true);
}

bool Storm::overdue_children(double t) const {
    for (const Kid &k : kids_)
        if (!k.hung && child_overdue(k.plan_s, t - k.start, hang_limits)) return true;
    return false;
}

void Storm::look_at_children(double t) {
    next_look_ = t + hang_limits.look_every_s;
    const HangLimits &l = hang_limits;
    for (Kid &k : kids_) {
        if (k.hung) continue;
        double elapsed = t - k.start;
        if (!child_overdue(k.plan_s, elapsed, l)) continue;
        char path[48];
        snprintf(path, sizeof path, "/proc/%d/stat", (int)k.pid);
        ProcLook now;
        if (!read_proc_stat(path, now)) continue;   // it has ended: reap() takes it
        HangSign sign = child_hang_sign(k.plan_s, elapsed, now, k.prev_cpu_s, t - k.prev_t, l);
        double gained = k.prev_cpu_s >= 0 ? now.cpu_s - k.prev_cpu_s : 0, since = t - k.prev_t;
        k.prev_cpu_s = now.cpu_s;
        k.prev_t = t;
        if (!k.suspicion.look(sign != HangSign::NONE, t, l.confirm_s, l.confirm_looks)) continue;
        k.hung = true;
        kill(k.pid, SIGKILL);
        int cpu = now.processor >= 0 ? now.processor : k.cpu;
        std::string where = cpu >= 0 ? std::to_string(cpu) : "unknown";
        const char *kernel = k.kernel >= 0 && k.kernel < K_COMPUTE ? kernel_names[k.kernel]
                             : k.kernel == CHILD_SPIN_ON_PURPOSE   ? "spin-on-purpose"
                             : k.kernel == CHILD_SLEEP_ON_PURPOSE  ? "sleep-on-purpose"
                                                                   : "?";
        char how[96];
        if (sign == HangSign::SPINNING)
            snprintf(how, sizeof how, "spinning: %.1f s of CPU time and no end", now.cpu_s);
        else
            snprintf(how, sizeof how, "asleep (state %c): %.2f s of CPU time in the last %.2f s", now.state, gained, since);
        char text[300];
        snprintf(text, sizeof text, "CHILD HUNG #%llu pid=%d cpu=%s kernel=%s elapsed=%.1fs planned=%.0fms %s; killed",
                 (unsigned long long)++child_hangs, (int)k.pid, where.c_str(), kernel, elapsed, k.plan_s * 1e3, how);
        on_error_("child_hung", cpu, text);
    }
}

// ---------------------------------------------------------------- the storm's child process

namespace {

int s_report_fd = -1;

double s_born = 0;
// the crash hook reads both from the signal handler
volatile sig_atomic_t s_cycle = 1, s_cycles = 1;

int age_ms() { return (int)((now_s() - s_born) * 1e3); }

// Also called from the crash handler: only what a signal handler may do.
void send_report(int kind, int cpu, int kernel, uint64_t got, uint64_t want, const CrashInfo *crash = nullptr) {
    if (s_report_fd < 0) return;
    ChildReport r;
    memset(&r, 0, sizeof r);
    r.pid = getpid();
    r.kind = kind;
    r.cpu = cpu;
    r.kernel = kernel;
    r.got = got;
    r.want = want;
    r.age_ms = crash ? (int32_t)crash->age_ms : age_ms();
    r.stage_ms = (int32_t)(crash ? crash->stage_ms : crash_stage_ms());
    r.cycle = s_cycle;
    r.cycles = s_cycles;
    if (crash) {
        r.has_addr = crash->has_addr;
        r.ip_in_program = crash->ip_in_program;
        r.addr = crash->addr;
        r.ip = crash->ip;
        for (size_t i = 0; crash->where && crash->where[i] && i + 1 < sizeof r.where; i++) r.where[i] = crash->where[i];
    }
    if (write(s_report_fd, &r, sizeof r) < 0) {}
}

void child_crash_hook(int, int cpu) { send_report(REPORT_CRASH, cpu, -1, 0, 0, &crash_info()); }

// Both loops are functions of their own at the start of a cache line: inside child_main the code around them changed
// their speed (4.0 instead of 3.1 clock cycles a word, docs/dev/PERFORMANCE.md). The empty asm statements keep them
// scalar: a compiler may turn them into AVX-512 code, which changes what a storm process does and how long it lives.
__attribute__((noinline, aligned(64))) void fresh_memory_write(uint64_t *m, size_t n) {
    for (size_t i = 0; i < n; i++) {
        m[i] = pattern_scalar(i, 77);
        __asm__ volatile("");
    }
}

// The first wrong word, or n.
__attribute__((noinline, aligned(64))) size_t fresh_memory_check(const uint64_t *m, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (m[i] != pattern_scalar(i, 77)) return i;
        __asm__ volatile("");
    }
    return n;
}

}   // namespace

int child_main(int argc, char **argv) {
    // No core dump: a crash is reported through the pipe, and hundreds of dumps would fill the disk.
    prctl(PR_SET_DUMPABLE, 0);
    if (argc != 9 && argc != 10) return EXIT_NO_START;
    uint64_t k = 0, mb = 0, gold = 0, logfd = 0, repfd = 0, cycles = 1;
    if (argc == 10 && (!parse_u64(argv[9], cycles) || cycles < 1 || cycles > 100)) return EXIT_NO_START;
    double ms = 0, t0 = 0;
    if (!parse_u64(argv[2], k) || !parse_double(argv[3], ms) || !parse_u64(argv[4], mb) || mb > 4096
        || !parse_double(argv[7], t0)
        || (k >= K_COMPUTE && k != CHILD_CRASH_ON_PURPOSE && k != CHILD_SPIN_ON_PURPOSE && k != CHILD_SLEEP_ON_PURPOSE))
        return EXIT_NO_START;
    {
        char *e;
        gold = strtoull(argv[5], &e, 16);
        if (e == argv[5] || *e) return EXIT_NO_START;
    }
    // "-1" for a descriptor the parent does not have
    if (parse_u64(argv[6], logfd)) log_attach((int)logfd, t0);
    if (parse_u64(argv[8], repfd)) s_report_fd = (int)repfd;
    s_born = now_s();
    s_cycles = (sig_atomic_t)cycles;
    crash_stage("start");
    crash_age_start();
    install_crash_handler("STORM PROCESS");
    add_crash_hook(child_crash_hook);

    if (k == CHILD_CRASH_ON_PURPOSE) {
        // a fault as a marginal core makes it, with an address and an instruction for the crash line
        volatile uintptr_t nowhere = 8;
        *(volatile int *)nowhere = 1;
        raise(SIGSEGV);
        return EXIT_NO_START;
    }
    if (k == CHILD_SPIN_ON_PURPOSE)
        for (;;) __asm__ volatile("");   // the parent's hang watch kills it
    if (k == CHILD_SLEEP_ON_PURPOSE)
        for (;;) pause();
    kernels_init();
    // The memory must be fresh in every round, but the C library keeps a freed block of up to 32 MiB: with a fixed
    // threshold every block of 128 KiB or more is mapped anew. Not for the usual process of one round: it stays as
    // it always was.
    if (cycles > 1) mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    for (uint64_t round = 1; round <= cycles; round++) {
        s_cycle = (sig_atomic_t)round;
        // page faults and page zeroing, like a new process
        if (mb > 0) {
            size_t n = (size_t)mb << 17;   // words
            uint64_t *m = (uint64_t *)malloc(n * 8);
            if (!m) return CHILD_NO_MEMORY_EXIT;
            crash_stage("memory-write");
            fresh_memory_write(m, n);
            crash_stage("memory-check");
            if (size_t i = fresh_memory_check(m, n); i < n) {
                int cpu = sched_getcpu();
                logline(false, "storm process pid=%d cpu=%d: MEMORY ERROR at word %zu of its own %llu MiB: got=%016llx "
                               "want=%016llx age=%dms for=%ldms", getpid(), cpu, i, (unsigned long long)mb,
                        (unsigned long long)m[i], (unsigned long long)pattern_scalar(i, 77), age_ms(), crash_stage_ms());
                send_report(REPORT_MEMORY, cpu, -1, m[i], pattern_scalar(i, 77));
                return CHILD_ERROR_EXIT;
            }
            crash_stage("free");
            free(m);
        }
        crash_stage(kernel_names[k]);
        KernelScratch scratch;
        double end = now_s() + ms * 1e-3;
        do {
            uint64_t r = run_kernel((Kernel)k, scratch);
            if (r != gold) {
                int cpu = sched_getcpu();
                logline(false, "storm process pid=%d cpu=%d: COMPUTE ERROR kernel=%s got=%016llx want=%016llx age=%dms "
                               "for=%ldms", getpid(), cpu, kernel_names[k], (unsigned long long)r, (unsigned long long)gold,
                        age_ms(), crash_stage_ms());
                send_report(REPORT_COMPUTE, cpu, (int)k, r, gold);
                return CHILD_ERROR_EXIT;
            }
        } while (now_s() < end);
    }
    crash_stage("exit");
    return 0;
}
