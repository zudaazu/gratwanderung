// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "log.hpp"

#include "common.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <fcntl.h>
#include <link.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

__thread const char *g_crash_note = nullptr;
static __thread double t_stage_t0 = -1;   // when the thread's stage began (now_s), -1: none

// The program's own code in memory, from the linker; weak: with one that does not define them every ip is an address.
extern char __executable_start[] __attribute__((weak));
extern char etext[] __attribute__((weak));

namespace {
int s_fd = -1;
double s_t0 = 0;
long s_utc_offset = 0;   // for the crash handler (localtime_r is not signal-safe)
std::mutex s_mu;
bool s_hold = false;
std::vector<std::string> s_events, s_errors;
size_t s_errors_dropped = 0;
constexpr size_t EVENTS_KEPT = 64, ERRORS_KEPT = 50;
unsigned long s_write_failures = 0;       // under s_mu
std::atomic<unsigned long> s_echo_dropped{0};

// Only when stdout takes the line without waiting. Up to PIPE_BUF bytes go in one piece into a pipe that reports POLLOUT.
void echo_line(const char *line, size_t n) {
    pollfd p = {STDOUT_FILENO, POLLOUT, 0};
    if (poll(&p, 1, 0) != 1 || !(p.revents & POLLOUT)) {
        s_echo_dropped.fetch_add(1);
        return;
    }
    if (unsigned long dropped = s_echo_dropped.exchange(0)) {
        char note[120];
        int k = snprintf(note, sizeof note, "(%lu lines not shown here: the output did not take them; they are in the log)\n",
                         dropped);
        if (write(STDOUT_FILENO, note, (size_t)k) < 0) {}
    }
    if (write(STDOUT_FILENO, line, n) < 0) {}
}

void note_utc_offset() {
    time_t t = time(nullptr);
    tm lt;
    localtime_r(&t, &lt);
    s_utc_offset = lt.tm_gmtoff;
}
}   // namespace

bool log_open(const std::string &path) {
    // not O_CLOEXEC: the storm's processes write through this descriptor
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return false;
    std::lock_guard<std::mutex> g(s_mu);
    if (s_fd >= 0) close(s_fd);
    s_fd = fd;
    s_t0 = now_s();
    note_utc_offset();
    return true;
}

int log_fd() { return s_fd; }
double log_t0() { return s_t0; }

void log_attach(int fd, double t0) {
    s_fd = fd;
    s_t0 = t0;
    note_utc_offset();
}

std::string default_log_path(const char *test) {
    std::string dir;
    if (geteuid() == 0) {
        dir = "/var/log/gratwanderung";
    } else {
        const char *state = getenv("XDG_STATE_HOME"), *home = getenv("HOME");
        if (state && state[0] == '/') dir = std::string(state) + "/gratwanderung";
        else if (home && home[0] == '/') dir = std::string(home) + "/.local/state/gratwanderung";
        else return "";
    }
    if (!make_dirs(dir)) return "";
    time_t t = time(nullptr);
    tm lt;
    localtime_r(&t, &lt);
    char stamp[32];
    strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &lt);
    return dir + "/" + test + "-" + stamp + ".log";
}

void logline(bool echo, const char *fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);

    timespec wt;
    clock_gettime(CLOCK_REALTIME, &wt);
    tm lt;
    localtime_r(&wt.tv_sec, &lt);
    int el = (int)(now_s() - s_t0);
    char line[1200];
    int n = snprintf(line, sizeof line, "%02d:%02d:%02d.%03ld +%02d:%02d:%02d %s\n", lt.tm_hour, lt.tm_min, lt.tm_sec,
                     wt.tv_nsec / 1000000, el / 3600, el / 60 % 60, el % 60, msg);
    if (n >= (int)sizeof line) n = (int)sizeof line - 1;
    bool print = false;
    int failed_errno = 0;
    {
        // the log under the lock, so lines of several threads keep their order; stdout after it, so a slow one
        // holds up nobody
        std::lock_guard<std::mutex> g(s_mu);
        if (s_fd >= 0) {
            errno = 0;
            if (write(s_fd, line, (size_t)n) != (ssize_t)n) {
                failed_errno = errno ? errno : ENOSPC;   // a part of the line was written: the disk is full
                if (s_write_failures++ != 0) failed_errno = 0;   // say it only the first time
            }
            fdatasync(s_fd);
        }
        if (echo && !s_hold) {
            print = true;
        } else if (echo) {
            std::string kept(line, (size_t)n - 1);
            if (kept.find("!!!") != std::string::npos) {
                if (s_errors.size() < ERRORS_KEPT) s_errors.push_back(kept);
                else s_errors_dropped++;
            }
            if (s_events.size() >= EVENTS_KEPT) s_events.erase(s_events.begin());
            s_events.push_back(kept);
        }
    }
    if (failed_errno) fprintf(stderr, "gratwanderung: log write failed (%s); the test goes on\n", strerror(failed_errno));
    if (print) echo_line(line, (size_t)n);
}

unsigned long log_write_failures() {
    std::lock_guard<std::mutex> g(s_mu);
    return s_write_failures;
}

void log_hold_echo(bool hold) {
    std::lock_guard<std::mutex> g(s_mu);
    s_hold = hold;
}

std::vector<std::string> log_events(size_t max) {
    std::lock_guard<std::mutex> g(s_mu);
    size_t n = std::min(max, s_events.size());
    return std::vector<std::string>(s_events.end() - (long)n, s_events.end());
}

std::vector<std::string> log_take_error_lines(size_t *more) {
    std::lock_guard<std::mutex> g(s_mu);
    if (more) *more = s_errors_dropped;
    s_errors_dropped = 0;
    std::vector<std::string> out;
    out.swap(s_errors);
    return out;
}

// ---------------------------------------------------------------- crash handler
// A signal handler: no formatting functions, no allocation, no locks.

namespace {

const char *s_who = "ENGINE";
CrashHook s_hooks[4];
int s_hook_count = 0;
CrashInfo s_crash;
bool s_age = false;
double s_age_t0 = 0;
// The load address of a position-independent program (the default build), 0 of one at a fixed address (the static build).
unsigned long s_load_bias = 0;

int first_object(struct dl_phdr_info *info, size_t, void *out) {
    *(unsigned long *)out = (unsigned long)info->dlpi_addr;
    return 1;   // the first object is the program itself
}

size_t put(char *b, size_t at, size_t cap, const char *s) {
    while (*s && at < cap) b[at++] = *s++;
    return at;
}

size_t put_num(char *b, size_t at, size_t cap, long v, int width) {
    char d[24];
    int n = 0;
    bool neg = v < 0;
    unsigned long u = neg ? (unsigned long)-v : (unsigned long)v;
    do { d[n++] = (char)('0' + u % 10); u /= 10; } while (u);
    if (neg && at < cap) b[at++] = '-';
    for (int i = n; i < width && at < cap; i++) b[at++] = '0';
    while (n > 0 && at < cap) b[at++] = d[--n];
    return at;
}

size_t put_hex(char *b, size_t at, size_t cap, unsigned long v) {
    char d[20];
    int n = 0;
    do { d[n++] = "0123456789abcdef"[v & 15]; v >>= 4; } while (v);
    at = put(b, at, cap, "0x");
    while (n > 0 && at < cap) b[at++] = d[--n];
    return at;
}

const char *signal_name(int sig) {
    switch (sig) {
    case SIGSEGV: return "SIGSEGV";
    case SIGBUS: return "SIGBUS";
    case SIGILL: return "SIGILL";
    case SIGFPE: return "SIGFPE";
    case SIGABRT: return "SIGABRT";
    default: return "?";
    }
}

void crash_handler(int sig, siginfo_t *si, void *context) {
    unsigned cpu = 0;
    int cpu_or_unknown = syscall(SYS_getcpu, &cpu, nullptr, nullptr) == 0 ? (int)cpu : -1;
    timespec wall, mono;
    clock_gettime(CLOCK_REALTIME, &wall);
    clock_gettime(CLOCK_MONOTONIC, &mono);
    const double t = (double)mono.tv_sec + (double)mono.tv_nsec * 1e-9;   // as now_s()

    CrashInfo &c = s_crash;
    c.where = g_crash_note;
    if (s_age) c.age_ms = (long)((t - s_age_t0) * 1e3);
    c.stage_ms = t_stage_t0 >= 0 ? (long)((t - t_stage_t0) * 1e3) : -1;
    // only when the kernel sent the signal for a fault (not kill() or raise())
    if (si && si->si_code > 0 && (sig == SIGSEGV || sig == SIGBUS || sig == SIGILL || sig == SIGFPE)) {
        c.has_addr = true;
        c.addr = (unsigned long)si->si_addr;
    }
    if (si && si->si_code > 0 && context) {
        c.ip = (unsigned long)((const ucontext_t *)context)->uc_mcontext.gregs[REG_RIP];
        const unsigned long lo = (unsigned long)__executable_start, hi = (unsigned long)etext;
        if (lo && c.ip >= lo && c.ip < hi) {
            c.ip_in_program = true;
            c.ip -= s_load_bias;
        }
    }
    for (int i = 0; i < s_hook_count; i++) s_hooks[i](sig, cpu_or_unknown);

    long day = (wall.tv_sec + s_utc_offset) % 86400;
    if (day < 0) day += 86400;
    long el = (long)(t - s_t0);
    if (el < 0) el = 0;
    char line[256];
    const size_t cap = sizeof line - 1;
    size_t n = 0;
    n = put_num(line, n, cap, day / 3600, 2); n = put(line, n, cap, ":");
    n = put_num(line, n, cap, day / 60 % 60, 2); n = put(line, n, cap, ":");
    n = put_num(line, n, cap, day % 60, 2); n = put(line, n, cap, ".");
    n = put_num(line, n, cap, wall.tv_nsec / 1000000, 3); n = put(line, n, cap, " +");
    n = put_num(line, n, cap, el / 3600, 2); n = put(line, n, cap, ":");
    n = put_num(line, n, cap, el / 60 % 60, 2); n = put(line, n, cap, ":");
    n = put_num(line, n, cap, el % 60, 2);
    n = put(line, n, cap, " !!! "); n = put(line, n, cap, s_who);
    n = put(line, n, cap, " CRASHED pid="); n = put_num(line, n, cap, getpid(), 0);
    n = put(line, n, cap, " signal="); n = put_num(line, n, cap, sig, 0);
    n = put(line, n, cap, " ("); n = put(line, n, cap, signal_name(sig));
    n = put(line, n, cap, ") cpu="); n = put_num(line, n, cap, cpu_or_unknown, 0);
    if (c.where) { n = put(line, n, cap, " in="); n = put(line, n, cap, c.where); }
    if (c.age_ms >= 0) { n = put(line, n, cap, " age="); n = put_num(line, n, cap, c.age_ms, 0); n = put(line, n, cap, "ms"); }
    if (c.stage_ms >= 0) { n = put(line, n, cap, " for="); n = put_num(line, n, cap, c.stage_ms, 0); n = put(line, n, cap, "ms"); }
    if (c.has_addr) { n = put(line, n, cap, " addr="); n = put_hex(line, n, cap, c.addr); }
    if (c.ip) { n = put(line, n, cap, c.ip_in_program ? " ip=+" : " ip="); n = put_hex(line, n, cap, c.ip); }
    line[n++] = '\n';
    if (s_fd >= 0) {
        if (write(s_fd, line, n) < 0) {}
        fdatasync(s_fd);
    }
    if (write(STDERR_FILENO, line, n) < 0) {}
    // the default action is back in place (SA_RESETHAND): the signal now ends the process, with the right status
    raise(sig);
}

}   // namespace

const CrashInfo &crash_info() { return s_crash; }

void crash_stage(const char *where) {
    g_crash_note = where;
    t_stage_t0 = now_s();
}

long crash_stage_ms() { return t_stage_t0 >= 0 ? (long)((now_s() - t_stage_t0) * 1e3) : -1; }

void crash_age_start() {
    s_age_t0 = now_s();
    s_age = true;
}

void add_crash_hook(CrashHook hook) {
    if (s_hook_count < (int)(sizeof s_hooks / sizeof s_hooks[0])) s_hooks[s_hook_count++] = hook;
}

void crash_stack_for_this_thread() {
    thread_local bool done = false;
    if (done) return;
    constexpr size_t SIZE = 64 * 1024;
    void *p = mmap(nullptr, SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return;
    stack_t ss {};
    ss.ss_sp = p;
    ss.ss_size = SIZE;
    if (sigaltstack(&ss, nullptr) != 0) {
        munmap(p, SIZE);
        return;
    }
    done = true;   // the mapping stays for the life of the process
}

void install_crash_handler(const char *who) {
    s_who = who;
    dl_iterate_phdr(first_object, &s_load_bias);
    struct sigaction sa {};
    sa.sa_sigaction = crash_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND | SA_ONSTACK;   // on the thread's own signal stack where it has one
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) sigaction(sig, &sa, nullptr);
}
