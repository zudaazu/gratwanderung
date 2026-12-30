// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "common.hpp"

#include "log.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>

#include <cpuid.h>
#include <dirent.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

// ---------------------------------------------------------------- clock

double now_s() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

timespec to_timespec(double t) {
    // beyond time_t the conversion is undefined behaviour (the futex then fails with EINVAL); 1e12 s is about 30 000 years
    constexpr double FAR = 1e12;
    if (!(t < FAR)) t = FAR;   // also NaN
    if (t < 0) t = 0;
    timespec ts;
    ts.tv_sec = (time_t)t;
    ts.tv_nsec = (long)((t - (double)ts.tv_sec) * 1e9);
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    if (ts.tv_nsec < 0) ts.tv_nsec = 0;
    return ts;
}

// EINTR (a signal) and EAGAIN (the flag changed) only mean "look again". Any other error would return at once each time:
// it is logged once, and the wait goes on in sleeps of at most 10 ms, so a stop is still noticed and nothing spins.
bool sleep_until(double t) {
    static std::atomic<bool> said{false};
    timespec ts = to_timespec(t);
    for (;;) {
        if (stopping()) return false;
        long r = syscall(SYS_futex, reinterpret_cast<int *>(&g_stop), FUTEX_WAIT_BITSET_PRIVATE, RUNNING, &ts, nullptr,
                         FUTEX_BITSET_MATCH_ANY);
        if (r == 0 || errno == EINTR || errno == EAGAIN) continue;
        if (errno == ETIMEDOUT) return true;
        if (!said.exchange(true)) logline(false, "note: a timed wait failed (%s); waiting in short sleeps instead", strerror(errno));
        double left = t - now_s();
        if (left <= 0) return true;
        sleep_plain(std::min(left, 0.01));
    }
}

bool sleep_for(double s) { return sleep_until(now_s() + s); }

void sleep_plain(double s) {
    timespec ts = to_timespec(now_s() + s);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
}

// ---------------------------------------------------------------- futex and the stop flag

void futex_wait(std::atomic<int> *a, int v) {
    syscall(SYS_futex, reinterpret_cast<int *>(a), FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
}
void futex_wait_for(std::atomic<int> *a, int v, double seconds) {
    timespec ts;
    ts.tv_sec = (time_t)seconds;
    ts.tv_nsec = (long)((seconds - (double)ts.tv_sec) * 1e9);
    syscall(SYS_futex, reinterpret_cast<int *>(a), FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake(std::atomic<int> *a) {
    syscall(SYS_futex, reinterpret_cast<int *>(a), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

std::atomic<int> g_stop{RUNNING};

void request_stop() {
    int expected = RUNNING;
    g_stop.compare_exchange_strong(expected, STOP_END);
    futex_wake(&g_stop);
}
void request_user_stop() {
    g_stop.store(STOP_SIGNAL);
    futex_wake(&g_stop);
}
bool stopped_by_signal() { return g_stop.load() == STOP_SIGNAL; }
void clear_stop() { g_stop.store(RUNNING); }

static void on_signal(int) {
    int saved = errno;
    g_stop.store(STOP_SIGNAL);
    futex_wake(&g_stop);   // a plain system call: allowed in a signal handler
    errno = saved;
}

void install_signal_handlers() {
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGQUIT, &sa, nullptr);   // Ctrl-\: no core dump of the test memory
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);   // `gratwanderung ... | head` must not kill the test
}

bool set_thread_nice(int nice) { return setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), nice) == 0; }
void set_precise_timers() { prctl(PR_SET_TIMERSLACK, 1UL); }

bool selftest_half_ok(int expected, const TestResult &r) {
    return expected > 0 && r.faults_made == expected && r.faults_found == expected;
}

// ---------------------------------------------------------------- files

long read_long(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return LONG_MIN;
    char b[64];
    ssize_t n = read(fd, b, sizeof b - 1);
    close(fd);
    if (n <= 0) return LONG_MIN;
    b[n] = 0;
    return atol(b);
}

std::string read_str(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) return "";
    char *line = nullptr;
    size_t cap = 0;
    std::string s;
    if (getline(&line, &cap, f) > 0) s = line;
    free(line);
    fclose(f);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

long meminfo_kb(const char *key) {
    long v = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    size_t kl = strlen(key);
    while (f && fgets(line, sizeof line, f))
        if (!strncmp(line, key, kl) && line[kl] == ':') { v = atol(line + kl + 1); break; }
    if (f) fclose(f);
    return v;
}

std::string cpuinfo(const char *key) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    char line[512];
    std::string r = "?";
    size_t kl = strlen(key);
    while (f && fgets(line, sizeof line, f)) {
        if (line[0] == '\n') break;   // the first CPU is enough
        if (!strncmp(line, key, kl) && (line[kl] == '\t' || line[kl] == ' ' || line[kl] == ':')) {
            const char *colon = strchr(line, ':');
            if (colon) {
                r = colon + 1;
                while (!r.empty() && (r.back() == '\n' || r.back() == ' ')) r.pop_back();
                while (!r.empty() && r.front() == ' ') r.erase(r.begin());
            }
            break;
        }
    }
    if (f) fclose(f);
    return r;
}

namespace {

bool is_uuid(const std::string &v) {   // 8-4-4-4-12 hex digits
    static const char form[] = "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx";
    if (v.size() != sizeof form - 1) return false;
    for (size_t i = 0; i < v.size(); i++)
        if (form[i] == '-' ? v[i] != '-' : !isxdigit((unsigned char)v[i])) return false;
    return true;
}

}   // namespace

std::string redact_cmdline(const std::string &cmdline) {
    std::string out;
    for (size_t p = 0; p < cmdline.size();) {
        size_t e = cmdline.find(' ', p);
        if (e == std::string::npos) e = cmdline.size();
        std::string tok = cmdline.substr(p, e - p);
        size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
            size_t u = std::string::npos;
            for (const char *mark : {"UUID=", "uuid=", "by-uuid/", "by-partuuid/"}) {
                size_t at = val.find(mark);
                if (at != std::string::npos) { u = at + strlen(mark); break; }
            }
            if (key == "cryptdevice" || key == "cryptkey" || key.rfind("rd.luks.", 0) == 0 || key.rfind("luks.", 0) == 0)
                tok = key + "=...";
            else if (u != std::string::npos)
                tok = key + "=" + val.substr(0, u) + "...";
            else if (is_uuid(val))
                tok = key + "=...";
        }
        if (p) out += " ";
        out += tok;
        p = e + 1;
    }
    return out;
}

std::string untested_cpu_note() {
    unsigned a, b, c, d;
    char vendor[13] = {0};
    if (!__get_cpuid(0, &a, &b, &c, &d)) return "note: the CPU's vendor is unknown; this test was made for AMD Zen 4 and Zen 5";
    memcpy(vendor, &b, 4);
    memcpy(vendor + 4, &d, 4);
    memcpy(vendor + 8, &c, 4);
    unsigned family = 0;
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        family = (a >> 8) & 0xf;
        if (family == 0xf) family += (a >> 20) & 0xff;
    }
    if (!strcmp(vendor, "AuthenticAMD") && (family == 0x19 || family == 0x1a)) return "";
    char note[200];
    snprintf(note, sizeof note, "note: this CPU (%s, family %xh) is not an AMD Zen 4 or Zen 5; the test runs because the "
                                "instruction set is there, but it has not been tested on this CPU", vendor, family);
    return note;
}

bool make_dirs(const std::string &path) {
    for (size_t i = 1; i <= path.size(); i++) {
        if (i < path.size() && path[i] != '/') continue;
        std::string part = path.substr(0, i);
        if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// ---------------------------------------------------------------- hang detection

HangLimits HangLimits::selftest() {
    HangLimits l;
    l.look_every_s = 0.02;
    l.min_wall_s = 0.2;
    l.min_cpu_s = 0.1;
    l.stall_s = 0.3;
    l.stall_cpu_s = 0.15;
    l.confirm_s = 0.1;
    return l;
}

bool parse_proc_stat(const char *text, long ticks_per_s, ProcLook &out) {
    // "pid (comm) state ppid ...": comm may hold spaces and parentheses
    const char *p = strrchr(text, ')');
    if (!p || ticks_per_s <= 0) return false;
    p++;
    unsigned long long utime = 0, stime = 0;
    long processor = -1;
    char state = '?';
    for (int field = 3; field <= 39; field++) {
        while (*p == ' ') p++;
        if (!*p || *p == '\n') return false;
        const char *start = p;
        while (*p && *p != ' ' && *p != '\n') p++;
        if (field == 3) state = *start;
        else if (field == 14) utime = strtoull(start, nullptr, 10);
        else if (field == 15) stime = strtoull(start, nullptr, 10);
        else if (field == 39) processor = strtol(start, nullptr, 10);
    }
    out.state = state;
    out.cpu_s = (double)(utime + stime) / (double)ticks_per_s;
    out.processor = (int)processor;
    return true;
}

bool read_proc_stat(const char *path, ProcLook &out) {
    static const long ticks = sysconf(_SC_CLK_TCK);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char b[1024];
    ssize_t n = read(fd, b, sizeof b - 1);
    close(fd);
    if (n <= 0) return false;
    b[n] = 0;
    return parse_proc_stat(b, ticks, out);
}

std::map<int, CpuTime> cpu_times(const std::string &proc_stat) {
    std::map<int, CpuTime> r;
    std::istringstream lines(proc_stat);
    for (std::string line; std::getline(lines, line) && line.compare(0, 3, "cpu") == 0;) {
        if (line.size() < 4 || !isdigit((unsigned char)line[3])) continue;   // the sum of all CPUs
        // "cpu12 user nice system idle iowait irq softirq steal guest guest_nice"; user and nice include the guests
        int cpu = 0;
        unsigned long long v[8] = {0};
        sscanf(line.c_str(), "cpu%d %llu %llu %llu %llu %llu %llu %llu %llu", &cpu, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
               &v[6], &v[7]);
        CpuTime &t = r[cpu];
        for (unsigned long long x : v) t.all += x;
        t.idle = v[3] + v[4];
    }
    return r;
}

std::string read_cpu_lines() {
    std::ifstream f("/proc/stat");
    std::string line, text;
    while (std::getline(f, line) && line.compare(0, 3, "cpu") == 0) text += line + "\n";
    return text;
}

// ---------------------------------------------------------------- CPUs

void pin_to(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof s, &s);
}

std::vector<int> allowed_cpus() {
    cpu_set_t s;
    CPU_ZERO(&s);
    sched_getaffinity(0, sizeof s, &s);
    std::vector<int> r;
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, &s)) r.push_back(c);
    return r;
}

bool restrict_to_cpus(const std::vector<int> &cpus) {
    cpu_set_t s;
    CPU_ZERO(&s);
    for (int c : cpus) CPU_SET(c, &s);
    return sched_setaffinity(0, sizeof s, &s) == 0;
}

std::vector<int> thread_siblings(int cpu, const std::string &root) {
    std::vector<int> r;
    if (!parse_cpu_list(read_str(root + "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list"), r)
        || r.empty())
        r.assign(1, cpu);
    return r;
}

std::vector<std::vector<int>> cores_of(const std::vector<int> &cpus, const std::string &root) {
    std::vector<std::vector<int>> cores;
    std::vector<bool> placed(cpus.size(), false);
    for (size_t i = 0; i < cpus.size(); i++) {
        if (placed[i]) continue;
        std::vector<int> sib = thread_siblings(cpus[i], root), core;
        for (size_t j = i; j < cpus.size(); j++)
            if (!placed[j] && std::find(sib.begin(), sib.end(), cpus[j]) != sib.end()) {
                core.push_back(cpus[j]);
                placed[j] = true;
            }
        cores.push_back(core);
    }
    return cores;
}

std::vector<int> core_numbers(const std::vector<std::vector<int>> &cores, const std::string &root) {
    const std::string base = root + "/sys/devices/system/cpu";
    std::map<int, std::pair<long, long>> where;   // CPU -> (package, core_id)
    std::set<std::pair<long, long>> all;          // in the order the tuner counts them
    if (DIR *d = opendir(base.c_str())) {
        while (dirent *e = readdir(d)) {
            const char *name = e->d_name;
            if (strncmp(name, "cpu", 3) != 0 || !isdigit((unsigned char)name[3])) continue;   // cpufreq, cpuidle
            char *rest = nullptr;
            long cpu = strtol(name + 3, &rest, 10);
            if (*rest) continue;
            const std::string t = base + "/" + name + "/topology/";
            long pkg = read_long(t + "physical_package_id"), id = read_long(t + "core_id");
            if (pkg == LONG_MIN || id == LONG_MIN) continue;   // an offline CPU has no topology
            where[(int)cpu] = {pkg, id};
            all.insert({pkg, id});
        }
        closedir(d);
    }
    std::vector<int> numbers;
    for (const std::vector<int> &core : cores) {
        auto it = core.empty() ? where.end() : where.find(core[0]);
        numbers.push_back(it == where.end() ? -1 : (int)std::distance(all.begin(), all.find(it->second)));
    }
    return numbers;
}

size_t l3_bytes(const std::vector<int> &cpus, const std::string &root) {
    std::vector<std::string> seen;
    size_t total = 0;
    for (int c : cpus) {
        std::string d = root + "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/";
        std::string shared = read_str(d + "shared_cpu_list");
        if (shared.empty() || std::find(seen.begin(), seen.end(), shared) != seen.end()) continue;
        seen.push_back(shared);
        total += (size_t)atol(read_str(d + "size").c_str()) << 10;   // "32768K"
    }
    return total;
}

int l3_id(int cpu, const std::string &root) {
    long v = read_long(root + "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/id");
    return v == LONG_MIN || v < 0 ? 0 : (int)v;
}

std::string cpu_list_str(const std::vector<int> &cpus) {
    std::string s;
    for (size_t i = 0; i < cpus.size();) {
        size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) j++;
        if (!s.empty()) s += ",";
        s += std::to_string(cpus[i]);
        if (j > i) s += (j == i + 1 ? "," : "-") + std::to_string(cpus[j]);
        i = j + 1;
    }
    return s;
}

// ---------------------------------------------------------------- option values

static bool parse_cpu_number(const std::string &s, size_t &i, int &v) {
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    long x = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        x = x * 10 + (s[i++] - '0');
        if (x >= CPU_SETSIZE) return false;
    }
    v = (int)x;
    return true;
}

bool parse_cpu_list(const std::string &s, std::vector<int> &out) {
    std::vector<int> r;
    size_t i = 0;
    for (;;) {
        int a, b;
        if (!parse_cpu_number(s, i, a)) return false;
        b = a;
        if (i < s.size() && s[i] == '-') {
            i++;
            if (!parse_cpu_number(s, i, b) || b < a) return false;
        }
        for (int x = a; x <= b; x++) r.push_back(x);
        if (i == s.size()) break;
        if (s[i++] != ',') return false;
    }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    out = r;
    return true;
}

bool parse_double(const char *s, double &v) {
    if (!s || !*s || *s == ' ') return false;
    char *e;
    errno = 0;
    double x = strtod(s, &e);
    if (e == s || *e || errno || !std::isfinite(x)) return false;
    v = x;
    return true;
}

bool parse_duration(const char *s, double &seconds) {
    if (!s || !*s || *s == ' ') return false;
    char *e;
    errno = 0;
    double x = strtod(s, &e);
    if (e == s || errno || !std::isfinite(x) || x < 0) return false;
    double unit = 1;
    switch (*e) {
    case 's': e++; break;
    case 'm': unit = 60; e++; break;
    case 'h': unit = 3600; e++; break;
    case 'd': unit = 86400; e++; break;
    default: break;
    }
    if (*e || x * unit > MAX_DURATION_S) return false;
    seconds = x * unit;
    return true;
}

bool parse_u64(const char *s, uint64_t &v) {
    if (!s || *s < '0' || *s > '9') return false;   // also rejects the sign strtoull would accept
    char *e;
    errno = 0;
    unsigned long long x = strtoull(s, &e, 0);
    if (e == s || *e || errno) return false;
    v = x;
    return true;
}
