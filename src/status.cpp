// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "status.hpp"

#include "common.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <unistd.h>

void status_set_topology(Status &s, const std::string &root) {
    s.cores.clear();
    s.core_ccd.clear();
    const std::vector<std::vector<int>> cores = cores_of(s.cpus, root);
    s.core_number = core_numbers(cores, root);
    for (const std::vector<int> &core : cores) {
        std::vector<int> pos;
        for (int cpu : core) pos.push_back((int)(std::find(s.cpus.begin(), s.cpus.end(), cpu) - s.cpus.begin()));
        s.cores.push_back(pos);
        s.core_ccd.push_back(l3_id(core[0], root));
    }
}

// ---------------------------------------------------------------- JSON

// The length of the well-formed UTF-8 sequence of two bytes or more at s[i], 0 when there is none.
static size_t utf8_length(const std::string &s, size_t i) {
    const unsigned char c = (unsigned char)s[i];
    const size_t len = c < 0xc2 ? 0 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : c < 0xf5 ? 4 : 0;
    if (!len || i + len > s.size()) return 0;
    for (size_t k = 1; k < len; k++)
        if (((unsigned char)s[i + k] & 0xc0) != 0x80) return 0;
    // longer than its character needs, half of a surrogate pair, or beyond U+10FFFF
    const unsigned char d = (unsigned char)s[i + 1];
    if ((c == 0xe0 && d < 0xa0) || (c == 0xed && d >= 0xa0) || (c == 0xf0 && d < 0x90) || (c == 0xf4 && d >= 0x90)) return 0;
    return len;
}

std::string json_escape(const std::string &s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else if (c < 0x80) o += (char)c;
        else if (size_t len = utf8_length(s, i)) { o.append(s, i, len); i += len - 1; }
        else o += '?';
    }
    return o;
}

namespace {

__attribute__((format(printf, 2, 3))) void add(std::string &o, const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (n > 0) o.append(b, std::min((size_t)n, sizeof b - 1));
}

void add_str(std::string &o, const char *key, const std::string &v) { o += '"'; o += key; o += "\": \""; o += json_escape(v); o += '"'; }

// Nothing when the value is not finite. Returns true when it wrote.
bool add_num(std::string &o, bool comma, const char *key, double v, int digits) {
    if (!std::isfinite(v)) return false;
    add(o, "%s\"%s\": %.*f", comma ? ", " : "", key, digits, v);
    return true;
}

bool add_list(std::string &o, bool comma, const char *key, const std::vector<double> &v, int digits) {
    if (v.empty()) return false;
    add(o, "%s\"%s\": [", comma ? ", " : "", key);
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += ", ";
        if (std::isfinite(v[i])) add(o, "%.*f", digits, v[i]);
        else o += "null";
    }
    o += "]";
    return true;
}

void add_sensors(std::string &o, const char *key, const SensorValues &v, bool with_now) {
    add(o, "\"%s\": {", key);
    bool c = false;
    c |= add_num(o, c, "tctl", v.tctl, 1);
    c |= add_list(o, c, "tccd", v.tccd, 1);
    c |= add_list(o, c, "dimm", v.dimm, 1);
    c |= add_num(o, c, "igpu", v.igpu, 0);
    c |= add_num(o, c, "nvme", v.nvme, 0);
    if (with_now) {
        c |= add_num(o, c, "vsoc_mv", v.vsoc_mv, 0);
        c |= add_num(o, c, "favg_ghz", v.favg_ghz, 2);
    }
    c |= add_num(o, c, "power_w", v.power_w, 1);
    c |= add_num(o, c, "fmax_ghz", v.fmax_ghz, 2);
    o += "}";
}

}   // namespace

std::string status_json(const Status &s) {
    std::string o = "{";
    add(o, "\"schema\": %d, ", STATUS_SCHEMA);
    add_str(o, "version", s.version);
    o += ", ";
    add_str(o, "test", s.test);
    o += ", ";
    add_str(o, "state", s.state);
    if (s.exit_code >= 0) add(o, ", \"exit_code\": %d", s.exit_code);
    else o += ", \"exit_code\": null";
    add(o, ", \"elapsed_s\": %.0f, \"duration_s\": %.0f, \"seed\": \"0x%llx\", \"cpus\": [", s.elapsed_s, s.duration_s,
        (unsigned long long)s.seed);
    for (size_t i = 0; i < s.cpus.size(); i++) add(o, "%s%d", i ? ", " : "", s.cpus[i]);
    o += "], ";
    add_str(o, "phase", s.phase);
    o += ", ";
    add_str(o, "mix", s.mix);

    add(o, ", \"errors\": {\"total\": %llu, \"compute\": %llu, \"memory\": %llu, \"child_crash\": %llu, \"child_error\": %llu, "
           "\"child_hung\": %llu, \"worker_stalled\": %llu}",
        (unsigned long long)s.errors, (unsigned long long)s.compute_errors, (unsigned long long)s.memory_errors,
        (unsigned long long)s.child_crashes, (unsigned long long)s.child_errors, (unsigned long long)s.child_hangs,
        (unsigned long long)s.worker_stalls);
    o += ", \"errors_by_cpu\": {";
    bool first = true;
    for (auto &e : s.errors_by_cpu) {
        if (!e.second) continue;
        add(o, "%s\"%d\": %llu", first ? "" : ", ", e.first, (unsigned long long)e.second);
        first = false;
    }
    add(o, "}, \"errors_without_cpu\": %llu, \"first_error\": ", (unsigned long long)s.errors_without_cpu);
    if (s.has_first_error) {
        add(o, "{\"at_s\": %.1f, ", s.first_error.at_s);
        add_str(o, "kind", s.first_error.kind);
        if (s.first_error.cpu >= 0) add(o, ", \"cpu\": %d, ", s.first_error.cpu);
        else o += ", \"cpu\": null, ";
        add_str(o, "phase", s.first_error.phase);
        o += ", ";
        add_str(o, "text", s.first_error.text);
        o += "}";
    } else {
        o += "null";
    }

    o += ", ";
    add_sensors(o, "sensors", s.sensors, true);
    o += ", ";
    add_sensors(o, "sensors_max", s.sensors_max, false);
    o += ", \"sensors_min\": {";
    add_num(o, false, "vsoc_mv", s.sensors_max.vsoc_min_mv, 0);
    o += "}";
    if (!s.dimm_names.empty()) {
        o += ", \"dimm_names\": [";
        for (size_t i = 0; i < s.dimm_names.size(); i++) o += std::string(i ? ", \"" : "\"") + json_escape(s.dimm_names[i]) + "\"";
        o += "]";
    }

    if (s.test == "cpu")
        add(o, ", \"cpu\": {\"units_per_s\": %llu, \"processes\": %llu, \"processes_per_s\": %.0f, \"spawn_failures\": %llu}",
            (unsigned long long)s.units_per_s, (unsigned long long)s.processes, s.processes_per_s,
            (unsigned long long)s.spawn_failures);

    if (s.has_ram) {
        const RamStatus &r = s.ram;
        add(o, ", \"ram\": {\"tested_gib\": %.2f, \"locked\": %s, ", r.tested_gib, r.locked ? "true" : "false");
        if (r.huge_pages_pct >= 0) add(o, "\"huge_pages_pct\": %d, ", r.huge_pages_pct);
        if (r.dimm_limit_c > 0) add(o, "\"dimm_limit\": %g, ", r.dimm_limit_c);
        add(o, "\"cycles\": %llu, \"gb_per_s\": %.1f, ", (unsigned long long)r.cycles, r.gb_per_s);
        add_str(o, "writing", r.writing);
        add(o, ", \"transient\": %llu, \"persistent\": %llu, \"changing\": %llu, \"by_test\": {",
            (unsigned long long)r.transient, (unsigned long long)r.persistent, (unsigned long long)r.changing);
        for (size_t i = 0; i < r.by_test.size(); i++)
            add(o, "%s\"%s\": %llu", i ? ", " : "", json_escape(r.by_test[i].first).c_str(), (unsigned long long)r.by_test[i].second);
        o += "}, \"by_dq\": {";
        for (size_t i = 0; i < r.by_dq.size(); i++)
            add(o, "%s\"%d\": %llu", i ? ", " : "", r.by_dq[i].first, (unsigned long long)r.by_dq[i].second);
        o += "}}";
    }
    o += "}\n";
    return o;
}

// ---------------------------------------------------------------- the file

namespace {

// For write_crashed(), prepared in advance because a signal handler may not format or allocate: the last snapshot
// with state "crashed" and two fixed-width number fields to fill in.
constexpr size_t CRASH_MAX = 16384, FIELD = 4;
struct CrashText {
    char text[CRASH_MAX];
    size_t len = 0, signal_at = 0, cpu_at = 0;
};
CrashText s_crash[2];
std::atomic<int> s_crash_ready{-1};   // the complete buffer, -1 = none
std::atomic<bool> s_crashed{false};   // no snapshot may replace the crashed file any more
char s_path[4096], s_crash_tmp[4096];   // the crash writer has a temporary file of its own

bool write_all(int fd, const char *p, size_t n) {
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= (size_t)w;
    }
    return true;
}

void put_number(char *field, int v) {   // right-aligned in FIELD characters, signal-safe
    for (size_t i = 0; i < FIELD; i++) field[i] = ' ';
    bool neg = v < 0;
    unsigned u = neg ? (unsigned)-v : (unsigned)v;
    size_t i = FIELD;
    do { field[--i] = (char)('0' + u % 10); u /= 10; } while (u && i > 0);
    if (neg && i > 0) field[--i] = '-';
}

void prepare_crash_text(const Status &s) {
    Status c = s;
    c.state = "crashed";
    c.exit_code = -1;
    std::string j = status_json(c);
    j.resize(j.size() - 2);   // drop "}\n"
    j += ", \"crash\": {\"signal\": ";
    size_t signal_at = j.size();
    j += "   0, \"cpu\": ";
    size_t cpu_at = j.size();
    j += "  -1}}\n";
    if (j.size() > CRASH_MAX) return;
    int next = s_crash_ready.load() == 0 ? 1 : 0;
    CrashText &t = s_crash[next];
    memcpy(t.text, j.data(), j.size());
    t.len = j.size();
    t.signal_at = signal_at;
    t.cpu_at = cpu_at;
    s_crash_ready.store(next);
}

}   // namespace

bool StatusFile::open(const std::string &path) {
    if (path.size() + 16 > sizeof s_path) return false;
    path_ = path;
    tmp_ = path + ".tmp";
    // can the folder take the file?
    int fd = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) { path_.clear(); return false; }
    close(fd);
    unlink(tmp_.c_str());
    snprintf(s_path, sizeof s_path, "%s", path_.c_str());
    snprintf(s_crash_tmp, sizeof s_crash_tmp, "%s.crash.tmp", path_.c_str());
    return true;
}

bool StatusFile::write(const Status &s, bool last) {
    if (path_.empty()) return true;
    if (last) s_crash_ready.store(-1);   // a crash after the end must not turn "done" into "crashed"
    else prepare_crash_text(s);
    std::string j = status_json(s);
    int fd = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    bool ok = write_all(fd, j.data(), j.size());
    if (last && fsync(fd) != 0) ok = false;
    close(fd);
    // After a crash handler in another thread wrote the file, the process lives some milliseconds more (the
    // handler's log line is synced): a snapshot renamed now would put "running" over it.
    if (s_crashed.load()) {
        unlink(tmp_.c_str());
        return true;
    }
    if (!ok || rename(tmp_.c_str(), path_.c_str()) != 0) {
        int e = errno;
        unlink(tmp_.c_str());
        errno = e;
        return false;
    }
    if (last) {
        size_t slash = path_.rfind('/');
        std::string dir = slash == std::string::npos ? "." : slash == 0 ? "/" : path_.substr(0, slash);
        int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) { fsync(dfd); close(dfd); }
    }
    return true;
}

void StatusFile::arm(const Status &s) {
    if (!path_.empty()) prepare_crash_text(s);
}

void StatusFile::write_crashed(int signal_number, int cpu) {
    int idx = s_crash_ready.load();
    if (idx < 0) return;
    s_crashed.store(true);   // first: from here on write() leaves the file alone
    CrashText &t = s_crash[idx];
    put_number(t.text + t.signal_at, signal_number);
    put_number(t.text + t.cpu_at, cpu);
    int fd = ::open(s_crash_tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    bool ok = write_all(fd, t.text, t.len);
    fsync(fd);
    close(fd);
    if (!ok || rename(s_crash_tmp, s_path) != 0) unlink(s_crash_tmp);
}
