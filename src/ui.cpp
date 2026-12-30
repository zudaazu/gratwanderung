// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "ui.hpp"

#include "common.hpp"
#include "log.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

// ---------------------------------------------------------------- text helpers
// Everything the display prints is one cell wide per code point.

namespace {

size_t cells(const std::string &s) {
    size_t n = 0;
    for (unsigned char c : s) n += (c & 0xc0) != 0x80;
    return n;
}

std::string clip(const std::string &s, size_t w) {
    size_t n = 0, i = 0;
    for (; i < s.size(); i++) {
        if (((unsigned char)s[i] & 0xc0) != 0x80 && n++ == w) break;
    }
    return s.substr(0, i);
}

std::string fit(const std::string &s, size_t w) {   // exactly w cells
    std::string r = clip(s, w);
    r.append(w - cells(r), ' ');
    return r;
}

std::string repeat(const char *glyph, size_t n) {
    std::string r;
    for (size_t i = 0; i < n; i++) r += glyph;
    return r;
}

std::string fmt(const char *f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char *f, ...) {
    char b[256];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}

std::string hms(double seconds) {
    long s = (long)std::max(0.0, seconds);
    return fmt("%02ld:%02ld:%02ld", s / 3600, s / 60 % 60, s % 60);
}

std::string grouped(uint64_t v) {   // 77880 -> "77 880"
    std::string d = std::to_string(v), r;
    for (size_t i = 0; i < d.size(); i++) {
        if (i && (d.size() - i) % 3 == 0) r += ' ';
        r += d[i];
    }
    return r;
}

// "07:44:26.120 +00:00:00 text" -> "07:44:26 text"
std::string event_text(const std::string &line) {
    if (line.size() > 23 && line[8] == '.' && line[13] == '+') return line.substr(0, 8) + line.substr(22);
    return line;
}

struct Glyphs {
    const char *h, *v, *tl, *tr, *bl, *br, *ml, *mr, *full, *empty;
    const char *part[2];    // a cell of the progress bar, one third and two thirds full
    const char *level[8];   // load 0 .. 1
    const char *degree;
};
const Glyphs UTF8 = {"─", "│", "┌", "┐", "└", "┘", "├", "┤", "█", "░", {"▒", "▓"},
                     {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"}, "°C"};
const Glyphs ASCII = {"-", "|", "+", "+", "+", "+", "+", "+", "#", ".", {"-", "="},
                      {"_", ".", ":", "-", "=", "+", "*", "#"}, "C"};

struct Row {
    std::string text;     // or the name of a section when rule is set
    bool rule = false;
    bool red = false;
};

// The cell at the front in shades, so the bar moves by a third of a cell (1.7 %). White and grey only: a partly
// filled block would show the terminal's background colour. tune/gratwanderung_tune/watch.py draws the same bar.
std::string progress(const Status &st, const Glyphs &g) {
    if (st.duration_s <= 0) return "runs until stopped";
    double share = std::min(1.0, st.elapsed_s / st.duration_s);
    const size_t n = (size_t)(share * 20 * 3 + 0.5), full = n / 3, part = n % 3;
    return repeat(g.full, full) + (part ? g.part[part - 1] : "") + repeat(g.empty, 20 - full - (part ? 1 : 0))
           + fmt(" %.0f %%", share * 100);
}

std::string sensors_line(const Status &st, const Glyphs &g) {
    const SensorValues &s = st.sensors;
    std::string r;
    auto add = [&](const std::string &t) { r += (r.empty() ? "" : "  ") + t; };
    auto temps = [](const std::vector<double> &v) {
        std::string t;
        for (double x : v) t += (t.empty() ? "" : "/") + (std::isnan(x) ? std::string("?") : fmt("%.0f", x));
        return t;
    };
    if (!std::isnan(s.tctl)) add(fmt("Tctl %.0f", s.tctl));
    if (!s.tccd.empty()) add("Tccd " + temps(s.tccd));
    if (!s.dimm.empty()) add("DIMM " + temps(s.dimm));
    if (!r.empty()) r += std::string(" ") + g.degree;
    if (!std::isnan(s.power_w)) add(fmt("%.0f W", s.power_w));
    else if (s.power_root_only) add("W: as root");
    if (!std::isnan(s.vsoc_mv)) add(fmt("VSOC %.3f V", s.vsoc_mv / 1000));
    if (!std::isnan(s.igpu)) add(fmt("iGPU %.0f", s.igpu));
    if (!std::isnan(s.nvme)) add(fmt("NVMe %.0f", s.nvme));
    return r.empty() ? "no sensors found" : r;
}

void cpu_rows(const Status &st, const Glyphs &g, std::vector<Row> &rows) {
    rows.push_back({progress(st, g) + fmt("     seed 0x%llx", (unsigned long long)st.seed)});
    rows.push_back({"phase  " + st.phase});
    rows.push_back({"mix    " + st.mix});

    // one table per CCD, at most 8 cores wide
    rows.push_back({"cores", true});
    std::vector<int> ccds = st.core_ccd;
    std::sort(ccds.begin(), ccds.end());
    ccds.erase(std::unique(ccds.begin(), ccds.end()), ccds.end());
    for (int ccd : ccds) {
        std::vector<size_t> in;
        for (size_t c = 0; c < st.cores.size(); c++)
            if (st.core_ccd[c] == ccd) in.push_back(c);
        for (size_t from = 0; from < in.size(); from += 8) {
            std::string core = "core  ", load = "load  ", ghz = "GHz   ", errs = "errors";
            uint64_t errors_here = 0;
            for (size_t k = from; k < std::min(in.size(), from + 8); k++) {
                const std::vector<int> &threads = st.cores[in[k]];
                // the number in the machine; where that is not known, its place here
                const bool known = in[k] < st.core_number.size() && st.core_number[in[k]] >= 0;
                core += fmt("%5d", known ? st.core_number[in[k]] : (int)in[k]);
                std::string bars;
                double f = NAN;
                uint64_t e = 0;
                for (int pos : threads) {
                    double l = (size_t)pos < st.load.size() ? st.load[(size_t)pos] : 0;
                    bars += g.level[(int)(std::min(1.0, std::max(0.0, l)) * 7 + 0.5)];
                    if ((size_t)pos < st.ghz.size() && !std::isnan(st.ghz[(size_t)pos]))
                        f = std::isnan(f) ? st.ghz[(size_t)pos] : std::max(f, st.ghz[(size_t)pos]);
                    auto it = st.errors_by_cpu.find(st.cpus[(size_t)pos]);
                    if (it != st.errors_by_cpu.end()) e += it->second;
                }
                load += std::string(5 - std::min<size_t>(5, threads.size()), ' ') + bars;
                ghz += std::isnan(f) ? std::string("    ?") : fmt("%5.1f", f);
                errs += fmt("%5llu", (unsigned long long)e);
                errors_here += e;
            }
            rows.push_back({core});
            rows.push_back({load});
            rows.push_back({ghz});
            rows.push_back({errs, false, errors_here > 0});
        }
    }
    rows.push_back({"sensors", true});
    rows.push_back({sensors_line(st, g)});
    rows.push_back({"totals", true});
    rows.push_back({"units/s " + grouped(st.units_per_s) + "  processes " + grouped(st.processes)
                    + fmt(" (%.0f/s)", st.processes_per_s) + "  errors " + grouped(st.errors), false, st.errors > 0});
}

void ram_rows(const Status &st, const Glyphs &g, std::vector<Row> &rows) {
    const RamStatus &r = st.ram;
    rows.push_back({progress(st, g) + fmt("     seed 0x%llx", (unsigned long long)st.seed)});
    rows.push_back({fmt("memory %.1f GiB  locked %s", r.tested_gib, r.locked ? "yes" : "NO")
                    + (r.huge_pages_pct >= 0 ? fmt("  huge pages %d %%", r.huge_pages_pct) : std::string())});
    if (st.phase.rfind("preparing", 0) == 0) rows.push_back({st.phase});
    else rows.push_back({fmt("speed  %.1f GB/s   cycle %llu   writing %s", r.gb_per_s, (unsigned long long)r.cycles, r.writing.c_str())});
    rows.push_back({"operations", true});
    std::string ops;
    for (auto &o : r.op_share) ops += (ops.empty() ? "" : "  ") + o.first + fmt(" %.0f", o.second);
    rows.push_back({ops + " % of the time"});
    rows.push_back({"DIMM" + (r.dimm_limit_c > 0 ? fmt(" (the test stops at %g %s)", r.dimm_limit_c, g.degree) : std::string()),
                    true});
    std::string dimm;
    for (size_t i = 0; i < st.sensors.dimm.size(); i++) {
        std::string name = i < st.dimm_names.size() && !st.dimm_names[i].empty() ? st.dimm_names[i] : fmt("%zu", i);
        double mx = i < st.sensors_max.dimm.size() ? st.sensors_max.dimm[i] : NAN;
        dimm += (dimm.empty() ? "" : "   ") + name + fmt(" %.1f %s", st.sensors.dimm[i], g.degree)
                + (std::isnan(mx) ? std::string() : fmt(" (max %.1f)", mx));
    }
    rows.push_back({dimm.empty() ? "no DIMM temperature sensor (driver spd5118)" : dimm});
    rows.push_back({"errors", true});
    bool bad = st.errors > 0;
    rows.push_back({"total " + grouped(st.errors) + "  transient " + grouped(r.transient) + "  persistent "
                    + grouped(r.persistent) + "  changing " + grouped(r.changing), false, bad});
    if (bad) {
        std::string by = "by test ", dq = "DQ lanes";
        for (auto &t : r.by_test) by += " " + t.first + fmt(" %llu", (unsigned long long)t.second) + " ";
        for (auto &l : r.by_dq) dq += fmt(" %d:%llu", l.first, (unsigned long long)l.second);
        rows.push_back({by, false, true});
        rows.push_back({dq, false, true});
    }
}

const char RED[] = "\x1b[1;31m", NORMAL[] = "\x1b[0m";

std::string compact(const Status &st, const std::vector<std::string> &events, size_t cols, size_t rows, const UiStyle &style) {
    std::vector<Row> out;
    std::string head = "Gratwanderung " + st.test + "  " + hms(st.elapsed_s);
    if (st.duration_s > 0) head += " / " + hms(st.duration_s) + fmt("  %.0f %%", std::min(100.0, 100 * st.elapsed_s / st.duration_s));
    out.push_back({head});
    out.push_back({st.phase});
    out.push_back({"errors " + grouped(st.errors)
                   + (st.has_ram ? fmt("   %.1f GB/s", st.ram.gb_per_s) : "   units/s " + grouped(st.units_per_s)),
                   false, st.errors > 0});
    if (!events.empty()) out.push_back({event_text(events.back()), false, events.back().find("!!!") != std::string::npos});
    out.push_back({"q = stop"});
    while (out.size() > rows && out.size() > 1) out.erase(out.end() - 2);   // keep the head
    std::string r;
    for (size_t i = 0; i < out.size() && i < rows; i++) {
        std::string t = clip(out[i].text, cols);
        r += (i ? "\n" : "") + (out[i].red && style.color ? RED + t + NORMAL : t);
    }
    return r;
}

}   // namespace

std::string ui_render(const Status &st, const std::vector<std::string> &events, int cols_in, int rows_in, const UiStyle &style) {
    const size_t cols = (size_t)std::max(1, cols_in), rows = (size_t)std::max(1, rows_in);
    if (cols < 60 || rows < 16) return compact(st, events, cols, rows, style);
    const Glyphs &g = style.utf8 ? UTF8 : ASCII;
    const size_t width = std::min<size_t>(cols, 100), inner = width - 4;

    std::vector<Row> content;
    if (st.has_ram) ram_rows(st, g, content);
    else cpu_rows(st, g, content);

    // the events get the lines that are left, at least 1 and at most 12
    size_t fixed = content.size() + 2;   // top and bottom line
    if (fixed + 2 <= rows) {
        size_t room = std::min<size_t>(rows - fixed - 1, 12), n = std::min(room, std::max<size_t>(events.size(), 1));
        content.push_back({"events", true});
        if (events.empty()) content.push_back({"none"});
        for (size_t i = events.size() - std::min(events.size(), n); i < events.size(); i++)
            content.push_back({event_text(events[i]), false, events[i].find("!!!") != std::string::npos});
    }
    if (content.size() + 2 > rows) content.resize(rows - 2);

    std::string clock = hms(st.elapsed_s) + (st.duration_s > 0 ? " / " + hms(st.duration_s) : ""), title = "Gratwanderung " + st.test;
    auto line_with = [&](const char *left, const std::string &label, const std::string &right_text, const char *right) {
        // exactly `width` cells
        std::string l = std::string(left) + " " + label + " ", r = right_text.empty() ? "" : " " + right_text + " ";
        size_t used = cells(l) + cells(r) + 1;
        if (used > width) return clip(l, width - 1) + right;
        return l + repeat(g.h, width - used) + r + right;
    };
    std::string out = line_with(g.tl, title, clock, g.tr);
    for (const Row &row : content) {
        out += "\n";
        if (row.rule) {
            out += line_with(g.ml, row.text, "", g.mr);
        } else {
            std::string body = fit(row.text, inner);
            out += std::string(g.v) + " " + (row.red && style.color ? RED + body + NORMAL : body) + " " + g.v;
        }
    }
    out += "\n" + line_with(g.bl, "q = stop", "", g.br);
    return out;
}

// ---------------------------------------------------------------- the terminal

namespace {

const char ENTER[] = "\x1b[?1049h\x1b[?25l\x1b[2J";   // alternate screen, cursor off, clear
const char LEAVE[] = "\x1b[?25h\x1b[?1049l";          // cursor on, normal screen

termios s_saved, s_raw;
bool s_have_saved = false, s_hooks_set = false;
std::atomic<bool> s_screen{false};
std::atomic<bool> s_suspended{false};   // Ctrl-Z left the alternate screen; SIGCONT enters it again
int s_wake[2] = {-1, -1};
std::thread s_keys;

// Only async-signal-safe calls: the crash handler runs this too.
void restore_terminal() {
    if (!s_screen.exchange(false)) return;
    if (write(STDOUT_FILENO, LEAVE, sizeof LEAVE - 1) < 0) {}
    if (s_have_saved) tcsetattr(STDIN_FILENO, TCSANOW, &s_saved);
}

void restore_on_crash(int, int) { restore_terminal(); }

// Ctrl-Z: give the shell a normal terminal, then stop as the default action would.
void on_suspend(int) {
    int saved = errno;
    s_suspended.store(s_screen.load());
    restore_terminal();
    signal(SIGTSTP, SIG_DFL);
    raise(SIGTSTP);   // blocked while this handler runs: it stops the process as soon as the handler returns
    errno = saved;
}

// After `fg`. Not while in the background, where a change of the terminal would stop the process again.
void on_continue(int) {
    int saved = errno;
    signal(SIGTSTP, on_suspend);
    if (s_suspended.load() && tcgetpgrp(STDIN_FILENO) == getpgrp()) {
        s_suspended.store(false);
        if (s_have_saved) tcsetattr(STDIN_FILENO, TCSANOW, &s_raw);
        if (write(STDOUT_FILENO, ENTER, sizeof ENTER - 1) < 0) {}
        s_screen.store(true);
    }
    errno = saved;
}

void key_loop() {
    pollfd p[2] = {{STDIN_FILENO, POLLIN, 0}, {s_wake[0], POLLIN, 0}};
    for (;;) {
        if (poll(p, 2, -1) < 0) {
            if (errno == EINTR) continue;
            return;
        }
        if (p[1].revents) return;
        if (p[0].revents & POLLIN) {
            char c;
            if (read(STDIN_FILENO, &c, 1) != 1) return;
            if (c == 'q' || c == 'Q') request_user_stop();
        } else if (p[0].revents) {
            return;   // the terminal is gone
        }
    }
}

bool env_has(const char *name, const char *needle1, const char *needle2) {
    const char *v = getenv(name);
    return v && (strcasestr(v, needle1) || strcasestr(v, needle2));
}

}   // namespace

void setup_error(Ui *ui, const char *fmt, ...) {
    char msg[600];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    logline(false, "cannot start: %s", msg);
    if (ui) ui->stop();
    fprintf(stderr, "gratwanderung: %s\n", msg);
}

Ui::~Ui() { stop(); }

void Ui::start(bool plain) {
    const char *term = getenv("TERM");
    if (plain || active_ || !isatty(STDOUT_FILENO) || !term || !strcmp(term, "dumb")) return;
    const char *lc = getenv("LC_ALL");
    const char *which = lc && *lc ? "LC_ALL" : (getenv("LC_CTYPE") && *getenv("LC_CTYPE")) ? "LC_CTYPE" : "LANG";
    style_.utf8 = env_has(which, "UTF-8", "UTF8");
    const char *no_color = getenv("NO_COLOR");
    style_.color = !(no_color && *no_color);

    if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &s_saved) == 0) {
        s_have_saved = true;
        s_raw = s_saved;
        s_raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO);   // keys arrive at once and are not shown; Ctrl-C still signals
        s_raw.c_iflag &= ~(tcflag_t)IXON;              // Ctrl-S must not stop the output
        s_raw.c_cc[VMIN] = 1;
        s_raw.c_cc[VTIME] = 0;
        tcsetattr(STDIN_FILENO, TCSANOW, &s_raw);
        if (pipe2(s_wake, O_CLOEXEC) == 0) s_keys = std::thread(key_loop);
    }
    if (!s_hooks_set) {
        s_hooks_set = true;
        add_crash_hook(restore_on_crash);
        atexit(restore_terminal);
    }
    s_screen.store(true);
    if (write(STDOUT_FILENO, ENTER, sizeof ENTER - 1) < 0) {}
    struct sigaction sa {};
    sa.sa_handler = on_suspend;
    sigaction(SIGTSTP, &sa, nullptr);
    sa.sa_handler = on_continue;
    sigaction(SIGCONT, &sa, nullptr);
    log_hold_echo(true);
    active_ = true;
}

void Ui::draw(const Status &st) {
    if (!active_) return;
    winsize ws {};
    int cols = 80, rows = 24;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    }
    std::string frame = ui_render(st, log_events(12), cols, rows, style_), out = "\x1b[H";
    for (char c : frame) {
        if (c == '\n') out += "\x1b[K\r\n";   // clear what an older, longer line left behind
        else out += c;
    }
    out += "\x1b[K\x1b[J";
    // Only as much as the terminal takes within 200 ms: a stuck one must not hold up the monitor thread, which
    // also writes the status file. The next frame starts at the top left again.
    const char *p = out.data();
    size_t n = out.size();
    while (n > 0) {
        pollfd pf = {STDOUT_FILENO, POLLOUT, 0};
        if (poll(&pf, 1, 200) != 1 || !(pf.revents & POLLOUT)) break;
        ssize_t w = write(STDOUT_FILENO, p, n);
        if (w <= 0) break;
        p += w;
        n -= (size_t)w;
    }
}

void Ui::stop() {
    if (!active_) return;
    active_ = false;
    signal(SIGTSTP, SIG_DFL);
    signal(SIGCONT, SIG_DFL);
    s_suspended.store(false);
    if (s_keys.joinable()) {
        if (write(s_wake[1], "x", 1) < 0) {}
        s_keys.join();
        close(s_wake[0]);
        close(s_wake[1]);
        s_wake[0] = s_wake[1] = -1;
    }
    restore_terminal();
    log_hold_echo(false);
    size_t more = 0;
    for (const std::string &line : log_take_error_lines(&more)) puts(line.c_str());
    if (more) printf("... and %zu more error lines in the log\n", more);
    fflush(stdout);
}
