// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The log file. Every line is written with fdatasync, so after a freeze the file ends at what was running.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Opens (appends to) the log and starts the elapsed-time clock of its lines. False with errno set on failure.
bool log_open(const std::string &path);

// In /var/log/gratwanderung/ as root, else $XDG_STATE_HOME/gratwanderung/ (~/.local/state/gratwanderung/); creates the
// folder. "" on failure.
std::string default_log_path(const char *test);

// "HH:MM:SS.mmm +HH:MM:SS text" to the log, and to stdout when echo is set. The echo never waits: a line that stdout
// does not take at once (a full pipe, Ctrl-S) is left out, and the next one that gets through says how many were.
void logline(bool echo, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
// Lines that could not be written to the log file (full disk, removed file system); the first one is also said on stderr.
unsigned long log_write_failures();

// While the full-screen display is up, echoed lines are kept: the last ones as its event list, and the error lines
// (with "!!!") to print when the screen closes.
void log_hold_echo(bool hold);
std::vector<std::string> log_events(size_t max);        // newest last
std::vector<std::string> log_take_error_lines(size_t *more);   // at most 50; *more = how many were not kept

// For the storm's processes: they inherit the descriptor (O_APPEND: lines of several processes do not overwrite
// each other).
int log_fd();
double log_t0();
void log_attach(int fd, double t0);

// On SIGSEGV, SIGBUS, SIGILL, SIGFPE and SIGABRT, a common result of instability: the handler runs the hooks (only
// async-signal-safe calls), writes one line "!!! <who> CRASHED pid=... signal=... cpu=... in=... age=... for=...
// addr=... ip=..." (docs/METHOD.md) and lets the signal kill the process. `addr2line -e gratwanderung 0x...` names
// the source line of ip=+0x... in a build with debug information; ip=0x... without the plus sign is outside the
// program's own code (a library, or the jump itself went wrong).
typedef void (*CrashHook)(int signal_number, int cpu);
struct CrashInfo {
    const char *where = nullptr;
    long age_ms = -1;               // -1: not counted
    long stage_ms = -1;             // since crash_stage(); -1: none
    bool has_addr = false, ip_in_program = false;
    unsigned long addr = 0, ip = 0; // the address in the program's file when ip_in_program, else in memory; 0: unknown
};
const CrashInfo &crash_info();      // for the hooks
// A word without spaces that lives as long as the program (a string literal). One store; cheap enough for every unit.
extern __thread const char *g_crash_note;
inline void crash_note(const char *where) { g_crash_note = where; }
// The same with for=Nms in the crash line. It reads the clock: for long stages, not for every unit of work.
void crash_stage(const char *where);
long crash_stage_ms();              // of the calling thread; -1 without one
void crash_age_start();             // age= counts from now
void install_crash_handler(const char *who);   // who: "ENGINE" or "STORM PROCESS"
// So that a stack overflow can still be reported. For every long-lived thread, not in storm processes: it costs a mapping.
void crash_stack_for_this_thread();
void add_crash_hook(CrashHook hook);           // at most 4
