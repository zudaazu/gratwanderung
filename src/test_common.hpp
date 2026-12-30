// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// What the CPU test and the RAM test do alike.
#pragma once

#include "common.hpp"
#include "status.hpp"

#include <functional>
#include <string>
#include <vector>

class MemReport;
class Sensors;
class Ui;

struct TestOptions {
    double duration = 0;        // seconds, 0 = until stopped
    std::vector<int> cpus;      // one worker thread per CPU; the process is already restricted to them
    uint64_t seed = 0;
    bool stop_on_error = false;
    bool selftest = false;      // faults made on purpose instead of the test
    int print_every = 5;        // seconds between heartbeat lines on stdout
    std::string log_path, version;
    StatusFile *status = nullptr;   // may be null
    Ui *ui = nullptr;               // may be null
};

void fill_common_status(Status &st, const TestOptions &o, const char *test, double t_start, double duration,
                        const Status &topology, const Sensors &sensors, const SensorValues &now, const SensorValues &max);

// The part of the log header that both tests share: an untested CPU, the kernel's command line, the first reading of the
// sensors (returned), a note when the run is too short to prove anything.
SensorValues log_machine(const TestOptions &o, double duration, const Sensors &sensors, MemReport &report);
// After the DONE line: the lowest SoC voltage of the run (nothing without that sensor), and lines the log did not take.
void log_run_notes(const SensorValues &extremes);

// The first memory error of the CPU test in its status. The memory report does not know what the test was doing:
// the phase is the one at the first snapshot that shows the error, at most a second after it.
class FirstMemoryError {
public:
    // Into `st`, unless `st` holds an earlier error. phase_now: the phase of this snapshot.
    void put(Status &st, MemReport &report, double t_start, const std::string &phase_now);

private:
    bool seen_ = false;
    std::string phase_;
};

// Before the first snapshot: from here on a crash leaves a status file (StatusFile::arm).
void arm_crash_status(const TestOptions &o, const char *test, double t_start, const Status &topology,
                      const Sensors &sensors);

// Once a second: the snapshot to the status file and the display (fill is called only when one of them wants it).
void publish_second(const TestOptions &o, const std::function<void(Status &)> &fill);
void stop_on_error_check(const TestOptions &o, uint64_t errors);

// By a signal before the planned end (a selftest has none: any stop by a signal counts).
bool stopped_early(const TestOptions &o, double duration, double t_end);
// 0 no errors, 1 errors, 3 stopped early; a selftest passes when it found every fault it made.
int final_exit_code(const TestOptions &o, bool early, const TestResult &res);
// The last status with state "done"; a failure to write it is logged.
void write_final_status(const TestOptions &o, Status &st, int exit_code);
