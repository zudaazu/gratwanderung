// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The status snapshot: what a test looks like right now. The tests fill one once a second; the display draws it
// and the status file (--status FILE, JSON) carries it to gratwanderung-tune.
#pragma once

#include "sensors.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

static constexpr int STATUS_SCHEMA = 1;

struct ErrorEvent {
    double at_s = 0;
    std::string kind;    // compute | memory | child_crash | child_error | child_hung | worker_stalled
    int cpu = -1;        // logical CPU, -1 = unknown
    std::string phase, text;
};

struct RamStatus {
    double tested_gib = 0;
    bool locked = false;
    int huge_pages_pct = -1;      // -1 = unknown
    double dimm_limit_c = 0;      // 0 = no limit, or no DIMM sensor
    uint64_t cycles = 0;
    double gb_per_s = 0;
    std::string writing;          // the pattern of the current cycle
    uint64_t transient = 0, persistent = 0, changing = 0;
    std::vector<std::pair<std::string, double>> op_share;      // % of the time
    std::vector<std::pair<std::string, uint64_t>> by_test;     // checks with errors
    std::vector<std::pair<int, uint64_t>> by_dq;               // DQ lanes with errors
};

struct Status {
    std::string version, test;    // test: cpu | ram | gpu
    std::string state = "running";   // running | done | crashed
    int exit_code = -1;           // -1 while running
    double elapsed_s = 0, duration_s = 0;   // duration 0 = until stopped
    uint64_t seed = 0;
    std::vector<int> cpus;
    std::string phase, mix;

    uint64_t errors = 0, compute_errors = 0, memory_errors = 0, child_crashes = 0, child_errors = 0;
    uint64_t child_hangs = 0, worker_stalls = 0;
    std::map<int, uint64_t> errors_by_cpu;
    uint64_t errors_without_cpu = 0;
    bool has_first_error = false;
    ErrorEvent first_error;

    SensorValues sensors, sensors_max;
    std::vector<std::string> dimm_names;     // slots of sensors.dimm, "" when unknown

    // for the display
    std::string log_path;
    std::vector<std::vector<int>> cores;   // per physical core: its threads as positions in cpus
    std::vector<int> core_ccd;             // per core: its CCD (L3 cache)
    std::vector<int> core_number;          // per core: core_numbers(), -1 = not known
    std::vector<double> load;     // per entry of cpus: busy share of the last second, 0..1
    std::vector<double> ghz;      // per entry of cpus

    // cpu test
    uint64_t units_per_s = 0, processes = 0, spawn_failures = 0;   // spawn_failures: storm processes that did not start
    double processes_per_s = 0;

    // ram test
    bool has_ram = false;
    RamStatus ram;
};

// Fills cores, core_ccd and core_number from cpus (`root` as for cores_of()).
void status_set_topology(Status &s, const std::string &root = "");

std::string json_escape(const std::string &s);
std::string status_json(const Status &s);   // one line of JSON and a line end

// A temporary file, then a rename, so a reader never sees half a file.
class StatusFile {
public:
    bool open(const std::string &path);        // false when the file cannot be written
    bool active() const { return !path_.empty(); }
    bool write(const Status &s, bool last);    // last: with fsync of the file and its folder
    // So that a test that crashes before its first snapshot leaves a status file as well. Writes nothing itself.
    void arm(const Status &s);

    // For a signal handler (only async-signal-safe calls): the last snapshot with state "crashed".
    static void write_crashed(int signal_number, int cpu);

private:
    std::string path_, tmp_;
};
