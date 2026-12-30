// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "test_common.hpp"

#include "log.hpp"
#include "memtest.hpp"
#include "sensors.hpp"
#include "ui.hpp"

#include <cerrno>
#include <cmath>
#include <cstring>

SensorValues log_machine(const TestOptions &o, double duration, const Sensors &sensors, MemReport &report) {
    if (!untested_cpu_note().empty()) logline(true, "%s", untested_cpu_note().c_str());
    logline(true, "kernel cmdline: %s", redact_cmdline(read_str("/proc/cmdline")).c_str());
    const SensorValues first = sensors.read();
    report.set_dimm_text(first.dimm_text());
    logline(true, "sensors: %s", first.text().c_str());
    if (duration > 0 && duration < 60 && !o.selftest)
        logline(true, "note: a run of less than a minute shows that the test starts; it proves nothing about stability");
    return first;
}

void log_run_notes(const SensorValues &extremes) {
    if (!std::isnan(extremes.vsoc_min_mv))
        logline(true, "SoC voltage: %.3f V at the lowest (read once a second)", extremes.vsoc_min_mv / 1000);
    if (unsigned long f = log_write_failures())
        logline(true, "note: log write failed: %lu lines could not be written to the log file", f);
}

void fill_common_status(Status &st, const TestOptions &o, const char *test, double t_start, double duration,
                        const Status &topology, const Sensors &sensors, const SensorValues &now, const SensorValues &max) {
    st.version = o.version;
    st.test = test;
    st.elapsed_s = now_s() - t_start;
    st.duration_s = duration;
    st.seed = o.seed;
    st.cpus = o.cpus;
    st.sensors = now;
    st.sensors_max = max;
    st.dimm_names = sensors.dimm_names();
    st.log_path = o.log_path;
    st.cores = topology.cores;
    st.core_ccd = topology.core_ccd;
    st.core_number = topology.core_number;
    st.load = now.cpu_load;
    st.ghz = now.cpu_ghz;
}

void FirstMemoryError::put(Status &st, MemReport &report, double t_start, const std::string &phase_now) {
    std::vector<MemError> first = report.first_errors();
    if (first.empty()) return;
    if (!seen_) {
        seen_ = true;
        phase_ = phase_now;
    }
    if (st.has_first_error && first[0].at - t_start >= st.first_error.at_s) return;
    st.has_first_error = true;
    st.first_error.at_s = first[0].at - t_start;
    st.first_error.kind = "memory";
    st.first_error.cpu = first[0].cpu;
    st.first_error.phase = phase_;
    st.first_error.text = report.first_text();
}

void arm_crash_status(const TestOptions &o, const char *test, double t_start, const Status &topology,
                      const Sensors &sensors) {
    if (!o.status) return;
    Status st;   // no sensor was read yet: the first reading belongs to the first snapshot
    fill_common_status(st, o, test, t_start, o.duration, topology, sensors, SensorValues(), SensorValues());
    o.status->arm(st);
}

void publish_second(const TestOptions &o, const std::function<void(Status &)> &fill) {
    const bool dashboard = o.ui && o.ui->dashboard();
    if (!o.status && !dashboard) return;
    Status st;
    fill(st);
    if (o.status) o.status->write(st, false);
    if (dashboard) o.ui->draw(st);
}

void stop_on_error_check(const TestOptions &o, uint64_t errors) {
    if (o.stop_on_error && !o.selftest && errors && !stopping()) {
        logline(true, "stopping: error seen and --stop-on-error is set");
        request_stop();
    }
}

bool stopped_early(const TestOptions &o, double duration, double t_end) {
    return stopped_by_signal() && (o.selftest || (duration > 0 && now_s() < t_end - 1));
}

int final_exit_code(const TestOptions &o, bool early, const TestResult &res) {
    if (o.selftest) return early ? EXIT_STOPPED : res.faults_found == res.faults_made ? EXIT_OK : EXIT_ERRORS;
    return res.errors ? EXIT_ERRORS : early ? EXIT_STOPPED : EXIT_OK;   // stopped early: not a pass
}

void write_final_status(const TestOptions &o, Status &st, int exit_code) {
    if (!o.status || o.selftest) return;
    st.state = "done";
    st.exit_code = exit_code;
    if (!o.status->write(st, true))
        logline(true, "note: the final status file could not be written (%s): a reader sees the last snapshot",
                strerror(errno));
}
