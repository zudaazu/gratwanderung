// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Temperatures, the SoC voltage, CPU frequencies and the CPU's power from sysfs (hwmon, cpufreq and powercap).
#pragma once

#include "common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

// One reading. NAN (or an empty list) = this machine does not have that sensor.
struct SensorValues {
    double tctl = NAN;              // °C
    std::vector<double> tccd;       // °C per CCD
    std::vector<double> dimm;       // °C per DIMM sensor, ordered by I2C address
    double vsoc_mv = NAN;           // as the iGPU reports it (amdgpu "vddnb")
    double vsoc_min_mv = NAN;       // the lowest that keep_max() was given
    double igpu = NAN, nvme = NAN;  // °C
    double power_w = NAN;           // of the CPU package, the mean since the last reading; NAN at the first one
    bool power_root_only = false;   // this user may not read the energy counter
    double fmax_ghz = NAN, favg_ghz = NAN;   // over the watched CPUs
    std::vector<double> cpu_ghz;    // per watched CPU
    std::vector<double> cpu_load;   // per watched CPU: busy share of the time since the last reading, 0..1

    void keep_max(const SensorValues &now);   // frequencies: fmax only; of the SoC voltage the minimum
    std::string text() const;       // "Tctl=71.2 Tccd=68.1 DIMM=39.5/37.2 ..."; missing sensors are left out
    std::string dimm_text() const;  // "39.5/37.2C", "" without DIMM sensors
};

class Sensors {
public:
    // `cpus`: the CPUs whose frequency and load are read. `root`: as for cores_of().
    void find(const std::vector<int> &cpus, const std::string &root = "");
    SensorValues read() const;      // call it from one thread at a time (load and power are measured between calls)

    const std::vector<std::string> &dimm_names() const { return dimm_names_; }   // "A2", or "0x51" off the usual addresses
    std::string found() const;      // for `info` and the log header

private:
    double read_power() const;
    std::vector<double> read_load() const;

    // The energy counter of a CPU package (RAPL through powercap), in microjoules. It wraps at range_uj.
    struct EnergyCounter { std::string file; long range_uj; mutable long last_uj; };
    std::vector<EnergyCounter> energy_;
    bool power_root_only_ = false;
    mutable double energy_at_ = 0, power_w_ = NAN;   // when last_uj was read, and the last result
    std::string tctl_, vsoc_, igpu_, nvme_;
    std::vector<std::string> tccd_, dimm_, dimm_names_, freq_;
    std::vector<int> cpus_;
    mutable std::vector<CpuTime> last_times_;        // of cpus_, at the last reading
};
