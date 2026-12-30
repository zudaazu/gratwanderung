// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The RAM test (`gratwanderung ram`).
#pragma once

#include "common.hpp"
#include "memtest.hpp"
#include "test_common.hpp"

#include <vector>

class Sensors;

// 85 °C is where the normal operating range of DDR5 ends (JEDEC, at the case of the memory chips). The sensor sits
// in the middle of the module, not on a chip, so the chips can be hotter than it reads (docs/METHOD.md).
constexpr double DIMM_LIMIT_DEFAULT_C = 85;
constexpr double DIMM_LIMIT_MAX_C = 125;   // the end of the sensor's range: a higher limit could never stop the test

struct RamOptions : TestOptions {
    double mem_gib = -1;         // -1 = available memory minus a reserve
    double dimm_limit_c = DIMM_LIMIT_DEFAULT_C;   // 0 = never stop
    // hidden option --inject CHECK:CYCLE: a check and the first cycle in which its fault may happen, in order of the cycles
    std::vector<std::pair<int, uint64_t>> inject;
    int writes = WRITE_DIRECT;   // hidden option --ram-writes: a MemWrites value
};

// Trips when a DIMM was at or above the limit in HOLD readings in a row, one per second: one wrong value from the SMBus
// does not end a test of hours, and a DIMM does not gain a degree in 3 s. A failed reading (NAN) counts neither way.
class DimmGuard {
public:
    static constexpr int HOLD = 3;
    explicit DimmGuard(double limit_c) : limit_c_(limit_c) {}
    double limit_c() const { return limit_c_; }    // 0 = off
    int look(const std::vector<double> &dimm_c);   // the index of the hottest DIMM that tripped it, -1 = none

private:
    double limit_c_;
    std::vector<int> over_;      // per DIMM: readings at or above the limit in a row
};

TestResult run_ram_test(const RamOptions &o, const Sensors &sensors);
int ram_selftest_faults();   // one per check
