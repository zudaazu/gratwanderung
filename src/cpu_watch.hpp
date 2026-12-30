// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Which CPU stopped first. When a core hangs at too low a voltage, the machine often runs on for a second or two,
// until the other CPUs wait for an answer from the dead one. In that time /proc/stat names the core: it counts the
// time of every CPU, busy or idle, and the counters of a dead one stand still (docs/METHOD.md).
#pragma once

#include <cstdint>
#include <map>
#include <vector>

constexpr double WATCH_EVERY_S = 0.2;    // one look of one thread; the counters move in steps of 10 ms
constexpr double SILENT_S = 0.25;        // a counter that stands still this long: the CPU is silent

class SilentCpus {
public:
    struct News {
        std::vector<int> silent, back;   // found silent by this look; moving again
        double for_s = 0;                // how long the silent ones have stood still, at most
    };
    // `counters`: the time counter of every CPU. A look that comes late (its thread waited for a CPU) finds every living
    // CPU moved on.
    News look(const std::map<int, uint64_t> &counters, double t);

private:
    struct Cpu {
        uint64_t counter = 0;
        double moved_at = 0;
        bool silent = false;
    };
    std::map<int, Cpu> cpus_;
};
