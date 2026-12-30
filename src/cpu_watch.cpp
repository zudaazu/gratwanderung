// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "cpu_watch.hpp"

#include <algorithm>

SilentCpus::News SilentCpus::look(const std::map<int, uint64_t> &counters, double t) {
    News news;
    for (const auto &[cpu, counter] : counters) {
        auto found = cpus_.find(cpu);
        if (found == cpus_.end() || found->second.counter != counter) {
            if (found != cpus_.end() && found->second.silent) news.back.push_back(cpu);
            cpus_[cpu] = {counter, t, false};
            continue;
        }
        Cpu &c = found->second;
        if (c.silent || t - c.moved_at < SILENT_S) continue;
        c.silent = true;
        news.silent.push_back(cpu);
        news.for_s = std::max(news.for_s, t - c.moved_at);
    }
    return news;
}
