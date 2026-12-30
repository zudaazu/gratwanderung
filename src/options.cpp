// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "options.hpp"

#include "common.hpp"
#include "memtest.hpp"

#include <algorithm>

namespace {

struct Bad {
    std::string message;
};

[[noreturn]] void fail(const std::string &message) { throw Bad{message}; }

bool word_in(const char *words, const std::string &word) {   // "cpu ram" contains "ram", not "am"
    std::string w = std::string(" ") + words + " ";
    return w.find(" " + word + " ") != std::string::npos;
}

Options parse(int argc, char **argv) {
    Options o;
    o.test = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        auto only = [&](const char *tests) {
            if (!word_in(tests, o.test)) fail(a + " is not an option of `" + o.test + "`");
        };
        if (a == "--duration") {
            only("cpu ram");
            const char *v = value();
            if (!parse_duration(v, o.both.duration)) fail(std::string("bad --duration ") + v + " (examples: 90s, 30m, 8h)");
        } else if (a == "--cpus") {
            only("cpu ram");
            const char *v = value();
            if (!parse_cpu_list(v, o.both.cpus)) fail(std::string("bad --cpus ") + v + " (examples: 0-5 or 4,10)");
        } else if (a == "--phases") {
            only("cpu");
            std::string v = value();
            std::vector<int> &phases = o.cpu.phases;
            for (size_t p = 0; p <= v.size();) {
                size_t e = std::min(v.find(',', p), v.size());
                int idx = cpu_phase_index(v.substr(p, e - p));
                if (idx < 0) fail("unknown phase `" + v.substr(p, e - p) + "` in --phases");
                if (std::find(phases.begin(), phases.end(), idx) == phases.end()) phases.push_back(idx);
                p = e + 1;
            }
            std::sort(phases.begin(), phases.end());
        } else if (a == "--anchor") {
            only("cpu");
            const char *v = value();
            if (!parse_cpu_list(v, o.cpu.anchor)) fail(std::string("bad --anchor ") + v + " (examples: 0,6 or 2-3)");
        } else if (a == "--mix") {
            only("cpu");
            const char *v = value();
            if ((o.cpu.mix = mix_index(v)) < 0) fail(std::string("unknown --mix ") + v);
        } else if (a == "--mem") {
            only("cpu ram");
            const char *v = value();
            double gib = 0;
            if (!parse_double(v, gib) || gib < 0) fail(std::string("bad --mem ") + v + " (GiB, for example 8 or 0.5)");
            o.cpu.mem_gib = o.ram.mem_gib = gib;
        } else if (a == "--seed") {
            only("cpu ram");
            const char *v = value();
            if (!parse_u64(v, o.both.seed)) fail(std::string("bad --seed ") + v);
        } else if (a == "--dimm-limit") {
            only("ram");
            const char *v = value();
            double &limit = o.ram.dimm_limit_c;
            if (!parse_double(v, limit) || limit < 0 || limit > DIMM_LIMIT_MAX_C)
                fail(std::string("bad --dimm-limit ") + v + " (degrees Celsius up to " + std::to_string((int)DIMM_LIMIT_MAX_C)
                     + ", for example 80; 0 = never stop for the temperature)");
        } else if (a == "--stop-on-error") {
            only("cpu ram");
            o.both.stop_on_error = true;
        } else if (a == "--log") {
            o.both.log_path = value();
        } else if (a == "--status") {
            only("cpu ram");
            o.status_path = value();
        } else if (a == "--storm") {
            // not in --help: fixed storm parameters (see CpuOptions)
            only("cpu");
            std::string v = value(), why;
            if (!parse_storm_spec(v, o.cpu.storm_conc, o.cpu.storm_bg, o.cpu.storm_plan, o.cpu.storm_short, why))
                fail("bad --storm " + v + ": " + why + " (PROCESSES,BUSY_THREADS[,KIND][,KEY=VALUE...], for example 6,1 or "
                     "2,0,short or 2,0,fma,mb=8)");
        } else if (a == "--hang") {
            // not in --help: a hang on purpose (see HangOnPurpose)
            only("cpu");
            std::string v = value();
            if (v == "child-spin") o.cpu.hang = HANG_CHILD_SPIN;
            else if (v == "child-sleep") o.cpu.hang = HANG_CHILD_SLEEP;
            else if (v == "worker") o.cpu.hang = HANG_WORKER;
            else if (v == "cpu") o.cpu.hang = HANG_CPU;
            else fail("bad --hang " + v + " (child-spin, child-sleep, worker or cpu)");
        } else if (a == "--start-fault") {
            // not in --help: a failure before the first snapshot (see StartFault)
            only("cpu");
            std::string v = value();
            if (v == "crash") o.cpu.start_fault = START_FAULT_CRASH;
            else if (v == "reference") o.cpu.start_fault = START_FAULT_REFERENCE;
            else fail("bad --start-fault " + v + " (crash or reference)");
        } else if (a == "--ram-writes") {
            // not in --help: how march and random write (see MemWrites)
            only("ram");
            std::string v = value();
            if (v == "direct") o.ram.writes = WRITE_DIRECT;
            else if (v == "cached") o.ram.writes = WRITE_CACHED;
            else if (v == "alternate") o.ram.writes = WRITE_ALTERNATE;
            else fail("bad --ram-writes " + v + " (direct, cached or alternate)");
        } else if (a == "--inject") {
            // not in --help: a fault on purpose, `--inject CHECK:CYCLE`
            only("ram");
            std::string v = value();
            size_t colon = v.find(':');
            int check = -1;
            for (int t = 0; t < T_COUNT; t++)
                if (v.substr(0, colon) == check_names[t]) check = t;
            uint64_t cycle = 0;
            if (check < 0 || colon == std::string::npos || !parse_u64(v.c_str() + colon + 1, cycle) || cycle < 1)
                fail("bad --inject " + v + " (CHECK:CYCLE, for example march-down:3)");
            o.ram.inject.push_back({check, cycle});
        } else if (a == "--plain") {
            o.plain = true;
        } else {
            fail("unknown option " + a);
        }
    }
    return o;
}

}   // namespace

bool parse_options(int argc, char **argv, Options &o, std::string &error) {
    try {
        o = parse(argc, argv);
        return true;
    } catch (const Bad &b) {
        error = b.message;
        return false;
    }
}
