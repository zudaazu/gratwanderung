// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Unit tests of the engine: plain checks, no framework. Exit code 0 = all passed.
// The binary is built for Zen 4 and newer like the engine, so on a CPU without AVX-512 it only says so.
#include "common.hpp"
#include "cpu_test.hpp"
#include "cpu_watch.hpp"
#include "kernels.hpp"
#include "memtest.hpp"
#include "options.hpp"
#include "ram_test.hpp"
#include "sensors.hpp"
#include "sched.hpp"
#include "status.hpp"
#include "storm.hpp"
#include "test_common.hpp"
#include "ui.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace {

int g_checks = 0, g_failed = 0;

#define CHECK(cond) \
    do { \
        g_checks++; \
        if (!(cond)) { \
            g_failed++; \
            printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        } \
    } while (0)

// ---------------------------------------------------------------- option values

void test_duration() {
    double v = -1;
    CHECK(parse_duration("90", v) && v == 90);
    CHECK(parse_duration("90s", v) && v == 90);
    CHECK(parse_duration("30m", v) && v == 1800);
    CHECK(parse_duration("8h", v) && v == 28800);
    CHECK(parse_duration("2d", v) && v == 172800);
    CHECK(parse_duration("1.5m", v) && v == 90);
    CHECK(parse_duration("0", v) && v == 0);
    CHECK(parse_duration("365d", v) && v == 365 * 86400.0);
    v = 7;
    for (const char *bad : {"", " 5", "abc", "5x", "5 s", "5ms", "30mm", "-5", "-5s", "nan", "inf", "1e999", "s", "5s ",
                            "366d", "8761h", "1e300"})
        CHECK(!parse_duration(bad, v) && v == 7);
}

// A timespec for every time a caller can give, and a wait for "no end" that sleeps instead of spinning.
void test_waits() {
    timespec t = to_timespec(NO_END);
    CHECK(t.tv_sec == 1000000000000LL && t.tv_nsec == 0);
    t = to_timespec(NAN);
    CHECK(t.tv_sec == 1000000000000LL && t.tv_nsec == 0);
    t = to_timespec(-5);
    CHECK(t.tv_sec == 0 && t.tv_nsec == 0);
    t = to_timespec(1.5);
    CHECK(t.tv_sec == 1 && t.tv_nsec == 500000000);
    t = to_timespec(2.9999999999);
    CHECK(t.tv_nsec >= 0 && t.tv_nsec < 1000000000);

    std::thread stopper([] { sleep_plain(0.05); request_stop(); });
    timespec c0, c1;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
    double t0 = now_s();
    bool reached = sleep_until(NO_END);
    double waited = now_s() - t0;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
    stopper.join();
    clear_stop();
    double cpu = (double)(c1.tv_sec - c0.tv_sec) + (double)(c1.tv_nsec - c0.tv_nsec) * 1e-9;
    CHECK(!reached && waited >= 0.04 && waited < 5);
    CHECK(cpu < 0.005);
}

// The verdict of a selftest half: every fault it should make, made and found.
void test_selftest_verdict() {
    CHECK(cpu_selftest_faults() == K_COMPUTE + 6 && ram_selftest_faults() == T_COUNT);
    TestResult r;
    CHECK(!selftest_half_ok(17, r));   // ended before its first fault (reference results differed)
    r.faults_made = 17;
    r.faults_found = 16;
    CHECK(!selftest_half_ok(17, r));   // one fault not found
    r.faults_made = r.faults_found = 16;
    CHECK(!selftest_half_ok(17, r));   // one fault not made
    r.faults_made = r.faults_found = 17;
    CHECK(selftest_half_ok(17, r));
    CHECK(!selftest_half_ok(0, TestResult()));
}

// The exit code at the end of a test: errors win over a stop; a stop before the end is not a pass.
void test_final_exit_code() {
    TestOptions o;
    TestResult r;
    CHECK(final_exit_code(o, false, r) == EXIT_OK);
    CHECK(final_exit_code(o, true, r) == EXIT_STOPPED);
    r.errors = 1;
    CHECK(final_exit_code(o, false, r) == EXIT_ERRORS);
    CHECK(final_exit_code(o, true, r) == EXIT_ERRORS);
    CHECK(EXIT_TOO_HOT == 4);   // the tuner and scripts know the number
    o.selftest = true;
    r.faults_made = 10;
    r.faults_found = 10;
    CHECK(final_exit_code(o, false, r) == EXIT_OK);   // the errors of a selftest are its faults
    CHECK(final_exit_code(o, true, r) == EXIT_STOPPED);
    r.faults_found = 9;
    CHECK(final_exit_code(o, false, r) == EXIT_ERRORS);
}

// What `info` and the log headers show of the kernel command line, which ends up in public bug reports.
void test_redact_cmdline() {
    CHECK(redact_cmdline("BOOT_IMAGE=/vmlinuz-linux root=UUID=0a1b2c3d-1111-2222-3333-444455556666 rw quiet")
          == "BOOT_IMAGE=/vmlinuz-linux root=UUID=... rw quiet");
    CHECK(redact_cmdline("cryptdevice=UUID=0a1b:cryptroot root=/dev/mapper/cryptroot")
          == "cryptdevice=... root=/dev/mapper/cryptroot");
    CHECK(redact_cmdline("rd.luks.uuid=0a1b rd.luks.name=0a1b=root resume=PARTUUID=1234-56 amd_pstate=active")
          == "rd.luks.uuid=... rd.luks.name=... resume=PARTUUID=... amd_pstate=active");
    CHECK(redact_cmdline("root=/dev/disk/by-uuid/0a1b ro") == "root=/dev/disk/by-uuid/... ro");
    CHECK(redact_cmdline("resume=0a1b2c3d-1111-2222-3333-444455556666") == "resume=...");
    CHECK(redact_cmdline("") == "");
    CHECK(redact_cmdline("quiet  splash nowatchdog") == "quiet  splash nowatchdog");
}

void test_numbers() {
    double d = 0;
    CHECK(parse_double("8", d) && d == 8);
    CHECK(parse_double("0.5", d) && d == 0.5);
    CHECK(parse_double("-1", d) && d == -1);
    for (const char *bad : {"", "abc", "8GiB", "1,5", " 1", "nan", "inf"}) CHECK(!parse_double(bad, d));
    uint64_t u = 0;
    CHECK(parse_u64("0", u) && u == 0);
    CHECK(parse_u64("12345", u) && u == 12345);
    CHECK(parse_u64("0xe896b0211ee", u) && u == 0xe896b0211eeULL);
    CHECK(parse_u64("18446744073709551615", u) && u == UINT64_MAX);
    for (const char *bad : {"", "-1", "+1", "abc", "12x", "0x", "18446744073709551616", " 1"}) CHECK(!parse_u64(bad, u));
}

void test_cpu_list() {
    std::vector<int> v;
    CHECK(parse_cpu_list("0", v) && v == std::vector<int>({0}));
    CHECK(parse_cpu_list("0-5", v) && v == std::vector<int>({0, 1, 2, 3, 4, 5}));
    CHECK(parse_cpu_list("4,10", v) && v == std::vector<int>({4, 10}));
    CHECK(parse_cpu_list("10,4,4,0-1", v) && v == std::vector<int>({0, 1, 4, 10}));
    CHECK(parse_cpu_list("0-2,8-9,31", v) && v == std::vector<int>({0, 1, 2, 8, 9, 31}));
    v = {99};
    for (const char *bad : {"", "abc", "0-", "-3", "5-2", "1,,2", "1,", ",1", "0-5x", "1 2", "0x4", "4096", "1-99999"})
        CHECK(!parse_cpu_list(bad, v) && v == std::vector<int>({99}));
    CHECK(cpu_list_str({0, 1, 2, 3, 4, 5}) == "0-5");
    CHECK(cpu_list_str({4, 10}) == "4,10");
    CHECK(cpu_list_str({0, 1, 4, 6, 7, 8}) == "0,1,4,6-8");
    CHECK(cpu_list_str({}) == "");
}

// ---------------------------------------------------------------- patterns

// what gen() must give for word w of the line at address a
uint64_t scalar_word(const Pat &p, const uint64_t *a, int w) {
    uint64_t w0 = ((uintptr_t)a >> 3) + (uint64_t)w, v;
    switch (p.type) {
    case P_RAND: v = pattern_scalar(w0, p.seed); break;
    case P_TOGGLE: {
        uint32_t base = (uint32_t)mix64(((uintptr_t)a >> 12) ^ p.seed);
        unsigned r = (unsigned)(w0 & 31);
        uint64_t x = (uint32_t)(base << r | (r ? base >> (32 - r) : 0));
        v = x | (x ^ 0xffffffffULL) << 32;
        break;
    }
    case P_SOLID: v = 0; break;
    default: v = (((uintptr_t)a >> 6) & 1) ? 0x55555555AAAAAAAAULL : 0xAAAAAAAA55555555ULL; break;
    }
    return p.inv ? ~v : v;
}

void test_patterns() {
    const size_t lines = 256;
    uint64_t *buf = (uint64_t *)aligned_alloc(4096, lines * MEM_LINE);
    for (int type : {P_RAND, P_TOGGLE, P_SOLID, P_CHECKER})
        for (bool inv : {false, true}) {
            Pat p;
            p.type = type;
            p.inv = inv;
            p.seed = 0x1234567 + (uint64_t)type;
            int bad = 0;
            for (size_t i = 0; i < lines; i++) {
                alignas(64) uint64_t got[8];
                l_store(got, gen(p, buf + i * 8));
                for (int w = 0; w < 8; w++) bad += got[w] != scalar_word(p, buf + i * 8, w);
            }
            CHECK(bad == 0);
        }
    // the two cycles of a pair are exact complements, and the types follow the documented sequence
    for (uint64_t c = 0; c < 2 * PAT_CYCLE; c += 2) {
        Pat a = cycle_pat(c, 42), b = cycle_pat(c + 1, 42);
        CHECK(a.type == b.type && a.seed == b.seed && !a.inv && b.inv);
        alignas(64) uint64_t x[8], y[8];
        l_store(x, gen(a, buf));
        l_store(y, gen(b, buf));
        int bad = 0;
        for (int w = 0; w < 8; w++) bad += x[w] != ~y[w];
        CHECK(bad == 0);
    }
    free(buf);
}

// ---------------------------------------------------------------- memory operations

// The random line order must give every line exactly once, also when the count is not a power of two.
void test_line_order() {
    Rng rng(99);
    for (size_t n : {1, 2, 3, 7, 64, 100, 255, 256, 257, 1000, 4096, 5000}) {
        std::vector<int> seen(n, 0);
        LineOrder order(n, rng);
        uint32_t idx[256];
        int cnt, outside = 0;
        while ((cnt = order.next(idx, 256)) > 0)
            for (int j = 0; j < cnt; j++) {
                if (idx[j] < n) seen[idx[j]]++;
                else outside++;
            }
        int wrong = 0;
        for (int c : seen) wrong += c != 1;
        CHECK(wrong == 0 && outside == 0);
    }
}

struct Buffer {
    size_t lines;
    uint64_t *mem;
    explicit Buffer(size_t n) : lines(n), mem((uint64_t *)aligned_alloc(4096, (n * MEM_LINE + 4095) / 4096 * 4096)) {}
    ~Buffer() { free(mem); }
    void fill(const Pat &p) { for (size_t i = 0; i < lines; i++) l_store(mem + i * 8, gen(p, mem + i * 8)); }
    size_t differing(const Pat &p) const {
        size_t bad = 0;
        for (size_t i = 0; i < lines; i++) bad += l_any(l_xor(l_load(mem + i * 8), gen(p, mem + i * 8)));
        return bad;
    }
};

// Two rounds of the mirror operation leave the block as it was: for 1, 2 and 4 regions and odd sizes.
void test_mirror_restores() {
    MemReport report;
    report.quiet = true;
    MemCtx c;
    c.report = &report;
    for (size_t n : {1, 2, 3, 4, 5, 8, 63, 64, 65, 101, 1024})
        for (size_t k : {1, 2, 4}) {
            if (n < k) continue;
            Buffer b(n);
            Pat p = cycle_pat(0, 7 + n);
            b.fill(p);
            mem_mirror(c, b.mem, n, k);
            CHECK(b.differing(p) == 0);
        }
}

// Every block operation on good memory reports nothing and leaves the block holding the new pattern.
void test_clean_memory() {
    MemReport report;
    report.quiet = true;
    MemCtx c;
    c.rng = Rng(5);
    c.report = &report;
    for (MemWrites writes : {WRITE_DIRECT, WRITE_CACHED, WRITE_ALTERNATE})
        for (size_t n : {64, 1000, 4097})
            for (int op = 0; op < OP_COUNT; op++)
                for (unsigned variant = 0; variant < 4; variant++)
                    for (uint64_t cycle = 1; cycle <= PAT_CYCLE; cycle++) {
                        Buffer b(n);
                        Pat prev = cycle_pat(cycle - 1, 11), cur = cycle_pat(cycle, 11);
                        b.fill(prev);
                        c.writes = writes;
                        mem_block_op(c, b.mem, n, op, variant, prev, cur, 1.0);
                        CHECK(b.differing(cur) == 0);
                    }
    CHECK(report.errors.load() == 0);
    Buffer b(256);
    Pat p = cycle_pat(3, 1);
    mem_fill(c, b.mem, 256, p);
    mem_verify(c, b.mem, 256, p, T_RETENTION, 1.0);
    CHECK(b.differing(p) == 0 && report.errors.load() == 0);
}

// A block that is wrong throughout (32 MiB, every bit flipped) is reported within about a second. Reading the DIMM sensors
// for every bad word (1.6 ms each) would stall the test for half an hour.
void test_bad_block_is_fast() {
    MemReport report;
    report.quiet = true;
    MemCtx c;
    c.cpu = 1;
    c.report = &report;
    const size_t n = (32u << 20) / MEM_LINE;
    Buffer b(n);
    b.fill(cycle_pat(0, 3));
    double t0 = now_s();
    mem_verify(c, b.mem, n, cycle_pat(1, 3), T_RETENTION, 1.0);   // cycle 1 is the complement of cycle 0
    double took = now_s() - t0;
    CHECK(report.errors.load() == n * 8);
#if defined(__SANITIZE_ADDRESS__)
    const double limit = 5.0;   // the sanitizers make every memory access several times slower
#else
    const double limit = 1.0;
#endif
    CHECK(took < limit);
    printf("     32 MiB wrong throughout: %.2f s\n", took);
}

// The first memory error in the status of the CPU test keeps the phase of the snapshot that first showed it.
void test_first_memory_error_keeps_its_phase() {
    MemReport report;
    report.quiet = true;
    MemCtx c;
    c.cpu = 3;
    c.report = &report;
    FirstMemoryError first;
    const double t0 = now_s() - 100;
    Status none;
    first.put(none, report, t0, "idle");
    CHECK(!none.has_first_error);                    // no error yet, and "idle" is not kept for a later one
    Buffer b(1000);
    b.fill(cycle_pat(0, 3));
    b.mem[17] ^= 1ULL << 9;
    mem_verify(c, b.mem, 1000, cycle_pat(0, 3), T_RETENTION, 1.0);
    CHECK(report.errors.load() == 1);
    Status seen, later, final;
    first.put(seen, report, t0, "storm on core 4");
    first.put(later, report, t0, "full mix=heavy");
    first.put(final, report, t0, "");
    for (const Status *st : {&seen, &later, &final}) {
        CHECK(st->has_first_error && st->first_error.kind == "memory" && st->first_error.cpu == 3);
        CHECK(st->first_error.phase == "storm on core 4");
        CHECK(st->first_error.at_s > 99 && st->first_error.at_s < 101 && !st->first_error.text.empty());
    }
    Status other;                                    // an earlier error of another kind stays the first
    other.has_first_error = true;
    other.first_error.at_s = 50;
    other.first_error.kind = "compute";
    first.put(other, report, t0, "full mix=heavy");
    CHECK(other.first_error.kind == "compute" && other.first_error.at_s == 50);
    other.first_error.at_s = 150;                    // a later one does not
    first.put(other, report, t0, "full mix=heavy");
    CHECK(other.first_error.kind == "memory" && other.first_error.phase == "storm on core 4");
}

// One fault for each check, made at the point where only that check can see it: reported exactly once,
// under the name of that check, at the right word and bit; and the block is good again afterwards.
void test_injection_matrix() {
    for (int check = 0; check < T_COUNT; check++)
        for (unsigned variant = 0; variant < 4; variant++) {
            MemReport report;
            report.quiet = true;
            MemCtx c;
            c.writes = variant < 2 ? WRITE_DIRECT : WRITE_CACHED;
            c.cpu = 3;
            c.rng = Rng(17 + (uint64_t)check);
            c.report = &report;
            MemInject inj;
            inj.check = check;
            inj.bit = 5 + check;
            inj.armed.store(true);
            c.inject = &inj;
            const size_t n = 2000;
            Buffer b(n);
            Pat prev = cycle_pat(4, 23), cur = cycle_pat(5, 23);
            b.fill(prev);
            mem_block_op(c, b.mem, n, op_of_check(check), variant, prev, cur, 2.5);
            std::vector<MemError> errs = report.first_errors();
            CHECK(inj.done.load());
            CHECK(report.errors.load() == 1 && errs.size() == 1);
            if (errs.size() == 1) {
                CHECK(errs[0].check == check);
                CHECK(errs[0].addr == inj.word);
                CHECK((errs[0].want ^ errs[0].got) == 1ULL << inj.bit);
                CHECK(errs[0].cpu == 3);
            }
            CHECK(report.by_check[check].load() == 1);
            CHECK(report.by_dq[inj.bit & 31].load() == 1);
            CHECK(report.persistent.load() == 1 && report.transient.load() == 0);
            CHECK(b.differing(cur) == 0);
        }
}

// Every block must meet all 40 pairs of operation and background pattern, and equally often.
void test_operation_pattern_pairs() {
    for (size_t block : {0, 1, 2, 3, 5, 100, 1021}) {
        int seen[OP_COUNT][PAT_CYCLE] = {};
        for (uint64_t cycle = 1; cycle <= 4 * OP_COUNT * PAT_CYCLE; cycle++) {
            int op = ram_op(cycle, block);
            CHECK(op >= 0 && op < OP_COUNT);
            seen[op][cycle % PAT_CYCLE]++;
        }
        int wrong = 0;
        for (auto &row : seen)
            for (int n : row) wrong += n != 4;
        CHECK(wrong == 0);
    }
    // neighbouring blocks run different operations in the same cycle
    for (uint64_t cycle = 1; cycle < 50; cycle++) CHECK(ram_op(cycle, 0) != ram_op(cycle, 1));
}

// ---------------------------------------------------------------- status

// The status file must stay readable for the tuner whatever bytes a path or a line of text holds.
void test_json_escape() {
    CHECK(json_escape("a \"b\" \\ \n") == "a \\\"b\\\" \\\\ \\u000a");
    for (const char *good : {"\xc3\xa4", "\xe2\x82\xac", "\xed\x9f\xbf", "\xee\x80\x80", "\xf0\x9f\x98\x80", "\xf4\x8f\xbf\xbf"})
        CHECK(json_escape(good) == good);
    // a byte alone, a sequence cut short, one longer than its character needs, half a surrogate pair, beyond U+10FFFF
    for (const char *bad : {"\x80", "\xff", "\xc0\xaf", "\xe2\x82", "\xe0\x80\x80", "\xed\xa0\x80", "\xf0\x80\x80\x80", "\xf4\x90\x80\x80",
                            "\xf5\x80\x80\x80", "\xf8\x88\x80\x80\x80"})
        CHECK(json_escape(bad) == std::string(strlen(bad), '?'));
    CHECK(json_escape("\xe2\x82x") == "??x");
}

// Sample snapshots as JSON, one per line, for tests/test_status.py (`unit --status-json`).
void print_status_samples() {
    Status s;
    s.version = "0.1.0";
    s.test = "cpu";
    s.elapsed_s = 761;
    s.duration_s = 7200;
    s.seed = 0xe896b0211eeULL;
    s.cpus = {4, 10};
    s.phase = "storm (3 short processes at a time, 1 pinned threads busy) mix=heavy";
    s.mix = "heavy";
    s.units_per_s = 77880;
    s.processes = 92440;
    s.processes_per_s = 31;
    fputs(status_json(s).c_str(), stdout);   // no errors, no sensors

    s.errors = 3;
    s.compute_errors = 1;
    s.child_crashes = 1;
    s.child_errors = 1;
    s.errors_by_cpu = {{4, 0}, {5, 2}};
    s.errors_without_cpu = 1;
    s.has_first_error = true;
    s.first_error.at_s = 99.1;
    s.first_error.kind = "child_crash";
    s.first_error.cpu = 5;
    s.first_error.phase = "quote \" backslash \\ tab \t newline \n bell \a";
    s.first_error.text = "UTF-8 \xc2\xb0" "C stays, a broken byte \xff does not";
    s.sensors.tctl = 71.25;
    s.sensors.tccd = {68.1, NAN};
    s.sensors.dimm = {39.5, 37.25};
    s.sensors.vsoc_mv = 1199;
    s.sensors.power_w = 141.87;
    s.sensors.fmax_ghz = 5.6;
    s.sensors.favg_ghz = 3.1;
    s.sensors_max = s.sensors;
    s.sensors_max.vsoc_min_mv = 1175;
    s.dimm_names = {"A2", "B2"};
    s.state = "done";
    s.exit_code = 1;
    fputs(status_json(s).c_str(), stdout);

    Status r;
    r.version = "0.1.0";
    r.test = "ram";
    r.has_ram = true;
    r.ram.tested_gib = 26.1;
    r.ram.locked = true;
    r.ram.huge_pages_pct = 99;
    r.ram.dimm_limit_c = 85;
    r.ram.cycles = 12;
    r.ram.gb_per_s = 53.2;
    r.ram.writing = "~random";
    r.ram.transient = 2;
    r.ram.persistent = 1;
    r.ram.by_test = {{"retention", 1}, {"march-up", 2}};
    r.ram.by_dq = {{9, 3}};
    r.errors = r.memory_errors = 3;
    fputs(status_json(r).c_str(), stdout);
}

// ---------------------------------------------------------------- display

Status sample_cpu_status(int cores, int ccds, bool errors) {
    Status s;
    s.version = "0.1.0";
    s.test = "cpu";
    s.elapsed_s = 761;
    s.duration_s = 7200;
    s.seed = 0xe896b0211eeULL;
    s.phase = "single cpu=4 +smt-sibling toggling period=17ms mix=heavy";
    s.mix = "heavy";
    for (int c = 0; c < cores; c++) {
        s.cpus.push_back(c);
        s.cpus.push_back(c + cores);
        s.cores.push_back({2 * c, 2 * c + 1});
        s.core_ccd.push_back(c * ccds / cores);
        for (int t = 0; t < 2; t++) {
            s.load.push_back(c == 4 ? 0.95 - 0.1 * t : 0.02);
            s.ghz.push_back(c == 4 ? 5.6 : 2.0 + 0.01 * c);
        }
    }
    s.sensors.tctl = 71.2;
    s.sensors.tccd.assign((size_t)ccds, 68.1);
    s.sensors.dimm = {39.5, 37.2};
    s.sensors.vsoc_mv = 1199;
    s.sensors.power_w = 141.87;
    s.sensors_max = s.sensors;
    s.sensors_max.vsoc_min_mv = 1175;
    s.dimm_names = {"A2", "B2"};
    s.units_per_s = 77880;
    s.processes = 92440;
    s.processes_per_s = 31;
    if (errors) {
        s.errors = s.child_crashes = 1;
        s.errors_by_cpu[5] = 1;
    }
    return s;
}

Status sample_ram_status(bool errors) {
    Status s = sample_cpu_status(6, 1, false);
    s.test = "ram";
    s.phase = "cycle 412, writing ~random";
    s.mix = "";
    s.has_ram = true;
    s.ram.tested_gib = 26.1;
    s.ram.locked = true;
    s.ram.huge_pages_pct = 99;
    s.ram.cycles = 412;
    s.ram.gb_per_s = 53.2;
    s.ram.writing = "~random";
    s.ram.op_share = {{"mirror", 24}, {"march", 21}, {"random", 31}, {"stride", 24}};
    s.ram.dimm_limit_c = 85;
    if (errors) {
        s.errors = s.memory_errors = 3;
        s.ram.transient = 2;
        s.ram.persistent = 1;
        s.ram.by_test = {{"retention", 1}, {"march-up", 2}};
        s.ram.by_dq = {{9, 3}};
    }
    return s;
}

const std::vector<std::string> sample_events = {
    "05:29:20.100 +00:12:37 gratwanderung 0.1.0  test=cpu duration=7200s",
    "05:29:24.123 +00:12:41 !!! CHILD CRASHED #1 pid=4711 signal=11 (Segmentation fault) cpu=5",
};

// the lines of a frame without colour sequences
std::vector<std::string> frame_lines(std::string frame) {
    for (const char *esc : {"\x1b[1;31m", "\x1b[0m"})
        for (size_t at; (at = frame.find(esc)) != std::string::npos;) frame.erase(at, strlen(esc));
    std::vector<std::string> lines;
    size_t from = 0;
    for (;;) {
        size_t nl = frame.find('\n', from);
        lines.push_back(frame.substr(from, nl == std::string::npos ? nl : nl - from));
        if (nl == std::string::npos) break;
        from = nl + 1;
    }
    return lines;
}

size_t cell_count(const std::string &s) {
    size_t n = 0;
    for (unsigned char c : s) n += (c & 0xc0) != 0x80;
    return n;
}

// A frame fits every window, in every style.
void test_display_fits() {
    struct Size { int cols, rows; };
    for (int which = 0; which < 4; which++) {
        Status st = which == 0 ? sample_cpu_status(6, 1, true) : which == 1 ? sample_cpu_status(16, 2, false)
                  : which == 2 ? sample_ram_status(true) : sample_ram_status(false);
        for (Size z : {Size{80, 24}, Size{120, 40}, Size{60, 16}, Size{200, 60}, Size{50, 12}, Size{59, 40}, Size{80, 15},
                       Size{10, 2}, Size{1, 1}})
            for (bool utf8 : {true, false})
                for (bool color : {true, false}) {
                    UiStyle style;
                    style.utf8 = utf8;
                    style.color = color;
                    // the error line among the events only together with an error count
                    std::vector<std::string> events(sample_events.begin(), sample_events.end() - (st.errors ? 0 : 1));
                    std::string frame = ui_render(st, events, z.cols, z.rows, style);
                    std::vector<std::string> lines = frame_lines(frame);
                    bool full = z.cols >= 60 && z.rows >= 16;
                    CHECK(lines.size() <= (size_t)z.rows);
                    size_t too_wide = 0, uneven = 0, non_ascii = 0;
                    for (auto &l : lines) {
                        too_wide += cell_count(l) > (size_t)z.cols;
                        uneven += full && cell_count(l) != (size_t)std::min(z.cols, 100);   // the box has straight sides
                        for (unsigned char c : l) non_ascii += c >= 0x80;
                    }
                    CHECK(too_wide == 0);
                    CHECK(uneven == 0);
                    if (!utf8) CHECK(non_ascii == 0);
                    if (!color) CHECK(frame.find('\x1b') == std::string::npos);
                    if (z.cols >= 20) CHECK(lines[0].find("Gratwanderung " + st.test) != std::string::npos);
                    if (z.cols >= 10 && z.rows >= 2) CHECK(lines.back().find("q = stop") != std::string::npos);
                    // the box only in the full form
                    CHECK((frame.find(utf8 ? "\xe2\x94\x8c" : "+ Gratwanderung") != std::string::npos) == full);
                    // errors are red, and only errors
                    if (color && z.cols >= 20 && z.rows >= 5) CHECK((frame.find("\x1b[1;31m") != std::string::npos) == (st.errors > 0));
                }
    }
}

// What the user needs to see is there.
void test_display_shows() {
    // 16 cores in two CCDs: two core tables of 8, and every core number appears
    UiStyle style;
    std::string frame = ui_render(sample_cpu_status(16, 2, false), {}, 80, 40, style);
    size_t tables = 0;
    for (auto &l : frame_lines(frame)) tables += l.find(" core  ") != std::string::npos;
    CHECK(tables == 2);
    CHECK(frame.find("   15") != std::string::npos);
    // a core has its number in the machine, as in the PHASE lines: a test of core 4 alone shows core 4, not core 0
    Status one_core = sample_cpu_status(1, 1, false);
    one_core.core_number = {4};
    for (auto &l : frame_lines(ui_render(one_core, {}, 80, 24, style)))
        if (l.find(" core  ") != std::string::npos) CHECK(l.find("    4") != std::string::npos && l.find("    0") == std::string::npos);
    one_core.core_number = {-1};   // not known (no core ids in sysfs): its place in the list
    for (auto &l : frame_lines(ui_render(one_core, {}, 80, 24, style)))
        if (l.find(" core  ") != std::string::npos) CHECK(l.find("    0") != std::string::npos);
    {   // the bar: always 20 cells, and the one at the front in shades, so it moves by less than a cell
        Status st = sample_cpu_status(6, 1, false);
        UiStyle plain;
        plain.utf8 = plain.color = false;
        st.elapsed_s = 0.52 * st.duration_s;
        CHECK(ui_render(st, {}, 80, 24, style).find("██████████▒░░░░░░░░░ 52 %") != std::string::npos);
        CHECK(ui_render(st, {}, 80, 24, plain).find("##########-......... 52 %") != std::string::npos);
        st.elapsed_s = 0.54 * st.duration_s;
        CHECK(ui_render(st, {}, 80, 24, style).find("██████████▓░░░░░░░░░ 54 %") != std::string::npos);
        CHECK(ui_render(st, {}, 80, 24, plain).find("##########=......... 54 %") != std::string::npos);
        st.elapsed_s = st.duration_s;
        CHECK(ui_render(st, {}, 80, 24, style).find("████████████████████ 100 %") != std::string::npos);
        st.elapsed_s = 0;
        CHECK(ui_render(st, {}, 80, 24, style).find("░░░░░░░░░░░░░░░░░░░░ 0 %") != std::string::npos);
    }
    frame = ui_render(sample_cpu_status(6, 1, true), sample_events, 80, 24, style);
    for (const char *want : {"11 %", "seed 0xe896b0211ee", "phase  single cpu=4", "mix    heavy", "Tctl 71", "DIMM 40/37", "142 W", "VSOC 1.199 V",
                             "units/s 77 880", "processes 92 440", "errors 1", "05:29:24 !!! CHILD CRASHED", "00:12:41 / 02:00:00"})
        CHECK(frame.find(want) != std::string::npos);
    frame = ui_render(sample_ram_status(true), sample_events, 80, 24, style);
    for (const char *want : {"memory 26.1 GiB", "locked yes", "huge pages 99 %", "53.2 GB/s", "cycle 412", "writing ~random", "mirror 24",
                             "A2 39.5", "(max 39.5)", "total 3  transient 2  persistent 1", "retention 1", "9:3",
                             "DIMM (the test stops at 85 °C)"})
        CHECK(frame.find(want) != std::string::npos);
    Status no_limit = sample_ram_status(true);   // --dimm-limit 0, or no DIMM sensor
    no_limit.ram.dimm_limit_c = 0;
    CHECK(ui_render(no_limit, sample_events, 80, 24, style).find("the test stops at") == std::string::npos);
}

// `unit --render cpu|cpu16|ram COLS ROWS [ascii]`: one frame, to look at
int print_frame(int argc, char **argv) {
    if (argc < 5) return 2;
    std::string what = argv[2];
    Status st = what == "ram" ? sample_ram_status(true) : sample_cpu_status(what == "cpu16" ? 16 : 6, what == "cpu16" ? 2 : 1, true);
    UiStyle style;
    style.utf8 = argc < 6;
    style.color = false;
    puts(ui_render(st, sample_events, atoi(argv[3]), atoi(argv[4]), style).c_str());
    return 0;
}

// ---------------------------------------------------------------- kernels

void test_reference_stable() {
    kernels_init();
    KernelScratch scratch;
    for (int k = 0; k < K_COMPUTE; k++) {
        uint64_t first = run_kernel((Kernel)k, scratch);
        int differ = 0;
        for (int i = 0; i < 100; i++) differ += run_kernel((Kernel)k, scratch) != first;
        CHECK(differ == 0);
    }
}

// A marginal CPU flips a bit somewhere in a kernel's state. The checksum must notice: 1000 random flips per
// kernel, at least 99 % must change the result.
void test_kernels_notice_bit_flips() {
    kernels_init();
    KernelScratch scratch;
    Rng rng(4711);
    for (int k = 0; k < K_COMPUTE; k++) {
        uint64_t good = run_kernel((Kernel)k, scratch);
        int noticed = 0, made = 0;
        for (int i = 0; i < 1000; i++) {
            KernelFault f;
            f.at = rng.next();
            f.which = rng.next();
            f.bit = rng.range(0, 63);
            uint64_t r = run_kernel_with_fault((Kernel)k, scratch, f);
            made += f.done;
            noticed += r != good;
        }
        printf("     %-7s %4d of 1000 bit flips changed the result\n", kernel_names[k], noticed);
        CHECK(made == 1000);
        CHECK(noticed >= 990);
        CHECK(run_kernel((Kernel)k, scratch) == good);   // and without a fault the result is the reference again
    }
}

// ---- is the arithmetic of the kernels what it claims to be? (Their checksums would also be stable if it
// were not: these tests make sure the load is the real one.)

// The carry-chain multiply of the bigmul kernel against a plain schoolbook product.
void test_bigmul_product() {
    constexpr int N = BIGMUL_LIMBS;
    static const uint64_t runs[] = {~0ULL, 0, 1, 1ULL << 63, 0x5555555555555555ULL, ~0ULL << 32, 0xffffffffULL};
    Rng rng(99);
    int bad = 0;
    for (int t = 0; t < 3000; t++) {
        uint64_t a[N], b[N], r[2 * N], want[2 * N] = {0};
        for (int i = 0; i < N; i++) {
            // random limbs; in every second product some limbs, in every fourth all, are runs of equal bits
            a[i] = t % 4 == 3 || (t % 2 && rng.range(0, 3) == 0) ? runs[rng.range(0, 6)] : rng.next();
            b[i] = t % 4 == 3 || (t % 2 && rng.range(0, 3) == 0) ? runs[rng.range(0, 6)] : rng.next();
            if (t < 2) a[i] = b[i] = t ? ~0ULL : 0;   // and the two extremes
        }
        for (int i = 0; i < N; i++) {
            uint64_t carry = 0;
            for (int j = 0; j < N; j++) {
                unsigned __int128 p = (unsigned __int128)a[j] * b[i] + want[i + j] + carry;
                want[i + j] = (uint64_t)p;
                carry = (uint64_t)(p >> 64);
            }
            want[i + N] = carry;
        }
        kernel_bigmul_check(r, a, b);
        bad += memcmp(r, want, sizeof r) != 0;
    }
    CHECK(bad == 0);
}

// Numbers of many bits for the test below: 64-bit limbs, the lowest first.
typedef std::vector<uint64_t> Big;

// The number that the digits of an FFT kernel stand for, modulo 2^p - 1 (0 <= x < 2^p - 1): digit j counts
// 2^ceil(p j / n). The digits may have any sign and need not be in their range.
Big from_fft_digits(const double *d, int n, int p) {
    auto first_bit = [&](long j) { return ((long)p * j + n - 1) / n; };
    std::vector<int64_t> t((size_t)n);
    for (int j = 0; j < n; j++) t[(size_t)j] = (int64_t)d[j];
    int64_t wrap = 0;
    do {   // every digit into its range, the carry out of the top back in at the bottom (2^p = 1)
        int64_t carry = wrap;
        for (int j = 0; j < n; j++) {
            int bits = (int)(first_bit(j + 1) - first_bit(j));
            int64_t v = t[(size_t)j] + carry;
            t[(size_t)j] = v & ((1LL << bits) - 1);
            carry = (v - t[(size_t)j]) >> bits;
        }
        wrap = carry;
    } while (wrap != 0);
    Big x((size_t)(p + 63) / 64 + 1, 0);
    bool all_ones = true;
    for (int j = 0; j < n; j++) {
        long at = first_bit(j);
        int bits = (int)(first_bit(j + 1) - at);
        all_ones &= t[(size_t)j] == (1LL << bits) - 1;
        x[(size_t)at / 64] |= (uint64_t)t[(size_t)j] << (at % 64);
        if (at % 64 + bits > 64) x[(size_t)at / 64 + 1] |= (uint64_t)t[(size_t)j] >> (64 - at % 64);
    }
    if (all_ones) std::fill(x.begin(), x.end(), 0);   // 2^p - 1 is 0
    return x;
}

// x * x - 2 modulo 2^p - 1 with whole numbers only.
Big square_minus_2(const Big &x, int p) {
    size_t n = x.size();
    Big sq(2 * n + 1, 0);
    for (size_t i = 0; i < n; i++) {
        uint64_t carry = 0;
        for (size_t j = 0; j < n; j++) {
            unsigned __int128 t = (unsigned __int128)x[i] * x[j] + sq[i + j] + carry;
            sq[i + j] = (uint64_t)t;
            carry = (uint64_t)(t >> 64);
        }
        sq[i + n] = carry;
    }
    auto bit = [&](const Big &v, size_t i) { return i / 64 < v.size() ? v[i / 64] >> (i % 64) & 1 : 0; };
    auto add_bit = [&](Big &v, size_t i) {   // v += 2^i
        for (size_t l = i / 64, c = 1ULL << (i % 64); c; l++) {
            v[l] += c;
            c = v[l] < c;
        }
    };
    // 2^p = 1: the bits from p on count again from 0. Then + (2^p - 1) - 2, so the result cannot go below 0,
    // and once more the bits from p on.
    Big r(n + 1, 0);
    for (size_t i = 0; i < sq.size() * 64; i++)
        if (bit(sq, i)) add_bit(r, i % (size_t)p);
    for (size_t i = 0; i < (size_t)p; i++)
        if (i != 1) add_bit(r, i);   // 2^p - 1 - 2: all bits below p but bit 1
    for (int round = 0; round < 3; round++) {
        Big f(n + 1, 0);
        for (size_t i = 0; i < r.size() * 64; i++)
            if (bit(r, i)) add_bit(f, i % (size_t)p);
        r = f;
    }
    bool all_ones = true;
    for (size_t i = 0; i < (size_t)p; i++) all_ones &= bit(r, i) == 1;
    if (all_ones) std::fill(r.begin(), r.end(), 0);
    r.resize(n);
    return r;
}

// The FFT kernels square: the digits after the first squaring of a unit are those of x * x - 2 modulo 2^p - 1,
// for every number of the unit, and no result was near the middle between two whole numbers before the carry step
// rounded it.
void test_fft_squares() {
    kernels_init();
    KernelScratch scratch;
    for (Kernel k : {K_FFT, K_FFTDRAM}) {
        FftCheck c;
        kernel_fft_check(k, scratch, c);
        CHECK(c.n > 0 && c.lanes > 0 && c.in.size() == (size_t)c.n * (size_t)c.lanes && c.out.size() == c.in.size());
        bool whole = true, same = true;
        for (double d : c.in) whole &= d == (double)(int64_t)d;
        for (double d : c.out) whole &= d == (double)(int64_t)d;
        for (int l = 0; l < c.lanes; l++) {
            Big x = from_fft_digits(c.in.data() + (size_t)l * (size_t)c.n, c.n, c.p);
            Big got = from_fft_digits(c.out.data() + (size_t)l * (size_t)c.n, c.n, c.p);
            same &= got == square_minus_2(x, c.p);
            CHECK(std::count(x.begin(), x.end(), 0) < 3);   // the test is of real numbers
        }
        printf("     %-7s %d numbers of %d digits squared modulo 2^%d - 1, largest rounding %.4f\n", kernel_names[k], c.lanes, c.n,
               c.p, c.max_round);
        CHECK(whole);
        CHECK(same);
        CHECK(c.max_round > 0 && c.max_round < 0.25);
    }
}

// The fftdram kernel gives the same result from the small buffer (a storm process) and from every window of the
// large one (the test's own threads), whichever thread reads it.
void test_fftdram_buffer() {
    kernels_init();
    KernelScratch scratch, other;
    uint64_t small = run_kernel(K_FFTDRAM, scratch);
    size_t bytes = kernels_use_dram_buffer(32u << 20);
    CHECK(bytes == (128u << 20));                         // four times the L3 cache
    CHECK(kernels_use_dram_buffer(1u << 30) == bytes);   // once per process
    int differ = 0;
    for (int i = 0; i < 1200; i++) differ += run_kernel(K_FFTDRAM, scratch) != small;   // more units than windows
    CHECK(differ == 0);
    CHECK(run_kernel(K_FFTDRAM, other) == small);
}

// The scheduler: within one round every phase runs as often as its weight says, and every phase runs once
// before any phase runs a second time; every core comes once before any core comes again.
void test_scheduler_covers_everything() {
    for (uint64_t seed : {1, 2, 42, 4711}) {
        Rng rng(seed);
        std::vector<int> phases = {0, 1, 2, 3, 4, 5, 6, 7}, weights = {1, 2, 2, 3, 3, 1, 1, 1};
        PhaseBag bag(phases, weights);
        CHECK(bag.round_length() == 14);
        for (int round = 0; round < 5; round++) {
            std::vector<int> count(phases.size(), 0);
            bool all_once_first = true;
            for (int i = 0; i < bag.round_length(); i++) {
                int p = bag.next(rng);
                count[(size_t)p]++;
                if (i < (int)phases.size() && count[(size_t)p] != 1) all_once_first = false;
            }
            CHECK(all_once_first);
            CHECK(count == weights);
        }
        // the phases to run first do so in every round, in their order; the others stay in random order
        PhaseBag hard(phases, weights, {phases[2], phases[0]});
        std::vector<int> third;
        for (int round = 0; round < 20; round++) {
            std::vector<int> count(phases.size(), 0);
            for (int i = 0; i < hard.round_length(); i++) {
                int p = hard.next(rng);
                count[(size_t)p]++;
                if (i < 2) CHECK(p == phases[i ? 0 : 2]);
                if (i == 2) third.push_back(p);
            }
            CHECK(count == weights);
        }
        CHECK(*std::min_element(third.begin(), third.end()) != *std::max_element(third.begin(), third.end()));
        // a selection of phases, as --phases gives it
        PhaseBag two({4, 7}, {3, 1});
        std::vector<int> seen;
        for (int i = 0; i < 4; i++) seen.push_back(two.next(rng));
        CHECK(std::count(seen.begin(), seen.end(), 4) == 3 && std::count(seen.begin(), seen.end(), 7) == 1);
        CHECK(seen[0] != seen[1]);
        PhaseBag one({4}, {3});
        CHECK(one.next(rng) == 4 && one.next(rng) == 4);

        for (int cores : {1, 2, 6, 16}) {
            Bag walk(cores);
            for (int round = 0; round < 4; round++) {
                std::vector<int> count((size_t)cores, 0);
                for (int i = 0; i < cores; i++) count[(size_t)walk.next(rng)]++;
                CHECK(count == std::vector<int>((size_t)cores, 1));
            }
        }
    }
    // a run of 10 minutes or more opens with storms, for a quarter of its time and at most 15 minutes; 0: without an end
    CHECK(storm_opening_s(0) == 900 && storm_opening_s(60) == 0 && storm_opening_s(599) == 0);
    CHECK(storm_opening_s(600) == 150 && storm_opening_s(3600) == 900 && storm_opening_s(86400) == 900);
    // the same seed gives the same sequence
    Rng a(7), b(7);
    PhaseBag x({0, 1, 2, 3}, {1, 2, 3, 1}), y({0, 1, 2, 3}, {1, 2, 3, 1});
    bool same = true;
    for (int i = 0; i < 50; i++) same &= x.next(a) == y.next(b);
    CHECK(same);
}

// The rounds of the transition phase: every change between idle, light code and heavy work comes, on every core and between
// the cores, and no round is without a load.
void test_transition_rounds() {
    Rng rng(11);
    for (int cores : {1, 2, 6, 16}) {
        std::vector<int> heavy_on((size_t)cores, 0), light_on((size_t)cores, 0);
        int light_only = 0, from_idle = 0, same_core = 0, other_core = 0, one = 0, all = 0, storms = 0, released = 0, bursts = 0;
        int one_beside = 0;        // heavy work on one core alone, beside a core with light code
        const int rounds = 4000;
        bool good = true;
        for (int i = 0; i < rounds; i++) {
            const TransitionRound r = transition_round(cores, rng);
            const bool light = !r.light.empty(), heavy = !r.heavy.empty();
            good &= r.idle_s >= 0.003 && r.idle_s <= 2 && (light || heavy);
            good &= light == (r.light_s > 0) && heavy == (r.heavy_s > 0) && (r.after >= 0) == (r.after_s > 0);
            good &= r.light_s <= 0.5 && r.after_s <= 0.5 && r.heavy_s <= 1.5 && (!r.storm || r.heavy_s >= 0.2);
            good &= r.light.size() <= 2 && (heavy || (!r.storm && r.after < 0)) && (light || !r.bursts);
            good &= std::is_sorted(r.heavy.begin(), r.heavy.end())
                    && std::adjacent_find(r.heavy.begin(), r.heavy.end()) == r.heavy.end();
            for (int c : r.light) { good &= c >= 0 && c < cores; light_on[(size_t)c]++; }
            for (int c : r.heavy) { good &= c >= 0 && c < cores; heavy_on[(size_t)c]++; }
            const bool in_heavy = light && std::find(r.heavy.begin(), r.heavy.end(), r.light[0]) != r.heavy.end();
            if (r.after >= 0)
                good &= std::find(r.heavy.begin(), r.heavy.end(), r.after) != r.heavy.end() || (light && r.after == r.light[0]);
            light_only += !heavy;
            from_idle += heavy && !light;
            same_core += in_heavy;
            other_core += heavy && light && !in_heavy;
            one_beside += r.heavy.size() == 1 && light && !in_heavy;
            one += r.heavy.size() == 1;
            all += (int)r.heavy.size() == cores;
            storms += r.storm;
            released += r.after >= 0;
            bursts += r.bursts;
        }
        CHECK(good);
        for (int n : {light_only, from_idle, same_core, one, all, storms, released, bursts}) CHECK(n > rounds / 20);
        if (cores > 1) CHECK(other_core > rounds / 20 && one_beside > rounds / 20);
        else CHECK(other_core == 0);
        // every core gets its share of both
        for (int c = 0; c < cores; c++) {
            CHECK(heavy_on[(size_t)c] > rounds * 3 / 10);
            CHECK(light_on[(size_t)c] > rounds / (3 * cores));
        }
    }
}

// The phase table: the tuner's phases run only when named, so the default test stays as it was measured
// (docs/dev/PERFORMANCE.md).
void test_phase_table() {
    std::vector<std::string> opt_in, rest;
    for (int i = 0; i < cpu_phase_count(); i++) (cpu_phase_opt_in(i) ? opt_in : rest).push_back(cpu_phase_name(i));
    CHECK(opt_in == (std::vector<std::string>{"steady", "join", "stormstart", "jump", "transition"}));
    CHECK(rest.size() == 10 && rest[0] == "full" && rest.back() == "idle");
    CHECK(cpu_phase_index("steady") >= 0 && cpu_phase_index("join") >= 0 && cpu_phase_index("spawn") < 0);
}

bool parse(std::vector<std::string> args, Options &o, std::string &error) {
    args.insert(args.begin(), "gratwanderung");
    std::vector<char *> argv;
    for (std::string &a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    return parse_options((int)args.size(), argv.data(), o, error);
}

// The command line: every option belongs to some tests only.
void test_parse_options() {
    Options o;
    std::string e;
    CHECK(parse({"cpu", "--duration", "30m", "--cpus", "4,10", "--phases", "storm,idle,storm", "--mix", "gemm", "--mem", "0"},
                o, e));
    CHECK(o.test == "cpu" && o.both.duration == 1800 && o.both.cpus == std::vector<int>({4, 10}) && o.cpu.mem_gib == 0);
    CHECK(o.cpu.phases.size() == 2 && o.cpu.mix == MIX_GEMM);
    // every kernel family has a mix of its own
    for (int m : {MIX_INT, MIX_NTT, MIX_FFT, MIX_BIGMUL, MIX_FFTDRAM, MIX_LIGHT})
        CHECK(parse({"cpu", "--mix", mix_names[m]}, o, e) && o.cpu.mix == m);
    for (const char *name : {"ntt", "fft", "bigmul", "fftdram"}) {
        int k = 0;
        while (k < K_COMPUTE && strcmp(kernel_names[k], name)) k++;
        CHECK(k < K_COMPUTE && mix_index(name) >= 0);
    }
    CHECK(!parse({"cpu", "--mix", "prime95"}, o, e) && e == "unknown --mix prime95");
    CHECK(K_FIRST_LIGHT + K_LIGHT_COUNT == K_MEM && K_BIGMUL >= K_FIRST_LIGHT && K_FFTDRAM >= K_FIRST_LIGHT && K_NTT < K_FIRST_LIGHT
          && K_FFT < K_FIRST_LIGHT);
    CHECK(parse({"cpu", "--hang", "child-spin"}, o, e) && o.cpu.hang == HANG_CHILD_SPIN);
    CHECK(parse({"cpu", "--hang", "child-sleep"}, o, e) && o.cpu.hang == HANG_CHILD_SLEEP);
    CHECK(parse({"cpu", "--hang", "worker"}, o, e) && o.cpu.hang == HANG_WORKER);
    CHECK(!parse({"cpu", "--hang", "everything"}, o, e) && !parse({"ram", "--hang", "worker"}, o, e));
    CHECK(parse({"cpu"}, o, e) && o.cpu.start_fault == START_FAULT_NONE);
    CHECK(parse({"cpu", "--start-fault", "crash"}, o, e) && o.cpu.start_fault == START_FAULT_CRASH);
    CHECK(parse({"cpu", "--start-fault", "reference"}, o, e) && o.cpu.start_fault == START_FAULT_REFERENCE);
    CHECK(!parse({"cpu", "--start-fault", "later"}, o, e) && !parse({"ram", "--start-fault", "crash"}, o, e));
    // options of the wrong test
    CHECK(!parse({"ram", "--phases", "storm"}, o, e) && e == "--phases is not an option of `ram`");
    CHECK(!parse({"cpu", "--inject", "stride:2"}, o, e) && e.find("not an option of `cpu`") != std::string::npos);
    CHECK(!parse({"selftest", "--duration", "1m"}, o, e));
    CHECK(parse({"selftest", "--log", "/tmp/x.log"}, o, e) && o.both.log_path == "/tmp/x.log");
    // values
    CHECK(!parse({"cpu", "--duration"}, o, e) && e == "missing value for --duration");
    CHECK(!parse({"cpu", "--phases", "storm,nothing"}, o, e) && e == "unknown phase `nothing` in --phases");
    CHECK(!parse({"cpu", "--mem", "-1"}, o, e));
    CHECK(!parse({"cpu", "--fast"}, o, e) && e == "unknown option --fast");
}

// The hidden option --storm: one fixed storm, with the parts of its processes.
void test_storm_option() {
    Options o;
    std::string e;
    CHECK(parse({"cpu", "--storm", "6,1"}, o, e) && o.cpu.storm_conc == 6 && o.cpu.storm_bg == 1 && !o.cpu.storm_short);
    CHECK(parse({"cpu", "--storm", "3,0,short"}, o, e) && o.cpu.storm_conc == 3 && o.cpu.storm_short);
    CHECK(o.cpu.storm_plan.kernels == StormKernels::FROZEN && o.cpu.storm_plan.kernel == -1 && o.cpu.storm_plan.part == StormPlan::WHOLE);
    CHECK(parse({"cpu", "--storm", "2,0,avx512"}, o, e) && o.cpu.storm_short && o.cpu.storm_plan.kernels == StormKernels::AVX512);
    CHECK(parse({"cpu", "--storm", "2,0,compute"}, o, e) && !o.cpu.storm_short && o.cpu.storm_plan.part == StormPlan::COMPUTE);
    CHECK(parse({"cpu", "--storm", "2,0,memory"}, o, e) && !o.cpu.storm_short && o.cpu.storm_plan.part == StormPlan::MEMORY);
    CHECK(parse({"cpu", "--storm", "2,0,gemm"}, o, e) && !o.cpu.storm_short && o.cpu.storm_plan.kernel == K_GEMM
          && o.cpu.storm_plan.part == StormPlan::WHOLE);
    for (const char *bad : {"0,1", "1001,0", "6", "6,1,long", "6,x", "6,1,", "6,1,mem"}) CHECK(!parse({"cpu", "--storm", bad}, o, e));
    // the parts of a storm process, for a measurement: MiB of fresh memory, milliseconds of kernel, rounds of both
    CHECK(parse({"cpu", "--storm", "2,0,fma"}, o, e) && o.cpu.storm_plan.mb_lo == -1 && o.cpu.storm_plan.ms_lo == -1 && o.cpu.storm_plan.cycles == 1
          && storm_plan_keys(o.cpu.storm_plan).empty());
    CHECK(parse({"cpu", "--storm", "2,0,fma,mb=16,ms=5-40"}, o, e) && o.cpu.storm_conc == 2 && o.cpu.storm_plan.kernel == K_FMA
          && o.cpu.storm_plan.mb_lo == 16 && o.cpu.storm_plan.mb_hi == 16 && o.cpu.storm_plan.ms_lo == 5 && o.cpu.storm_plan.ms_hi == 40
          && storm_plan_keys(o.cpu.storm_plan) == ", mb=16, ms=5-40");
    CHECK(parse({"cpu", "--storm", "2,0,fma,cycles=8,mb=0"}, o, e) && o.cpu.storm_plan.cycles == 8 && o.cpu.storm_plan.mb_hi == 0
          && storm_plan_keys(o.cpu.storm_plan) == ", mb=0, cycles=8");
    CHECK(parse({"cpu", "--storm", "3,1,mb=0-64"}, o, e) && o.cpu.storm_conc == 3 && o.cpu.storm_bg == 1 && o.cpu.storm_plan.kernel == -1
          && o.cpu.storm_plan.mb_lo == 0 && o.cpu.storm_plan.mb_hi == 64 && !o.cpu.storm_short);
    CHECK(parse({"cpu", "--storm", "1,1,memory,mb=8,cycles=100"}, o, e) && o.cpu.storm_plan.part == StormPlan::MEMORY);
    CHECK(parse({"cpu", "--storm", "2,0,compute,ms=0-10000"}, o, e) && o.cpu.storm_plan.part == StormPlan::COMPUTE);
    for (const char *bad : {"2,0,fma,mb=", "2,0,fma,mb=1025", "2,0,fma,mb=9-3", "2,0,fma,mb=-3", "2,0,fma,mb=3-", "2,0,fma,ms=10001",
                            "2,0,fma,cycles=0", "2,0,fma,cycles=101", "2,0,fma,cycles=2-4", "2,0,fma,mb=1,mb=2", "2,0,short,ms=5",
                            "2,0,avx512,cycles=2", "2,0,compute,mb=4", "2,0,memory,ms=3", "2,0,fma,x=1", "2,0,fma,mb", "2,0,mb=4,fma"})
        CHECK(!parse({"cpu", "--storm", bad}, o, e));
    CHECK(!parse({"cpu", "--storm", "2,0,short,ms=5"}, o, e) && e.find("not for the kind `short`") != std::string::npos);
    CHECK(!parse({"cpu", "--storm", "2,0,memory,mb=4,ms=3"}, o, e) && e.find("no kernel time to set with ms") != std::string::npos);
    CHECK(!parse({"cpu", "--storm", "2,0,compute,ms=3,mb=4"}, o, e) && e.find("no fresh memory to set with mb") != std::string::npos);
}

void test_ram_options() {
    Options o;
    std::string e;
    CHECK(parse({"ram", "--ram-writes", "alternate", "--inject", "march-down:3"}, o, e));
    CHECK(o.ram.writes == WRITE_ALTERNATE && o.ram.inject.size() == 1 && o.ram.inject[0].first == T_MARCH_DOWN && o.ram.inject[0].second == 3);
    CHECK(!parse({"ram", "--inject", "march-down:0"}, o, e));
    CHECK(parse({"ram", "--mem", "2.5", "--seed", "7"}, o, e) && o.ram.mem_gib == 2.5 && o.both.seed == 7 && o.ram.writes == WRITE_DIRECT);
    // the DIMM temperature at which the RAM test stops: not given, a value, off
    CHECK(parse({"ram"}, o, e) && o.ram.dimm_limit_c == DIMM_LIMIT_DEFAULT_C);
    CHECK(parse({"ram", "--dimm-limit", "72.5"}, o, e) && o.ram.dimm_limit_c == 72.5);
    CHECK(parse({"ram", "--dimm-limit", "0"}, o, e) && o.ram.dimm_limit_c == 0);
    CHECK(parse({"ram", "--dimm-limit", "125"}, o, e) && o.ram.dimm_limit_c == 125);
    for (const char *bad : {"-1", "126", "850", "hot", "nan", "inf", ""}) CHECK(!parse({"ram", "--dimm-limit", bad}, o, e));
    CHECK(!parse({"ram", "--dimm-limit", "850"}, o, e) && e.find("bad --dimm-limit 850") == 0);
    CHECK(!parse({"cpu", "--dimm-limit", "80"}, o, e) && e == "--dimm-limit is not an option of `cpu`");
}

// ---------------------------------------------------------------- topology and sensors on a fake /sys

// A temporary folder with files in it, removed again at the end.
struct FakeSys {
    std::string root;
    FakeSys() {
        char tmpl[] = "/tmp/gratwanderung-unit-XXXXXX";
        root = mkdtemp(tmpl) ? tmpl : "/nonexistent";
    }
    ~FakeSys() { if (system(("rm -rf '" + root + "'").c_str()) != 0) {} }
    void file(const std::string &path, const std::string &text) {
        make_dirs(root + path.substr(0, path.rfind('/')));
        FILE *f = fopen((root + path).c_str(), "w");
        if (f) { fputs(text.c_str(), f); fclose(f); }
    }
    void link(const std::string &path, const std::string &target) {
        make_dirs(root + path.substr(0, path.rfind('/')));
        if (symlink(target.c_str(), (root + path).c_str()) != 0) {}
    }
    // n_cpus logical CPUs; siblings(cpu) gives the thread_siblings_list, l3(cpu) the L3 id and size in KiB
    template <typename Sib, typename L3> void cpus(int n_cpus, Sib siblings, L3 l3) {
        for (int c = 0; c < n_cpus; c++) {
            std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/";
            file(d + "topology/thread_siblings_list", siblings(c) + "\n");
            auto [id, kib] = l3(c);
            file(d + "cache/index3/id", std::to_string(id) + "\n");
            file(d + "cache/index3/size", std::to_string(kib) + "K\n");
            std::string shared;
            for (int o = 0; o < n_cpus; o++)
                if (l3(o).first == id) shared += (shared.empty() ? "" : ",") + std::to_string(o);
            file(d + "cache/index3/shared_cpu_list", shared + "\n");
        }
    }
};

std::vector<int> range(int n) {
    std::vector<int> v;
    for (int i = 0; i < n; i++) v.push_back(i);
    return v;
}

void test_topology() {
    {   // SMT off: every CPU is a core of its own
        FakeSys f;
        f.cpus(6, [](int c) { return std::to_string(c); }, [](int) { return std::pair<int, int>(0, 32768); });
        auto cores = cores_of(range(6), f.root);
        CHECK(cores.size() == 6 && cores[5] == std::vector<int>({5}));
    }
    {   // a 9600X: cpu c and c+6 are the two threads of one core
        FakeSys f;
        f.cpus(12, [](int c) { return std::to_string(c % 6) + "," + std::to_string(c % 6 + 6); },
               [](int) { return std::pair<int, int>(0, 32768); });
        auto cores = cores_of(range(12), f.root);
        CHECK(cores.size() == 6 && cores[0] == std::vector<int>({0, 6}) && cores[5] == std::vector<int>({5, 11}));
        CHECK(cores_of({4, 10}, f.root) == std::vector<std::vector<int>>({{4, 10}}));
        CHECK(l3_bytes(range(12), f.root) == 32u << 20);
    }
    {   // core ids that are not contiguous (cores off in the BIOS): the sibling lists decide, not the numbers
        FakeSys f;
        const int pair_of[8] = {4, 5, 6, 7, 0, 1, 2, 3};   // cpus 0-3 and 4-7 are the threads of cores 0-3
        f.cpus(8, [&](int c) { return std::to_string(std::min(c, pair_of[c])) + "," + std::to_string(std::max(c, pair_of[c])); },
               [](int) { return std::pair<int, int>(0, 32768); });
        CHECK(cores_of({0, 2, 4, 6}, f.root) == std::vector<std::vector<int>>({{0, 4}, {2, 6}}));
    }
    {   // the number of a core in the machine: by package and core id over every CPU, whatever CPUs the test got
        FakeSys f;
        f.cpus(12, [](int c) { return std::to_string(c % 6) + "," + std::to_string(c % 6 + 6); },
               [](int) { return std::pair<int, int>(0, 32768); });
        CHECK(core_numbers({{4, 10}}, f.root) == std::vector<int>({-1}));          // no core ids in sysfs: not known
        const int id_of[6] = {0, 1, 4, 5, 6, 7};                                   // ids with a gap, as with cores switched off
        for (int c = 0; c < 12; c++) {
            std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            f.file(d + "core_id", std::to_string(id_of[c % 6]) + "\n");
            f.file(d + "physical_package_id", "0\n");
        }
        f.file("/sys/devices/system/cpu/cpufreq/boost", "1\n");                    // a folder that is no CPU
        CHECK(core_numbers(cores_of({4, 10}, f.root), f.root) == std::vector<int>({4}));   // a test of core 4 alone
        CHECK(core_numbers(cores_of({10, 5}, f.root), f.root) == std::vector<int>({4, 5}));
        Status st;                                                                 // the status carries them, for the display
        st.cpus = {10, 5, 4};
        status_set_topology(st, f.root);
        CHECK(st.cores == std::vector<std::vector<int>>({{0, 2}, {1}}) && st.core_number == std::vector<int>({4, 5}));
        CHECK(core_numbers(cores_of(range(12), f.root), f.root) == std::vector<int>({0, 1, 2, 3, 4, 5}));
        CHECK(core_numbers({{3}, {99}, {}}, f.root) == std::vector<int>({3, -1, -1}));
        f.file("/sys/devices/system/cpu/cpu12/topology/core_id", "0\n");            // a second package: after the first
        f.file("/sys/devices/system/cpu/cpu12/topology/physical_package_id", "1\n");
        CHECK(core_numbers({{12}, {5}}, f.root) == std::vector<int>({6, 5}));
    }
    {   // a 7950X / 9950X: two CCDs with an L3 each; a 7950X3D: the same with 96 + 32 MiB
        for (int x3d : {0, 1}) {
            FakeSys f;
            f.cpus(32, [](int c) { return std::to_string(c % 16) + "," + std::to_string(c % 16 + 16); },
                   [&](int c) { return std::pair<int, int>(c % 16 / 8, c % 16 < 8 && x3d ? 98304 : 32768); });
            Status st;
            st.cpus = range(32);
            status_set_topology(st, f.root);
            CHECK(st.cores.size() == 16);
            CHECK(st.core_ccd == std::vector<int>({0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}));
            CHECK(l3_bytes(range(32), f.root) == (x3d ? 128u : 64u) << 20);
            CHECK(l3_bytes({0, 16}, f.root) == (x3d ? 96u : 32u) << 20);
        }
    }
}

void test_sensors() {
    {   // a desktop Ryzen: Tctl and two CCDs, two DIMMs, the iGPU next to a graphics card (both amdgpu), an NVMe
        FakeSys f;
        f.file("/sys/class/hwmon/hwmon0/name", "k10temp\n");
        f.file("/sys/class/hwmon/hwmon0/temp1_label", "Tctl\n");
        f.file("/sys/class/hwmon/hwmon0/temp1_input", "71250\n");
        f.file("/sys/class/hwmon/hwmon0/temp3_label", "Tccd1\n");
        f.file("/sys/class/hwmon/hwmon0/temp3_input", "68000\n");
        f.file("/sys/class/hwmon/hwmon0/temp4_label", "Tccd2\n");
        f.file("/sys/class/hwmon/hwmon0/temp4_input", "66000\n");
        for (int slot : {3, 1}) {   // found out of order, shown by address
            std::string d = "/sys/class/hwmon/hwmon" + std::to_string(slot) + "/";
            f.file(d + "name", "spd5118\n");
            f.file(d + "temp1_input", slot == 1 ? "39500\n" : "37250\n");
            f.link(d + "device", "../../../devices/pci0000:00/i2c-4/4-005" + std::to_string(slot == 1 ? 1 : 3));
        }
        f.file("/sys/class/hwmon/hwmon4/name", "amdgpu\n");   // the graphics card: no vddnb
        f.file("/sys/class/hwmon/hwmon4/in0_label", "vddgfx\n");
        f.file("/sys/class/hwmon/hwmon4/in0_input", "800\n");
        f.file("/sys/class/hwmon/hwmon4/temp1_input", "55000\n");
        f.file("/sys/class/hwmon/hwmon5/name", "amdgpu\n");   // the iGPU
        f.file("/sys/class/hwmon/hwmon5/in0_label", "vddgfx\n");
        f.file("/sys/class/hwmon/hwmon5/in1_label", "vddnb\n");
        f.file("/sys/class/hwmon/hwmon5/in1_input", "1199\n");
        f.file("/sys/class/hwmon/hwmon5/temp1_input", "45000\n");
        Sensors s;
        s.find({0}, f.root);
        SensorValues v = s.read();
        CHECK(v.tctl == 71.25 && v.tccd == std::vector<double>({68, 66}));
        CHECK(v.dimm == std::vector<double>({39.5, 37.25}) && s.dimm_names() == std::vector<std::string>({"A2", "B2"}));
        CHECK(v.vsoc_mv == 1199 && v.igpu == 45);   // from the iGPU, not from the card
        CHECK(v.dimm_text() == "39.5/37.2C" || v.dimm_text() == "39.5/37.3C");
    }
    {   // an APU with only Tctl, no DIMM sensor (spd5118 not loaded), no iGPU hwmon, no cpufreq
        FakeSys f;
        f.file("/sys/class/hwmon/hwmon0/name", "k10temp\n");
        f.file("/sys/class/hwmon/hwmon0/temp1_label", "Tctl\n");
        f.file("/sys/class/hwmon/hwmon0/temp1_input", "50000\n");
        Sensors s;
        s.find({0, 1}, f.root);
        SensorValues v = s.read();
        CHECK(v.tctl == 50 && v.tccd.empty() && v.dimm.empty() && std::isnan(v.vsoc_mv) && std::isnan(v.igpu));
        CHECK(v.dimm_text() == "" && s.dimm_names().empty());
        CHECK(v.cpu_ghz.size() == 2 && std::isnan(v.cpu_ghz[0]) && std::isnan(v.fmax_ghz));
    }
}

// The RAM test's stop for hot DIMMs: only a DIMM that was at or above the limit 3 readings in a row trips it.
void test_dimm_guard() {
    CHECK(DimmGuard::HOLD == 3 && DIMM_LIMIT_DEFAULT_C == 85);
    {
        DimmGuard g(85);
        CHECK(g.look({66.5, 63.8}) == -1);
        CHECK(g.look({85, 63.8}) == -1 && g.look({85.2, 63.8}) == -1);   // at the limit counts
        CHECK(g.look({85.5, 64}) == 0);                                    // the third reading in a row
        CHECK(g.look({86, 64}) == 0);                                      // and it stays tripped while hot
        CHECK(g.look({84.9, 64}) == -1);
        CHECK(g.look({90, 64}) == -1);                                     // counted from the start again
    }
    {   // one wrong reading does not stop the test, and neither do two
        DimmGuard g(85);
        CHECK(g.look({255.8, 40}) == -1 && g.look({40, 40}) == -1 && g.look({99, 40}) == -1 && g.look({99, 40}) == -1);
        CHECK(g.look({40, 40}) == -1);
    }
    {   // a reading that failed counts neither way
        DimmGuard g(85);
        CHECK(g.look({NAN, 86}) == -1 && g.look({NAN, NAN}) == -1 && g.look({NAN, 86}) == -1);
        CHECK(g.look({NAN, 86}) == 1);
        CHECK(g.look({NAN, NAN}) == -1);   // no reading: no DIMM to name, and the count is kept
        CHECK(g.look({50, 86}) == 1);
    }
    {   // every DIMM is counted for itself, the hottest one is named, and a sensor may appear late
        DimmGuard g(85);
        CHECK(g.look({86}) == -1 && g.look({86, 90}) == -1 && g.look({86, 90}) == 0);
        CHECK(g.look({86, 90}) == 1);
    }
    {   // off, and no sensors
        DimmGuard off(0), none(85);
        for (int i = 0; i < 5; i++) CHECK(off.look({120, 120}) == -1 && none.look({}) == -1);
        CHECK(off.limit_c() == 0 && none.limit_c() == 85);
    }
}

// The power is the energy counter's increase over the time between two readings.
void test_power() {
    auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(120)); };
    const std::string zone = "/sys/class/powercap/intel-rapl:0/";
    FakeSys f;
    f.file(zone + "name", "package-0\n");
    f.file(zone + "max_energy_range_uj", "65532610987\n");
    f.file(zone + "energy_uj", "65530000000\n");
    f.file("/sys/class/powercap/intel-rapl:0:0/name", "core\n");   // part of the package: not added to it
    f.file("/sys/class/powercap/intel-rapl:0:0/energy_uj", "1\n");
    Sensors s;
    s.find({}, f.root);
    CHECK(s.found() == "CPU power");
    double t0 = now_s();
    CHECK(std::isnan(s.read().power_w));                            // one reading says nothing yet
    f.file(zone + "energy_uj", "65532610986\n");                    // 2.610986 J more
    CHECK(std::isnan(s.read().power_w));                            // at once after the last one: not measured
    wait();
    double w = s.read().power_w, longest = now_s() - t0;
    CHECK(w <= 2.610986 / 0.1 && w >= 2.610986 / longest);
    CHECK(s.read().power_w == w);                                   // read again at once: the last result
    f.file(zone + "energy_uj", "1999999\n");                        // the counter wrapped: 2 J
    t0 = now_s();
    wait();
    w = s.read().power_w;
    CHECK(w > 0 && w <= 2.1 / 0.1);
    SensorValues m;
    m.keep_max(s.read());
    CHECK(m.power_w == w && std::isnan(m.vsoc_min_mv));             // no SoC sensor here
    for (double mv : {1189.0, 1170.0, (double)NAN, 1194.0}) {       // the lowest counts; a reading that failed does not
        SensorValues now;
        now.vsoc_mv = mv;
        m.keep_max(now);
    }
    CHECK(m.vsoc_min_mv == 1170 && m.power_w == w);
    f.file(zone + "energy_uj", "5\n");                              // reset, not wrapped: 65 kJ in 0.1 s is no power
    wait();
    CHECK(std::isnan(s.read().power_w));

    FakeSys g;                                                      // what a user without root sees
    g.file(zone + "name", "package-0\n");
    g.file(zone + "energy_uj", "1\n");
    if (geteuid() != 0 && chmod((g.root + zone + "energy_uj").c_str(), 0) == 0) {
        Sensors u;
        u.find({}, g.root);
        SensorValues v = u.read();
        CHECK(std::isnan(v.power_w) && v.power_root_only && u.found() == "CPU power (only root can read it)");
    }
}

// What the end of a storm process means: only crashes and errors count; the stop that ends the test, the
// out-of-memory killer and a child without memory do not.
void test_classify_child_exit() {
    auto exited = [](int code) { return code << 8; };   // the wait status of a process that called exit(code)
    ChildReport compute {}, memory {};
    compute.kind = REPORT_COMPUTE;
    memory.kind = REPORT_MEMORY;
    for (bool stopping : {false, true}) {
        for (int sig : {SIGINT, SIGTERM, SIGHUP}) CHECK(classify_child_exit(sig, nullptr, stopping) == ChildExit::STOPPED);
        CHECK(classify_child_exit(SIGSEGV, nullptr, stopping) == ChildExit::CRASHED);
        CHECK(classify_child_exit(SIGILL, &compute, stopping) == ChildExit::CRASHED);
        CHECK(classify_child_exit(exited(0), nullptr, stopping) == ChildExit::CLEAN);
        CHECK(classify_child_exit(exited(CHILD_ERROR_EXIT), &compute, stopping) == ChildExit::COMPUTE_ERROR);
        CHECK(classify_child_exit(exited(CHILD_ERROR_EXIT), &memory, stopping) == ChildExit::OTHER_ERROR);
        CHECK(classify_child_exit(exited(CHILD_ERROR_EXIT), nullptr, stopping) == ChildExit::OTHER_ERROR);
        CHECK(classify_child_exit(exited(CHILD_NO_MEMORY_EXIT), nullptr, stopping) == ChildExit::NO_MEMORY);
        for (int code : {1, 2, 127, 255}) CHECK(classify_child_exit(exited(code), nullptr, stopping) == ChildExit::UNEXPECTED_EXIT);
    }
    CHECK(classify_child_exit(SIGKILL, nullptr, false) == ChildExit::KILLED);   // the out-of-memory killer
    CHECK(classify_child_exit(SIGKILL, nullptr, true) == ChildExit::STOPPED);   // this program, at the end
}

// ---------------------------------------------------------------- hang detection

void test_proc_stat() {
    ProcLook l;
    // a real line of a storm process, with a comm that holds a space and a parenthesis
    const char *line = "2667884 (grat (x) y) R 2667860 2667860 7890 34816 2667860 4194304 120 0 0 0 31 2 0 0 20 0 1 0 "
                       "123456 1234567 300 18446744073709551615 1 1 0 0 0 0 0 0 0 0 0 0 17 7 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
    CHECK(parse_proc_stat(line, 100, l) && l.state == 'R' && std::fabs(l.cpu_s - 0.33) < 1e-9 && l.processor == 7);
    CHECK(!parse_proc_stat("2667884 (gratwanderung) S 1 2 3", 100, l));   // cut short
    CHECK(!parse_proc_stat("no stat line", 100, l));
    // this process: running, a CPU it may use
    CHECK(read_proc_stat("/proc/self/stat", l) && l.state == 'R' && l.processor >= 0 && l.cpu_s >= 0);
    CHECK(!read_proc_stat("/proc/0/stat", l));
}

void test_silent_cpus() {
    auto r = cpu_times("cpu  9 9 9 9 9 9 9 9 0 0\ncpu0 1 2 3 4 5 6 7 8 100 100\ncpu11 10 0 0 90 0 0 0 0 0 0\nintr 5 cpu3\n");
    CHECK(r.size() == 2 && r[0].all == 36 && r[11].all == 100);      // without the sum of all and the guests' time
    CHECK(r[0].idle == 9 && r[11].idle == 90 && cpu_times("").empty());
    SilentCpus w;
    CHECK(w.look({{0, 10}, {5, 10}, {11, 10}}, 1.0).silent.empty());
    CHECK(w.look({{0, 30}, {5, 10}, {11, 30}}, 1.2).silent.empty());                 // 0.2 s are too short
    auto n = w.look({{0, 50}, {5, 10}, {11, 30}}, 1.4);
    CHECK(n.silent == std::vector<int>({5}) && n.back.empty() && std::fabs(n.for_s - 0.4) < 1e-9);
    n = w.look({{0, 70}, {5, 10}, {11, 30}}, 1.6);
    CHECK(n.silent == std::vector<int>({11}));                                       // each is said once
    n = w.look({{0, 90}, {5, 10}, {11, 31}}, 1.8);
    CHECK(n.silent.empty() && n.back == std::vector<int>({11}));
    // a look that comes 5 s late finds the living CPUs moved on: no false alarm
    n = w.look({{0, 590}, {5, 10}, {11, 531}}, 6.8);
    CHECK(n.silent.empty() && n.back.empty());
    CHECK(!cpu_times(read_cpu_lines()).empty());                     // this machine's
}

void test_suspicion() {
    Suspicion s;
    CHECK(!s.look(true, 10, 2, 3) && !s.look(true, 11, 2, 3));
    CHECK(s.look(true, 12, 2, 3));                                   // three looks over 2 s
    s = Suspicion();
    CHECK(!s.look(true, 10, 2, 3) && !s.look(true, 11, 2, 3) && !s.look(false, 12, 2, 3));   // cleared: starts over
    CHECK(!s.look(true, 13, 2, 3) && !s.look(true, 14, 2, 3) && s.look(true, 15, 2, 3));
    s = Suspicion();
    for (int i = 0; i < 10; i++) CHECK(!s.look(true, 10 + i * 0.1, 2, 3));   // many looks, but not yet 2 s
    CHECK(s.look(true, 12, 2, 3));
}

// The decisions of the hang watch from times and CPU times alone.
void test_hang_decisions() {
    const HangLimits l;
    CHECK(child_plan_s(8, 0) == 0.008 && std::fabs(child_plan_s(300, 256) - 0.556) < 1e-12);
    // overdue: max(2 s, 20 x plan)
    CHECK(!child_overdue(0.008, 1.9, l) && child_overdue(0.008, 2.1, l));
    CHECK(!child_overdue(0.556, 11, l) && child_overdue(0.556, 11.2, l));

    auto look = [](char state, double cpu) {
        ProcLook p;
        p.state = state;
        p.cpu_s = cpu;
        p.processor = 3;
        return p;
    };
    const double plan = 0.008;
    // on time: never a sign, whatever /proc says
    CHECK(child_hang_sign(plan, 1.5, look('R', 1.4), 0.4, 1, l) == HangSign::NONE);
    CHECK(child_hang_sign(plan, 1.5, look('S', 0.0), 0.0, 1, l) == HangSign::NONE);
    // spinning: overdue and had max(1 s, 5 x plan) of CPU time
    CHECK(child_hang_sign(plan, 3, look('R', 1.0), 0.1, 1, l) == HangSign::SPINNING);
    CHECK(child_hang_sign(0.556, 12, look('R', 2.7), 1.7, 1, l) == HangSign::NONE);       // 5 x 0.556 s not reached
    CHECK(child_hang_sign(0.556, 12, look('R', 2.8), 1.8, 1, l) == HangSign::SPINNING);
    // waiting for a CPU on a loaded machine: runnable, little CPU time, also none at all since the last look
    CHECK(child_hang_sign(plan, 6, look('R', 0.3), 0.3, 1, l) == HangSign::NONE);
    CHECK(child_hang_sign(plan, 6, look('R', 0.3), 0.2, 1, l) == HangSign::NONE);
    // sleeping: asleep and gaining less than half of the time between the looks
    CHECK(child_hang_sign(plan, 3, look('S', 0.01), 0.01, 1, l) == HangSign::SLEEPING);
    CHECK(child_hang_sign(plan, 3, look('D', 0.3), 0.0, 1, l) == HangSign::SLEEPING);
    CHECK(child_hang_sign(plan, 3, look('S', 0.6), 0.0, 1, l) == HangSign::NONE);         // it was running
    CHECK(child_hang_sign(plan, 3, look('S', 0.01), -1, 0, l) == HangSign::NONE);         // the first look
    // ended (not reaped yet) or stopped on purpose
    for (char st : {'Z', 'X', 'T', 't'}) CHECK(child_hang_sign(plan, 30, look(st, 5), 5, 1, l) == HangSign::NONE);

    // workers: still for 5 s, 2 s of CPU time in that time, and given work
    CHECK(worker_stalled(5, 2, true, l));
    CHECK(!worker_stalled(4.9, 4.9, true, l));   // not long enough
    CHECK(!worker_stalled(60, 1.9, true, l));    // preempted: hardly any CPU time
    CHECK(!worker_stalled(60, 60, false, l));    // never given work
    const HangLimits s = HangLimits::selftest();
    CHECK(s.confirm_looks == l.confirm_looks && s.stall_s < 1 && s.min_wall_s < 1 && s.wall_factor == l.wall_factor);
}

// `unit --time-kernels`: microseconds per unit of every kernel on this thread (not a test)
int time_kernels() {
    kernels_init();
    kernels_use_dram_buffer(l3_bytes(allowed_cpus()));   // as the CPU test runs the fftdram kernel
    KernelScratch scratch;
    for (int k = 0; k < K_COMPUTE; k++) {
        run_kernel((Kernel)k, scratch);
        double t0 = now_s();
        int n = 0;
        while (now_s() - t0 < 0.3) { run_kernel((Kernel)k, scratch); n++; }
        printf("%-7s %7.1f us per unit\n", kernel_names[k], (now_s() - t0) / n * 1e6);
    }
    return 0;
}

const struct {
    const char *name;
    void (*fn)();
} tests[] = {
    {"duration", test_duration},   {"numbers", test_numbers},   {"cpu list", test_cpu_list},
    {"waits", test_waits},   {"selftest verdict", test_selftest_verdict},
    {"exit code", test_final_exit_code},   {"kernel command line", test_redact_cmdline},
    {"a bad block is reported fast", test_bad_block_is_fast},
    {"patterns", test_patterns},   {"reference results are stable", test_reference_stable},
    {"random line order", test_line_order},   {"mirror restores the block", test_mirror_restores},
    {"clean memory gives no error", test_clean_memory},   {"injection matrix", test_injection_matrix},
    {"the first memory error keeps its phase", test_first_memory_error_keeps_its_phase},
    {"text in the status file", test_json_escape},   {"display: size", test_display_fits},   {"display: content", test_display_shows},
    {"operation and pattern pairs", test_operation_pattern_pairs},
    {"bigmul multiplies", test_bigmul_product},   {"fft kernels square", test_fft_squares},
    {"kernels notice bit flips", test_kernels_notice_bit_flips},
    {"fftdram reads the same digits everywhere", test_fftdram_buffer},
    {"scheduler covers every phase and core", test_scheduler_covers_everything},
    {"rounds of the transition phase", test_transition_rounds},
    {"phase table", test_phase_table},   {"end of a storm process", test_classify_child_exit},
    {"proc stat", test_proc_stat},   {"silent cpus", test_silent_cpus},   {"suspicion", test_suspicion},   {"hang decisions", test_hang_decisions},
    {"command line", test_parse_options},   {"command line: --storm", test_storm_option},   {"command line: ram", test_ram_options},
    {"topology", test_topology},   {"sensors", test_sensors},
    {"power", test_power},   {"dimm guard", test_dimm_guard},
};

}   // namespace

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--render")) return print_frame(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "--time-kernels")) return time_kernels();
    if (argc > 2 && (!strcmp(argv[1], "--status-crash") || !strcmp(argv[1], "--status-crash-then-snapshot"))) {
        // a snapshot, then what the crash handler writes over it (signal 11 on cpu 3)
        StatusFile f;
        if (!f.open(argv[2])) return 2;
        Status s;
        s.version = "0.1.0";
        s.test = "cpu";
        s.cpus = {0, 1, 2, 3};
        s.phase = "storm \"quoted\"";
        if (!f.write(s, false)) return 2;
        StatusFile::write_crashed(11, 3);
        // the thread that writes a snapshot every second runs on until the process ends: its next one must not
        // replace the crash (with --status-crash-then-snapshot; it did, once in 33 crashes of the engine)
        if (!strcmp(argv[1], "--status-crash-then-snapshot") && !f.write(s, false)) return 2;
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--status-json")) {
        print_status_samples();
        return 0;
    }
    for (auto &t : tests) {
        if (argc > 1 && !strstr(t.name, argv[1])) continue;
        int before = g_failed;
        t.fn();
        printf("%-4s %s\n", g_failed == before ? "ok" : "FAIL", t.name);
    }
    printf("unit tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
