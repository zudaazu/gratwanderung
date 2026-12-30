// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// DRAM stability test, written for DDR5 on Zen 4 / Zen 5; the method is in docs/METHOD.md. It is inspired by the test
// methods of TestMem5 and the anta777 DDR5 configurations for it; no code of either is used. In cycle c every block
// still holds the pattern written in cycle c-1: one operation runs on that data, then the block is checked once more
// and rewritten with cycle c's pattern (non-temporal stores, so the next read comes from DRAM, not from the cache).
#include "ram_test.hpp"

#include "log.hpp"
#include "memtest.hpp"
#include "sensors.hpp"
#include "status.hpp"
#include "ui.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

#include <sys/mman.h>
#include <sys/resource.h>

namespace {

constexpr double GiB = 1024.0 * 1024 * 1024;

struct Worker {
    MemCtx ctx;
    void *map = nullptr;           // holds mem
    size_t map_bytes = 0;
    uint64_t *mem = nullptr;
    size_t lines = 0, block_lines = 0, nblocks = 0;
    uint64_t seed = 0;
    std::vector<double> written;   // when each block was last written
    unsigned opn[OP_COUNT] = {0};
    std::atomic<uint64_t> op_ns[OP_COUNT], op_bytes[OP_COUNT];
    std::atomic<bool> locked{false};   // by the worker; read by the controller once all are ready
    std::atomic<uint64_t> cycle{0}, block{0};
    std::thread th;
};

class RamTest {
public:
    // the selftest runs for 2 s on a few MiB: it heats nothing
    RamTest(const RamOptions &o, const Sensors &sensors)
        : o_(o), sensors_(sensors), guard_(o.selftest ? 0 : o.dimm_limit_c) {}
    ~RamTest() {
        for (auto &w : ws_)
            if (w->map) munmap(w->map, w->map_bytes);
    }
    TestResult run();

private:
    void step(Worker &w, size_t b, uint64_t c, const Pat &prev, const Pat &cur);
    void worker_main(Worker *wp);
    void monitor_main();
    int huge_page_share();
    void fill_status(Status &st, const SensorValues &now, double gb_per_s);
    struct Cycles { uint64_t least, most; };
    Cycles cycles() const;                  // of the slowest and of the fastest worker
    // the parts of run()
    bool plan_memory();
    SensorValues log_header();
    bool make_workers();
    void log_summary(const TestResult &res);
    void judge_faults(TestResult &res);

    RamOptions o_;
    const Sensors &sensors_;
    MemReport report_;
    std::vector<std::unique_ptr<Worker>> ws_;
    std::atomic<int> ready_{0};
    double t_start_ = 0, duration_ = 0, tested_gib_ = 0;
    int locked_ = 0;
    std::atomic<int> huge_pct_{-1};         // -1 = not measured yet
    SensorValues sensors_max_;              // monitor thread only
    DimmGuard guard_;                       // monitor thread only
    std::atomic<bool> too_hot_{false};
    Status topology_;                       // cores and core_ccd, filled once

    // faults made on purpose, all by worker 0 in the order of the list
    std::vector<std::unique_ptr<MemInject>> inject_;
    size_t inject_next_ = 0;                // worker 0 only
    std::atomic<bool> inject_finished_{false};

    size_t slice_ = 0, block_ = 0;          // bytes per thread, and per block
    double total_gib_ = 0, available_gib_ = 0;   // of the machine, when the test started
};

void RamTest::step(Worker &w, size_t b, uint64_t c, const Pat &prev, const Pat &cur) {
    uint64_t *base = w.mem + b * w.block_lines * 8;
    size_t n = std::min(w.block_lines, w.lines - b * w.block_lines);
    double age = now_s() - w.written[b];
    int op = ram_op(c, b);
    unsigned var = w.opn[op]++;
    double t0 = now_s();
    uint64_t b0 = w.ctx.bytes.load(std::memory_order_relaxed);

    MemInject *inj = nullptr;
    if (&w == ws_[0].get() && inject_next_ < inject_.size() && c >= o_.inject[inject_next_].second
        && op == op_of_check(inject_[inject_next_]->check)) {
        inj = inject_[inject_next_].get();
        inj->armed.store(true);
        w.ctx.inject = inj;
    }
    mem_block_op(w.ctx, base, n, op, var, prev, cur, age);
    if (inj) {
        w.ctx.inject = nullptr;
        if (inj->done.load()) {
            logline(true, "fault made on purpose for the check `%s`: flipped bit %d of the word at %p (cycle %llu, cpu %d)",
                    check_names[inj->check], inj->bit, (void *)inj->word, (unsigned long long)c, w.ctx.cpu);
            if (++inject_next_ == inject_.size()) inject_finished_.store(true);
        }
    }

    w.written[b] = now_s();
    w.op_ns[op].fetch_add((uint64_t)((w.written[b] - t0) * 1e9), std::memory_order_relaxed);
    w.op_bytes[op].fetch_add(w.ctx.bytes.load(std::memory_order_relaxed) - b0, std::memory_order_relaxed);
}

void RamTest::worker_main(Worker *wp) {
    Worker &w = *wp;
    crash_stack_for_this_thread();
    pin_to(w.ctx.cpu);
    // first touch (and lock) from the owning core
    w.locked.store(mlock(w.mem, w.lines * MEM_LINE) == 0);
    w.mem[0] = 0;
    ready_.fetch_add(1);
    Pat cur = cycle_pat(0, w.seed);
    for (size_t b = 0; b < w.nblocks && !stopping(); b++) {
        w.block.store(b);
        mem_fill(w.ctx, w.mem + b * w.block_lines * 8, std::min(w.block_lines, w.lines - b * w.block_lines), cur);
        w.written[b] = now_s();
    }
    for (uint64_t c = 1; !stopping(); c++) {
        Pat prev = cur;
        cur = cycle_pat(c, w.seed);
        w.cycle.store(c);
        for (size_t b = 0; b < w.nblocks && !stopping(); b++) {
            w.block.store(b);
            step(w, b, c, prev, cur);
        }
    }
}

RamTest::Cycles RamTest::cycles() const {
    Cycles c = {UINT64_MAX, 0};
    for (auto &w : ws_) {
        const uint64_t at = w->cycle.load(std::memory_order_relaxed);
        c.least = std::min(c.least, at);
        c.most = std::max(c.most, at);
    }
    return ws_.empty() ? Cycles{0, 0} : c;
}

void RamTest::fill_status(Status &st, const SensorValues &now, double gb_per_s) {
    fill_common_status(st, o_, "ram", t_start_, duration_, topology_, sensors_, now, sensors_max_);
    st.mix = "";
    st.errors = st.memory_errors = report_.errors.load();
    st.errors_by_cpu = report_.by_cpu();
    std::vector<MemError> first = report_.first_errors();
    if (!first.empty()) {
        st.has_first_error = true;
        st.first_error.at_s = first[0].at - t_start_;
        st.first_error.kind = "memory";
        st.first_error.cpu = first[0].cpu;
        st.first_error.phase = check_names[first[0].check];
        st.first_error.text = report_.first_text();
    }
    st.has_ram = true;
    RamStatus &r = st.ram;
    const Cycles at = cycles();
    double ns[OP_COUNT] = {0}, total_ns = 0;
    for (auto &w : ws_)
        for (int o = 0; o < OP_COUNT; o++) {
            ns[o] += (double)w->op_ns[o].load(std::memory_order_relaxed);
            total_ns += (double)w->op_ns[o].load(std::memory_order_relaxed);
        }
    r.tested_gib = tested_gib_;
    r.locked = locked_ == (int)ws_.size();
    r.huge_pages_pct = huge_pct_.load();
    r.dimm_limit_c = sensors_.dimm_names().empty() ? 0 : guard_.limit_c();
    r.cycles = at.least;
    r.gb_per_s = gb_per_s;
    r.writing = pat_name(cycle_pat(at.most, 0));
    st.phase = "cycle " + std::to_string(at.most) + ", writing " + r.writing;
    r.transient = report_.transient.load();
    r.persistent = report_.persistent.load();
    r.changing = report_.changing.load();
    for (int o = 0; o < OP_COUNT; o++) r.op_share.push_back({op_names[o], total_ns > 0 ? 100 * ns[o] / total_ns : 0.0});
    for (int t = 0; t < T_COUNT; t++)
        if (report_.by_check[t].load()) r.by_test.push_back({check_names[t], report_.by_check[t].load()});
    for (int l = 0; l < 32; l++)
        if (report_.by_dq[l].load()) r.by_dq.push_back({l, report_.by_dq[l].load()});
}

// -1 when it cannot be read. With 4 KiB pages random and stride spend their time on page table walks, not on the DIMMs.
int RamTest::huge_page_share() {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "AnonHugePages: %ld kB", &kb) == 1) break;
    fclose(f);
    if (kb < 0 || tested_gib_ <= 0) return -1;
    return (int)std::min(100.0, (double)kb / (tested_gib_ * 1048576.0) * 100 + 0.5);
}

void RamTest::monitor_main() {
    crash_stack_for_this_thread();
    uint64_t last = 0;
    int tick = 0;
    double next = now_s() + 1, tlast = now_s();
    while (sleep_until(next)) {
        next += 1;
        uint64_t bytes = 0;
        for (auto &w : ws_) bytes += w->ctx.bytes.load(std::memory_order_relaxed);
        const Cycles at = cycles();
        SensorValues now = sensors_.read();
        sensors_max_.keep_max(now);
        report_.set_dimm_text(now.dimm_text());
        if (at.least >= 1 && (huge_pct_.load() < 0 || tick % 60 == 59)) {   // once all memory was written, then every minute
            int pct = huge_page_share();
            if (huge_pct_.exchange(pct) < 0 && pct >= 0) {
                logline(true, "huge pages back %d %% of the memory under test", pct);
                if (pct < 90)
                    logline(true, "note: below 90 %%: the test is slower and less hard on the DIMMs. Free memory is "
                                  "fragmented; a reboot helps, or `echo 1 | sudo tee /proc/sys/vm/compact_memory`.");
            }
        }
        double t = now_s(), gb_per_s = (double)(bytes - last) / (t - tlast) / 1e9;
        bool dashboard = o_.ui && o_.ui->dashboard();
        ++tick;   // on its own: inside the condition the display kept it at 0
        logline(!dashboard && tick % o_.print_every == 0,
                "HB %6.1f GB/s cycle=%llu..%llu writing %-9s err=%llu (transient %llu, persistent %llu) | %s", gb_per_s,
                (unsigned long long)at.least, (unsigned long long)at.most, pat_name(cycle_pat(at.most, 0)),
                (unsigned long long)report_.errors.load(), (unsigned long long)report_.transient.load(),
                (unsigned long long)report_.persistent.load(), now.text().c_str());
        publish_second(o_, [&](Status &st) { fill_status(st, now, gb_per_s); });
        last = bytes;
        tlast = t;
        stop_on_error_check(o_, report_.errors.load());
        int hot = guard_.look(now.dimm);
        if (hot >= 0 && !stopping()) {
            const std::vector<std::string> &names = sensors_.dimm_names();
            const size_t i = (size_t)hot;
            std::string name = i < names.size() && !names[i].empty() ? names[i] : std::to_string(i);
            logline(true, "!!! DIMM %s TOO HOT: %.1f C, the limit is %g C (--dimm-limit). The test stops here: no pass, and "
                          "no error of the memory. Give the DIMMs more air (a fan over them), then run it again.",
                    name.c_str(), now.dimm[i], guard_.limit_c());
            too_hot_.store(true);
            request_stop();
        }
    }
}

// How much memory is tested, in slices (one per thread) of blocks. False (said) when that is too much or too little.
bool RamTest::plan_memory() {
    total_gib_ = (double)meminfo_kb("MemTotal") * 1024.0 / GiB;
    available_gib_ = (double)meminfo_kb("MemAvailable") * 1024.0 / GiB;
    const int n = (int)o_.cpus.size();
    double gib = o_.mem_gib;
    if (o_.selftest && gib < 0) gib = n * 16.0 / 1024;   // 16 MiB per thread: 4 blocks each
    if (gib < 0) gib = available_gib_ - std::max(1.5, total_gib_ * 0.06);
    if (!o_.selftest && gib > available_gib_) {
        setup_error(o_.ui, "--mem %.1f GiB is more than the available memory (%.1f GiB)", gib, available_gib_);
        return false;
    }
    slice_ = gib > 0 ? (size_t)(gib * GiB / n) / MEM_HUGE * MEM_HUGE : 0;
    if (slice_ < 4 * MEM_HUGE) {
        setup_error(o_.ui, "not enough memory for the RAM test: %.2f GiB for %d threads (need 8 MiB per thread)", gib, n);
        return false;
    }
    // The blocks in flight (one per thread) must be at least 4 times the L3 cache, or part of a re-read comes from
    // the cache.
    block_ = std::max<size_t>(32u << 20, (4 * l3_bytes(o_.cpus) / (size_t)n + MEM_HUGE - 1) / MEM_HUGE * MEM_HUGE);
    if (slice_ < 4 * block_) block_ = std::max(MEM_HUGE, slice_ / 4 / MEM_HUGE * MEM_HUGE);
    tested_gib_ = (double)slice_ * n / GiB;
    return true;
}

SensorValues RamTest::log_header() {
    const size_t n = o_.cpus.size(), l3 = l3_bytes(o_.cpus);
    logline(true, "gratwanderung %s  test=ram%s duration=%s seed=0x%llx cpus=%s (%zu threads) mem=%.2fGiB "
                  "(%zu MiB per thread, blocks of %zu MiB) log=%s",
            o_.version.c_str(), o_.selftest ? " (selftest)" : "",
            o_.selftest ? "-" : duration_ > 0 ? (std::to_string((long)duration_) + "s").c_str() : "until Ctrl-C",
            (unsigned long long)o_.seed, cpu_list_str(o_.cpus).c_str(), n, tested_gib_, slice_ >> 20, block_ >> 20,
            o_.log_path.c_str());
    logline(true, "cpu: %s, L3 %zu MiB; memory: %.1f GiB total, %.1f GiB available", cpuinfo("model name").c_str(), l3 >> 20,
            total_gib_, available_gib_);
    const SensorValues first = log_machine(o_, duration_, sensors_, report_);
    if (sensors_.dimm_names().empty())
        logline(true, "note: no DIMM temperature sensor (DDR5: load the spd5118 driver, `sudo modprobe spd5118`)%s",
                guard_.limit_c() > 0 ? ": the test cannot stop when a DIMM gets too hot" : "");
    else if (guard_.limit_c() > 0)
        logline(true, "the test stops when a DIMM reaches %g C (--dimm-limit)", guard_.limit_c());
    else if (!o_.selftest)
        logline(true, "note: --dimm-limit 0: the test does not stop when a DIMM gets too hot");
    if (!o_.selftest && n * block_ < 4 * l3)
        logline(true, "note: the memory under test is small: the blocks in flight (%zu MiB) are less than 4x the L3 cache "
                      "(%zu MiB), so part of the re-reads comes from the cache. Give more memory with --mem.",
                (n * block_) >> 20, l3 >> 20);
    return first;
}

// False (said) without the memory.
bool RamTest::make_workers() {
    for (size_t i = 0; i < o_.cpus.size(); i++) {
        auto w = std::make_unique<Worker>();
        w->ctx.cpu = o_.cpus[i];
        w->ctx.rng = Rng(o_.seed * 131 + (uint64_t)i + 1);
        w->ctx.report = &report_;
        w->ctx.writes = (MemWrites)o_.writes;
        w->seed = mix64(o_.seed + 7777 + (uint64_t)i);
        for (int o = 0; o < OP_COUNT; o++) { w->op_ns[o].store(0); w->op_bytes[o].store(0); }
        void *p = mmap(nullptr, slice_ + MEM_HUGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            setup_error(o_.ui, "cannot map %zu MiB of memory under test: %s", slice_ >> 20, strerror(errno));
            return false;
        }
        uintptr_t al = ((uintptr_t)p + MEM_HUGE - 1) / MEM_HUGE * MEM_HUGE;   // 2 MiB aligned: transparent huge pages
        madvise((void *)al, slice_, MADV_HUGEPAGE);
        madvise(p, slice_ + MEM_HUGE, MADV_DONTDUMP);   // no core dump of the whole memory
        w->map = p;
        w->map_bytes = slice_ + MEM_HUGE;
        w->mem = (uint64_t *)al;
        w->lines = slice_ / MEM_LINE;
        w->block_lines = block_ / MEM_LINE;
        w->nblocks = (w->lines + w->block_lines - 1) / w->block_lines;
        w->written.assign(w->nblocks, 0.0);
        ws_.push_back(std::move(w));
    }
    return true;
}

void RamTest::log_summary(const TestResult &res) {
    auto u = [](uint64_t v) { return (unsigned long long)v; };
    uint64_t bytes = 0;
    for (auto &w : ws_) bytes += w->ctx.bytes.load();
    const std::string hottest = sensors_max_.dimm_text();
    logline(true, "DONE errors=%llu (transient %llu, persistent %llu, changing %llu) cycles=%llu data=%.0f GB "
                  "tested=%.2f GiB locked=%s huge pages=%s DIMM max=%s",
            u(res.errors), u(report_.transient.load()), u(report_.persistent.load()), u(report_.changing.load()),
            u(cycles().least), (double)bytes / 1e9, tested_gib_, locked_ == (int)ws_.size() ? "yes" : "no",
            huge_pct_.load() < 0 ? "?" : (std::to_string(huge_pct_.load()) + "%").c_str(), hottest.empty() ? "?" : hottest.c_str());
    log_run_notes(sensors_max_);
    if (too_hot_.load())
        logline(true, "stopped after %.0f min by the DIMM temperature limit of %g C: no pass (exit code %d)",
                (now_s() - t_start_) / 60, guard_.limit_c(), (int)(res.errors ? EXIT_ERRORS : EXIT_TOO_HOT));

    std::string ops;
    double ns[OP_COUNT] = {0}, op_bytes[OP_COUNT] = {0}, total_ns = 0;
    for (auto &w : ws_)
        for (int o = 0; o < OP_COUNT; o++) {
            ns[o] += (double)w->op_ns[o].load();
            op_bytes[o] += (double)w->op_bytes[o].load();
            total_ns += (double)w->op_ns[o].load();
        }
    for (int o = 0; o < OP_COUNT; o++) {
        char x[80];
        snprintf(x, sizeof x, " %s %.0f%% %.1fGB/s", op_names[o], total_ns > 0 ? 100 * ns[o] / total_ns : 0.0,
                 ns[o] > 0 ? op_bytes[o] / ns[o] * (double)ws_.size() : 0.0);
        ops += x;
    }
    logline(true, "time share and speed (incl. the check+rewrite) per block operation:%s", ops.c_str());

    if (!res.errors) return;
    std::string by_test, by_dq, by_cpu;
    for (int t = 0; t < T_COUNT; t++)
        if (report_.by_check[t]) by_test += std::string(" ") + check_names[t] + "=" + std::to_string(report_.by_check[t].load());
    for (int l = 0; l < 32; l++)
        if (report_.by_dq[l]) by_dq += " " + std::to_string(l) + ":" + std::to_string(report_.by_dq[l].load());
    for (auto &e : report_.by_cpu()) by_cpu += " cpu" + std::to_string(e.first) + "=" + std::to_string(e.second);
    logline(true, "errors by test:%s", by_test.c_str());
    logline(true, "failed bits by DQ lane (bit %% 32):%s", by_dq.c_str());
    logline(true, "errors by the CPU that read the bad word:%s", by_cpu.c_str());
    logline(true, "addresses: %zu distinct, %zu failed more than once (repeats at one address: weak cell)",
            report_.distinct_addresses(), report_.repeated_addresses());
}

// Each fault made on purpose must be reported exactly once, by its check, at its word and bit.
void RamTest::judge_faults(TestResult &res) {
    const std::vector<MemError> errs = report_.first_errors();
    for (auto &inj : inject_) {
        int hits = 0;
        for (auto &e : errs)
            hits += inj->done.load() && e.addr == inj->word && e.check == inj->check && (e.want ^ e.got) == 1ULL << inj->bit;
        res.faults_made++;
        res.faults_found += hits == 1;
        if (!o_.selftest) continue;
        char what[80];
        snprintf(what, sizeof what, "flipped bit for the RAM check `%s`", check_names[inj->check]);
        logline(true, "selftest: %-58s %s", what, hits == 1 ? "found" : !inj->done.load() ? "NOT MADE" : "NOT FOUND");
    }
    if (o_.selftest && res.errors != (uint64_t)res.faults_made) {
        logline(true, "selftest: %llu errors were reported for %d faults", (unsigned long long)res.errors, res.faults_made);
        res.faults_found = std::min(res.faults_found, res.faults_made - 1);
    }
}

TestResult RamTest::run() {
    TestResult res;
    const int n = (int)o_.cpus.size();
    t_start_ = now_s();
    topology_.cpus = o_.cpus;
    status_set_topology(topology_);
    arm_crash_status(o_, "ram", t_start_, topology_, sensors_);
    rlimit rl = {RLIM_INFINITY, RLIM_INFINITY};
    setrlimit(RLIMIT_MEMLOCK, &rl);   // works as root; otherwise mlock fails above the limit
    duration_ = o_.duration;
    if (o_.selftest) {
        duration_ = 20;               // the limit; it ends as soon as every fault was made
        o_.inject.clear();
        for (int t = 0; t < T_COUNT; t++) o_.inject.push_back({t, (uint64_t)(2 + t)});
    }
    for (auto &e : o_.inject) {
        inject_.push_back(std::make_unique<MemInject>());
        inject_.back()->check = e.first;
    }
    res.exit_code = EXIT_NO_START;    // until the test has run
    if (!plan_memory()) return res;
    const SensorValues first = log_header();
    if (!make_workers()) return res;

    double t0 = now_s();
    if (o_.ui) {   // locking all memory can take a while
        Status st;
        fill_status(st, first, 0);
        st.phase = "preparing memory: " + std::to_string((long)(tested_gib_ * 1024)) + " MiB, first touch and lock";
        o_.ui->draw(st);
    }
    for (auto &w : ws_) w->th = std::thread(&RamTest::worker_main, this, w.get());
    while (ready_.load() < n && sleep_for(0.02)) {}
    for (auto &w : ws_) locked_ += w->locked;
    logline(true, "memory ready in %.1fs: %d of %d slices locked%s", now_s() - t0, locked_, n,
            locked_ == n ? "" : " -- NOT locked: the kernel may move part of it to swap/zram, so less of the DIMMs is"
                                " tested (run as root)");
    logline(true, "physical addresses in error reports: %s", report_.phys(ws_[0]->mem) != 0 ? "yes" : "no (run as root)");

    {   // A first snapshot at once: a crash in the first second leaves a status file.
        // Before the monitor thread starts, which is the only other reader of the sensors.
        Status st;
        fill_status(st, sensors_.read(), 0);
        if (o_.status) o_.status->write(st, false);
        if (o_.ui) o_.ui->draw(st);
    }
    std::thread mon(&RamTest::monitor_main, this);
    const double t_end = duration_ > 0 ? now_s() + duration_ : NO_END;
    while (now_s() < t_end && !(o_.selftest && inject_finished_.load()) && sleep_for(o_.selftest ? 0.005 : 0.1)) {}
    const bool early = stopped_early(o_, duration_, t_end);
    request_stop();
    for (auto &w : ws_) w->th.join();
    mon.join();
    if (o_.ui) o_.ui->stop();   // back to the normal screen

    const SensorValues last = sensors_.read();
    sensors_max_.keep_max(last);
    res.errors = res.mem_errors = report_.errors.load();
    log_summary(res);
    judge_faults(res);
    res.exit_code = final_exit_code(o_, early, res);
    if (too_hot_.load() && res.exit_code != EXIT_ERRORS) res.exit_code = EXIT_TOO_HOT;   // errors found before it stay errors
    if (o_.status && !o_.selftest) {
        Status st;
        fill_status(st, last, 0);
        write_final_status(o_, st, res.exit_code);
    }
    return res;
}

}   // namespace

int ram_selftest_faults() { return T_COUNT; }

int DimmGuard::look(const std::vector<double> &dimm_c) {
    if (!(limit_c_ > 0)) return -1;
    if (over_.size() < dimm_c.size()) over_.resize(dimm_c.size(), 0);
    int hot = -1;
    for (size_t i = 0; i < dimm_c.size(); i++) {
        if (std::isnan(dimm_c[i])) continue;
        over_[i] = dimm_c[i] >= limit_c_ ? over_[i] + 1 : 0;
        if (over_[i] >= HOLD && (hot < 0 || dimm_c[i] > dimm_c[(size_t)hot])) hot = (int)i;
    }
    return hot;
}

TestResult run_ram_test(const RamOptions &o, const Sensors &sensors) {
    RamTest t(o, sensors);
    return t.run();
}
