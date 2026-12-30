// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "memtest.hpp"

#include "log.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

#include <fcntl.h>
#include <unistd.h>

const char *const check_names[T_COUNT] = {"retention", "march-up", "march-down", "random-1", "random-2", "stride",
                                          "after-mirror", "after-march", "after-random", "after-stride"};
const char *const op_names[OP_COUNT] = {"mirror", "march", "random", "stride"};

Pat cycle_pat(uint64_t c, uint64_t seed) {
    static const int seq[PAT_CYCLE][2] = {{P_RAND, 0},  {P_RAND, 1},  {P_TOGGLE, 0}, {P_TOGGLE, 1},  {P_RAND, 0},
                                          {P_RAND, 1},  {P_SOLID, 0}, {P_SOLID, 1},  {P_CHECKER, 0}, {P_CHECKER, 1}};
    Pat p;
    p.type = seq[c % PAT_CYCLE][0];
    p.inv = seq[c % PAT_CYCLE][1];
    p.seed = mix64(seed ^ ((c / 2 + 1) * 0x9e3779b97f4a7c15ULL));
    return p;
}

const char *pat_name(const Pat &p) {
    switch (p.type) {
    case P_RAND: return p.inv ? "~random" : "random";
    case P_TOGGLE: return p.inv ? "~toggle32" : "toggle32";
    case P_SOLID: return p.inv ? "ones" : "zeros";
    default: return p.inv ? "~checker" : "checker";
    }
}

// ---------------------------------------------------------------- error report

int op_of_check(int check) {
    switch (check) {
    case T_MARCH_UP: case T_MARCH_DOWN: case T_AFTER_MARCH: return OP_MARCH;
    case T_RANDOM1: case T_RANDOM2: case T_AFTER_RANDOM: return OP_RANDOM;
    case T_STRIDE: case T_AFTER_STRIDE: return OP_STRIDE;
    default: return OP_MIRROR;
    }
}

MemReport::MemReport() {
    for (auto &c : by_check) c.store(0);
    for (auto &c : by_dq) c.store(0);
    pagemap_ = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
}

MemReport::~MemReport() {
    if (pagemap_ >= 0) close(pagemap_);
}

uint64_t MemReport::phys(const void *p) const {
    if (pagemap_ < 0) return 0;
    uint64_t e = 0;
    if (pread(pagemap_, &e, 8, (off_t)((uintptr_t)p / 4096 * 8)) != 8) return 0;
    if (!(e >> 63)) return 0;
    uint64_t pfn = e & ((1ULL << 55) - 1);   // 0 without CAP_SYS_ADMIN
    return pfn ? pfn * 4096 + ((uintptr_t)p & 4095) : 0;
}

size_t MemReport::distinct_addresses() {
    std::lock_guard<std::mutex> g(mu_);
    return addr_.size();
}

size_t MemReport::repeated_addresses() {
    std::lock_guard<std::mutex> g(mu_);
    size_t n = 0;
    for (auto &e : addr_) n += e.second > 1;
    return n;
}

std::map<int, uint64_t> MemReport::by_cpu() {
    std::lock_guard<std::mutex> g(mu_);
    return by_cpu_;
}

std::vector<MemError> MemReport::first_errors() {
    std::lock_guard<std::mutex> g(mu_);
    return first_;
}

void MemReport::set_dimm_text(const std::string &text) {
    std::lock_guard<std::mutex> g(mu_);
    dimm_text_ = text;
}

std::string MemReport::first_text() {
    std::lock_guard<std::mutex> g(mu_);
    return first_text_;
}

__attribute__((noinline, cold)) void MemReport::bad_line(int cpu, uint64_t *a, Line want, Line got, int check,
                                                         const Pat &p, double age) {
    alignas(64) uint64_t wv[8], gv[8];
    uint64_t rv[8];
    l_store(wv, want);
    l_store(gv, got);
    _mm_mfence();
    _mm_clflush(a);
    _mm_mfence();
    for (int i = 0; i < 8; i++) rv[i] = ((volatile uint64_t *)a)[i];
    // repair, so that mirror does not report the error again; a weak cell fails again later ("this address failed before")
    for (int i = 0; i < 8; i++)
        if (wv[i] != gv[i]) ((volatile uint64_t *)a)[i] = wv[i];
    // Counted per line, not per word or bit: a block that is wrong throughout must cost about a second.
    int kinds[8] = {0};   // per word: 0 good, 1 transient, 2 persistent, 3 changing
    int nbad = 0;
    uint64_t by_kind[4] = {0};
    uint32_t dq_count[32] = {0};
    for (int i = 0; i < 8; i++) {
        uint64_t x = wv[i] ^ gv[i];
        if (!x) continue;
        kinds[i] = rv[i] == wv[i] ? 1 : rv[i] == gv[i] ? 2 : 3;
        by_kind[kinds[i]]++;
        nbad++;
        for (uint64_t m = x; m; m &= m - 1) dq_count[__builtin_ctzll(m) & 31]++;
    }
    if (nbad == 0) return;
    const uint64_t first_n = errors.fetch_add((uint64_t)nbad) + 1;   // the number of this line's first bad word
    transient += by_kind[1];
    persistent += by_kind[2];
    changing += by_kind[3];
    by_check[check] += (uint64_t)nbad;
    for (int l = 0; l < 32; l++)
        if (dq_count[l]) by_dq[l] += dq_count[l];

    // After a stop request past the logged lines, or once the table of failed addresses is full, nothing needs the address.
    const bool logged = first_n <= 200;
    const bool counting_only = !logged && (stopping() || addr_full_.load(std::memory_order_relaxed));
    const uint64_t line_phys = counting_only ? 0 : phys(a);   // one read per line: its 8 words share a page
    int rep[8] = {0};
    std::string dimm;
    {
        std::lock_guard<std::mutex> g(mu_);
        by_cpu_[cpu] += (uint64_t)nbad;
        for (int i = 0; i < 8; i++) {
            if (!kinds[i]) continue;
            rep[i] = 1;
            if (!counting_only) {
                uint64_t key = line_phys ? line_phys + (uint64_t)i * 8 : (uintptr_t)(a + i);
                auto it = addr_.find(key);
                if (it != addr_.end()) rep[i] = ++it->second;
                else if (addr_.size() < 65536) addr_[key] = 1;
                else addr_full_.store(true, std::memory_order_relaxed);
            }
            if (first_.size() < 64) {
                MemError e;
                e.check = check;
                e.cpu = cpu;
                e.addr = a + i;
                e.want = wv[i];
                e.got = gv[i];
                e.at = now_s();
                first_.push_back(e);
            }
        }
        if (logged) dimm = dimm_text_;
    }
    if (!logged) return;

    static const char *const kind_text[4] = {"", "TRANSIENT (re-read correct: read path, timing, signal, IMC)",
                                             "PERSISTENT (wrong value in DRAM: write, cell or refresh)",
                                             "CHANGING (re-read differs from both)"};
    uint64_t n = first_n;
    for (int i = 0; i < 8; i++) {
        if (!kinds[i]) continue;
        if (n > 200) break;
        uint64_t x = wv[i] ^ gv[i];
        uint32_t lanes = 0;
        for (uint64_t m = x; m; m &= m - 1) lanes |= 1u << (__builtin_ctzll(m) & 31);
        char dq[160] = "";
        for (int l = 0, k = 0; l < 32; l++)
            if (lanes >> l & 1) k += snprintf(dq + k, sizeof dq - (size_t)k, "%s%d", k ? "," : "", l);
        uint64_t ph = line_phys ? line_phys + (uint64_t)i * 8 : 0;
        char phs[24] = "?", ag[24] = "fresh", line[700];
        if (ph) snprintf(phs, sizeof phs, "0x%llx", (unsigned long long)ph);
        if (age >= 0) snprintf(ag, sizeof ag, "%.1fs", age);
        snprintf(line, sizeof line,
                 "RAM ERROR #%llu cpu=%d test=%s pattern=%s age=%s vaddr=%p phys=%s want=%016llx got=%016llx "
                 "xor=%016llx bits=%d DQ=%s %s%s DIMM=%s",
                 (unsigned long long)n, cpu, check_names[check], pat_name(p), ag, (void *)(a + i), phs,
                 (unsigned long long)wv[i], (unsigned long long)gv[i], (unsigned long long)x, __builtin_popcountll(x), dq,
                 kind_text[kinds[i]], rep[i] > 1 ? " [this address failed before]" : "", dimm.empty() ? "?" : dimm.c_str());
        if (n == 1) {
            std::lock_guard<std::mutex> g(mu_);
            first_text_ = line;
        }
        if (!quiet) logline(true, "!!! %s", line);
        n++;
    }
}

// ---------------------------------------------------------------- fault injection

void MemInject::hit(int at_check, uint64_t *base, size_t n) {
    if (at_check != check || n == 0 || !armed.exchange(false)) return;
    word = base + (n / 2) * 8 + 3;
    *(volatile uint64_t *)word ^= 1ULL << bit;
    done.store(true);
}

// ---------------------------------------------------------------- block operations

#define MEM_CHECK(a, want, got, check, pat, age) \
    do { \
        if (__builtin_expect(l_any(l_xor(want, got)), 0)) c.report->bad_line(c.cpu, a, want, got, check, pat, age); \
    } while (0)

void mem_fill(MemCtx &c, uint64_t *base, size_t n, const Pat &p) {
    for (size_t i = 0; i < n; i++) l_stream(base + i * 8, gen(p, base + i * 8));
    _mm_sfence();
    c.bytes.fetch_add(n * MEM_LINE, std::memory_order_relaxed);
}

void mem_verify(MemCtx &c, uint64_t *base, size_t n, const Pat &p, int check, double age) {
    for (size_t i = 0; i < n; i++) {
        uint64_t *a = base + i * 8;
        Line g = l_load(a), x = gen(p, a);
        MEM_CHECK(a, x, g, check, p, age);
    }
    c.bytes.fetch_add(n * MEM_LINE, std::memory_order_relaxed);
}

void mem_verify_write(MemCtx &c, uint64_t *base, size_t n, const Pat &old, const Pat &neu, int check, double age) {
    for (size_t i = 0; i < n; i += 64) {
        size_t e = std::min(n, i + 64);
        for (size_t j = i; j < e; j++) {
            uint64_t *a = base + j * 8;
            Line g = l_load(a), x = gen(old, a);
            MEM_CHECK(a, x, g, check, old, age);
        }
        for (size_t j = i; j < e; j++) l_stream(base + j * 8, gen(neu, base + j * 8));
    }
    _mm_sfence();
    c.bytes.fetch_add(n * 2 * MEM_LINE, std::memory_order_relaxed);
}

// Two separate loops, so the choice costs nothing per line.
template <bool DIRECT>
static inline void put(uint64_t *a, Line v) {
    if (DIRECT) l_stream(a, v);
    else l_store(a, v);
}

template <bool DIRECT>
static void march(MemCtx &c, uint64_t *base, size_t n, const Pat &p, double age) {
    for (size_t i = 0; i < n; i++) {
        uint64_t *a = base + i * 8;
        Line g = l_load(a), x = gen(p, a);
        MEM_CHECK(a, x, g, T_MARCH_UP, p, age);
        put<DIRECT>(a, l_not(x));
    }
    if (DIRECT) _mm_sfence();
    mem_inject_point(c, T_MARCH_DOWN, base, n);
    for (size_t i = n; i-- > 0;) {
        uint64_t *a = base + i * 8;
        Line x = gen(p, a), g = l_load(a), nx = l_not(x);
        MEM_CHECK(a, nx, g, T_MARCH_DOWN, p, -1);
        put<DIRECT>(a, x);
    }
    if (DIRECT) _mm_sfence();
    c.bytes.fetch_add(n * 4 * MEM_LINE, std::memory_order_relaxed);
}

void mem_march(MemCtx &c, uint64_t *base, size_t n, const Pat &p, double age, bool direct) {
    if (direct) march<true>(c, base, n, p, age);
    else march<false>(c, base, n, p, age);
}

LineOrder::LineOrder(size_t lines, Rng &rng) : n(lines) {
    unsigned k = lines > 1 ? 64 - (unsigned)__builtin_clzll(lines - 1) : 1;
    mask = (1ULL << k) - 1;
    mul = (rng.next() & ~7ULL) | 5;   // 5 mod 8 and an odd increment: full period modulo 2^k
    add = rng.next() | 1;
    x = rng.next() & mask;
    left = mask + 1;
}

int LineOrder::next(uint32_t *idx, int max) {
    int cnt = 0;
    while (cnt < max && left > 0) {
        x = (x * mul + add) & mask;
        left--;
        if (x < n) idx[cnt++] = (uint32_t)x;
    }
    return cnt;
}

template <bool DIRECT>
static void random_order(MemCtx &c, uint64_t *base, size_t n, const Pat &p, double age) {
    uint32_t idx[256];
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) mem_inject_point(c, T_RANDOM2, base, n);
        LineOrder order(n, c.rng);
        int cnt;
        while ((cnt = order.next(idx, 256)) > 0) {
            for (int j = 0; j < cnt; j++) {
                if (j + 16 < cnt) __builtin_prefetch(base + (size_t)idx[j + 16] * 8, 1, 3);
                uint64_t *a = base + (size_t)idx[j] * 8;
                Line want = gen(p, a), g = l_load(a);
                if (pass == 0) {
                    MEM_CHECK(a, want, g, T_RANDOM1, p, age);
                    put<DIRECT>(a, l_not(want));
                } else {
                    Line nw = l_not(want);
                    MEM_CHECK(a, nw, g, T_RANDOM2, p, -1);
                    put<DIRECT>(a, want);
                }
            }
        }
        if (DIRECT) _mm_sfence();
    }
    c.bytes.fetch_add(n * 4 * MEM_LINE, std::memory_order_relaxed);
}

void mem_random(MemCtx &c, uint64_t *base, size_t n, const Pat &p, double age, bool direct) {
    if (direct) random_order<true>(c, base, n, p, age);
    else random_order<false>(c, base, n, p, age);
}

// Line t <-> line m-1-t of each region, words reversed. Every pair is swapped twice per round, the middle line of
// an odd region reversed once, so 2 rounds restore the block.
void mem_mirror(MemCtx &c, uint64_t *base, size_t n, size_t k) {
    size_t m = n / k;
    for (int round = 0; round < 2; round++)
        for (size_t t = 0; t < m; t++)
            for (size_t r = 0; r < k; r++) {
                uint64_t *a = base + (r * m + t) * 8, *b = base + (r * m + m - 1 - t) * 8;
                Line A = l_load(a), B = l_load(b);
                l_store(a, l_rev(B));
                l_store(b, l_rev(A));
            }
    c.bytes.fetch_add(2 * k * m * 4 * MEM_LINE, std::memory_order_relaxed);   // 2 rounds, 2 reads + 2 writes per pair
}

// Offsets stride-1 .. 0, each stepping by `stride` lines.
void mem_stride(MemCtx &c, uint64_t *base, size_t n, size_t stride, const Pat &q) {
    const size_t N = std::min(stride, n);
    for (size_t k = N; k-- > 0;)
        for (size_t i = k; i < n; i += N) l_stream(base + i * 8, gen(q, base + i * 8));
    _mm_sfence();
    mem_inject_point(c, T_STRIDE, base, n);
    for (int rep = 0; rep < 2; rep++)
        for (size_t k = N; k-- > 0;)
            for (size_t i = k; i < n; i += N) {
                if (N > 1 && i + 8 * N < n) __builtin_prefetch(base + (i + 8 * N) * 8, 0, 3);
                uint64_t *a = base + i * 8;
                Line g = l_load(a), x = gen(q, a);
                MEM_CHECK(a, x, g, T_STRIDE, q, -1);
            }
    c.bytes.fetch_add(n * 3 * MEM_LINE, std::memory_order_relaxed);
}

void mem_block_op(MemCtx &c, uint64_t *base, size_t n, int op, unsigned variant, const Pat &prev, const Pat &cur, double age) {
    const bool direct = c.writes == WRITE_DIRECT || (c.writes == WRITE_ALTERNATE && (variant & 1));
    switch (op) {
    case OP_MIRROR: {
        static const size_t regions[] = {1, 2, 4};
        mem_inject_point(c, T_RETENTION, base, n);
        mem_verify(c, base, n, prev, T_RETENTION, age);
        mem_mirror(c, base, n, regions[variant % 3]);
        mem_inject_point(c, T_AFTER_MIRROR, base, n);
        mem_verify_write(c, base, n, prev, cur, T_AFTER_MIRROR, -1);
        break;
    }
    case OP_MARCH:
        mem_inject_point(c, T_MARCH_UP, base, n);
        mem_march(c, base, n, prev, age, direct);
        mem_inject_point(c, T_AFTER_MARCH, base, n);
        mem_verify_write(c, base, n, prev, cur, T_AFTER_MARCH, -1);
        break;
    case OP_RANDOM:
        mem_inject_point(c, T_RANDOM1, base, n);
        mem_random(c, base, n, prev, age, direct);
        mem_inject_point(c, T_AFTER_RANDOM, base, n);
        mem_verify_write(c, base, n, prev, cur, T_AFTER_RANDOM, -1);
        break;
    default: {
        static const size_t strides[] = {1, 6, 65, 513};   // lines: 64 B, 384 B, 4 KiB + 64 B, 32 KiB + 64 B
        Pat q;
        q.seed = c.rng.next();
        mem_verify(c, base, n, prev, T_RETENTION, age);
        mem_stride(c, base, n, strides[variant % 4], q);
        mem_inject_point(c, T_AFTER_STRIDE, base, n);
        mem_verify_write(c, base, n, q, cur, T_AFTER_STRIDE, -1);
        break;
    }
    }
}
