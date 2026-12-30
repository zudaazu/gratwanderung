// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Memory test building blocks: line operations, patterns that depend only on the address, block operations, error report.
#pragma once

#include "common.hpp"

#include <immintrin.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr size_t MEM_LINE = 64;          // bytes: one cache line, one AVX-512 register
static constexpr size_t MEM_HUGE = 2u << 20;    // bytes: a transparent huge page

// ---------------------------------------------------------------- line operations (one 64-byte line = 8 words)

typedef __m512i Line;
static inline Line l_load(const uint64_t *p) { return _mm512_load_si512((const void *)p); }
static inline void l_store(uint64_t *p, Line v) { _mm512_store_si512((void *)p, v); }
static inline void l_stream(uint64_t *p, Line v) { _mm512_stream_si512((__m512i *)p, v); }
static inline Line l_xor(Line a, Line b) { return _mm512_xor_si512(a, b); }
static inline Line l_set1(uint64_t x) { return _mm512_set1_epi64((long long)x); }
static inline Line l_not(Line a) { return _mm512_xor_si512(a, _mm512_set1_epi64(-1)); }
static inline bool l_any(Line a) { return _mm512_test_epi64_mask(a, a) != 0; }
static inline Line l_rev(Line a) { return _mm512_permutexvar_epi64(_mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7), a); }
static inline Line l_idx(uint64_t w0) {
    return _mm512_add_epi64(_mm512_set1_epi64((long long)w0), _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0));
}

// ---------------------------------------------------------------- patterns

// A hash of (word index, seed); the scalar version gives the same value.
static inline __m512i pattern(__m512i idx, __m512i seed) {
    const __m512i m1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL);
    const __m512i m2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
    __m512i x = _mm512_xor_si512(idx, seed);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30)); x = _mm512_mullo_epi64(x, m1);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27)); x = _mm512_mullo_epi64(x, m2);
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
    return x;
}
static inline uint64_t pattern_scalar(uint64_t idx, uint64_t seed) { return mix64(idx ^ seed); }

static inline Line l_rand(uint64_t w0, uint64_t seed) { return pattern(l_idx(w0), _mm512_set1_epi64((long long)seed)); }

// 64-bit word = X | ~X << 32 with X = base rotated by (word index % 32): every DQ line flips on every beat of the
// 32-bit DDR5 subchannel (before any data scrambling of the memory controller)
static inline Line l_toggle(uint64_t w0, uint32_t base) {
    const __m512i lo32 = _mm512_set1_epi64(0xffffffffLL);
    __m512i r = _mm512_and_si512(l_idx(w0), _mm512_set1_epi64(31));
    __m512i x = _mm512_and_si512(_mm512_rolv_epi32(_mm512_set1_epi64((long long)base), r), lo32);
    return _mm512_or_si512(x, _mm512_slli_epi64(_mm512_xor_si512(x, lo32), 32));
}

enum PatType { P_RAND, P_TOGGLE, P_SOLID, P_CHECKER };
struct Pat {
    int type = P_RAND;
    bool inv = false;
    uint64_t seed = 0;
};

static constexpr int PAT_CYCLE = 10;        // the background pattern repeats its types
Pat cycle_pat(uint64_t cycle, uint64_t seed);   // cycles 2k and 2k+1 share the seed and are exact complements
const char *pat_name(const Pat &p);

// The 8 words of the line at a (64-byte aligned).
static inline Line gen(const Pat &p, const uint64_t *a) {
    uint64_t w0 = (uintptr_t)a >> 3;
    Line v;
    switch (p.type) {
    case P_RAND: v = l_rand(w0, p.seed); break;
    case P_TOGGLE: v = l_toggle(w0, (uint32_t)mix64(((uintptr_t)a >> 12) ^ p.seed)); break;
    case P_SOLID: v = l_set1(0); break;
    default: v = l_set1(((w0 >> 3) & 1) ? 0x55555555AAAAAAAAULL : 0xAAAAAAAA55555555ULL); break;
    }
    return p.inv ? l_not(v) : v;
}

// ---------------------------------------------------------------- checks, operations, error report

enum MemCheck { T_RETENTION, T_MARCH_UP, T_MARCH_DOWN, T_RANDOM1, T_RANDOM2, T_STRIDE,
                T_AFTER_MIRROR, T_AFTER_MARCH, T_AFTER_RANDOM, T_AFTER_STRIDE, T_COUNT };
extern const char *const check_names[T_COUNT];

enum MemOp { OP_MIRROR, OP_MARCH, OP_RANDOM, OP_STRIDE, OP_COUNT };
extern const char *const op_names[OP_COUNT];

int op_of_check(int check);   // retention: mirror

// The pattern of a cycle is cycle % PAT_CYCLE; the term cycle / PAT_CYCLE shifts the operations, so that every block meets
// all 40 pairs of operation and pattern within 40 cycles (without it only 20: both followed the parity of the cycle).
static inline int ram_op(uint64_t cycle, size_t block) { return (int)((cycle + cycle / PAT_CYCLE + block) % OP_COUNT); }

struct MemError {
    int check = 0, cpu = 0;
    uint64_t *addr = nullptr;     // virtual address of the word
    uint64_t want = 0, got = 0;
    double at = 0;                // now_s()
};

// Shared by the workers of one test.
class MemReport {
public:
    MemReport();
    ~MemReport();
    MemReport(const MemReport &) = delete;
    MemReport &operator=(const MemReport &) = delete;

    // Re-reads a wrong line from DRAM to tell a wrong read (transient) from a wrong stored value (persistent),
    // repairs it, counts and logs every bad word (the first 200). No sensor and at most one system call per page, so
    // a block that is wrong throughout costs about a second, not half an hour; after a stop request it only counts.
    void bad_line(int cpu, uint64_t *a, Line want, Line got, int check, const Pat &p, double age);
    // For the error lines ("39.5/37.2C"); the test's monitor thread sets it once a second.
    void set_dimm_text(const std::string &text);

    uint64_t phys(const void *p) const;   // 0 when unknown (needs root)
    size_t distinct_addresses();
    size_t repeated_addresses();          // those that failed more than once
    std::map<int, uint64_t> by_cpu();     // by the CPU that read the bad word
    std::vector<MemError> first_errors(); // at most 64
    std::string first_text();             // its log line, "" when there is none

    bool quiet = false;                   // no log lines (unit tests)
    std::atomic<uint64_t> errors{0}, transient{0}, persistent{0}, changing{0};
    std::atomic<uint64_t> by_check[T_COUNT], by_dq[32];

private:
    int pagemap_ = -1;
    std::string dimm_text_;
    std::atomic<bool> addr_full_{false};     // addr_ holds as many as it may
    std::mutex mu_;
    std::unordered_map<uint64_t, int> addr_;   // word address (physical if known) -> errors
    std::map<int, uint64_t> by_cpu_;
    std::vector<MemError> first_;
    std::string first_text_;
};

// A fault made on purpose, for `selftest` and the unit tests: one bit flipped where exactly one check must find it.
struct MemInject {
    int check = -1;               // the MemCheck that has to report the fault
    std::atomic<bool> armed{false};   // for the one block operation that must take the fault
    std::atomic<bool> done{false};    // the bit was flipped
    uint64_t *word = nullptr;     // valid once done
    int bit = 17;
    void hit(int at_check, uint64_t *base, size_t n);   // by the thread that owns the memory
};

// How march and random write. DIRECT: to the DIMM at once (non-temporal), so each line is read and then written on the
// bus, and the next pass reads it from DRAM. CACHED: the cache evicts the line megabytes later. (Mirror always writes
// through the cache: its evicted writes mix with the reads of later lines, which is what the operation is for.)
enum MemWrites { WRITE_DIRECT, WRITE_CACHED, WRITE_ALTERNATE };

struct MemCtx {
    int cpu = 0;
    Rng rng;
    MemReport *report = nullptr;
    MemInject *inject = nullptr;
    MemWrites writes = WRITE_DIRECT;
    std::atomic<uint64_t> bytes{0};   // read or written so far
};

// A full-period LCG modulo the next power of two, indices >= n skipped, so every line comes exactly once.
struct LineOrder {
    uint64_t mask, mul, add, x, left;
    size_t n;
    LineOrder(size_t lines, Rng &rng);
    int next(uint32_t *idx, int max);   // returns how many; 0 when all lines were given
};

// On n lines starting at base (64-byte aligned).
void mem_fill(MemCtx &c, uint64_t *base, size_t n, const Pat &p);   // non-temporal stores
void mem_verify(MemCtx &c, uint64_t *base, size_t n, const Pat &p, int check, double age);
// check against `old`, then rewrite with `neu` (non-temporal), 4 KiB at a time
void mem_verify_write(MemCtx &c, uint64_t *base, size_t n, const Pat &old, const Pat &neu, int check, double age);
// ascending: check p, write ~p; descending: check ~p, write p. direct: see MemWrites
void mem_march(MemCtx &c, uint64_t *base, size_t n, const Pat &p, double age, bool direct);
// the same two passes in random line order
void mem_random(MemCtx &c, uint64_t *base, size_t n, const Pat &p, double age, bool direct);
// k regions, each mirrored in place twice, so the block is unchanged afterwards
void mem_mirror(MemCtx &c, uint64_t *base, size_t n, size_t k);
// write q in interleaved stride order (in lines), then check it twice in that order
void mem_stride(MemCtx &c, uint64_t *base, size_t n, size_t stride, const Pat &q);

// One step of the RAM test on a block that holds `prev`, written `age` seconds ago: the operation (`variant` picks
// its region count or stride), a last check, and the rewrite with `cur`.
void mem_block_op(MemCtx &c, uint64_t *base, size_t n, int op, unsigned variant, const Pat &prev, const Pat &cur, double age);

// One never-taken branch when no injection is set.
static inline void mem_inject_point(MemCtx &c, int check, uint64_t *base, size_t n) {
    if (__builtin_expect(c.inject != nullptr, 0)) c.inject->hit(check, base, n);
}
