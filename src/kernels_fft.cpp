// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The fft kernel and what both FFT kernels share. With -ffp-contract=off: a multiply-add that is fused is written as one.
#include "kernels_fft.hpp"

#include "common.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include <sys/mman.h>

namespace {

struct Avx512 {
    typedef __m512d D;   // eight doubles
    typedef __m512i U;   // and their bit patterns
    static constexpr int LANES = 8;
    static D load(const double *p) { return _mm512_load_pd(p); }
    static void store(double *p, D v) { _mm512_store_pd(p, v); }
    static D set1(double x) { return _mm512_set1_pd(x); }
    static D bcast(const double *p) { return _mm512_set1_pd(*p); }
    static D zero() { return _mm512_setzero_pd(); }
    static D add(D a, D b) { return _mm512_add_pd(a, b); }
    static D sub(D a, D b) { return _mm512_sub_pd(a, b); }
    static D mul(D a, D b) { return _mm512_mul_pd(a, b); }
    static D mul_add(D a, D b, D c) { return _mm512_fmadd_pd(a, b, c); }        // a * b + c, rounded once
    static D mul_sub(D a, D b, D c) { return _mm512_fmsub_pd(a, b, c); }        // a * b - c
    static D neg_mul_add(D a, D b, D c) { return _mm512_fnmadd_pd(a, b, c); }   // c - a * b
    static U bits(D v) { return _mm512_castpd_si512(v); }
    static U uzero() { return _mm512_setzero_si512(); }
    static U bxor(U a, U b) { return _mm512_xor_si512(a, b); }
    static U xor3(U a, U b, U c) { return _mm512_ternarylogic_epi64(a, b, c, 0x96); }
    static U fold(U sum, U x) { return _mm512_add_epi64(_mm512_rol_epi64(sum, 9), x); }
    static uint64_t ulane(U v, int l) {
        alignas(64) uint64_t t[8];
        _mm512_store_si512(t, v);
        return t[l];
    }
    static double lane(D v, int l) {
        alignas(64) double t[8];
        _mm512_store_pd(t, v);
        return t[l];
    }
    static void flip(U &v, int l, int bit) {
        alignas(64) uint64_t t[8];
        _mm512_store_si512(t, v);
        t[l] ^= 1ULL << (bit & 63);
        v = _mm512_load_si512(t);
    }
    static void flip(D &v, int l, int bit) {
        U u = bits(v);
        flip(u, l, bit);
        v = _mm512_castsi512_pd(u);
    }
};

void build_plan(FftPlan *p) {
    // These need only give the same values in every process of this binary on this machine: a run has its own references.
    double *tw = p->tw;
    for (int q = FFT_N / 4; q >= 1; q /= 4)
        for (int k = 0; k < q; k++)
            for (int m = 1; m <= 3; m++) {
                double angle = 2.0 * M_PI * (double)(m * k) / (double)(4 * q);
                *tw++ = cos(angle);
                *tw++ = sin(angle);
            }
    // Digit j starts at bit ceil(p j / N); its weight is 2 to the power of what the ceiling added.
    auto first_bit = [](long j) { return ((long)FFT_P * j + FFT_N - 1) / FFT_N; };
    for (long j = 0; j < FFT_N; j++) {
        double weight = exp2((double)(first_bit(j) * FFT_N - (long)FFT_P * j) / (double)FFT_N);
        int bits = (int)(first_bit(j + 1) - first_bit(j));
        p->wt[4 * j] = weight;
        p->wt[4 * j + 1] = 1.0 / (weight * (double)FFT_N);
        p->wt[4 * j + 2] = ldexp(1.0, bits);
        p->wt[4 * j + 3] = ldexp(1.0, -bits);
    }
    Rng r(0xff7500c0ffeeULL);
    for (int i = 0; i < FFT_N * FFT_LANES; i++) p->in[i] = (double)((int64_t)(r.next() >> 45) - (1 << 18));   // 19 bits, signed
}

// ---- the buffer of the fftdram kernel

FftDramBuffer s_dram_small, s_dram_large;            // each written once, before s_dram points to it
std::atomic<const FftDramBuffer *> s_dram{nullptr};
std::mutex s_dram_mu;
size_t s_dram_bytes = 0;          // of the large buffer, 0 while there is none

const double *dram_pattern() {    // one window per region; call with s_dram_mu held
    static double *pattern = nullptr;
    if (!pattern) {
        size_t doubles = FFTDRAM_STREAMS * FFTDRAM_WINDOW_BYTES / sizeof(double);
        double *p = (double *)aligned_alloc(4096, doubles * sizeof(double));
        if (!p) abort();
        // 16 bits, signed: the sum of the 8 streams has the size of the fft kernel's digits
        Rng r(0xd7a3b10cULL);
        for (size_t i = 0; i < doubles; i++) p[i] = (double)((int64_t)(r.next() >> 48) - (1 << 15));
        pattern = p;
    }
    return pattern;
}

}   // namespace

std::atomic<uint32_t> g_fftdram_units{0};

const FftPlan &fft_plan() {
    static FftPlan plan;
    static std::once_flag once;
    std::call_once(once, build_plan, &plan);   // not in kernels_init(): a storm process that runs another kernel
    return plan;                               // should not pay for the tables
}

const FftDramBuffer &fftdram_buffer() {
    const FftDramBuffer *b = s_dram.load(std::memory_order_acquire);
    if (b) return *b;
    std::lock_guard<std::mutex> g(s_dram_mu);
    b = s_dram.load(std::memory_order_acquire);
    if (!b) {   // no large buffer: the pattern itself, one window per region
        s_dram_small = {dram_pattern(), FFTDRAM_WINDOW_BYTES / sizeof(double), 1};
        s_dram.store(b = &s_dram_small, std::memory_order_release);
    }
    return *b;
}

size_t kernels_use_dram_buffer(size_t l3_bytes) {
    std::lock_guard<std::mutex> g(s_dram_mu);
    if (s_dram_bytes) return s_dram_bytes;
    const size_t mib = 1u << 20;
    size_t region = std::clamp(4 * l3_bytes, 64 * mib, 512 * mib) / FFTDRAM_STREAMS / FFTDRAM_WINDOW_BYTES * FFTDRAM_WINDOW_BYTES;
    size_t bytes = region * FFTDRAM_STREAMS;
    void *m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 0;
    // 4 KiB pages on purpose: every page a stream enters costs a page table walk, as in a program without huge pages
    madvise(m, bytes, MADV_NOHUGEPAGE);
    madvise(m, bytes, MADV_DONTDUMP);
    const double *pattern = dram_pattern();
    for (int s = 0; s < FFTDRAM_STREAMS; s++)
        for (size_t at = 0; at < region; at += FFTDRAM_WINDOW_BYTES)
            memcpy((char *)m + s * region + at, (const char *)pattern + s * FFTDRAM_WINDOW_BYTES, FFTDRAM_WINDOW_BYTES);
    mprotect(m, bytes, PROT_READ);
    // an earlier small buffer stays as it is: a unit that still reads it gets the same digits
    s_dram_large = {(const double *)m, region / sizeof(double), (uint32_t)(region / FFTDRAM_WINDOW_BYTES)};
    s_dram.store(&s_dram_large, std::memory_order_release);
    s_dram_bytes = bytes;
    return bytes;
}

uint64_t fft_steps(int iters) { return (uint64_t)iters * FFT_STEPS_PER_ITER + FFT_N; }

// a function of its own, so a profile names the kernel
__attribute__((noinline)) uint64_t fft_run(double *work) {
    const FftPlan &plan = fft_plan();
    const double *src[1] = {plan.in};
    return fft_square<Avx512, 1, false>(work, src, FFT_ITERS, plan, nullptr, nullptr);
}

uint64_t fft_run_with_fault(double *work, KernelFault &f) {
    const FftPlan &plan = fft_plan();
    const double *src[1] = {plan.in};
    return fft_square<Avx512, 1, true>(work, src, FFT_ITERS, plan, &f, nullptr);
}

void fft_check(double *work, FftProbe &probe) {
    const FftPlan &plan = fft_plan();
    const double *src[1] = {plan.in};
    fft_square<Avx512, 1, true>(work, src, 1, plan, nullptr, &probe);
}
