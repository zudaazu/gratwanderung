// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The fftdram kernel: the squaring of kernels_fft.hpp on 128-bit vectors. Compiled without AVX, so all of it is in
// the legacy SSE encoding, as old binaries have it: no VEX prefix, no fused multiply-add. One busy core stays at
// its highest clock while its data comes from DRAM.
#include "kernels_fft.hpp"

#include <emmintrin.h>

#ifdef __AVX__
#error "kernels_fft_sse.cpp must be compiled with -mno-avx (the Makefile does)"
#endif

namespace {

struct Sse2 {
    typedef __m128d D;   // two doubles
    typedef __m128i U;   // and their bit patterns
    static constexpr int LANES = 2;
    static D load(const double *p) { return _mm_load_pd(p); }
    static void store(double *p, D v) { _mm_store_pd(p, v); }
    static D set1(double x) { return _mm_set1_pd(x); }
    static D bcast(const double *p) { return _mm_set1_pd(*p); }
    static D zero() { return _mm_setzero_pd(); }
    static D add(D a, D b) { return _mm_add_pd(a, b); }
    static D sub(D a, D b) { return _mm_sub_pd(a, b); }
    static D mul(D a, D b) { return _mm_mul_pd(a, b); }
    static D mul_add(D a, D b, D c) { return _mm_add_pd(_mm_mul_pd(a, b), c); }       // two operations, rounded twice
    static D mul_sub(D a, D b, D c) { return _mm_sub_pd(_mm_mul_pd(a, b), c); }
    static D neg_mul_add(D a, D b, D c) { return _mm_sub_pd(c, _mm_mul_pd(a, b)); }   // c - a * b
    static U bits(D v) { return _mm_castpd_si128(v); }
    static U uzero() { return _mm_setzero_si128(); }
    static U bxor(U a, U b) { return _mm_xor_si128(a, b); }
    static U xor3(U a, U b, U c) { return _mm_xor_si128(_mm_xor_si128(a, b), c); }
    static U fold(U sum, U x) { return _mm_add_epi64(_mm_or_si128(_mm_slli_epi64(sum, 9), _mm_srli_epi64(sum, 55)), x); }
    static uint64_t ulane(U v, int l) {
        alignas(16) uint64_t t[2];
        _mm_store_si128((__m128i *)t, v);
        return t[l];
    }
    static double lane(D v, int l) {
        alignas(16) double t[2];
        _mm_store_pd(t, v);
        return t[l];
    }
    static void flip(U &v, int l, int bit) {
        alignas(16) uint64_t t[2];
        _mm_store_si128((__m128i *)t, v);
        t[l] ^= 1ULL << (bit & 63);
        v = _mm_load_si128((const __m128i *)t);
    }
    static void flip(D &v, int l, int bit) {
        U u = bits(v);
        flip(u, l, bit);
        v = _mm_castsi128_pd(u);
    }
};

// The data of a unit was last read a whole buffer ago, and comes from DRAM.
inline void next_window(const double *src[FFTDRAM_STREAMS]) {
    const FftDramBuffer &b = fftdram_buffer();
    uint32_t w = g_fftdram_units.fetch_add(1, std::memory_order_relaxed) % b.windows;
    for (int s = 0; s < FFTDRAM_STREAMS; s++)
        src[s] = b.base + (size_t)s * b.region_doubles + (size_t)w * (FFTDRAM_WINDOW_BYTES / sizeof(double));
}

}   // namespace

// a function of its own, so a profile names the kernel
__attribute__((noinline)) uint64_t fftdram_run(double *work) {
    const double *src[FFTDRAM_STREAMS];
    next_window(src);
    return fft_square<Sse2, FFTDRAM_STREAMS, false>(work, src, FFTDRAM_ITERS, fft_plan(), nullptr, nullptr);
}

uint64_t fftdram_run_with_fault(double *work, KernelFault &f) {
    const double *src[FFTDRAM_STREAMS];
    next_window(src);
    return fft_square<Sse2, FFTDRAM_STREAMS, true>(work, src, FFTDRAM_ITERS, fft_plan(), &f, nullptr);
}

void fftdram_check(double *work, FftProbe &probe) {
    const double *src[FFTDRAM_STREAMS];
    next_window(src);
    fft_square<Sse2, FFTDRAM_STREAMS, true>(work, src, 1, fft_plan(), nullptr, &probe);
}
