// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The two FFT kernels: Lucas-Lehmer steps, x -> x * x - 2 modulo 2^p - 1, as a Mersenne prime search does them:
// the number is split into digits of varying size (an irrational base), the digits are weighted, transformed with
// a complex floating-point FFT, squared point by point, transformed back, and a carry step rounds every result to
// a whole number and brings the digits back into their range. The arithmetic is a template on the vector type:
// AVX-512 with FMA in kernels_fft.cpp, SSE2 in kernels_fft_sse.cpp. No instruction mixes the lanes of a vector: 8
// (or 2) numbers are squared side by side.
#pragma once

#include "kernels.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

constexpr int FFT_N = 1024;        // digits of a number; a power of 4
constexpr int FFT_P = 19963;       // modulo 2^FFT_P - 1: 19 or 20 bits per digit
constexpr int FFT_CHAINS = 4;      // carry chains per number, side by side
constexpr int FFT_FIX = 4;         // digits over which the carry out of one chain goes into the next
constexpr int FFT_LANES = 8, FFTDRAM_LANES = 2;      // doubles per vector = numbers squared side by side
constexpr int FFT_ITERS = 4, FFTDRAM_ITERS = 1;      // squarings per unit, each of the result before
constexpr int FFTDRAM_STREAMS = 8;                   // far-apart parts of the buffer that one unit reads
constexpr size_t FFT_WORK_DOUBLES = 2 * (size_t)FFT_N * FFT_LANES;            // per thread: 128 KiB
constexpr size_t FFTDRAM_WORK_DOUBLES = 2 * (size_t)FFT_N * FFTDRAM_LANES;    // per thread: 32 KiB
constexpr size_t FFTDRAM_WINDOW_BYTES = (size_t)FFT_N * FFTDRAM_LANES * sizeof(double);   // per stream and unit: 16 KiB

// Of both kernels. Written once (on first use), read-only afterwards.
struct FftPlan {
    // Per pass (blocks of 4q points, q = FFT_N / 4 .. 1) and k < q: cos and sin of a, 2 a and 3 a, with a = 2 pi k / 4q.
    alignas(64) double tw[(FFT_N - 1) / 3 * 6];
    // Per digit: its weight, 1 / (weight * FFT_N), its base (a power of two) and 1 / base.
    alignas(64) double wt[FFT_N * 4];
    alignas(64) double in[FFT_N * FFT_LANES];   // the digits the fft kernel starts from
};
const FftPlan &fft_plan();

// Every window of a region holds the same digits: a unit gives the same result wherever it reads, in a buffer of any size.
struct FftDramBuffer {
    const double *base;
    size_t region_doubles;     // from one region to the next
    uint32_t windows;          // per region
};
const FftDramBuffer &fftdram_buffer();
// The units of all threads: unit n reads window n modulo `windows` of every region, so a window is read again only after
// all the others. (With a place of its own per thread, 12 threads found more than half of the data in the L3 cache.)
extern std::atomic<uint32_t> g_fftdram_units;

// For the unit tests: see FftCheck.
struct FftProbe {
    double *in, *out;
    double max_round;
};

uint64_t fft_run(double *work);
uint64_t fft_run_with_fault(double *work, KernelFault &f);
void fft_check(double *work, FftProbe &probe);
uint64_t fftdram_run(double *work);
uint64_t fftdram_run_with_fault(double *work, KernelFault &f);
void fftdram_check(double *work, FftProbe &probe);
uint64_t fft_steps(int iters);   // of a unit of `iters` squarings, for the unit tests

// ---------------------------------------------------------------- the arithmetic
// Unnamed: the two files that include this are compiled for different instruction sets, and each needs code of its own.

namespace {

// Adding and subtracting 3 * 2^51 rounds to the nearest whole number (round-to-nearest mode, |x| < 2^51).
constexpr double FFT_ROUND = 6755399441055744.0;

constexpr int FFT_PASSES = 5;                         // log4(FFT_N)
constexpr uint64_t FFT_STEPS_PER_ITER = FFT_N + 2 * FFT_PASSES * (FFT_N / 4) + FFT_N + FFT_N / FFT_CHAINS;
static_assert(1 << 2 * FFT_PASSES == FFT_N && FFT_FIX < FFT_N / FFT_CHAINS && FFT_N % FFT_CHAINS == 0);

inline void fft_flip(double *p, int bit) {
    uint64_t u;
    memcpy(&u, p, 8);
    u ^= 1ULL << (bit & 63);
    memcpy(p, &u, 8);
}

// The checksum. Rounding forgets a flipped low bit, so every pass adds the bit patterns of all values it loads to
// a running sum before it uses them: a value that was computed wrongly, or changed while it waited in memory, is
// in the sum the next time it is loaded. TEST = false is what the engine runs: no fault hook, no check. `src`:
// STREAMS streams of FFT_N vectors whose sum is the number to square.
template <class V, int STREAMS, bool TEST>
inline __attribute__((always_inline)) uint64_t fft_square(double *d, const double *const *src, int iters, const FftPlan &plan,
                                                           KernelFault *f, FftProbe *check) {
    typedef typename V::D D;
    typedef typename V::U U;
    constexpr int L = V::LANES, N = FFT_N, Q4 = FFT_N / FFT_CHAINS;
    auto re = [d](int j) { return d + (size_t)(2 * j) * L; };
    auto im = [d](int j) { return d + (size_t)(2 * j + 1) * L; };
    U sum = V::uzero();
    uint64_t step = 0;
    // `data` words of d are in use, and `extra` others (the sum, carries, loaded vectors). Returns -1 (no fault at
    // this step), or the word to flip: below `extra` one of those, else extra + an index into the data words.
    auto fault_at = [&](uint64_t data, uint64_t extra) -> int64_t {
        if (!TEST || !f || step++ != f->at) return -1;
        f->done = true;
        if (data == 0 || (f->which >> 56) % 8 == 0) return (int64_t)(f->which % extra);
        return (int64_t)(extra + f->which % data);
    };

    for (int it = 0; it < iters; it++) {
        // ---- the digits, times their weights
        if (it == 0) {
            for (int j = 0; j < N; j++) {
                D v[STREAMS];
                for (int s = 0; s < STREAMS; s++) v[s] = V::load(src[s] + (size_t)j * L);
                if (int64_t w = fault_at((uint64_t)2 * j * L, (uint64_t)(STREAMS + 1) * L); w >= 0) {
                    if (w < L) V::flip(sum, (int)w, f->bit);
                    else if (w < (STREAMS + 1) * L) V::flip(v[(w - L) / L], (int)(w % L), f->bit);
                    else fft_flip(d + (w - (STREAMS + 1) * L), f->bit);
                }
                D x = v[0];
                U g = V::bits(v[0]);
                for (int s = 1; s < STREAMS; s++) {
                    x = V::add(x, v[s]);
                    g = V::bxor(g, V::bits(v[s]));
                }
                sum = V::fold(sum, g);
                if (TEST && check)
                    for (int l = 0; l < L; l++) check->in[(size_t)l * N + j] = V::lane(x, l);
                V::store(re(j), V::mul(x, V::bcast(&plan.wt[4 * j])));
                V::store(im(j), V::zero());
            }
        } else {
            for (int j = 0; j < N; j++) {
                // in use: every real part, and the imaginary parts set to zero so far
                if (int64_t w = fault_at((uint64_t)(N + j) * L, L); w >= 0) {
                    if (w < L) V::flip(sum, (int)w, f->bit);
                    else if (w < L + N * L) fft_flip(re((int)((w - L) / L)) + w % L, f->bit);
                    else fft_flip(im((int)((w - L - N * L) / L)) + w % L, f->bit);
                }
                D x = V::load(re(j));
                sum = V::fold(sum, V::bits(x));
                V::store(re(j), V::mul(x, V::bcast(&plan.wt[4 * j])));
                V::store(im(j), V::zero());
            }
        }
        auto fault_anywhere = [&]() {   // every word of d is in use
            if (int64_t w = fault_at((uint64_t)2 * N * L, L); w >= 0) {
                if (w < L) V::flip(sum, (int)w, f->bit);
                else fft_flip(d + (w - L), f->bit);
            }
        };

        // ---- the transform, the squaring and the transform back
        // One block of 4q points at b becomes four blocks of q.
        auto forward = [&](int b, int q) {
            const double *tw = plan.tw + 2 * (N - 4 * q);
            for (int k = 0; k < q; k++) {
                if (TEST) fault_anywhere();
                int j0 = b + k, j1 = j0 + q, j2 = j1 + q, j3 = j2 + q;
                D ar = V::load(re(j0)), ai = V::load(im(j0)), br = V::load(re(j1)), bi = V::load(im(j1));
                D cr = V::load(re(j2)), ci = V::load(im(j2)), dr = V::load(re(j3)), di = V::load(im(j3));
                sum = V::fold(sum, V::bxor(V::xor3(V::xor3(V::bits(ar), V::bits(ai), V::bits(br)), V::bits(bi), V::bits(cr)),
                                           V::xor3(V::bits(ci), V::bits(dr), V::bits(di))));
                const double *w = tw + 6 * k;
                D t0r = V::add(ar, cr), t0i = V::add(ai, ci), t1r = V::sub(ar, cr), t1i = V::sub(ai, ci);
                D t2r = V::add(br, dr), t2i = V::add(bi, di), t3r = V::sub(br, dr), t3i = V::sub(bi, di);
                V::store(re(j0), V::add(t0r, t2r));
                V::store(im(j0), V::add(t0i, t2i));
                // times w^2, w and w^3, with w = cos - i sin: (u * w).re = ur cos + ui sin, .im = ui cos - ur sin
                D ur = V::sub(t0r, t2r), ui = V::sub(t0i, t2i);
                D c2 = V::bcast(w + 2), s2 = V::bcast(w + 3);
                V::store(re(j1), V::mul_add(ur, c2, V::mul(ui, s2)));
                V::store(im(j1), V::mul_sub(ui, c2, V::mul(ur, s2)));
                ur = V::add(t1r, t3i), ui = V::sub(t1i, t3r);              // t1 - i t3
                D c1 = V::bcast(w), s1 = V::bcast(w + 1);
                V::store(re(j2), V::mul_add(ur, c1, V::mul(ui, s1)));
                V::store(im(j2), V::mul_sub(ui, c1, V::mul(ur, s1)));
                ur = V::sub(t1r, t3i), ui = V::add(t1i, t3r);              // t1 + i t3
                D c3 = V::bcast(w + 4), s3 = V::bcast(w + 5);
                V::store(re(j3), V::mul_add(ur, c3, V::mul(ui, s3)));
                V::store(im(j3), V::mul_sub(ui, c3, V::mul(ur, s3)));
            }
        };
        // Undone: four blocks of q points at b become one block of 4q.
        auto backward = [&](int b, int q) {
            const double *tw = plan.tw + 2 * (N - 4 * q);
            for (int k = 0; k < q; k++) {
                if (TEST) fault_anywhere();
                int j0 = b + k, j1 = j0 + q, j2 = j1 + q, j3 = j2 + q;
                D ar = V::load(re(j0)), ai = V::load(im(j0)), br = V::load(re(j1)), bi = V::load(im(j1));
                D cr = V::load(re(j2)), ci = V::load(im(j2)), dr = V::load(re(j3)), di = V::load(im(j3));
                sum = V::fold(sum, V::bxor(V::xor3(V::xor3(V::bits(ar), V::bits(ai), V::bits(br)), V::bits(bi), V::bits(cr)),
                                           V::xor3(V::bits(ci), V::bits(dr), V::bits(di))));
                const double *w = tw + 6 * k;
                // times the conjugates, cos + i sin: (u * w).re = ur cos - ui sin, .im = ui cos + ur sin
                D c2 = V::bcast(w + 2), s2 = V::bcast(w + 3), c1 = V::bcast(w), s1 = V::bcast(w + 1);
                D c3 = V::bcast(w + 4), s3 = V::bcast(w + 5);
                D p1r = V::mul_sub(br, c2, V::mul(bi, s2)), p1i = V::mul_add(bi, c2, V::mul(br, s2));
                D p2r = V::mul_sub(cr, c1, V::mul(ci, s1)), p2i = V::mul_add(ci, c1, V::mul(cr, s1));
                D p3r = V::mul_sub(dr, c3, V::mul(di, s3)), p3i = V::mul_add(di, c3, V::mul(dr, s3));
                D s0r = V::add(ar, p1r), s0i = V::add(ai, p1i), s1r = V::sub(ar, p1r), s1i = V::sub(ai, p1i);
                D er = V::add(p2r, p3r), ei = V::add(p2i, p3i), fr = V::sub(p2r, p3r), fi = V::sub(p2i, p3i);
                V::store(re(j0), V::add(s0r, er));
                V::store(im(j0), V::add(s0i, ei));
                V::store(re(j2), V::sub(s0r, er));
                V::store(im(j2), V::sub(s0i, ei));
                V::store(re(j1), V::sub(s1r, fi));                         // s1 + i f
                V::store(im(j1), V::add(s1i, fr));
                V::store(re(j3), V::add(s1r, fi));                         // s1 - i f
                V::store(im(j3), V::sub(s1i, fr));
            }
        };
        // The first and the last pass run over the whole number. In between, each quarter is taken alone, and in it
        // each quarter of that (FFT_N / 16 points, 8 KiB of AVX-512 vectors) goes down to single points, is squared
        // ((r + i s)^2 = r r - s s + 2 i r s) and goes back while it is in the L1 cache. Pass by pass over the whole
        // number gives the same results, but was 12 % slower: every pass had to bring the number in from L2.
        forward(0, N / 4);
        for (int b1 = 0; b1 < N; b1 += N / 4) {
            forward(b1, N / 16);
            for (int b2 = b1; b2 < b1 + N / 4; b2 += N / 16) {
                for (int q = N / 64; q >= 1; q /= 4)
                    for (int b = b2; b < b2 + N / 16; b += 4 * q) forward(b, q);
                for (int j = b2; j < b2 + N / 16; j++) {
                    if (TEST) fault_anywhere();
                    D r = V::load(re(j)), s = V::load(im(j));
                    sum = V::fold(sum, V::bxor(V::bits(r), V::bits(s)));
                    V::store(re(j), V::mul_sub(r, r, V::mul(s, s)));
                    V::store(im(j), V::mul(V::add(r, r), s));
                }
                for (int q = 1; q <= N / 64; q *= 4)
                    for (int b = b2; b < b2 + N / 16; b += 4 * q) backward(b, q);
            }
            backward(b1, N / 16);
        }
        backward(0, N / 4);

        // ---- the carry step: weights off, round to whole numbers, bring every digit into its range. Each chain runs
        // over a quarter of the digits; then its carry goes into the first digits of the next one, and that of the last
        // chain to digit 0 (2^p = 1 modulo 2^p - 1). The first chain starts with -2: the "- 2" of the Lucas-Lehmer step.
        const D rnd = V::set1(FFT_ROUND);
        D c[FFT_CHAINS];
        c[0] = V::set1(-2.0);
        for (int s = 1; s < FFT_CHAINS; s++) c[s] = V::zero();
        double max_round = 0;
        for (int j = 0; j < Q4; j++) {
            // in use: every real part, the imaginary parts not yet reached, the carries
            if (int64_t w = fault_at((uint64_t)(N + FFT_CHAINS * (Q4 - j)) * L, (uint64_t)(1 + FFT_CHAINS) * L); w >= 0) {
                if (w < L) V::flip(sum, (int)w, f->bit);
                else if (w < (1 + FFT_CHAINS) * L) V::flip(c[(w - L) / L], (int)(w % L), f->bit);
                else if (w < (1 + FFT_CHAINS + N) * L) fft_flip(re((int)((w - (1 + FFT_CHAINS) * L) / L)) + w % L, f->bit);
                else {
                    int64_t i = (w - (1 + FFT_CHAINS + N) * L) / L;   // which of the imaginary parts not yet reached
                    fft_flip(im((int)(i / (Q4 - j) * Q4 + j + i % (Q4 - j))) + w % L, f->bit);
                }
            }
            U g = V::uzero(), gc = V::uzero();
            for (int s = 0; s < FFT_CHAINS; s++) {
                int l = s * Q4 + j;
                D x = V::load(re(l)), y = V::load(im(l));
                g = V::xor3(g, V::bits(x), V::bits(y));
                gc = V::bxor(gc, V::bits(c[s]));
                const double *wt = &plan.wt[4 * l];
                D t = V::mul_add(x, V::bcast(wt + 1), c[s]);
                D r = V::sub(V::add(t, rnd), rnd);
                if (TEST && check && it == 0)
                    for (int ln = 0; ln < L; ln++) {
                        double e = V::lane(t, ln) - V::lane(r, ln);
                        max_round = e > max_round ? e : -e > max_round ? -e : max_round;
                    }
                c[s] = V::sub(V::add(V::mul(r, V::bcast(wt + 3)), rnd), rnd);
                V::store(re(l), V::neg_mul_add(c[s], V::bcast(wt + 2), r));     // r - carry * base
            }
            sum = V::fold(V::fold(sum, g), gc);
        }
        {
            U gc = V::bits(c[0]);
            for (int s = 1; s < FFT_CHAINS; s++) gc = V::bxor(gc, V::bits(c[s]));
            sum = V::fold(sum, gc);
        }
        for (int s = 0; s < FFT_CHAINS; s++) {
            int l = (s + 1) % FFT_CHAINS * Q4;
            D cy = c[s];
            for (int i = 0; i < FFT_FIX; i++, l++) {
                D x = V::load(re(l));
                sum = V::fold(sum, V::bits(x));
                D t = V::add(x, cy);
                cy = V::sub(V::add(V::mul(t, V::bcast(&plan.wt[4 * l + 3])), rnd), rnd);
                V::store(re(l), V::neg_mul_add(cy, V::bcast(&plan.wt[4 * l + 2]), t));
            }
            D x = V::load(re(l));
            sum = V::fold(sum, V::bits(x));
            V::store(re(l), V::add(x, cy));     // what is left (nearly always 0) stays in this digit
        }
        if (TEST && check && it == 0) {
            check->max_round = max_round;
            for (int j = 0; j < N; j++) {
                D x = V::load(re(j));
                for (int l = 0; l < L; l++) check->out[(size_t)l * N + j] = V::lane(x, l);
            }
        }
    }

    // ---- the result: the exact bit patterns of all digits
    for (int j = 0; j < N; j++) {
        if (int64_t w = fault_at((uint64_t)(N - j) * L, L); w >= 0) {   // in use: the digits not yet added
            if (w < L) V::flip(sum, (int)w, f->bit);
            else fft_flip(re(j + (int)((w - L) / L)) + w % L, f->bit);
        }
        sum = V::fold(sum, V::bits(V::load(re(j))));
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int l = 0; l < L; l++) h = (h ^ V::ulane(sum, l)) * 0x100000001b3ULL;
    return h;
}

}   // namespace
