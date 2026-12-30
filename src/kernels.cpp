// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The only file that includes Eigen.
#include "kernels.hpp"

#include "common.hpp"
#include "kernels_fft.hpp"
#include "kernels_light.hpp"

#include <immintrin.h>
#include <Eigen/Dense>

#include <cstdlib>
#include <cstring>

#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
#error "Gratwanderung needs AVX-512 (Zen 4 or Zen 5): build with -march=znver4 (the Makefile does)"
#endif

const char *const kernel_names[K_COUNT] = {"fma", "avx2", "scalar", "gemm", "eigen", "ntt", "fft", "int", "fpdiv",
                                          "aes", "crc", "clmul", "bmi2", "sse", "movsb", "chase", "bigmul", "fftdram", "mem"};

const char *eigen_version() {
#ifdef EIGEN_VERSION_STRING
    return EIGEN_VERSION_STRING;
#else
#define GW_STR2(x) #x
#define GW_STR(x) GW_STR2(x)
    return GW_STR(EIGEN_WORLD_VERSION) "." GW_STR(EIGEN_MAJOR_VERSION) "." GW_STR(EIGEN_MINOR_VERSION);
#endif
}

// ---------------------------------------------------------------- input data
// The same in every process: the storm's processes check against the parent's results. Read-only after kernels_init().

namespace {

constexpr int FMA_ITERS = 20000;
constexpr int SCALAR_ITERS = 40000;
constexpr int GEMM_K = 256, GEMM_PANELS = 8;   // 8 x 48 KB A panels: L2 resident
constexpr int EIGEN_N = 128;
constexpr int NTT_VECTORS = 512, NTT_PASSES = 64;   // two arrays of 32 KiB, written in turn: beyond L1, inside L2

alignas(64) double s_tbl[64];
alignas(64) uint32_t s_itbl[4096];
double *s_A = nullptr;   // GEMM_PANELS * GEMM_K * 24
double *s_B = nullptr;   // GEMM_K * 8
Eigen::MatrixXd s_EA, s_EB, s_EL;

inline uint64_t hash512(__m512d v, uint64_t h) {
    alignas(64) uint64_t l[8];
    _mm512_store_si512((void *)l, _mm512_castpd_si512(v));
    for (int i = 0; i < 8; i++) h = (h ^ l[i]) * 0x100000001b3ULL;
    return h;
}

inline uint64_t hash256(__m256d v, uint64_t h) {
    alignas(32) uint64_t l[4];
    _mm256_store_si256((__m256i *)l, _mm256_castpd_si256(v));
    for (int i = 0; i < 4; i++) h = (h ^ l[i]) * 0x100000001b3ULL;
    return h;
}

// ---- fault hook (unit tests only)
// With FAULT = false, as the engine runs it, the hook is no code at all; else one bit of the state flips at step f->at.

inline void flip(__m512d &v, uint64_t lane, int bit) {
    alignas(64) uint64_t l[8];
    _mm512_store_si512((void *)l, _mm512_castpd_si512(v));
    l[lane % 8] ^= 1ULL << (bit & 63);
    v = _mm512_castsi512_pd(_mm512_load_si512((const void *)l));
}

inline void flip(__m256d &v, uint64_t lane, int bit) {
    alignas(32) uint64_t l[4];
    _mm256_store_si256((__m256i *)l, _mm256_castpd_si256(v));
    l[lane % 4] ^= 1ULL << (bit & 63);
    v = _mm256_castsi256_pd(_mm256_load_si256((const __m256i *)l));
}

// ---- running checksum
// The FMA chains multiply by a little less than 1, so a flipped low mantissa bit shrinks away. The DGEMM
// accumulators grow, and a growing sum rounds its lowest bits away (17 of 1000 random bit flips left no trace). So
// at intervals all accumulators are XORed, then rotated-and-added into a running sum (so that a difference that
// stays cannot cancel itself). The cost is about 2 % more instructions, on units the FMAs do not use. (avx2 needs
// none: its chains shrink 1000 times slower, and 998 of 1000 flips show without.)
constexpr int FMA_FOLD = 32;    // steps between two folds: fma
constexpr int GEMM_FOLD = 16;   // gemm

template <int N>
inline __attribute__((always_inline)) __m512i fold(__m512i sum, const __m512d (&v)[N]) {
    __m512i x = _mm512_castpd_si512(v[0]);
    int i = 1;
    for (; i + 1 < N; i += 2) x = _mm512_ternarylogic_epi64(x, _mm512_castpd_si512(v[i]), _mm512_castpd_si512(v[i + 1]), 0x96);
    if (i < N) x = _mm512_xor_si512(x, _mm512_castpd_si512(v[i]));
    return _mm512_add_epi64(_mm512_rol_epi64(sum, 9), x);
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t fma_body(int iters, KernelFault *f) {
    __m512d acc[12], ad[8];
    for (int i = 0; i < 12; i++) acc[i] = _mm512_load_pd(s_tbl + 8 * (i % 8));
    for (int i = 0; i < 8; i++) ad[i] = _mm512_load_pd(s_tbl + 8 * ((i + 3) % 8));
    const __m512d a = _mm512_set1_pd(0.99999904632568359375), b = _mm512_set1_pd(1.25e-6);
    const __m512d c = _mm512_set1_pd(0.3141592653589793);
    __m512i sum = _mm512_setzero_si512();
    for (int it = 0; it < iters; it += 2) {
        if (FAULT && (uint64_t)(it / 2) == f->at) {
            uint64_t w = f->which % 160;
            if (w < 96) flip(acc[w / 8], w, f->bit);
            else flip(ad[(w - 96) / 8], w, f->bit);
            f->done = true;
        }
        for (int i = 0; i < 4; i++) acc[i] = _mm512_fmadd_pd(acc[i], _mm512_load_pd(s_tbl + 8 * i), b);
        for (int i = 4; i < 12; i++) acc[i] = _mm512_fmadd_pd(acc[i], a, b);
        for (int i = 0; i < 8; i++) ad[i] = _mm512_add_pd(ad[i], c);
        for (int i = 0; i < 4; i++) acc[i] = _mm512_fmadd_pd(acc[i], _mm512_load_pd(s_tbl + 8 * (i + 4)), b);
        for (int i = 4; i < 12; i++) acc[i] = _mm512_fmadd_pd(acc[i], a, b);
        for (int i = 0; i < 8; i++) ad[i] = _mm512_sub_pd(ad[i], c);
        if ((it & (FMA_FOLD - 2)) == FMA_FOLD - 2) sum = fold(fold(sum, acc), ad);
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 12; i++) h = hash512(acc[i], h);
    for (int i = 0; i < 8; i++) h = hash512(ad[i], h);
    return hash512(_mm512_castsi512_pd(sum), h);
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t avx2_body(int iters, KernelFault *f) {
    __m256d acc[12], ad[4];
    for (int i = 0; i < 12; i++) acc[i] = _mm256_loadu_pd(s_tbl + 4 * i);
    for (int i = 0; i < 4; i++) ad[i] = _mm256_loadu_pd(s_tbl + 48 + 4 * i);
    const __m256d a = _mm256_set1_pd(0.99999904632568359375), b = _mm256_set1_pd(1.25e-6);
    const __m256d c = _mm256_set1_pd(0.3141592653589793);
    for (int it = 0; it < iters; it += 2) {
        if (FAULT && (uint64_t)(it / 2) == f->at) {
            uint64_t w = f->which % 64;
            if (w < 48) flip(acc[w / 4], w, f->bit);
            else flip(ad[(w - 48) / 4], w, f->bit);
            f->done = true;
        }
        for (int i = 0; i < 12; i++) acc[i] = _mm256_fmadd_pd(acc[i], a, b);
        for (int i = 0; i < 4; i++) ad[i] = _mm256_add_pd(ad[i], c);
        for (int i = 0; i < 12; i++) acc[i] = _mm256_fmadd_pd(acc[i], a, b);
        for (int i = 0; i < 4; i++) ad[i] = _mm256_sub_pd(ad[i], c);
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 12; i++) h = hash256(acc[i], h);
    for (int i = 0; i < 4; i++) h = hash256(ad[i], h);
    return h;
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t scalar_body(int iters, KernelFault *f) {
    uint64_t x = 0x243f6a8885a308d3ULL, y = 0x13198a2e03707344ULL, h = 0;
    for (int i = 0; i < iters; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            (f->which % 3 == 0 ? x : f->which % 3 == 1 ? y : h) ^= 1ULL << (f->bit & 63);
            f->done = true;
        }
        uint32_t t = s_itbl[(x >> 20) & 4095];
        if ((x ^ t) & 1) x = (x << 7 | x >> 57) + t;
        else             x ^= (uint64_t)t * 0x9e3779b97f4a7c15ULL;
        if (t & 0x80) y += x >> 3; else y ^= x << 5;
        h += x ^ y;
    }
    // a flipped top bit of x or y changes h by 2^63 per step, which adds up to nothing over an even number of steps
    return mix64(h ^ mix64(x) ^ mix64(~y));
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t gemm_body(KernelFault *f) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int p = 0; p < GEMM_PANELS; p++) {
        const double *A = s_A + (size_t)p * GEMM_K * 24;
        __m512d c[3][8];
        for (int r = 0; r < 3; r++)
            for (int j = 0; j < 8; j++) c[r][j] = _mm512_setzero_pd();
        __m512i sum = _mm512_setzero_si512();
        for (int k = 0; k < GEMM_K; k++) {
            if (FAULT && (uint64_t)(p * GEMM_K + k) == f->at) {
                uint64_t w = f->which % 192;
                flip(c[w / 64][w / 8 % 8], w, f->bit);
                f->done = true;
            }
            if ((k & (GEMM_FOLD - 1)) == 0 && k) sum = fold(fold(fold(sum, c[0]), c[1]), c[2]);
            __m512d a0 = _mm512_load_pd(A + k * 24), a1 = _mm512_load_pd(A + k * 24 + 8),
                    a2 = _mm512_load_pd(A + k * 24 + 16);
            const double *B = s_B + k * 8;
            for (int j = 0; j < 8; j++) {
                __m512d bj = _mm512_set1_pd(B[j]);
                c[0][j] = _mm512_fmadd_pd(a0, bj, c[0][j]);
                c[1][j] = _mm512_fmadd_pd(a1, bj, c[1][j]);
                c[2][j] = _mm512_fmadd_pd(a2, bj, c[2][j]);
            }
        }
        for (int r = 0; r < 3; r++)
            for (int j = 0; j < 8; j++) h = hash512(c[r][j], h);
        h = hash512(_mm512_castsi512_pd(sum), h);
    }
    return h;
}

// The code path of the first crash this tool was written for (Eigen picks its AVX-512 kernels).
template <bool FAULT>
inline __attribute__((always_inline)) uint64_t eigen_body(Eigen::MatrixXd &C, KernelFault *f) {
    C.noalias() = s_EA * s_EB;
    if (FAULT) {   // one step: between the product and the solve
        uint64_t bits;
        double *e = C.data() + f->which % (uint64_t)C.size();
        memcpy(&bits, e, 8);
        bits ^= 1ULL << (f->bit & 63);
        memcpy(e, &bits, 8);
        f->done = true;
    }
    s_EL.triangularView<Eigen::Lower>().solveInPlace(C);
    uint64_t h = 0xcbf29ce484222325ULL;
    const uint64_t *p = reinterpret_cast<const uint64_t *>(C.data());
    for (long i = 0; i < C.size(); i++) h = (h ^ p[i]) * 0x100000001b3ULL;
    return h;
}

// ---- the ntt kernel
// The load of a number-theoretic transform on the AVX-512 integer units, but no transform of anything: a true
// butterfly reduces modulo the prime, which forgets the upper bits of a lane, and the 52-bit multiplier never
// reads them. Here every butterfly is two lifting steps, X = odd * X + F(Y), then Y = (odd * reverse(Y) + G(X) ^
// ...) + ..., each one-to-one whatever F and G are. So a flipped bit in the array can never disappear, and the
// reversal of all 512 bits brings the upper bits of a lane to where the next pass's multiplier reads them.
constexpr uint64_t NTT_P = 0x3fffffd900001ULL;      // a prime of 50 bits, 1 modulo 2^20
constexpr uint64_t NTT_ROOT = 0x32390d2b1ec2cULL;   // of order 2^20 modulo NTT_P
constexpr int NTT_TW = 16;                          // vectors of twiddle factors

constexpr uint64_t ntt_mulmod(uint64_t a, uint64_t b) { return (uint64_t)((unsigned __int128)a * b % NTT_P); }

// W: residues modulo NTT_P, scattered powers of the root; WP: floor(W 2^52 / P), for Shoup's method.
struct NttTwiddles {
    alignas(64) uint64_t w[NTT_TW * 8], wp[NTT_TW * 8];
    constexpr NttTwiddles() : w(), wp() {
        uint64_t x = NTT_ROOT;
        for (int i = 0; i < NTT_TW * 8; i++) {
            x = ntt_mulmod(ntt_mulmod(x, x), NTT_ROOT);
            w[i] = x;
            wp[i] = (uint64_t)(((unsigned __int128)x << 52) / NTT_P);
        }
    }
};
constexpr NttTwiddles s_ntt_tw;

inline __m512i ntt_hash(__m512i h, __m512i v) {   // one-to-one in h and in v
    return _mm512_mullo_epi64(_mm512_xor_si512(h, v), _mm512_set1_epi64(0x100000001b3LL));
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t ntt_body(uint64_t *buf, KernelFault *f) {
    constexpr int V = NTT_VECTORS;
    uint64_t *A = buf, *B = buf + V * 8;
    {   // a counter through a mixing function
        const __m512i gamma = _mm512_set1_epi64((long long)0x9e3779b97f4a7c15ULL);
        const __m512i c1 = _mm512_set1_epi64((long long)0xbf58476d1ce4e5b9ULL), c2 = _mm512_set1_epi64((long long)0x94d049bb133111ebULL);
        __m512i ctr = _mm512_mullo_epi64(_mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1), gamma);
        for (int i = 0; i < V; i++) {
            __m512i z = ctr;
            ctr = _mm512_add_epi64(ctr, _mm512_slli_epi64(gamma, 3));
            z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
            z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
            _mm512_store_si512(A + 8 * i, _mm512_xor_si512(z, _mm512_srli_epi64(z, 31)));
        }
    }
    const __m512i zero = _mm512_setzero_si512();
    const __m512i p = _mm512_set1_epi64((long long)NTT_P), pneg = _mm512_set1_epi64((long long)((1ULL << 52) - NTT_P));
    const __m512i m52 = _mm512_set1_epi64((1LL << 52) - 1);
    const __m512i k0 = _mm512_set1_epi64(0x85ebca6bLL), k1 = _mm512_set1_epi64(0xc2b2ae35LL);            // 32 bits
    const __m512i k2 = _mm512_set1_epi64((long long)0xd6e8feb86659fd93ULL);                                // 64 bits
    const __m512i k3 = _mm512_set1_epi64(0x000b5ad4eceda1ceLL), k4 = _mm512_set1_epi64(0x000f1bbcdcbfa53fLL);   // 52 bits
    const __m512i k5 = _mm512_set1_epi64((long long)0x9fb21c651e98df25ULL), k6 = _mm512_set1_epi64((long long)0xc2b2ae3d27d4eb4fULL);   // odd
    const __m512i k7 = _mm512_set1_epi64(0x0009e3779b97f4a7LL), k8 = _mm512_set1_epi64(0x000c6a4a7935bd1fLL);   // 52 bits
    const __m512i bit_reverse = _mm512_set1_epi64((long long)0x8040201008040201ULL);   // as a matrix over GF(2)
    const __m512i byte_reverse = _mm512_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                                                 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
                                                 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63);
    const __m512i lanes_lo = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0), lanes_hi = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
    for (int s = 0; s < NTT_PASSES; s++) {
        for (int i = 0; i < V / 2; i++) {
            if (FAULT && (uint64_t)(s * (V / 2) + i) == f->at) {
                // in use: the 2 i vectors of B written so far, and those of A not read yet: A[i .. V/2) and A[V/2 + i .. V)
                uint64_t w = f->which % (uint64_t)(V * 8), v = w / 8;
                uint64_t *word = v < (uint64_t)(2 * i) ? B + w : v < (uint64_t)(V / 2 + i) ? A + w - 8 * i : A + w;
                *word ^= 1ULL << (f->bit & 63);
                f->done = true;
            }
            __m512i x = _mm512_load_si512(A + 8 * i), y = _mm512_load_si512(A + 8 * (i + V / 2));
            const int t = (i + 5 * s) & (NTT_TW - 1);
            // W * Y modulo P by Shoup's method, on the low 52 bits of Y: quotient, remainder, one conditional subtract
            __m512i q = _mm512_madd52hi_epu64(zero, y, _mm512_load_si512(s_ntt_tw.wp + 8 * t));
            __m512i r = _mm512_madd52lo_epu64(zero, y, _mm512_load_si512(s_ntt_tw.w + 8 * t));
            r = _mm512_and_si512(_mm512_madd52lo_epu64(r, q, pneg), m52);
            r = _mm512_mask_sub_epi64(r, _mm512_cmpge_epu64_mask(r, p), r, p);
            // lift 1: X = K5 X + lo52(Y K3) + hi52(Y K4) + (W Y mod P)
            x = _mm512_mullo_epi64(x, k5);
            x = _mm512_madd52lo_epu64(x, y, k3);
            x = _mm512_madd52hi_epu64(x, y, k4);
            x = _mm512_add_epi64(x, r);
            // lift 2: Y = ((K6 reverse(Y) + lo52(X K7) + hi52(X K8)) ^ lo64(X K2) ^ hi32(X) K1) + (lo32(X) K0 ^ hi32(X) lo32(X))
            __m512i xh = _mm512_srli_epi64(x, 32);
            y = _mm512_permutexvar_epi8(byte_reverse, _mm512_gf2p8affine_epi64_epi8(y, bit_reverse, 0));
            y = _mm512_mullo_epi64(y, k6);
            y = _mm512_madd52lo_epu64(y, x, k7);
            y = _mm512_madd52hi_epu64(y, x, k8);
            y = _mm512_ternarylogic_epi64(y, _mm512_mullo_epi64(x, k2), _mm512_mul_epu32(xh, k1), 0x96);
            y = _mm512_add_epi64(y, _mm512_xor_si512(_mm512_mul_epu32(x, k0), _mm512_mul_epu32(xh, x)));
            _mm512_store_si512(B + 16 * i, _mm512_permutex2var_epi64(x, lanes_lo, y));
            _mm512_store_si512(B + 16 * i + 8, _mm512_permutex2var_epi64(x, lanes_hi, y));
        }
        std::swap(A, B);
    }
    __m512i h0 = _mm512_set1_epi64((long long)0xcbf29ce484222325ULL), h1 = h0;
    for (int i = 0; i < V; i += 2) {
        h0 = ntt_hash(h0, _mm512_load_si512(A + 8 * i));
        h1 = ntt_hash(h1, _mm512_load_si512(A + 8 * i + 8));
    }
    return hash512(_mm512_castsi512_pd(h1), hash512(_mm512_castsi512_pd(h0), 0xcbf29ce484222325ULL));
}

// separate functions, so a profile names the kernel
__attribute__((noinline)) uint64_t k_fma() { return fma_body<false>(FMA_ITERS, nullptr); }
__attribute__((noinline)) uint64_t k_avx2() { return avx2_body<false>(FMA_ITERS, nullptr); }
__attribute__((noinline)) uint64_t k_scalar() { return scalar_body<false>(SCALAR_ITERS, nullptr); }
__attribute__((noinline)) uint64_t k_gemm() { return gemm_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_eigen(Eigen::MatrixXd &C) { return eigen_body<false>(C, nullptr); }
__attribute__((noinline)) uint64_t k_ntt(uint64_t *buf) { return ntt_body<false>(buf, nullptr); }
}   // namespace

void kernels_init() {
    if (s_A) return;
    Rng r(0x5eed1234abcdULL);
    for (int i = 0; i < 64; i++) s_tbl[i] = 0.9990 + 0.0009 * r.uni();   // FMA multipliers just below 1
    for (int i = 0; i < 4096; i++) s_itbl[i] = (uint32_t)r.next();
    s_A = (double *)aligned_alloc(64, sizeof(double) * GEMM_PANELS * GEMM_K * 24);
    s_B = (double *)aligned_alloc(64, sizeof(double) * GEMM_K * 8);
    if (!s_A || !s_B) abort();
    for (int i = 0; i < GEMM_PANELS * GEMM_K * 24; i++) s_A[i] = 2.0 * r.uni() - 1.0;
    for (int i = 0; i < GEMM_K * 8; i++) s_B[i] = 2.0 * r.uni() - 1.0;
    s_EA.resize(EIGEN_N, EIGEN_N);
    s_EB.resize(EIGEN_N, EIGEN_N);
    s_EL.resize(EIGEN_N, EIGEN_N);
    for (int j = 0; j < EIGEN_N; j++)
        for (int i = 0; i < EIGEN_N; i++) {
            s_EA(i, j) = 2.0 * r.uni() - 1.0;
            s_EB(i, j) = 2.0 * r.uni() - 1.0;
            s_EL(i, j) = (i > j) ? (2.0 * r.uni() - 1.0) / EIGEN_N : (i == j ? 1.0 + r.uni() : 0.0);
        }
}

// No kernel reads what it has not written in the same unit: nothing is cleared, and a process touches only what it uses.
struct KernelScratch::Impl {
    Eigen::MatrixXd C{EIGEN_N, EIGEN_N};
    alignas(64) unsigned char copy[2][LIGHT_COPY_BYTES];   // movsb
    alignas(64) uint64_t ntt[2 * NTT_VECTORS * 8];         // the two arrays of ntt
    alignas(64) double fft[FFT_WORK_DOUBLES];              // the numbers fft squares
    alignas(64) double fftdram[FFTDRAM_WORK_DOUBLES];      // and those of fftdram
};
KernelScratch::KernelScratch() : impl(new Impl) {}
KernelScratch::~KernelScratch() { delete impl; }

uint64_t run_kernel(Kernel k, KernelScratch &scratch) {
    switch (k) {
    case K_FMA:    return k_fma();
    case K_AVX2:   return k_avx2();
    case K_SCALAR: return k_scalar();
    case K_GEMM:   return k_gemm();
    case K_EIGEN:  return k_eigen(scratch.impl->C);
    case K_NTT:    return k_ntt(scratch.impl->ntt);
    case K_FFT:    return fft_run(scratch.impl->fft);
    case K_FFTDRAM:
        _mm256_zeroupper();   // it runs without AVX (see run_sse in kernels_light.cpp)
        return fftdram_run(scratch.impl->fftdram);
    default:       return run_light_kernel(k, scratch.impl->copy[0], scratch.impl->copy[1]);
    }
}

uint64_t kernel_steps(Kernel k) {
    switch (k) {
    case K_FMA: case K_AVX2: return FMA_ITERS / 2;
    case K_SCALAR: return SCALAR_ITERS;
    case K_GEMM: return GEMM_PANELS * GEMM_K;
    case K_EIGEN: return 1;
    case K_NTT: return NTT_PASSES * (NTT_VECTORS / 2);
    case K_FFT: return fft_steps(FFT_ITERS);
    case K_FFTDRAM: return fft_steps(FFTDRAM_ITERS);
    default: return light_kernel_steps(k);
    }
}

uint64_t run_kernel_with_fault(Kernel k, KernelScratch &scratch, KernelFault &fault) {
    fault.at %= kernel_steps(k);
    fault.done = false;
    switch (k) {
    case K_FMA:    return fma_body<true>(FMA_ITERS, &fault);
    case K_AVX2:   return avx2_body<true>(FMA_ITERS, &fault);
    case K_SCALAR: return scalar_body<true>(SCALAR_ITERS, &fault);
    case K_GEMM:   return gemm_body<true>(&fault);
    case K_EIGEN:  return eigen_body<true>(scratch.impl->C, &fault);
    case K_NTT:    return ntt_body<true>(scratch.impl->ntt, &fault);
    case K_FFT:    return fft_run_with_fault(scratch.impl->fft, fault);
    case K_FFTDRAM:
        _mm256_zeroupper();
        return fftdram_run_with_fault(scratch.impl->fftdram, fault);
    default:       return run_light_kernel_with_fault(k, scratch.impl->copy[0], scratch.impl->copy[1], fault);
    }
}

void kernel_fft_check(Kernel k, KernelScratch &scratch, FftCheck &c) {
    c.n = FFT_N;
    c.p = FFT_P;
    c.lanes = k == K_FFT ? FFT_LANES : FFTDRAM_LANES;
    c.in.assign((size_t)c.n * (size_t)c.lanes, 0.0);
    c.out.assign((size_t)c.n * (size_t)c.lanes, 0.0);
    FftProbe probe{c.in.data(), c.out.data(), 0};
    if (k == K_FFT) {
        fft_check(scratch.impl->fft, probe);
    } else {
        _mm256_zeroupper();
        fftdram_check(scratch.impl->fftdram, probe);
    }
    c.max_round = probe.max_round;
}
