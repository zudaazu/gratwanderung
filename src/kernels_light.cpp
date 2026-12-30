// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Compiled without auto-vectorisation (see kernels_light.hpp).
#include "kernels_light.hpp"

#include "common.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

// Every kernel keeps its whole state in the checksum: the state either goes through a one-to-one update (a
// difference can never disappear) or is added to the checksum before it is used.

constexpr int INT_ITERS = 5000, FPDIV_ITERS = 2500, AES_ITERS = 28000, CRC_ITERS = 24000, CLMUL_ITERS = 10000,
              BMI2_ITERS = 6000, SSE_ITERS = 3500, MOVSB_COPIES = 256, CHASE_STEPS = 8000, BIGMUL_STEPS = 40;
constexpr size_t MOVSB_BYTES = LIGHT_COPY_BYTES - 64 - 8;   // 4133, an odd length: every copy ends inside a word
constexpr uint32_t CHASE_SIZE = 1u << 16;     // 65536 x 4 bytes = 256 KiB: beyond L1, inside L2
constexpr uint64_t LCG_MUL = 6364136223846793005ULL, LCG_ADD = 1442695040888963407ULL;

uint32_t *s_chase = nullptr;                  // one cycle through all CHASE_SIZE entries
std::once_flag s_chase_once;

inline uint64_t rotl(uint64_t x, int r) { return x << r | x >> (64 - r); }
inline uint64_t bits_of(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
inline void flip_double(double &d, int bit) {
    uint64_t u = bits_of(d) ^ 1ULL << (bit & 63);
    memcpy(&d, &u, 8);
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t int_body(KernelFault *f) {
    uint64_t x = 0x243f6a8885a308d3ULL, y = 0x13198a2e03707344ULL, h = 0xa4093822299f31d0ULL;
    for (int i = 0; i < INT_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            (f->which % 3 == 0 ? x : f->which % 3 == 1 ? y : h) ^= 1ULL << (f->bit & 63);
            f->done = true;
        }
        x = x * LCG_MUL + LCG_ADD;
        uint64_t d = (y >> 33) | 1;                  // a 31-bit divisor
        uint64_t q = x / d, r = x % d;               // one div instruction gives both
        int64_t sq = (int64_t)(x ^ y) / (int64_t)(d + 2);   // and a signed one
        y = y * 0xd1342543de82ef95ULL + q;           // one-to-one in y
        h = rotl(h, 7) + (r ^ (uint64_t)sq);         // one-to-one in h
    }
    return mix64(h ^ mix64(x) ^ mix64(~y));
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t fpdiv_body(KernelFault *f) {
    uint64_t x = 0x082efa98ec4e6c89ULL, h = 0x452821e638d01377ULL;
    double a = 1.5, b = 0.5;
    for (int i = 0; i < FPDIV_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            switch (f->which % 4) {
            case 0: x ^= 1ULL << (f->bit & 63); break;
            case 1: h ^= 1ULL << (f->bit & 63); break;
            case 2: flip_double(a, f->bit); break;
            default: flip_double(b, f->bit); break;
            }
            f->done = true;
        }
        h = rotl(h, 9) + bits_of(a);                 // before it is used: the divisions
        h = rotl(h, 9) + bits_of(b);                 // below would shrink a small difference away
        x = x * LCG_MUL + LCG_ADD;
        double u = 1.0 + (double)(x >> 12) * 0x1p-52;   // 1 <= u < 2
        a = __builtin_sqrt(u * 3.0 + a) / (a + 0.75);
        b = (u + b) / __builtin_sqrt(b + 2.0);
    }
    return mix64(h ^ mix64(x) ^ bits_of(a) ^ rotl(bits_of(b), 32));
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t aes_body(KernelFault *f) {
    // as many chains as the two AES units take in the four cycles a round lasts
    __m128i s0 = _mm_set_epi64x((long long)mix64(1), (long long)mix64(101)), s1 = _mm_set_epi64x((long long)mix64(2), (long long)mix64(102)),
            s2 = _mm_set_epi64x((long long)mix64(3), (long long)mix64(103)), s3 = _mm_set_epi64x((long long)mix64(4), (long long)mix64(104));
    const __m128i key = _mm_set_epi64x(0x0f0e0d0c0b0a0908LL, 0x0706050403020100LL);
    for (int i = 0; i < AES_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            __m128i m = f->which & 1 ? _mm_set_epi64x((long long)(1ULL << (f->bit & 63)), 0)
                                     : _mm_set_epi64x(0, (long long)(1ULL << (f->bit & 63)));
            switch (f->which / 2 % 4) {
            case 0: s0 = _mm_xor_si128(s0, m); break;
            case 1: s1 = _mm_xor_si128(s1, m); break;
            case 2: s2 = _mm_xor_si128(s2, m); break;
            default: s3 = _mm_xor_si128(s3, m); break;
            }
            f->done = true;
        }
        s0 = _mm_aesenc_si128(s0, key);   // a round is one-to-one: a difference never disappears
        s1 = _mm_aesenc_si128(s1, key);
        s2 = _mm_aesdec_si128(s2, key);
        s3 = _mm_aesdec_si128(s3, key);
    }
    uint64_t h = 0xcbf29ce484222325ULL;
    for (__m128i s : {s0, s1, s2, s3}) {
        h = (h ^ (uint64_t)_mm_cvtsi128_si64(s)) * 0x100000001b3ULL;
        h = (h ^ (uint64_t)_mm_extract_epi64(s, 1)) * 0x100000001b3ULL;
    }
    return h;
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t crc_body(KernelFault *f) {
    uint64_t x = 0xbe5466cf34e90c6cULL, c[3] = {0x11111111, 0x22222222, 0x33333333};
    for (int i = 0; i < CRC_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            if (f->which % 4 == 3) x ^= 1ULL << (f->bit & 63);
            else c[f->which % 4] ^= 1ULL << (f->bit & 31);   // a CRC register has 32 bits
            f->done = true;
        }
        x = x * LCG_MUL + LCG_ADD;
        c[0] = _mm_crc32_u64(c[0], x);               // one-to-one in the register for a given x
        c[1] = _mm_crc32_u64(c[1], x >> 7);
        c[2] = _mm_crc32_u64(c[2], ~x);
    }
    return mix64(c[0] | c[1] << 32) ^ mix64(c[2] ^ mix64(x));
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t clmul_body(KernelFault *f) {
    uint64_t x = 0xc0ac29b7c97c50ddULL, h = 0x3f84d5b5b5470917ULL;
    __m128i acc = _mm_set_epi64x(0x1234567890abcdefLL, 0x0fedcba987654321LL);
    const __m128i key = _mm_set_epi64x((long long)0xc200000000000000ULL, 0x1b);
    for (int i = 0; i < CLMUL_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            uint64_t m = 1ULL << (f->bit & 63);
            switch (f->which % 4) {
            case 0: x ^= m; break;
            case 1: h ^= m; break;
            case 2: acc = _mm_xor_si128(acc, _mm_set_epi64x(0, (long long)m)); break;
            default: acc = _mm_xor_si128(acc, _mm_set_epi64x((long long)m, 0)); break;
            }
            f->done = true;
        }
        h = rotl(h, 9) + (uint64_t)_mm_cvtsi128_si64(acc);     // before use: the fold below
        h = rotl(h, 9) + (uint64_t)_mm_extract_epi64(acc, 1);  // need not be one-to-one
        x = x * LCG_MUL + LCG_ADD;
        __m128i v = _mm_xor_si128(acc, _mm_set_epi64x((long long)~x, (long long)x));
        acc = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(v, key, 0x00), _mm_clmulepi64_si128(v, key, 0x11)),
                            _mm_shuffle_epi32(v, 0x4e));
    }
    return mix64(h ^ mix64(x)) ^ (uint64_t)_mm_cvtsi128_si64(acc) ^ rotl((uint64_t)_mm_extract_epi64(acc, 1), 32);
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t bmi2_body(KernelFault *f) {
    uint64_t x = 0x9216d5d98979fb1bULL, y = 0xd1310ba698dfb5acULL, h = 0x2ffd72dbd01adfb7ULL;
    for (int i = 0; i < BMI2_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            (f->which % 3 == 0 ? x : f->which % 3 == 1 ? y : h) ^= 1ULL << (f->bit & 63);
            f->done = true;
        }
        h = rotl(h, 11) + y;                         // before use
        x = x * LCG_MUL + LCG_ADD;
        uint64_t mask = rotl(y, 17) ^ x;
        uint64_t a = _pext_u64(x, mask), b = _pdep_u64(a, ~mask);
        unsigned long long hi;
        uint64_t lo = _mulx_u64(x, y | 1, &hi);
        y = (y >> 13 | y << 51) + (hi ^ b);          // rorx
        h ^= _bzhi_u64(lo, (unsigned)(a & 63)) + (lo & ~b);
    }
    return mix64(h ^ mix64(x) ^ mix64(~y));
}

// Legacy SSE encoding (no VEX prefix), as old binaries have it: compiled without AVX. It uses the compiler's
// vector types, because the intrinsics are built for this file's AVX-512 target.
typedef double V2d __attribute__((vector_size(16)));
typedef unsigned long long V2u __attribute__((vector_size(16)));

template <bool FAULT>
__attribute__((noinline, target("no-avx"))) uint64_t sse_body(KernelFault *f) {
    V2d a[4] = {{1.125, 1.25}, {1.375, 1.5}, {1.625, 1.75}, {1.875, 1.0625}};
    const V2d m = {1.0000002, 0.9999998}, c = {1e-7, -1e-7}, d = {1.0000001, 0.9999999};
    V2u h = {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL};
    for (int i = 0; i < SSE_ITERS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            V2u u = (V2u)a[f->which / 2 % 4];
            u[f->which & 1] ^= 1ULL << (f->bit & 63);
            a[f->which / 2 % 4] = (V2d)u;
            f->done = true;
        }
        for (int j = 0; j < 4; j++) h = ((h << 9) | (h >> 55)) + (V2u)a[j];   // before use
        for (int j = 0; j < 4; j++) a[j] = (a[j] * m + c) / d;                // mulpd, addpd, divpd
    }
    for (int j = 0; j < 4; j++) h = ((h << 9) | (h >> 55)) + (V2u)a[j];
    return mix64(h[0] ^ mix64(h[1]));
}

// The copies go back and forth, each time from and to another alignment: an error in any travels to the check at the end.
template <bool FAULT>
inline __attribute__((always_inline)) uint64_t movsb_body(unsigned char *buf0, unsigned char *buf1, KernelFault *f) {
    uint64_t x = 0xba7c9045f12c7f99ULL;
    for (size_t i = 0; i < MOVSB_BYTES; i += 8) {
        x = x * LCG_MUL + LCG_ADD;
        memcpy(buf0 + i, &x, std::min<size_t>(8, MOVSB_BYTES - i));
    }
    unsigned char *from = buf0, *to = buf1;
    size_t from_off = 0;
    for (int i = 0; i < MOVSB_COPIES; i++) {
        x = x * LCG_MUL + LCG_ADD;
        size_t to_off = (x >> 40) & 63;
        void *dst = to + to_off;
        const void *src = from + from_off;
        size_t n = MOVSB_BYTES;
        __asm__ volatile("rep movsb" : "+D"(dst), "+S"(src), "+c"(n) : : "memory");
        if (FAULT && (uint64_t)i == f->at) {
            to[to_off + f->which % MOVSB_BYTES] ^= (unsigned char)(1u << (f->bit & 7));
            f->done = true;
        }
        std::swap(from, to);
        from_off = to_off;
    }
    uint64_t h = 0xcbf29ce484222325ULL, w = 0;
    for (size_t i = 0; i < MOVSB_BYTES; i += 8) {
        w = 0;
        memcpy(&w, from + from_off + i, std::min<size_t>(8, MOVSB_BYTES - i));
        h = rotl(h, 9) + w;
    }
    return mix64(h);
}

void build_chase_table() {
    // Sattolo's shuffle: a permutation that is one single cycle, so a walk never closes early
    uint32_t *t = (uint32_t *)aligned_alloc(4096, CHASE_SIZE * sizeof(uint32_t));
    if (!t) abort();
    for (uint32_t i = 0; i < CHASE_SIZE; i++) t[i] = i;
    Rng r(0xc4a5e7ab1eULL);
    for (uint32_t i = CHASE_SIZE - 1; i > 0; i--) std::swap(t[i], t[r.next() % i]);
    s_chase = t;
}

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t chase_body(KernelFault *f) {
    std::call_once(s_chase_once, build_chase_table);   // not in kernels_init(): a storm process that runs another
    const uint32_t *next = s_chase;                    // kernel should not pay for the table
    uint64_t h = 0x636920d871574e69ULL;
    uint32_t p = 12345;
    for (int i = 0; i < CHASE_STEPS; i++) {
        if (FAULT && (uint64_t)i == f->at) {
            p ^= 1u << (f->bit & 15);                  // stays inside the table
            f->done = true;
        }
        p = next[p];
        h = rotl(h, 5) + p;
    }
    return mix64(h);
}

// ---- the bigmul kernel: multi-precision multiplies, as the basecase of a bignum library does them
// In assembly, so that every compiler keeps the carry chains: out of add-with-carry intrinsics a compiler makes
// one chain at most, and none that keeps two carries.

// r[0..n] = r[0..n) + a[0..n) * m: one row of the schoolbook product; n is a multiple of 4. MULX leaves the flags
// alone, so two carry chains run side by side: ADCX links the high halves of the products through the carry flag,
// ADOX adds what is in r through the overflow flag.
__attribute__((noinline)) void addmul_row(uint64_t *r, const uint64_t *a, uint64_t m, long n) {
    long i = -n;
    uint64_t lo, hi0, hi1;
    __asm__ volatile(
        "xor %k[hi1], %k[hi1]\n\t"                   // clears both carries as well
        "1:\n\t"
        "mulx (%[a],%[i],8), %[lo], %[hi0]\n\t"
        "adcx %[hi1], %[lo]\n\t"
        "adox (%[r],%[i],8), %[lo]\n\t"
        "mov %[lo], (%[r],%[i],8)\n\t"
        "mulx 8(%[a],%[i],8), %[lo], %[hi1]\n\t"
        "adcx %[hi0], %[lo]\n\t"
        "adox 8(%[r],%[i],8), %[lo]\n\t"
        "mov %[lo], 8(%[r],%[i],8)\n\t"
        "mulx 16(%[a],%[i],8), %[lo], %[hi0]\n\t"
        "adcx %[hi1], %[lo]\n\t"
        "adox 16(%[r],%[i],8), %[lo]\n\t"
        "mov %[lo], 16(%[r],%[i],8)\n\t"
        "mulx 24(%[a],%[i],8), %[lo], %[hi1]\n\t"
        "adcx %[hi0], %[lo]\n\t"
        "adox 24(%[r],%[i],8), %[lo]\n\t"
        "mov %[lo], 24(%[r],%[i],8)\n\t"
        "lea 4(%[i]), %[i]\n\t"                      // lea, jrcxz and mov leave both carries alone
        "jrcxz 2f\n\t"
        "jmp 1b\n\t"
        "2:\n\t"
        "mov $0, %k[lo]\n\t"
        "adcx %[lo], %[hi1]\n\t"                     // the last high half and both carries
        "adox %[lo], %[hi1]\n\t"
        "mov %[hi1], (%[r])\n\t"
        : [i] "+c"(i), [lo] "=&r"(lo), [hi0] "=&r"(hi0), [hi1] "=&r"(hi1)
        : [a] "r"(a + n), [r] "r"(r + n), "d"(m)
        : "cc", "memory");
}

// r[0..2n) = a[0..n) * b[0..n)
__attribute__((noinline)) void mul_basecase(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) {
    for (long i = 0; i < n; i++) {
        r[i] = 0;
        __asm__ volatile("");   // keeps the loop scalar: a compiler clears the limbs with 512-bit stores
    }
    for (long i = 0; i < n; i++) addmul_row(r + i, a, b[i], n);
}

// r = a + b and r = a - b over n limbs (n > 0). They return the carry or borrow out.
inline __attribute__((always_inline)) uint64_t add_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) {
    long i = -n;
    uint64_t t, c;
    __asm__ volatile(
        "xor %k[c], %k[c]\n\t"
        "1:\n\t"
        "mov (%[a],%[i],8), %[t]\n\t"
        "adc (%[b],%[i],8), %[t]\n\t"
        "mov %[t], (%[r],%[i],8)\n\t"
        "inc %[i]\n\t"                               // inc leaves the carry flag alone
        "jnz 1b\n\t"
        "setc %b[c]\n\t"
        : [i] "+r"(i), [t] "=&r"(t), [c] "=&q"(c)
        : [a] "r"(a + n), [b] "r"(b + n), [r] "r"(r + n)
        : "cc", "memory");
    return c;
}

inline __attribute__((always_inline)) uint64_t sub_n(uint64_t *r, const uint64_t *a, const uint64_t *b, long n) {
    long i = -n;
    uint64_t t, c;
    __asm__ volatile(
        "xor %k[c], %k[c]\n\t"
        "1:\n\t"
        "mov (%[a],%[i],8), %[t]\n\t"
        "sbb (%[b],%[i],8), %[t]\n\t"
        "mov %[t], (%[r],%[i],8)\n\t"
        "inc %[i]\n\t"
        "jnz 1b\n\t"
        "setc %b[c]\n\t"
        : [i] "+r"(i), [t] "=&r"(t), [c] "=&q"(c)
        : [a] "r"(a + n), [b] "r"(b + n), [r] "r"(r + n)
        : "cc", "memory");
    return c;
}

// One Karatsuba step over three schoolbook products of 16 x 16 limbs. With a = a1 W + a0 and b = b1 W + b0: a b =
// a1 b1 W^2 + ((a0 + a1)(b0 + b1) - a0 b0 - a1 b1) W + a0 b0.
__attribute__((noinline)) void bigmul(uint64_t *r, const uint64_t *a, const uint64_t *b) {
    constexpr long H = BIGMUL_LIMBS / 2;
    uint64_t sa[H], sb[H], mid[2 * H];
    mul_basecase(r, a, b, H);                        // a0 b0 -> r[0..2H)
    mul_basecase(r + 2 * H, a + H, b + H, H);        // a1 b1 -> r[2H..4H)
    uint64_t ca = add_n(sa, a, a + H, H), cb = add_n(sb, b, b + H, H);
    mul_basecase(mid, sa, sb, H);                    // (a0 + a1)(b0 + b1) without the two carry bits ...
    uint64_t top = ca & cb;
    if (ca) top += add_n(mid + H, mid + H, sb, H);   // ... whose products come in here
    if (cb) top += add_n(mid + H, mid + H, sa, H);
    top -= sub_n(mid, mid, r, 2 * H);                // minus both outer products: the middle term, 2H limbs and `top`
    top -= sub_n(mid, mid, r + 2 * H, 2 * H);
    uint64_t carry = top + add_n(r + H, r + H, mid, 2 * H);   // into the middle of the result,
    for (long i = 3 * H; i < 4 * H; i++) {                    // and the rest up to its top
        r[i] += carry;
        carry = r[i] < carry;
    }
}

// Limbs that send carries a long way.
constexpr uint64_t s_runs[8] = {~0ULL, 0, 1, 1ULL << 63, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL, ~0ULL << 32, 0xffffffffULL};

template <bool FAULT>
inline __attribute__((always_inline)) uint64_t bigmul_body(KernelFault *f) {
    constexpr int N = BIGMUL_LIMBS;
    uint64_t a[N], b[N], r[2 * N];
    uint64_t x = 0x243f6a8885a308d3ULL, h = 0x13198a2e03707344ULL;
    for (int i = 0; i < N; i++) {
        a[i] = mix64(x += 0x9e3779b97f4a7c15ULL);
        b[i] = mix64(x += 0x9e3779b97f4a7c15ULL);
    }
    for (int s = 0; s < BIGMUL_STEPS; s++) {
        if (FAULT && (uint64_t)s == f->at) {
            uint64_t w = f->which % (2 * N + 2);
            (w < (uint64_t)N ? a[w] : w < 2 * (uint64_t)N ? b[w - N] : w == 2 * (uint64_t)N ? x : h) ^= 1ULL << (f->bit & 63);
            f->done = true;
        }
        bigmul(r, a, b);
        for (int i = 0; i < 2 * N; i++) h = rotl(h, 7) + r[i];   // the whole product
        // The next operands come out of the product. b stays odd, so the product can never become 0 and stay there.
        x = x * LCG_MUL + LCG_ADD;
        for (int i = 0; i < N; i++) {
            a[i] = r[i + N / 2] ^ b[i];
            b[i] = r[i + N] + r[i];
        }
        a[(x >> 40) % N] = s_runs[x >> 61];
        b[(x >> 30) % N] = s_runs[(x >> 56) & 7];
        b[0] |= 1;
    }
    return mix64(h ^ mix64(x));
}

// separate functions, so a profile names the kernel
__attribute__((noinline)) uint64_t k_int() { return int_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_fpdiv() { return fpdiv_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_aes() { return aes_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_crc() { return crc_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_clmul() { return clmul_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_bmi2() { return bmi2_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_movsb(unsigned char *a, unsigned char *b) { return movsb_body<false>(a, b, nullptr); }
__attribute__((noinline)) uint64_t k_chase() { return chase_body<false>(nullptr); }
__attribute__((noinline)) uint64_t k_bigmul() { return bigmul_body<false>(nullptr); }

// It runs without AVX: clear the upper halves of the vector registers first, or every one of its instructions
// waits for them.
template <bool FAULT>
inline uint64_t run_sse(KernelFault *f) {
    _mm256_zeroupper();
    return sse_body<FAULT>(f);
}

}   // namespace

uint64_t run_light_kernel(Kernel k, unsigned char *copy0, unsigned char *copy1) {
    switch (k) {
    case K_INT:   return k_int();
    case K_FPDIV: return k_fpdiv();
    case K_AES:   return k_aes();
    case K_CRC:   return k_crc();
    case K_CLMUL: return k_clmul();
    case K_BMI2:  return k_bmi2();
    case K_SSE:   return run_sse<false>(nullptr);
    case K_MOVSB: return k_movsb(copy0, copy1);
    case K_CHASE: return k_chase();
    case K_BIGMUL: return k_bigmul();
    default:      return 0;
    }
}

uint64_t run_light_kernel_with_fault(Kernel k, unsigned char *copy0, unsigned char *copy1, KernelFault &fault) {
    switch (k) {
    case K_INT:   return int_body<true>(&fault);
    case K_FPDIV: return fpdiv_body<true>(&fault);
    case K_AES:   return aes_body<true>(&fault);
    case K_CRC:   return crc_body<true>(&fault);
    case K_CLMUL: return clmul_body<true>(&fault);
    case K_BMI2:  return bmi2_body<true>(&fault);
    case K_SSE:   return run_sse<true>(&fault);
    case K_MOVSB: return movsb_body<true>(copy0, copy1, &fault);
    case K_CHASE: return chase_body<true>(&fault);
    case K_BIGMUL: return bigmul_body<true>(&fault);
    default:      return 0;
    }
}

uint64_t light_kernel_steps(Kernel k) {
    switch (k) {
    case K_INT: return INT_ITERS;
    case K_FPDIV: return FPDIV_ITERS;
    case K_AES: return AES_ITERS;
    case K_CRC: return CRC_ITERS;
    case K_CLMUL: return CLMUL_ITERS;
    case K_BMI2: return BMI2_ITERS;
    case K_SSE: return SSE_ITERS;
    case K_MOVSB: return MOVSB_COPIES;
    case K_CHASE: return CHASE_STEPS;
    case K_BIGMUL: return BIGMUL_STEPS;
    default: return 1;
    }
}

void kernel_bigmul_check(uint64_t *r, const uint64_t *a, const uint64_t *b) { bigmul(r, a, b); }
