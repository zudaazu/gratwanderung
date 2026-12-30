// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Each kernel returns a checksum of the exact bit patterns of its results; the input comes from a fixed seed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

enum Kernel {
    // heavy: wide vectors, the highest power
    K_FMA,      // AVX-512: 12 FMA chains (4 with a memory operand) and 8 add/sub chains, both 512-bit FMA pipes busy
    K_AVX2,     // the same idea on 256-bit vectors
    K_SCALAR,   // integer, branchy, load-dependent: the kind of load a compiler puts on a core
    K_GEMM,     // AVX-512 24x8 DGEMM micro-kernel over L2-resident panels: the most power-dense realistic load
    K_EIGEN,    // Eigen matrix product and triangular solve
    K_NTT,      // AVX-512 integer: butterflies as in a number-theoretic transform, on the 52-bit (IFMA), 32-bit and
                // 64-bit multipliers, with byte and lane permutes
    K_FFT,      // AVX-512 with FMA: Lucas-Lehmer squarings with a floating-point FFT, as a Mersenne prime search does them
    // light: no wide vectors, so a single core runs them at its highest clock and lowest voltage, where a
    // too-negative Curve Optimizer value fails first. One family of instructions each, except the last two.
    K_INT,      // 64-bit integer multiply and divide
    K_FPDIV,    // scalar floating-point divide and square root
    K_AES,      // AES-NI rounds
    K_CRC,      // the CRC32 instruction
    K_CLMUL,    // carry-less multiply (PCLMULQDQ)
    K_BMI2,     // PEXT, PDEP, MULX, RORX
    K_SSE,      // 128-bit packed double arithmetic in the legacy SSE encoding
    K_MOVSB,    // rep movsb copies at varying alignment
    K_CHASE,    // pointer chasing through an L2-sized table
    K_BIGMUL,   // 2048-bit multiplies on the MULX, ADCX and ADOX carry chains, with one Karatsuba step
    K_FFTDRAM,  // the squaring of K_FFT in SSE2, on digits streamed from a buffer far larger than the L3 cache
    K_MEM,      // not a compute kernel: one unit of the worker's memory test
    K_COUNT
};
static constexpr int K_COMPUTE = K_MEM;   // kernels 0 .. K_COMPUTE-1 have a reference result
static constexpr int K_FIRST_LIGHT = K_INT, K_LIGHT_COUNT = K_MEM - K_INT;

extern const char *const kernel_names[K_COUNT];

void kernels_init();   // builds the input tables; once per process, before run_kernel
// Makes the buffer the fftdram kernel reads: four times `l3_bytes` (with twice, more than a third of the data still came
// from the L3 cache; with four times, 15 to 21 %), at least 64 MiB and at most 512 MiB, read-only for all threads. Without
// this call the kernel reads the same digits from 128 KiB that stay in the cache: a storm process must not spend its few
// milliseconds on filling a buffer. Returns the bytes, 0 without the memory. Call it before the worker threads start.
size_t kernels_use_dram_buffer(size_t l3_bytes);
const char *eigen_version();   // "5.0.1"

// Per-thread working memory of the kernels.
class KernelScratch {
public:
    KernelScratch();
    ~KernelScratch();
    KernelScratch(const KernelScratch &) = delete;
    KernelScratch &operator=(const KernelScratch &) = delete;
    struct Impl;
    Impl *impl;
};

uint64_t run_kernel(Kernel k, KernelScratch &scratch);

// For the unit tests: one bit flipped once while the kernel runs, as a marginal CPU would do it; the result must
// then differ.
struct KernelFault {
    uint64_t at = 0;      // the step, modulo kernel_steps()
    uint64_t which = 0;   // the word of the state, modulo their number
    int bit = 0;          // 0 .. 63
    bool done = false;
};
uint64_t kernel_steps(Kernel k);
uint64_t run_kernel_with_fault(Kernel k, KernelScratch &scratch, KernelFault &fault);

// For the unit tests: the first squaring of a unit of K_FFT or K_FFTDRAM, modulo 2^p - 1 and minus 2. in and out hold
// `lanes` numbers of `n` digits, number after number: digit j counts 2^ceil(p j / n). max_round is the largest distance
// of a result from a whole number before it was rounded; near 0.5 the transform would be too coarse for its digits.
struct FftCheck {
    int n = 0, lanes = 0, p = 0;
    std::vector<double> in, out;
    double max_round = 0;
};
void kernel_fft_check(Kernel k, KernelScratch &scratch, FftCheck &c);
constexpr int BIGMUL_LIMBS = 32;   // 64-bit limbs of one operand of K_BIGMUL
void kernel_bigmul_check(uint64_t *r, const uint64_t *a, const uint64_t *b);   // r[0..64) = a[0..32) * b[0..32)
