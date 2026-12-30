// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// Does this CPU have the instruction sets the rest was built for? The rest is built with -march=znver4, so AVX-512
// instructions may be anywhere, also in the initialisation of a global object, before main: without them the
// program would die with SIGILL (exit status 132) and no word of why. This file is built for any x86-64 CPU and
// uses no C++ library type; its check is a constructor of the highest priority, before the initialisers of every
// other file. (A static build with a C library optimised for a newer CPU, as some distributions ship it, fails
// even before this: release binaries come from the release build, see the Makefile.)
#include "version.h"

#include <cpuid.h>
#include <cstddef>
#include <unistd.h>

namespace {

size_t length(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

bool same(const char *a, const char *b) {
    while (*a && *a == *b) a++, b++;
    return *a == *b;
}

void say(int fd, const char *s) {
    if (write(fd, s, length(s)) < 0) {}
}

struct Feature {
    const char *name;
    unsigned leaf, sub;
    int reg;          // 1 ebx, 2 ecx, 3 edx
    int bit;
};

// What -march=znver4 lets the compiler use, and an older CPU may lack.
const Feature FEATURES[] = {
    {"avx2", 7, 0, 1, 5},           {"fma", 1, 0, 2, 12},          {"bmi2", 7, 0, 1, 8},
    {"adx", 7, 0, 1, 19},
    {"avx512f", 7, 0, 1, 16},       {"avx512dq", 7, 0, 1, 17},     {"avx512bw", 7, 0, 1, 30},
    {"avx512vl", 7, 0, 1, 31},      {"avx512cd", 7, 0, 1, 28},     {"avx512ifma", 7, 0, 1, 21},
    {"avx512vbmi", 7, 0, 2, 1},     {"avx512vbmi2", 7, 0, 2, 6},   {"avx512vnni", 7, 0, 2, 11},
    {"avx512bitalg", 7, 0, 2, 12},  {"avx512vpopcntdq", 7, 0, 2, 14}, {"gfni", 7, 0, 2, 8},
    {"vaes", 7, 0, 2, 9},           {"vpclmulqdq", 7, 0, 2, 10},
};

// What the CPU lacks comes first. Then AVX-512 also needs the operating system to save the vector registers (OSXSAVE, and in XCR0:
// SSE, AVX, opmask, both upper ZMM states).
const char *first_missing() {
    if (__get_cpuid_max(0, nullptr) < 7) return "avx2";
    unsigned a, b, c, d;
    for (const Feature &f : FEATURES) {
        __cpuid_count(f.leaf, f.sub, a, b, c, d);
        unsigned r = f.reg == 1 ? b : f.reg == 2 ? c : d;
        if (!(r >> f.bit & 1)) return f.name;
    }
    unsigned xcr0_lo = 0, xcr0_hi;
    __cpuid_count(1, 0, a, b, c, d);
    if (c >> 27 & 1) __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    return (xcr0_lo & 0xe6) == 0xe6 ? nullptr : "support for AVX-512 by the operating system";
}

void brand(char out[49]) {
    unsigned *w = reinterpret_cast<unsigned *>(out);
    out[0] = 0;
    if (__get_cpuid_max(0x80000000, nullptr) < 0x80000004) return;
    for (unsigned i = 0; i < 3; i++) __cpuid(0x80000002 + i, w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
    out[48] = 0;
    char *s = out;
    while (*s == ' ') s++;
    if (s != out) {
        size_t i = 0;
        while ((out[i] = s[i])) i++;
    }
}

// glibc passes argc and argv to the constructors of a program.
__attribute__((constructor(101))) void check_cpu(int argc, char **argv, char **) {
    const char *missing = first_missing();
    if (!missing) return;
    for (int i = 1; i < argc; i++)
        if (same(argv[i], "--version")) {
            say(1, "gratwanderung " GW_VERSION "\n");
            _exit(0);
        }
    char name[49];
    brand(name);
    say(2, "gratwanderung " GW_VERSION ": this CPU (");
    say(2, name[0] ? name : "unknown");
    say(2, ") has no ");
    say(2, missing);
    say(2, ". The program needs an AMD Zen 4 or Zen 5 CPU (AVX-512 with the extensions of Zen 4).\n");
    _exit(2);
}

}   // namespace
