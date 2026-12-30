// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The light kernels (K_INT .. K_BIGMUL). In a file of their own because it is compiled without auto-vectorisation:
// left alone, the compiler packs for example eight 128-bit AES chains into two 512-bit instructions.
#pragma once

#include "kernels.hpp"

#include <cstddef>

static constexpr size_t LIGHT_COPY_BYTES = 4133 + 64 + 8;   // each of the two buffers of the movsb kernel

uint64_t run_light_kernel(Kernel k, unsigned char *copy0, unsigned char *copy1);
uint64_t run_light_kernel_with_fault(Kernel k, unsigned char *copy0, unsigned char *copy1, KernelFault &fault);
uint64_t light_kernel_steps(Kernel k);
