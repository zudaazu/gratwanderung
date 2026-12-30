#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
#
# release-check.sh: what a release engine must do before it is packed.
#
#   tools/release-check.sh [ENGINE]          (default ./gratwanderung; QEMU=... names qemu-x86_64)
#
# 1. It is statically linked: it must run on any distribution, musl ones too.
# 2. On a CPU without AVX-512 (qemu-x86_64 -cpu Nehalem) it answers --version with exit code 0 and refuses
#    `cpu` with exit code 2 and a message, not with SIGILL (exit code 132): the CPU check in src/entry.cpp
#    must run before any code built for -march=znver4. tests/test_entry.py checks the same and more, but skips
#    without qemu; here a missing qemu is an error.

set -euo pipefail

engine=${1:-./gratwanderung}
qemu=${QEMU:-qemu-x86_64}
fail() { echo "release-check: $*" >&2; exit 1; }

[ -x "$engine" ] || fail "$engine is not there or not executable"
command -v "$qemu" >/dev/null || fail "needs $qemu (the package qemu-user)"

# grep without -q: with pipefail, grep -q may end before file has written, and file then dies of SIGPIPE
file -b "$engine" | grep 'statically linked' || fail "$engine is not statically linked: $(file -b "$engine")"

rc=0
out=$("$qemu" -cpu Nehalem "$engine" --version) || rc=$?
[ "$rc" -eq 0 ] || fail "--version on a Nehalem: exit code $rc, expected 0"
[[ $out =~ ^gratwanderung\ [^[:space:]]+$ ]] || fail "--version on a Nehalem printed '$out'"
echo "Nehalem, --version: $out"

rc=0
err=$("$qemu" -cpu Nehalem "$engine" cpu 2>&1 >/dev/null) || rc=$?
[ "$rc" -ne 132 ] || fail "cpu on a Nehalem died of SIGILL (exit code 132): an instruction ran before the CPU check"
[ "$rc" -eq 2 ] || fail "cpu on a Nehalem: exit code $rc, expected 2: $err"
[[ $err == *"Zen 4 or Zen 5"* ]] || fail "cpu on a Nehalem: no message that names Zen 4 or Zen 5: $err"
echo "Nehalem, cpu: exit code 2: $err"
echo "release-check: $engine passed"
