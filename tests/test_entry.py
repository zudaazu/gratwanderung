# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The CPU check that runs before anything else (src/entry.cpp), on CPUs that lack what the engine needs.

Runs the engine under qemu-x86_64 (user-mode emulation) with older CPU models. It needs qemu-user and a C
library built for plain x86-64: a distribution that builds its C library for a newer CPU (CachyOS's znver4
repository, for example) makes even the dynamic loader fail on an old CPU model. CI always runs it.
"""
import os
import shutil
import subprocess
import unittest

from real_engine import ENGINE

QEMU = shutil.which("qemu-x86_64")


def runs_on_old_cpus():
    if not (QEMU and os.access(ENGINE, os.X_OK)):
        return False
    r = subprocess.run([QEMU, "-cpu", "Nehalem", "/bin/true"], check=False, capture_output=True)
    return r.returncode == 0


@unittest.skipUnless(runs_on_old_cpus(), "needs qemu-x86_64, the engine, and a C library that runs on a Nehalem")
class OldCpu(unittest.TestCase):
    def run_on(self, model, *args):
        return subprocess.run([QEMU, "-cpu", model, ENGINE, *args], check=False, capture_output=True, timeout=60)

    def test_version_works_everywhere(self):
        r = self.run_on("Nehalem", "--version")
        self.assertEqual(r.returncode, 0)
        self.assertRegex(r.stdout.decode(), r"^gratwanderung \S+\n$")

    def test_a_cpu_without_avx_gets_a_message_not_sigill(self):
        r = self.run_on("Nehalem", "cpu")
        self.assertEqual(r.returncode, 2, r.stderr)
        text = r.stderr.decode()
        self.assertIn("has no avx2.", text)
        self.assertIn("Zen 4 or Zen 5", text)

    def test_a_cpu_without_avx512(self):
        """It names what the CPU lacks, not the operating system, which has no AVX-512 registers to save there either. (The
        emulation has no AVX-512 at all, so no CPU model with a part of it can be tried.)"""
        r = self.run_on("Haswell", "info")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertRegex(r.stderr.decode(), r"has no (adx|avx512f)\.")


if __name__ == "__main__":
    unittest.main()
