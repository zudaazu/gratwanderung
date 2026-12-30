# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The process storm when its binary changes under it or it cannot start processes at all, and what the storms of
`stormstart` (the searches' test of one core) and of `jump` (their test of how the load arrives) are made of; and the rounds of
`transition`, which has storms too.

The storms here run on one CPU with two very short processes at a time, or for some seconds on the two threads of one
core at a time, so the tests put little load on the machine.
"""
import itertools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import fakes  # noqa: F401  (puts tune/ on the path)
from gratwanderung_tune import smu
from real_engine import ENGINE, Run, needs_engine

STORM = ["cpu", "--cpus", "0", "--phases", "storm", "--storm", "2,0,short", "--mem", "0"]


def user_scopes():
    """True when `systemd-run --user --scope` can put a command into a cgroup with a task limit."""
    if not shutil.which("systemd-run"):
        return False
    r = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "-p", "TasksMax=8", "true"], check=False,
                       capture_output=True, timeout=30)
    return r.returncode == 0


def count(run, what):
    """A number of the DONE line: processes, or the units of a kernel."""
    done = next(line for line in run.log.splitlines() if " DONE " in line)
    return int(re.search(rf" {what}=(\d+)", done).group(1))


@needs_engine
class Storm(unittest.TestCase):
    def run_while(self, change):
        """Runs an 8 s storm from a copy of the engine, calls change(copy) once the status file shows that storm processes
        have run, and returns the file's process count at that moment and the final status."""
        with tempfile.TemporaryDirectory() as tmp:
            exe = shutil.copy2(ENGINE, tmp)
            run = Run(*STORM, "--duration", "8s", engine=exe)
            before, end = 0, time.monotonic() + 6       # a slow start (sensors, another load) is no reason to fail
            while not before and time.monotonic() < end:
                time.sleep(0.2)
                before = ((run.status_now() or {}).get("cpu") or {}).get("processes", 0)
            change(exe)
            self.assertEqual(run.wait().code, 0)
        return before, run.status

    def test_a_deleted_binary_still_starts_its_storm_processes(self):
        before, st = self.run_while(os.unlink)
        self.assertEqual(st["errors"]["total"], 0)
        self.assertGreater(before, 0)
        self.assertGreater(st["cpu"]["processes"], before + 50, "no storm process started after the binary was deleted")
        self.assertEqual(st["cpu"]["spawn_failures"], 0)

    def test_a_replaced_binary_does_not_start_other_code(self):
        def replace(exe):
            os.unlink(exe)
            with open(exe, "w") as f:
                f.write("#!/bin/sh\nexit 1\n")       # a child of this would report "unexpected exit code 1"
            os.chmod(exe, 0o755)

        before, st = self.run_while(replace)
        self.assertEqual(st["errors"]["total"], 0)
        self.assertGreater(st["cpu"]["processes"], before + 50)

    def test_a_storm_started_by_a_program_that_ignores_sigchld(self):
        """An ignored SIGCHLD is inherited over exec. The kernel then removes every ended process itself, and waitpid() never
        sees one: the storm would wait for its first processes for ever, start no other, and the engine would never end."""
        ignoring = [sys.executable, "-c", "import os, signal, sys\nsignal.signal(signal.SIGCHLD, signal.SIG_IGN)\n"
                                           "os.execv(sys.argv[1], sys.argv[1:])"]
        run = Run(*STORM, "--duration", "3s", before=ignoring).wait(timeout=30)
        self.assertEqual(run.code, 0, run.log[-600:])
        self.assertGreater(run.status["cpu"]["processes"], 50)

    def run_phase(self, phase, cpus, *more, seconds=4):
        """One phase of the CPU test on these CPUs. It must pass and log its rounds."""
        run = Run("cpu", "--cpus", ",".join(map(str, cpus)), "--phases", phase, "--mem", "0", "--duration", f"{seconds}s", *more)
        run.wait()
        self.assertEqual(run.code, 0, run.log[-600:])
        self.assertTrue(run.phases())
        return run

    def test_stormstart_is_one_thread_on_fma_beside_fresh_memory(self):
        """What `rank` found to fail a core fastest, and so what `co` tests a core with: one thread computes fma, and
        memory-only processes run beside it, one at a time."""
        cpus = smu.linux_cores()[0]
        if len(cpus) != 2:
            self.skipTest("the first core has no second thread")
        for mix in ((), ("--mix", "heavy")):           # `co` runs the phase with --mix heavy
            run = self.run_phase("stormstart", cpus, *mix)
            for text in run.phases():
                self.assertIn("1 short processes at a time, 1 pinned threads busy", text)
                self.assertRegex(text, rf"fresh memory only, busy: cpu ({cpus[0]}|{cpus[1]}) on fma$")
            self.assertGreater(count(run, "processes"), 20)
            self.assertGreater(count(run, "fma"), 1000)
            self.assertEqual(count(run, "gemm"), 0)
        # another mix replaces fma on the busy thread
        run = self.run_phase("stormstart", cpus, "--mix", "gemm")
        self.assertTrue(all(text.endswith("mix=gemm, fresh memory only") for text in run.phases()), run.phases())
        self.assertGreater(count(run, "gemm"), 1000)
        # --storm still fixes any other storm, as the races need it
        for text in self.run_phase("stormstart", cpus, "--storm", "2,0,fma").phases():
            self.assertRegex(text, r"2 short processes at a time, 0 pinned threads busy, mix=\w+, kernel=fma$")

    def test_a_storm_names_the_core_by_its_number_in_the_machine(self):
        """A test of one core alone knows no other core, and its storms still name the core as `status` does
        (smu.linux_cores): the search's test of core 4 must not call it core 0."""
        cores = smu.linux_cores()
        if len(cores) < 2:
            self.skipTest("this machine has one core")
        k = len(cores) - 1
        for text in self.run_phase("stormstart", cores[k]).phases():
            self.assertRegex(text, rf"^storm on core {k} \(cpus [\d,-]+\): ")

    def test_stormstart_on_a_core_with_one_thread(self):
        """Without a second thread there is none for the memory: 2 processes with fresh memory and then gemm or fma."""
        for text in self.run_phase("stormstart", [0]).phases():
            self.assertRegex(text, r"2 short processes at a time, 0 pinned threads busy, mix=\w+, kernel=(gemm|fma)$")

    def test_the_jump_phase_moves_to_another_core_each_time(self):
        """The searches' test of all cores: each storm on another core than the one before, for 0.2 to 3 s, every core in turn at
        random, and most of them with the short processes that take fresh memory."""
        cores = smu.linux_cores()
        if len(cores) < 3:
            self.skipTest("this machine has fewer than three cores")
        run = self.run_phase("jump", [c for core in cores[:3] for c in core], seconds=15)
        on = [int(re.match(r"storm on core (\d+) ", text).group(1)) for text in run.phases()]
        self.assertGreater(len(on), 5)                                  # 15 s, at most 3 s each
        self.assertTrue(all(a != b for a, b in itertools.pairwise(on)), on)
        self.assertLessEqual(set(on), {0, 1, 2})
        self.assertGreater(count(run, "processes"), 50)
        self.assertRegex(run.phases()[0], r"[2-6] (very )?short processes at a time, [01] pinned threads busy, mix=\w+$")

    def test_the_transition_phase(self):
        """Every round begins with all cores asleep; then light code, a storm or heavy threads, and light code again, on some of
        the cores. All of a round stands in its PHASE line, and everything that runs is checked."""
        cores = smu.linux_cores()
        if len(cores) < 3 or len(cores[0]) != 2:
            self.skipTest("this machine has fewer than three cores with two threads")
        light = r", light on core [\d,-]+( in bursts)? \d+ms"
        heavy = (r", (storm on core [\d,-]+ \d+ms \(\d+( very short)? at a time(, fresh memory only, beside a busy thread)?\)"
                 r"|heavy on core [\d,-]+ \d+ms \(\d+ threads\))")
        run = self.run_phase("transition", [c for core in cores[:3] for c in core], "--seed", "5", seconds=25)
        rounds = run.phases()
        self.assertGreater(len(rounds), 12)                             # 0.8 s each on average, at most 4.5 s
        for text in rounds:
            self.assertRegex(text, rf"^transition idle \d+ms({light})?({heavy})?({light})? mix=\w+$")
            self.assertRegex(text, "light|storm|heavy")
            self.assertLessEqual({int(n) for on in re.findall(r"on core ([\d,-]+)", text) for n in re.findall(r"\d+", on)},
                                 {0, 1, 2})
        for what in (", light on", ", storm on", ", heavy on"):
            self.assertTrue(any(what in text for text in rounds), what)
        self.assertGreater(count(run, "processes"), 20)
        self.assertGreater(count(run, "fpdiv"), 0)                      # light code ran
        self.assertRegex(run.log, r" HB act= ?0/6 ")                    # and every core slept

    def test_the_transition_phase_on_one_core(self):
        """`rank` runs it on the core under test alone, also on a core with one thread."""
        for cpus in (smu.linux_cores()[0], [0]):
            log = self.run_phase("transition", cpus, seconds=6).log
            self.assertEqual(set(re.findall(r"on core ([\d,-]+) ", log)), {"0"})
            if len(cpus) == 1:
                self.assertNotIn("beside a busy thread", log)           # it needs the core's other thread

    @unittest.skipUnless(user_scopes(), "systemd-run --user --scope is not available")
    def test_a_storm_without_processes_is_not_a_pass(self):
        # main thread, one worker, the monitor: a limit of 3 tasks leaves no room for a storm process
        run = Run(*STORM, "--duration", "4s", before=["systemd-run", "--user", "--scope", "--quiet", "-p", "TasksMax=3"]).wait()
        self.assertEqual((run.code, run.status["exit_code"]), (2, 2), run.log[-500:])
        self.assertIn("test incomplete", run.log)
        self.assertEqual(run.status["cpu"]["processes"], 0)
        self.assertGreater(run.status["cpu"]["spawn_failures"], 0)


if __name__ == "__main__":
    unittest.main()
