# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The hang watch of the CPU test, with hangs made on purpose (the hidden option --hang).

A storm process that spins or sleeps instead of ending, and a worker stuck inside a unit, must each be reported
once, as an error of the CPU they ran on, within seconds and with the limits of a real run (the selftest checks
the same paths with shorter limits). The three runs go in parallel, each on one CPU, and end at their first
error (--stop-on-error).
"""
import os
import re
import unittest

import fakes  # noqa: F401  (puts tune/ on the path)
from gratwanderung_tune import smu
from real_engine import Run, needs_engine

BASE = ["cpu", "--mem", "0", "--stop-on-error", "--duration", "30s"]
RUNS = {   # what hangs -> the rest of its command line, and the kind of error
    "child-spin": (["--phases", "storm", "--storm", "2,0,short"], "child_hung"),
    "child-sleep": (["--phases", "storm", "--storm", "2,0,short"], "child_hung"),
    "worker": (["--phases", "full", "--mix", "light"], "worker_stalled"),
}


@needs_engine
class HangWatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpus = sorted(os.sched_getaffinity(0))
        cls.runs = {}
        for i, (what, (args, _)) in enumerate(RUNS.items()):
            cpu = cpus[(i + 1) % len(cpus)]
            cls.runs[what] = cpu, Run(*BASE, "--cpus", str(cpu), *args, "--hang", what)
        for _, run in cls.runs.values():
            run.wait()

    def check(self, what):
        cpu, run = self.runs[what]
        st, kind = run.status, RUNS[what][1]
        self.assertEqual((run.code, st["exit_code"]), (1, 1), run.log[-2000:])
        # exactly one error: the hang, and no second one for the killed process
        self.assertEqual((st["errors"]["total"], st["errors"][kind]), (1, 1), run.log[-2000:])
        self.assertEqual((st["first_error"]["kind"], st["first_error"]["cpu"]), (kind, cpu))
        self.assertEqual(st["errors_by_cpu"], {str(cpu): 1})
        self.assertLess(run.seconds, 25, "the hang was found too late, or the run did not end at it")
        return st["first_error"]["text"]

    def test_a_spinning_storm_process(self):
        text = self.check("child-spin")
        self.assertIn("kernel=spin-on-purpose", text)
        self.assertIn("spinning", text)

    def test_a_sleeping_storm_process(self):
        text = self.check("child-sleep")
        self.assertIn("kernel=sleep-on-purpose", text)
        self.assertIn("asleep", text)

    def test_a_worker_stuck_in_a_unit(self):
        text = self.check("worker")
        self.assertIn("WORKER STALLED #1 cpu=", text)
        # the stall made on purpose ends with the test, so the worker is joined, not left running
        self.assertNotIn("left running", self.runs["worker"][1].log)

    def test_a_core_that_looks_dead(self):
        """The watch for a dead core (src/cpu_watch.hpp), in a test of two cores: it says which CPUs stand still, and that they
        move again. That is no error. A healthy machine under load gives no such line, and a test of one core has no watch."""
        cores = smu.linux_cores()
        if len(cores) < 2:
            self.skipTest("this machine has one core")
        two, one = (Run("cpu", "--mem", "0", "--phases", "full", "--mix", "light", "--duration", "5s", "--hang", "cpu",
                        "--cpus", ",".join(str(c) for core in some for c in core)) for some in (cores[-2:], cores[:1]))
        self.assertEqual((two.wait().code, one.wait().code), (0, 0))
        named = {tuple(int(c) for c in m.split(",")) for m in re.findall(r" SILENT cpus=([\d,]+) for 0\.\d+ s: ", two.log)}
        self.assertEqual(named, {tuple(sorted(cores[-1]))}, two.log)
        self.assertIn(" BACK cpus=", two.log)
        self.assertNotIn(" SILENT ", one.log)


if __name__ == "__main__":
    unittest.main()
