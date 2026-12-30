# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The status file of the engine (--status FILE) must be valid JSON with the agreed fields.

The samples come from `build/unit --status-json`, which prints what status_json() in src/status.cpp makes.
"""
import json
import os
import signal
import subprocess
import tempfile
import unittest

import fakes  # noqa: F401  (puts tune/ on the path)
from gratwanderung_tune import smu
from real_engine import UNIT, Run, needs_engine, needs_unit


@needs_unit
class StatusJson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = subprocess.run([UNIT, "--status-json"], check=True, capture_output=True).stdout
        cls.lines = out.decode("utf-8").splitlines()
        cls.docs = [json.loads(ln) for ln in cls.lines]     # raises when a line is not valid JSON

    def test_one_object_per_line(self):
        self.assertEqual(len(self.docs), 3)
        for d in self.docs:
            self.assertIsInstance(d, dict)

    def test_fields_every_reader_relies_on(self):
        for d in self.docs:
            self.assertEqual(d["schema"], 1)
            self.assertIn(d["test"], ("cpu", "ram"))
            self.assertIn(d["state"], ("running", "done", "crashed"))
            self.assertEqual(set(d["errors"]), {"total", "compute", "memory", "child_crash", "child_error", "child_hung",
                                                "worker_stalled"})
            for key in ("version", "exit_code", "elapsed_s", "duration_s", "seed", "cpus", "phase", "mix",
                        "errors_by_cpu", "errors_without_cpu", "first_error", "sensors", "sensors_max",
                        "sensors_min"):
                self.assertIn(key, d)

    def test_running_cpu_test_without_errors(self):
        d = self.docs[0]
        self.assertEqual((d["state"], d["exit_code"], d["first_error"]), ("running", None, None))
        self.assertEqual(d["cpus"], [4, 10])
        self.assertEqual(int(d["seed"], 16), 0xe896b0211ee)
        self.assertEqual(d["cpu"], {"units_per_s": 77880, "processes": 92440, "processes_per_s": 31, "spawn_failures": 0})
        self.assertEqual((d["sensors"], d["sensors_min"]), ({}, {}))      # a missing sensor is left out, never NaN
        self.assertNotIn("ram", d)

    def test_finished_cpu_test_with_errors(self):
        d = self.docs[1]
        self.assertEqual((d["state"], d["exit_code"]), ("done", 1))
        self.assertEqual(d["errors"]["total"], 3)
        self.assertEqual((d["errors"]["child_hung"], d["errors"]["worker_stalled"]), (0, 0))
        self.assertEqual(d["errors_by_cpu"], {"5": 2})        # CPUs without errors are left out
        self.assertEqual(d["errors_without_cpu"], 1)
        first = d["first_error"]
        self.assertEqual((first["kind"], first["cpu"], first["at_s"]), ("child_crash", 5, 99.1))
        self.assertEqual(first["phase"], 'quote " backslash \\ tab \t newline \n bell \x07')
        self.assertEqual(first["text"], "UTF-8 °C stays, a broken byte ? does not")
        self.assertEqual(d["sensors"]["tccd"], [68.1, None])
        self.assertEqual(d["sensors"]["dimm"], [39.5, 37.2])
        self.assertEqual((d["sensors"]["vsoc_mv"], d["sensors_min"]), (1199, {"vsoc_mv": 1175}))
        self.assertEqual((d["sensors"]["power_w"], d["sensors_max"]["power_w"]), (141.9, 141.9))
        self.assertEqual(d["dimm_names"], ["A2", "B2"])
        self.assertNotIn("nan", self.lines[1].lower())

    def test_ram_test(self):
        r = self.docs[2]["ram"]
        self.assertEqual((r["tested_gib"], r["locked"], r["huge_pages_pct"], r["cycles"]), (26.1, True, 99, 12))
        self.assertEqual(r["by_test"], {"retention": 1, "march-up": 2})
        self.assertEqual(r["by_dq"], {"9": 3})
        self.assertEqual(r["dimm_limit"], 85)                 # the temperature at which the test stops itself
        self.assertNotIn("cpu", self.docs[2])


@needs_unit
class CrashedStatus(unittest.TestCase):
    def test_the_crash_is_the_last_word(self):
        """Valid JSON and no temporary file. The crash handler runs in the thread that crashed; the thread that writes a snapshot
        every second runs on until the process ends, some milliseconds later. Its snapshot (state "running", no CPU) must not
        replace the crash."""
        for option in ("--status-crash", "--status-crash-then-snapshot"):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "run.status.json")
                subprocess.run([UNIT, option, path], check=True, capture_output=True)
                with open(path) as f:
                    d = json.load(f)
                self.assertEqual(os.listdir(tmp), ["run.status.json"])
            self.assertEqual((d["state"], d["crash"]), ("crashed", {"signal": 11, "cpu": 3}), option)
            self.assertEqual(d["phase"], 'storm "quoted"')


@needs_engine
class FailureBeforeTheFirstSnapshot(unittest.TestCase):
    """A CPU test computes reference results before it starts its workers and writes its first snapshot. A run that
    fails there leaves a status file as well, and the file names the CPU when the engine knows it. The failures are
    made on purpose with the hidden option --start-fault."""

    def start(self, fault, cpus):
        run = Run("cpu", "--mem", "0", "--duration", "5s", "--cpus", ",".join(map(str, cpus)), "--start-fault", fault).wait()
        self.assertEqual(run.files, ["run.log", "run.status.json"], run.log[-400:])
        return run.code, run.status, run.log

    def one_cpu(self):
        cpus = sorted(os.sched_getaffinity(0))
        return cpus[1 % len(cpus)]

    def test_a_crash_names_its_cpu(self):
        cpu = self.one_cpu()
        rc, st, log = self.start("crash", [cpu])
        self.assertEqual(rc, -signal.SIGSEGV)
        self.assertEqual((st["state"], st["crash"]), ("crashed", {"signal": signal.SIGSEGV, "cpu": cpu}))
        self.assertEqual((st["test"], st["cpus"], st["first_error"]), ("cpu", [cpu], None))
        self.assertIn("ENGINE CRASHED pid=", log)
        self.assertIn(f" cpu={cpu} ", log)

    def test_reference_results_that_differ_on_one_core_name_it(self):
        cpu = self.one_cpu()
        rc, st, log = self.start("reference", [cpu])
        self.assertEqual(rc, 1)
        self.assertEqual((st["state"], st["exit_code"]), ("done", 1))
        self.assertEqual((st["errors"]["total"], st["errors"]["compute"]), (1, 1))
        self.assertEqual((st["errors_by_cpu"], st["errors_without_cpu"]), ({str(cpu): 1}, 0))
        first = st["first_error"]
        self.assertEqual((first["kind"], first["cpu"]), ("compute", cpu))
        self.assertIn(f"differ between runs on cpu {cpu} and cpu {cpu}: the machine is already miscomputing", first["text"])
        self.assertIn("!!! reference results of the ", log)

    def test_reference_results_that_differ_between_two_cores_name_none(self):
        """Two runs, one on each of two cores: nothing says which of them is wrong."""
        cpus = [core[0] for core in smu.linux_cores()[:2]]
        if len(cpus) < 2:
            self.skipTest("needs two cores")
        rc, st, log = self.start("reference", cpus)
        self.assertEqual(rc, 1)
        self.assertEqual((st["state"], st["exit_code"], st["errors"]["total"]), ("done", 1, 1))
        self.assertEqual((st["errors_by_cpu"], st["errors_without_cpu"]), ({}, 1))
        self.assertIsNone(st["first_error"]["cpu"])
        self.assertIn(f"differ between runs on cpu {cpus[0]} and cpu {cpus[1]}", log)


if __name__ == "__main__":
    unittest.main()
