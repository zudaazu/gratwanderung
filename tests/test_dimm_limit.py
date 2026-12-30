# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The RAM test's stop at a hot DIMM (--dimm-limit), with the real engine and the real sensors of this machine.

A limit of 1 °C is below the temperature of any DIMM, so the test must stop at its third reading with exit code 4 and
say why in the log and in the final status. With the stop switched off (--dimm-limit 0) the same run ends as a pass.
The two runs go in parallel, each on one CPU and 256 MiB. They need a DIMM temperature sensor (DDR5: the driver
spd5118); the decision itself is tested without one in tests/unit.cpp ("dimm guard").
"""
import glob
import os
import unittest

from real_engine import Run, needs_engine

RUNS = {"limit": ["--dimm-limit", "1", "--duration", "30s"], "off": ["--dimm-limit", "0", "--duration", "6s"]}


def dimm_sensors():
    """The temperature files of the DIMM sensors, as src/sensors.cpp finds them."""
    found = []
    for name in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            with open(name) as f:
                driver = f.read().strip()
        except OSError:
            continue
        temp = os.path.join(os.path.dirname(name), "temp1_input")
        if driver in ("spd5118", "jc42") and os.access(temp, os.R_OK):
            found.append(temp)
    return found


@needs_engine
@unittest.skipUnless(dimm_sensors(), "this machine has no DIMM temperature sensor (DDR5: `sudo modprobe spd5118`)")
class DimmLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cpus = sorted(os.sched_getaffinity(0))
        cls.runs = {what: Run("ram", "--cpus", str(cpus[(i + 1) % len(cpus)]), "--mem", "0.25", *args)
                    for i, (what, args) in enumerate(RUNS.items())}
        for run in cls.runs.values():
            run.wait()

    def test_a_dimm_at_the_limit_stops_the_test_with_exit_code_4(self):
        run = self.runs["limit"]
        st, log = run.status, run.log
        self.assertEqual(run.code, 4, log[-600:])
        self.assertLess(run.seconds, 20, "the test must stop at the third reading, not at the end of --duration")
        self.assertEqual((st["state"], st["exit_code"], st["errors"]["total"]), ("done", 4, 0))
        self.assertEqual(st["ram"]["dimm_limit"], 1)
        self.assertIn("the test stops when a DIMM reaches 1 C (--dimm-limit)", log)
        self.assertEqual(log.count("TOO HOT"), 1, "the stop is said once")
        self.assertRegex(log, r"!!! DIMM \S+ TOO HOT: \d+\.\d C, the limit is 1 C")
        self.assertIn("DONE errors=0", log)
        self.assertRegex(log, r"stopped after \d+ min by the DIMM temperature limit of 1 C: no pass \(exit code 4\)")

    def test_without_a_limit_the_test_runs_to_its_end(self):
        run = self.runs["off"]
        st, log = run.status, run.log
        self.assertEqual(run.code, 0, log[-600:])
        self.assertEqual((st["state"], st["exit_code"]), ("done", 0))
        self.assertNotIn("dimm_limit", st["ram"])
        self.assertIn("note: --dimm-limit 0: the test does not stop when a DIMM gets too hot", log)
        self.assertNotIn("TOO HOT", log)


if __name__ == "__main__":
    unittest.main()
