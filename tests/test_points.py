# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""points.py: where the Curve Shaper's frequency points lie, measured on a fake CPU whose voltage follows the table."""

import os
import tempfile
import unittest

import fakes
from gratwanderung_tune import freqwin, points
from gratwanderung_tune.smu import GRANITE_RIDGE, CpuId, Smu

MIN, MAX = 615_790, 5_678_948
P9950X = [3600, 4200, 4800, 5300, 5700]         # as measured by others on a 9950X
P9600X = [3600, 4200, 4775, 5525, 5900]         # Med and High as two tables fit them on a 9600X; its Max lies above its clocks


def exact(points_mhz, clocks, steps=10, step_mv=2.5):
    """Readings without the steps of the VID: every point adds exactly its share."""
    out = []
    for mhz in clocks:
        w = [fakes.ShapedMsrs(None, None, points_mhz).share(t, mhz) for t in range(5)]
        out.append({"mhz": mhz, "mv": 1000.0, "all": steps * step_mv, "one": [steps * step_mv * x for x in w]})
    return out


class Fit(unittest.TestCase):
    def test_the_shares_of_a_reading(self):
        self.assertEqual(points.shares({"one": [25, 0, 0, 0, 0]}), [1, 0, 0, 0, 0])
        self.assertEqual(points.shares({"one": [0, 10, 15, 0, 0]}), [0, 0.4, 0.6, 0, 0])
        self.assertEqual(points.shares({"one": [0, -5, 20, 5, 0]}), [0, 0, 0.8, 0.2, 0])       # a voltage never falls by a raise
        self.assertIsNone(points.shares({"one": [0, 5, 5, 0, 0]}))                             # 10 mV in all: too little to tell

    def test_the_model_is_one_point_alone_at_and_beyond_the_ends(self):
        self.assertEqual(points.model(P9950X, 3000), [1, 0, 0, 0, 0])
        self.assertEqual(points.model(P9950X, 3600), [1, 0, 0, 0, 0])
        self.assertEqual(points.model(P9950X, 6000), [0, 0, 0, 0, 1])
        self.assertEqual(points.model(P9950X, 4200), [0, 1, 0, 0, 0])
        for a, b in zip(points.model(P9950X, 5050), [0, 0, 0.5, 0.5, 0], strict=True):
            self.assertAlmostEqual(a, b)
        for mhz in range(2000, 6100, 37):
            self.assertAlmostEqual(sum(points.model(P9950X, mhz)), 1)

    def test_exact_readings_give_the_points_back(self):
        for truth in (P9950X, P9600X, [3325, 3875, 4425, 4900, 5275]):
            top = min(truth[4] + 100, 5650)
            r = points.evaluate(exact(truth, range(top, truth[0] - 250, -50)))
            self.assertIsNone(r["problem"], truth)
            seen = [t for t in range(5) if truth[t] < top]             # a point above the clocks reached is worked out only
            for t in seen:
                self.assertLessEqual(abs(r["points"][t] - truth[t]), 5, (truth, r["points"]))
                self.assertLessEqual(r["spans"][t][0], truth[t])
                self.assertGreaterEqual(r["spans"][t][1], truth[t])
            self.assertLess(r["misfit"], 0.01)

    def test_too_few_readings_and_readings_that_do_not_fit(self):
        self.assertIn("at only 5 of the clocks (12 are", points.evaluate(exact(P9950X, range(5600, 5350, -50)))["problem"])
        flat = [{"mhz": mhz, "mv": 1000.0, "all": 25.0, "one": [5.0] * 5} for mhz in range(5600, 3000, -50)]
        self.assertIn("do not fit five points", points.evaluate(flat)["problem"])              # every point everywhere
        twice = exact(P9950X, range(5600, 3300, -50))
        for r in twice:
            r["all"] *= 2                                                                      # the points do not add up
        self.assertIn("do not add what all five add together", points.evaluate(twice)["problem"])

    def test_the_points_the_stage_takes(self):
        self.assertEqual(points.band_points(P9950X, 5_700_000), [3600, 4200, 4800, 5300])
        self.assertEqual(points.band_points([3612, 4188, 4774, 5290, 5700], 5_700_000), [3600, 4200, 4775, 5300])
        # a High point above what the CPU reaches: just below the maximum, so that the Max band has room
        self.assertEqual(points.band_points(P9600X, 5_450_000), [3600, 4200, 4775, 5400])
        self.assertIsNone(freqwin.boost_band(freqwin.make_bands([3600, 4200, 4775, 5400], MIN, 5_450_000)))    # High stays >= 0
        self.assertEqual(points.band_points(P9600X, MAX), [3600, 4200, 4775, 5525])
        self.assertIsNone(points.band_points([3600, 4200, 4800, 5300, 5700], 4_850_000))       # Med would not be below High

    def test_cores_that_agree_and_cores_that_do_not(self):
        def result(truth):
            return points.evaluate(exact(truth, range(5650, 3300, -50)))
        same = {0: result(P9950X), 8: result([3610, 4190, 4810, 5320, 5700])}
        self.assertEqual(points.agreed(same, 5_700_000), ([3600, 4200, 4800, 5300], None))
        other = {0: result(P9950X), 8: result([3600, 4200, 4800, 5150, 5500])}
        got, why = points.agreed(other, 5_700_000)
        self.assertIsNone(got)
        self.assertIn("High lies between 5150 and 5300 MHz", why)
        bad = {0: result(P9950X), 3: points.evaluate([])}
        self.assertIn("core 3: the table moved the voltage by 15 mV or more at only 0 of", points.agreed(bad, 5_700_000)[1])


class Measured(unittest.TestCase):
    """The sweep on a fake CPU: the voltage in steps of 5 mV, the clock at the top of the frequency window."""

    def machine(self, truth, top=None, max_khz=MAX):
        root = tempfile.mkdtemp(prefix="gw-points-")
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.sysfs = fakes.fake_sysfs_cpufreq(root, max_khz=max_khz)
        self.smu = Smu(self.t, GRANITE_RIDGE, self.ctx.lock, cpu=CpuId("AuthenticAMD", 26, 68, "9600X"))
        self.engine = fakes.FakeEngine(self.t, [0] * 6)
        self.windows = freqwin.FreqWindows(os.path.join(root, "run", "cpufreq.json"), sysfs=self.sysfs)
        self.msrs = fakes.ShapedMsrs(self.t, self.sysfs, truth, top)
        system = self.ctx.system
        return points.Sweep(self.smu, self.windows, self.engine, self.msrs, 0x1A, system.time, system.sleep)

    def test_a_sweep_finds_the_points(self):
        # the last: a core that stays far below the CPU's maximum, as on the slower CCD of a CPU with two kinds of them
        for truth, top in ((P9950X, None), (P9600X, 5580), ([3325, 3875, 4425, 4900, 5275], None), (P9950X, 5200)):
            sweep = self.machine(truth, top, max_khz=MAX if truth[4] > 5300 else 5_271_000)
            readings = sweep.run(fakes.CORES_9600X, 4)
            r = points.evaluate(readings)
            self.assertIsNone(r["problem"], (truth, r))
            reached = top or self.windows.range_khz()[1] // 1000
            for t in range(4):
                if truth[t] < reached - 100:
                    self.assertLessEqual(abs(r["points"][t] - truth[t]), 60, (truth, r["points"]))
            self.assertEqual(self.t.shaper, [[0, 0, 0]] * 5)                                   # the table is back at 0
            self.assertEqual(fakes.read_window(self.sysfs, 0), self.windows.range_khz())       # and so are the limits
            self.assertEqual(self.engine.loads, [(4, points.LOAD_S, "points", "light")])       # one load, of the core's cpu
            self.assertEqual({c[1] for c in self.t.calls if c[0] == "mp1_smu_cmd"}, set())     # no CO was written
            self.assertEqual(self.t.unlocked_calls, 0)

    def test_a_point_is_only_ever_raised(self):
        sweep = self.machine(P9950X)
        seen = []
        real = self.smu.shaper_set

        def shaper_set(tier, values):
            seen.append(tuple(values))
            return real(tier, values)
        self.smu.shaper_set = shaper_set
        sweep.run(fakes.CORES_9600X, 0)
        self.assertEqual(set(seen), {(0, 0, 0), (points.STEPS,) * 3, (points.STEPS_MOST,) * 3})      # more at the low clocks

    def test_the_sweep_ends_below_the_min_point(self):
        readings = self.machine(P9950X).run(fakes.CORES_9600X, 0)
        self.assertLess(min(r["mhz"] for r in readings), 3600)
        self.assertGreater(min(r["mhz"] for r in readings), 3600 - (points.ALONE_IN_A_ROW + 2) * points.STEP_MHZ)

    def test_a_clock_that_does_not_follow_the_limits_ends_the_sweep(self):
        """Where the frequency limits do nothing the sweep ends after some of them, with one reading: no points."""
        sweep = self.machine(P9950X)
        limits = []
        self.windows.set = lambda cpus, lo, hi: limits.append(hi)       # a driver that takes no limit
        readings = sweep.run(fakes.CORES_9600X, 0)
        self.assertEqual(len(readings), 1)
        self.assertEqual(len(limits), 1 + points.STUCK)
        self.assertIn("at only 1 of the clocks", points.evaluate(readings)["problem"])
        self.assertEqual(self.t.shaper, [[0, 0, 0]] * 5)

    def test_an_interrupt_leaves_the_table_at_0(self):
        sweep = self.machine(P9950X)
        real, n = self.windows.set, []

        def set_window(*a):
            n.append(1)
            return real(*a)

        def sleep(seconds, real=sweep.sleep):       # Ctrl-C at the fifth clock, while a point is raised
            if len(n) == 5 and any(any(row) for row in self.t.shaper):
                raise KeyboardInterrupt
            real(seconds)
        self.windows.set, sweep.sleep = set_window, sleep
        with self.assertRaises(KeyboardInterrupt):
            sweep.run(fakes.CORES_9600X, 0)
        self.assertEqual(self.t.shaper, [[0, 0, 0]] * 5)
        self.assertEqual(fakes.read_window(self.sysfs, 0), self.windows.range_khz())


class Kept(unittest.TestCase):
    def test_the_result_of_this_cpu_and_this_version_only(self):
        path = os.path.join(tempfile.mkdtemp(prefix="gw-points-"), "points.json")
        cpu = points.cpu_key("AMD Ryzen 5 9600X", GRANITE_RIDGE.name, fakes.SLOTS_9600X)
        r = points.evaluate(exact(P9950X, range(5650, 3300, -50)))
        self.assertEqual(points.load(path, cpu), {})
        points.save(path, cpu, {4: r}, now=0)
        self.assertEqual(points.load(path, cpu)[4]["points"], r["points"])
        points.save(path, cpu, {0: r}, now=0)                                  # another core is added
        self.assertEqual(sorted(points.load(path, cpu)), [0, 4])
        other = points.cpu_key("AMD Ryzen 5 9600X", GRANITE_RIDGE.name, [0, 1, 2, 5, 6, 7])        # another chip of the model
        self.assertEqual(points.load(path, other), {})
        old, points.VERSION = points.VERSION, points.VERSION + 1               # an update that changed the measurement
        try:
            self.assertEqual(points.load(path, cpu), {})
        finally:
            points.VERSION = old
        with open(path, "w") as f:
            f.write("{half a file")
        self.assertEqual(points.load(path, cpu), {})


if __name__ == "__main__":
    unittest.main()
