# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Frequency windows (freqwin.py) against a fake cpufreq tree: band edges, write order, save and restore."""

import os
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import freqwin
from gratwanderung_tune.state import TuneError

MIN, MAX = 615_790, 5_678_948


class Bands(unittest.TestCase):
    def test_each_window_ends_at_its_point(self):
        b = freqwin.make_bands((3600, 4200, 4800, 5300), MIN, MAX)
        self.assertEqual([x.name for x in b], ["Min", "Low", "Med", "High", "Max"])
        self.assertEqual([(x.lo_khz, x.hi_khz) for x in b],
                         [(MIN, 3_600_000), (3_600_000, 4_200_000), (4_200_000, 4_800_000),
                          (4_800_000, 5_300_000), (5_300_000, MAX)])
        self.assertTrue(all(x.hi_khz == x.point_mhz * 1000 for x in b[:4]))
        self.assertEqual([x.point_mhz for x in b], [3600, 4200, 4800, 5300, MAX // 1000])
        self.assertEqual(freqwin.Band.from_json(b[2].to_json()), b[2])

    def test_points_that_do_not_fit(self):
        for pts in ((3600, 4200, 4800), (4200, 3600, 4800, 5300), (3600, 4200, 4800, 5700), (500, 4200, 4800, 5300)):
            with self.assertRaises(TuneError):
                freqwin.make_bands(pts, MIN, MAX)


class DefaultPoints(unittest.TestCase):
    """Without --points: the measured points where they fit below the CPU's maximum, else the same shares of that maximum."""

    def test_every_cpu_that_boosts_above_the_high_point_keeps_the_measured_points(self):
        # 9600X, 9700X and 9900X3D, 9850X3D and 9900X, 9950X; and this project's own CPU with its boost override
        for max_khz in (5_400_000, 5_500_000, 5_600_000, 5_700_000, MAX, 5_350_001):
            self.assertEqual(freqwin.default_points(max_khz), [3600, 4200, 4800, 5300], max_khz)

    def test_a_cpu_that_boosts_less_gets_the_same_shares_of_its_maximum(self):
        self.assertEqual(freqwin.default_points(5_271_000), [3325, 3875, 4425, 4900])       # a 9800X3D
        for max_khz in (5_350_000, 5_300_000, 5_271_000, 5_200_000, 5_000_000, 4_400_000):     # 5350: no room for a Max band
            pts = freqwin.default_points(max_khz)
            bands = freqwin.make_bands(pts, MIN, max_khz)                                    # they fit, and they rise
            self.assertTrue(all(p % freqwin.POINT_STEP_MHZ == 0 for p in pts), pts)
            # both windows above a point exist, as on the CPU the points were measured on: High may go below 0, Med below High
            self.assertIsNotNone(freqwin.boost_band(bands), max_khz)
            self.assertIsNotNone(freqwin.slope_band(bands), max_khz)

    def test_the_windows_of_a_cpu_take_them(self):
        root = tempfile.mkdtemp(prefix="gw-freqwin-")
        w = freqwin.FreqWindows(os.path.join(root, "run", "cpufreq.json"),
                                sysfs=fakes.fake_sysfs_cpufreq(root, max_khz=5_271_000))
        self.assertEqual([b.point_mhz for b in w.bands()], [3325, 3875, 4425, 4900, 5271])
        self.assertEqual([b.point_mhz for b in w.bands((3600, 4200, 4800, 5100))], [3600, 4200, 4800, 5100, 5271])    # --points
        with self.assertRaises(TuneError):
            w.bands((3600, 4200, 4800, 5300))            # given by hand and above this CPU's maximum: refused, as before


class Windows(unittest.TestCase):
    def setUp(self):
        root = tempfile.mkdtemp(prefix="gw-freqwin-")
        self.sysfs = fakes.fake_sysfs_cpufreq(root)
        self.saved = os.path.join(root, "run", "cpufreq.json")
        self.log = []
        self.w = freqwin.FreqWindows(self.saved, self.log.append, sysfs=self.sysfs)

    def test_available(self):
        self.assertIsNone(self.w.problem())
        self.assertEqual(self.w.range_khz(), (MIN, MAX))
        with open(os.path.join(self.sysfs, "cpu0", "cpufreq", "scaling_driver"), "w") as f:
            f.write("acpi-cpufreq\n")
        self.assertIn("acpi-cpufreq", self.w.problem())
        self.assertIsNotNone(freqwin.FreqWindows(self.saved, sysfs="/nonexistent").problem())

    def test_set_writes_in_an_order_that_never_crosses(self):
        writes = []
        real = self.w._write

        def spy(cpu, name, value):
            lo, hi = fakes.read_window(self.sysfs, cpu)
            lo, hi = (int(value), hi) if name == "scaling_min_freq" else (lo, int(value))
            writes.append((cpu, name, int(value)))
            self.assertLessEqual(lo, hi, writes)       # the kernel would refuse min > max
            real(cpu, name, value)
        self.w._write = spy
        self.w.set([0, 6], 5_000_000, 5_300_000)
        self.w.set([0, 6], 3_000_000, 3_900_000)       # down again: max first would cross without the first write
        self.assertEqual(fakes.read_window(self.sysfs, 6), (3_000_000, 3_900_000))
        self.assertEqual(fakes.read_window(self.sysfs, 1), (MIN, MAX))
        self.assertIsNone(self.w.held([0, 6], 3_000_000, 3_900_000))

    def test_restore_brings_the_first_saved_values_back(self):
        self.w.set([0, 6], 5_000_000, 5_300_000)
        self.w.set([1, 7], 4_500_000, 5_050_000)        # the second set keeps the first copy
        self.assertTrue(self.w.restore())
        self.assertFalse(os.path.exists(self.saved))
        for c in (0, 1, 6, 7):
            self.assertEqual(fakes.read_window(self.sysfs, c), (MIN, MAX))
        self.assertFalse(self.w.restore())               # nothing saved: nothing to do

    def test_limits_that_are_not_back_stay_saved(self):
        """One CPU does not take its limits: the others get theirs, the log says so, and the next restore tries again."""
        self.w.set([0, 6], 4_200_000, 4_800_000)
        real = self.w._write

        def write(cpu, name, value):
            if cpu == 6:
                raise OSError(5, "no")
            real(cpu, name, value)
        self.w._write = write
        self.assertFalse(self.w.restore())
        self.assertIn("the cpufreq limits of 1 CPU(s) are not back (cpu6:", self.log[-1])
        self.assertEqual([fakes.read_window(self.sysfs, c) for c in (0, 6)], [(MIN, MAX), (4_200_000, 4_800_000)])
        self.w._write = real
        self.w.set([1, 7], 4_500_000, 5_050_000)          # the first copy stays, not the window that was left
        self.assertTrue(self.w.restore())
        self.assertEqual({fakes.read_window(self.sysfs, c) for c in range(12)}, {(MIN, MAX)})
        self.assertFalse(os.path.exists(self.saved))

    def test_a_change_by_someone_else_is_noticed(self):
        self.w.set([2, 8], 4_500_000, 5_050_000)
        self.assertIsNone(self.w.held([2, 8], 4_500_000, 5_050_000 + 10_000))   # rounding is tolerated
        with open(os.path.join(self.sysfs, "cpu8", "cpufreq", "scaling_max_freq"), "w") as f:
            f.write(f"{MAX}\n")
        self.assertIn("cpu8", self.w.held([2, 8], 4_500_000, 5_050_000))

    def test_probe(self):
        """A window holds when the clock under load stays inside it and nobody changed the limits meanwhile."""
        def clock(cpu, khz):
            with open(os.path.join(self.sysfs, f"cpu{cpu}", "cpufreq", "scaling_cur_freq"), "w") as f:
                f.write(str(khz))

        def limits_changed(lo, hi):
            clock(0, hi)
            self.w._write(6, "scaling_max_freq", MAX - 1_000_000)
        for under_load, held in ((lambda lo, hi: clock(0, hi), True), (lambda lo, hi: clock(0, MAX), False),
                                 (lambda lo, hi: clock(0, MIN), False), (limits_changed, False)):
            out, loads = [], []

            def load(cpu, seconds, loads=loads, under_load=under_load):
                loads.append(cpu)
                under_load(*fakes.read_window(self.sysfs, cpu))
                return mock.Mock()
            self.assertEqual(freqwin.probe(self.w, self.w.bands(), [0, 6], load, out.append, sleep=lambda s: None), held)
            self.assertEqual((loads, len(out)), ([0] * 5, 5))
            self.assertEqual(all("NOT HELD" not in line for line in out), held, out)
            self.assertEqual(fakes.read_window(self.sysfs, 0), (MIN, MAX))              # restored


if __name__ == "__main__":
    unittest.main()
