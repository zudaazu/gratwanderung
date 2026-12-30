# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""vid.py: the P-state register, the counters, the core rail, and the `vid` command, which only reads. Against fakes: no root,
no hardware."""

import os
import struct
import tempfile
import unittest

import fakes
from gratwanderung_tune import cli, vid
from gratwanderung_tune.state import TuneError

TSC_HZ = 3_900_000_000
TABLE = {0x11C: 2000.0, 0x12C: 2800.0, 0x13C: 2800.0, 0xD8: 1.2090,         # clocks and VSOC: what marks the layout as right
         0xC0: 1.250, 0xC4: 1.215, 0xC8: 42.0, 0xD0: 47.0}


def pstate(mhz, code):
    """The register of a Zen 5 core that asks for this clock and VID code, with other bits set around the fields."""
    return mhz // 5 | code << 14 | 1 << 22 | 0x1234 << 32


class FakeMsrs:
    """Counters that run with the fake clock. busy and ghz: per logical CPU. Every read is noted, and there is no write."""

    def __init__(self, clock, busy=None, ghz=None, state=None):
        self.clock, self.busy, self.ghz, self.state = clock, busy or {}, ghz or {}, state or {}
        self.start = clock()
        self.reads = []
        self.closed = False

    def read(self, cpu, reg):
        self.reads.append((cpu, reg))
        t = self.clock() - self.start
        busy = self.busy.get(cpu, 0.01)
        return {vid.MSR_TSC: int(TSC_HZ * t), vid.MSR_MPERF: int(TSC_HZ * busy * t),
                vid.MSR_APERF: int(self.ghz.get(cpu, 3.0) * 1e9 * busy * t),
                vid.MSR_PSTATE_NOW: self.state.get(cpu, pstate(3000, 131))}[reg]

    def close(self):
        self.closed = True


class Decode(unittest.TestCase):
    def test_volts(self):
        self.assertIsNone(vid.vid_volts(0))
        self.assertAlmostEqual(vid.vid_volts(1), 0.250)
        self.assertAlmostEqual(vid.vid_volts(201), 1.250)

    def test_zen5(self):
        volts, mhz = vid.decode_pstate(pstate(5400, 201), 0x1A)
        self.assertAlmostEqual(volts, 1.250)
        self.assertEqual(mhz, 5400)
        self.assertEqual(vid.decode_pstate(0, 0x1A), (None, None))

    def test_zen4(self):
        volts, mhz = vid.decode_pstate(168 | 8 << 8 | 191 << 14, 0x19)
        self.assertAlmostEqual(volts, 1.200)
        self.assertEqual(mhz, 4200)
        self.assertEqual(vid.decode_pstate(168, 0x19), (None, None))            # a divider of 0


class Files(unittest.TestCase):
    def test_reads_the_register_at_its_own_offset(self):
        root = tempfile.mkdtemp()
        with open(os.path.join(root, "3"), "wb") as f:
            f.seek(vid.MSR_APERF)
            f.write(struct.pack("<Q", 0x1122334455667788))
        m = vid.MsrFiles(root + "/{}")
        self.assertEqual(m.read(3, vid.MSR_APERF), 0x1122334455667788)
        with self.assertRaises(OSError):                                        # opened for reading only
            os.write(m.fds[3], b"x")
        with self.assertRaisesRegex(TuneError, "register 0xc0010293 of cpu 3"):   # nothing there: a short read
            m.read(3, vid.MSR_PSTATE_NOW)
        m.close()
        self.assertEqual(m.fds, {})

    def test_without_the_driver(self):
        with self.assertRaisesRegex(TuneError, "sudo modprobe msr"):
            vid.MsrFiles(tempfile.mkdtemp() + "/{}/msr").read(0, vid.MSR_TSC)

    def test_tctl(self):
        root = tempfile.mkdtemp()
        self.assertIsNone(vid.read_tctl(root))
        os.makedirs(root + "/hwmon3")
        for name, text in (("name", "k10temp"), ("temp1_label", "Tctl"), ("temp1_input", "48500")):
            with open(f"{root}/hwmon3/{name}", "w") as f:
                f.write(text + "\n")
        self.assertEqual(vid.read_tctl(root), 48.5)


class Command(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.t.values = dict(zip(fakes.SLOTS_9600X, [0, 0, 0, 0, -10, 0], strict=True))
        self.t.pm_values = dict(TABLE)
        self.lines = []
        clock = self.ctx.system.time
        # core 4 under load on its second thread, held at 5400 MHz and running a little slower
        self.msrs = FakeMsrs(clock, busy={10: 1.0}, ghz={10: 5.35}, state={4: pstate(5400, 201)})
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=fakes.FakeEngine(self.t, [0] * 6),
                           probe_kw={"sysfs": fakes.fake_sysfs_cpus(tempfile.mkdtemp()), "sleep": lambda s: None},
                           msrs=self.msrs, tctl=lambda: 61.5)

    def main(self, *argv):
        return *fakes.run_cli(self.app, "vid", *argv), "\n".join(self.lines)

    def row(self, k):
        return next(line for line in self.lines if line.startswith(f"{k:>4}  "))

    def test_shows_the_loaded_core_and_the_rail(self):
        code, _, text = self.main()
        self.assertEqual(code, 0)
        self.assertRegex(self.row(4), r"^   4  4,10 +-10 +100%  1\.250 V +5\.400 GHz +5\.350 GHz$")
        self.assertRegex(self.row(0), r"^   0  0,6 +0 +1%  0\.900 V +3\.000 GHz +3\.000 GHz$")
        self.assertIn("core rail: measured 1.215 V, asked for 1.250 V, 42 A, VRM 47 °C\n", text)
        self.assertIn("Tctl: 61.5 °C", text)
        self.assertIn("samples in 5.", text)
        self.assertNotIn("note:", text)

    def test_only_reads(self):
        self.main("--seconds", "1")
        self.assertEqual({c[:2] for c in self.t.calls}, {("rsmu_cmd", 0xD5)})     # GetDldoPsmMargin, nothing else
        self.assertEqual(self.t.values[6], -10)
        self.assertEqual(self.t.unlocked_calls, 0)
        self.assertEqual(self.ctx.system.runs, [])
        self.assertTrue(self.msrs.closed)
        self.assertFalse(os.path.exists(self.ctx.paths.cpufreq_saved))

    def test_one_value_for_all_cores_is_shown_once(self):
        """As the 9600X does it: every core's register shows the busy core's VID and clock."""
        codes = iter([v for v in (149, 149, 148, 225) * 100 for _ in range(6)])
        read = self.msrs.read
        self.msrs.read = lambda cpu, reg: pstate(4185, next(codes)) if reg == vid.MSR_PSTATE_NOW else read(cpu, reg)
        _, _, text = self.main()
        self.assertIn("\nVID, the same on every core: 0.990 V (0.985-1.370), clock asked for 4.185 GHz\n", text)
        self.assertRegex(self.row(4), r"^   4  4,10 +-10 +100%  5\.350 GHz$")
        self.assertEqual(text.count("VID"), 1)

    def test_a_value_that_moves_shows_its_range(self):
        codes = iter([199, 201, 203] * 100)
        read = self.msrs.read
        self.msrs.read = lambda cpu, reg: (pstate(5400, next(codes)) if (cpu, reg) == (4, vid.MSR_PSTATE_NOW)
                                           else read(cpu, reg))
        self.main()
        self.assertIn("1.250 V (1.240-1.260)", self.row(4))

    def test_without_ryzen_smu_the_registers_are_still_shown(self):
        self.t.loaded = False
        code, _, text = self.main()
        self.assertEqual(code, 0)
        self.assertRegex(self.row(4), r"4,10 +\? +100%  1\.250 V")
        self.assertIn("note: CO and core rail not read: the ryzen_smu driver is not loaded", text)
        self.assertNotIn("core rail: ", text)

    def test_a_table_without_the_rail(self):
        for values, why in (({**TABLE, 0xC4: 0.0}, "no plausible value"), ({**TABLE, 0xD8: 9.0}, "VSOC or the memory clock")):
            self.lines.clear()
            self.t.pm_values = values
            _, _, text = self.main()
            self.assertEqual(text.count("note: core rail not read"), 1)
            self.assertIn(why, text)
            self.assertNotIn("core rail: ", text)

    def test_refusals(self):
        self.assertIn("--seconds takes 1 to 3600", self.main("--seconds", "0")[1])
        self.ctx.system.cpuinfo_text = fakes.cpuinfo("AMD Ryzen 7 5800X", family=25, model=33)
        self.assertIn("not supported", self.main()[1])
        self.ctx.system.root = False
        self.assertIn("needs root", self.main()[1])
        self.assertEqual((self.lines, self.msrs.reads, self.t.calls), ([], [], []))


if __name__ == "__main__":
    unittest.main()
