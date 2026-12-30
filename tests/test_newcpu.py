# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""newcpu.py: `report --new-cpu`: what it reads, that it writes nothing, and that its text is enough to repeat the checks."""

import os
import tempfile
import unittest
import zipfile
from unittest import mock

import fakes
from gratwanderung_tune import cli, newcpu, report, smu
from gratwanderung_tune.state import Lock, TuneError

SLOTS_8400F = [0, 1, 2, 3, 5, 7]                # cores 4 and 6 are fused off: 0x2860 >> 7 & 0xff = 0x50


class Replay:
    """A transport that gives the readings of a report back, in their order. Any other question than the one asked then fails."""

    def __init__(self, text):
        self.left = [w for w in map(str.split, text.splitlines()) if w and w[0] in ("table", "smn", "rsmu_cmd")]
        self.pm_table()                         # the first one is the header's (its size)

    def _next(self, *question):
        words = self.left.pop(0)
        assert tuple(words[:len(question)]) == question, (words[:3], question)
        return words[len(question):]

    def present(self):
        return True

    def codename(self):
        return smu.GRANITE_RIDGE.codename

    def version(self):
        return smu.TESTED_DRIVER

    def command(self, mailbox, msg, arg0):
        _, status, *reply = self._next(mailbox, f"0x{msg:02x}", f"0x{arg0:08x}")
        return int(status, 16), tuple(int(x, 16) for x in reply)

    def smn_read(self, addr):
        return int(self._next("smn", f"0x{addr:08x}", "=")[0], 16)

    def pm_table(self):
        return bytes.fromhex(self._next("table")[0])


class NewCpu(unittest.TestCase):
    def machine(self, slots=fakes.SLOTS_9600X, cpuinfo=fakes.CPUINFO_9600X, codename=23):
        self.ctx = fakes.make_ctx()
        self.ctx.system.cpuinfo_text = cpuinfo
        self.t = fakes.FakeTransport(lock=self.ctx.lock, slots=slots, codename=codename)
        self.engine = fakes.FakeEngine(self.t, [-30] * 6, slots=slots)
        self.sysfs = fakes.fake_sysfs_cpus(tempfile.mkdtemp())
        fakes.fake_ranking(self.sysfs, [200] * 6)
        self.lines = []
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=self.engine,
                           probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})
        self.path = os.path.join(tempfile.mkdtemp(), "r.zip")

    def an_8400f(self):
        self.machine(SLOTS_8400F, fakes.cpuinfo("AMD Ryzen 5 8400F 6-Core Processor", 0x19, 0x75), codename=22)
        self.t.smn = {0x5D528: 0x2860}

    def make(self):
        """The command, and newcpu.txt of the file it wrote."""
        with mock.patch.object(self.app, "status_text", return_value="the status"), \
                mock.patch.object(cli.install, "find_binary", return_value="/opt/gratwanderung"):
            self.assertEqual(self.app.command(cli.build_parser().parse_args(["report", "--new-cpu", self.path])), 0)
        self.assertEqual((self.t.values, self.t.unlocked_calls), ({}, 0))
        self.assertFalse(any(c[0] != "rsmu_cmd" for c in self.t.calls))         # the mailbox that writes the CO
        with zipfile.ZipFile(self.path) as z:
            return z.read("gratwanderung-report/newcpu.txt").decode()

    def refused(self, *argv):
        with mock.patch.object(cli.install, "find_binary", return_value="/opt/gratwanderung"):
            code, err = fakes.run_cli(self.app, "report", "--new-cpu", *argv)
        self.assertEqual((code, self.t.calls, self.t.smn_reads), (1, [], {}))
        return err

    def test_a_supported_cpu(self):
        self.machine()
        text = self.make()
        self.assertIn("PM-table calibration agrees with the fuses", text)
        self.assertIn("SMU slot per core: [0, 1, 4, 5, 6, 7]", text)
        self.assertIn("highest clock per core in kHz: " + " ".join(["5678948"] * 6), text)
        self.assertIn("power table: 0x620105, 2048 bytes", text)
        screen = "\n".join(self.lines)
        self.assertIn("agrees with the fuses", screen)
        self.assertNotIn("\ntable ", screen)                                    # the readings are in the file only

    def test_the_checks_can_be_repeated_from_the_text(self):
        self.machine()
        t = Replay(self.make())
        s = smu.Smu.open(t, fakes.CPUINFO_9600X, Lock(os.path.join(tempfile.mkdtemp(), "lock")))
        lines = []
        _, slots = smu.probe(s, lines.append, lambda cpu: self.engine.load_cpu(cpu, 7),
                             sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual((slots, t.left), (fakes.SLOTS_9600X, []))
        self.assertIn("PM-table calibration agrees with the fuses", lines)

    def test_an_unsupported_cpu(self):
        """No SMU command at all, and the core map follows from the tables and the fuse."""
        self.an_8400f()
        text = self.make()
        self.assertEqual(self.t.calls, [])
        self.assertIn("CPU: AMD Ryzen 5 8400F 6-Core Processor, family 25 (19h), model 117 (75h)", text)
        self.assertIn("core fuse 0x5d528: 0x00002860", text)
        self.assertIn("rise with one core alone, per core: [2, 2, 2, 2, 2, 2]", text)
        self.assertNotIn("stopped", text)
        self.assertEqual([x for x in text.splitlines() if x.startswith("load ")], [f"load cpu {k}" for k in range(6)])
        t = Replay(text)
        t.smn_read(0x5D528)
        s = smu.Smu(t, None, Lock(os.path.join(tempfile.mkdtemp(), "lock")))
        found = smu.calibrate_slots(s, [fakes.CORES_9600X], [[4, 6]], lambda cpu: self.engine.load_cpu(cpu, 7),
                                    lambda msg: None, lambda s: None)
        self.assertEqual((found, t.left), (SLOTS_8400F, []))

    def test_an_unknown_model(self):
        """No address is known: no register is read."""
        self.an_8400f()
        self.ctx.system.cpuinfo_text = fakes.cpuinfo("AMD Ryzen 5 8500G", 0x19, 0x78)
        self.assertNotIn("core fuse", self.make())
        self.assertEqual((self.t.calls, self.t.smn_reads), ([], {}))

    def test_disturbed_readings(self):
        self.an_8400f()
        self.t.pm_map = {s: s for s in SLOTS_8400F if s != 7}                   # nothing follows the last core
        text = self.make()
        self.assertIn("per core: [2, 2, 2, 2, 2, 0]", text)
        self.assertIn("did another program load the CPU?", text)

    def test_what_cannot_be_read(self):
        """The file is written all the same: what fails is a result too."""
        self.an_8400f()
        self.t.pm_table = mock.Mock(side_effect=OSError(2, "No such file or directory"))
        text = self.make()
        self.assertIn("power table: [Errno 2] No such file or directory", text)
        self.assertIn("stopped: the ryzen_smu driver gives no power table for this CPU ([Errno 2]", text)
        self.assertIn("core fuse 0x5d528", text)
        self.machine()
        self.engine.calibration_hangs = True
        self.assertIn("inconclusive on this CPU (the calibration load on cpu 0 did not end", self.make())

    def test_the_driver_does_not_know_the_cpu(self):
        self.an_8400f()
        self.t.loaded = False
        self.ctx.system.kernel_log = ("Dec 28 20:00:00 box kernel: ryzen_smu: loading version: 0.1.7\n"
                                      "Dec 28 20:00:00 box kernel: usb 1-1: new device\n"
                                      "Dec 28 20:00:00 box kernel: ryzen_smu: Failed to initialize the SMU\n")
        text = self.make()
        self.assertIn("does not load on this CPU", text)
        self.assertIn("HOST kernel: ryzen_smu: Failed to initialize the SMU", text)
        self.assertNotIn("usb", text)
        self.assertEqual(self.t.smn_reads, {})

    def test_firmware_with_four_numbers(self):
        self.an_8400f()
        self.t.firmware = lambda: "4.76.75.0"
        self.assertIn("SMU firmware: v4.76.75.0", self.make())

    def test_refusals(self):
        """Each before anything is read or loaded."""
        self.machine()
        with open(self.path, "w") as f:
            f.write("mine")
        self.assertIn("exists already", self.refused(self.path))
        self.ctx.system.root = False
        self.assertIn("needs root", self.refused())
        self.machine()
        self.t.loaded = False
        self.ctx.system.missing = {smu.DRIVER_MODULE}
        self.assertIn("driver is not installed", self.refused())
        self.machine(cpuinfo=fakes.cpuinfo("AMD Ryzen 5 5600X", 0x19, 0x21).replace("avx512f", "avx2"))
        self.assertIn("only AMD CPUs with AVX-512", self.refused())
        self.machine()
        with mock.patch.object(self.app, "no_series_runs", side_effect=TuneError("a co series is running")):
            self.assertIn("a co series is running", self.refused())


class ReadOnly(unittest.TestCase):
    def test_only_known_reads_go_through(self):
        t = fakes.FakeTransport()
        r = newcpu.Recorder(t, lambda line: None)
        for mailbox, msg in (("mp1_smu_cmd", smu.MSG_MP1_SET_CO), ("rsmu_cmd", smu.MSG_RSMU_SET_SHAPER), ("rsmu_cmd", 0x4B),
                             ("mp1_smu_cmd", 0xD5)):
            with self.assertRaisesRegex(smu.SmuError, "not sent"):
                r.command(mailbox, msg, 0)
        self.assertEqual(t.calls, [])

    def test_values_of_one_core(self):
        """Idle, core 0, core 1: the second value follows core 0, the third both, the last is no number."""
        nan = float("nan")
        self.assertEqual(newcpu.single_core_values([[5, 1, 1, nan], [5, 3, 3, 1], [5, 1.5, 3, 1]]), [1, 0])


class Contents(unittest.TestCase):
    def test_a_plain_report_has_none(self):
        ctx = fakes.make_ctx()
        self.assertNotIn("newcpu.txt", dict(report.collect(ctx.paths, "", "", "")))
        self.assertEqual(dict(report.collect(ctx.paths, "", "", "", "x"))["newcpu.txt"], "x")


if __name__ == "__main__":
    unittest.main()
