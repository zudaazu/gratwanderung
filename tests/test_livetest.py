# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""livetest.py: `curve live-test` against a fake SMU whose voltage follows the Curve Shaper, or does not."""

import tempfile
import unittest

import fakes
from gratwanderung_tune import cli, freqwin


class LiveTest(unittest.TestCase):
    def run_it(self, *argv, reads=True, writes=True, follows=1, table=None, prepare=None):
        root = tempfile.mkdtemp(prefix="gw-live-")
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.t.shaper_reads, self.t.shaper_writes = reads, writes
        if table:
            self.t.shaper = [list(x) for x in table]
        self.sysfs = fakes.fake_sysfs_cpus(root)
        fakes.fake_sysfs_cpufreq(root)
        self.lines = []
        self.msrs = fakes.FollowingMsrs(self.t, follows)
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=fakes.FakeEngine(self.t, [0] * 6),
                           windows=freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.sysfs), msrs=self.msrs,
                           probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})
        if prepare:
            prepare(self)
        code, err = fakes.run_cli(self.app, "curve", "live-test", *argv)
        return code, "\n".join(self.lines) + err

    def writes(self):
        return [c for c in self.t.calls if c[:2] == ("rsmu_cmd", 0xA6)]

    def test_writes_and_reads(self):
        code, text = self.run_it()
        self.assertEqual(code, 0)
        self.assertIn("can be written AND read back", text)
        self.assertIn("10 steps moved the voltage by +25 mV", text)
        self.assertIn("SMU firmware 98.84.0", text)
        self.assertEqual(self.t.shaper, [[0, 0, 0]] * 5)
        self.assertEqual(self.t.unlocked_calls, 0)
        self.assertTrue(self.msrs.closed)
        self.assertEqual(fakes.read_window(self.sysfs, 0), (615_790, 5_678_948))        # the windows are gone
        self.assertEqual({c[1] for c in self.t.calls if c[0] == "mp1_smu_cmd"}, set())  # no CO was written

    def test_a_table_in_the_bios_comes_back(self):
        table = [[-3, -3, -3], [-5, -6, -7], [0, 0, 0], [2, 2, 2], [0, 0, 0]]
        _, text = self.run_it(table=table)
        self.assertIn("can be written AND read back", text)
        self.assertEqual(self.t.shaper, table)

    def test_the_read_is_rejected(self):
        """Behind the driver's OK: without the response register it would look like a table with the argument in it."""
        _, text = self.run_it(reads=False)
        self.assertIn("SMU status 0xfe (unknown command)", text)
        self.assertIn("reading it back does not", text)
        self.assertEqual(self.t.shaper, [[0, 0, 0]] * 5)

    def test_the_read_answers_with_zeros(self):
        def zeros(case):
            real = case.t._run
            case.t._run = lambda box, msg, arg, slot: (1, (0,) * 6) if msg == 0x84 else real(box, msg, arg, slot)
        _, text = self.run_it(prepare=zeros)
        self.assertIn("reading it back does not", text)

    def test_the_write_does_nothing(self):
        _, text = self.run_it(writes=False, follows=False)
        self.assertIn("cannot be written at runtime", text)
        _, text = self.run_it(follows=0)
        self.assertIn("the voltage did not follow", text)

    def test_how_far_the_voltage_must_move(self):
        """40 % of the expected 25 mV at least, up with the write and down again with the way back: else it was something else."""
        def stays_up(case):
            real, seen = case.msrs.read, {}

            def read(cpu, reg):
                seen[reg] = max(seen.get(reg, 0), real(cpu, reg))
                return seen[reg]
            case.msrs.read = read
        for kw, verdict in (({"follows": 0.6}, "can be written AND read back"), ({"follows": 0.2}, "the voltage did not follow"),
                            ({"prepare": stays_up}, "the voltage did not follow")):
            with self.subTest(**kw):
                self.assertIn(verdict, self.run_it(**kw)[1])

    def test_a_write_that_changes_another_band_too(self):
        """The table read back is compared as a whole: a search could not trust such a write."""
        def leaks(case):
            real = case.t._run

            def run(box, msg, arg, slot):
                if msg == 0xA6 and case.t.shaper[3] == [0, 0, 0]:
                    case.t.shaper[3] = [1, 1, 1]
                return real(box, msg, arg, slot)
            case.t._run = run
        self.assertIn("reading it back does not", self.run_it(prepare=leaks)[1])

    def test_the_old_values_come_back_after_an_interrupt(self):
        def interrupt(case):
            real, n = case.app.engine.load_cpu, []

            def load_cpu(*a, **kw):
                n.append(1)
                if len(n) == 2:
                    raise KeyboardInterrupt
                return real(*a, **kw)
            case.app.engine.load_cpu = load_cpu
        code, _ = self.run_it(prepare=interrupt)
        self.assertEqual(code, 130)
        self.assertEqual(self.t.shaper, [[0, 0, 0]] * 5)
        self.assertEqual(fakes.read_window(self.sysfs, 0), (615_790, 5_678_948))

    def test_refusals_write_nothing(self):
        def co_applied(case):
            case.t.values = {4: -10}

        def zen4(case):
            case.ctx.system.cpuinfo_text = fakes.cpuinfo("AMD Ryzen 5 7600X", 25, 97)

        def running(case):
            case.ctx.store.save("co", {"phase": "search", "created": "now"})
            case.ctx.store.set_active("co")

        def user(case):
            case.ctx.system.root = False

        def notebook(case):
            case.ctx.system.chassis = 10

        for prepare, why in ((co_applied, "set it to 0"), (zen4, "Ryzen 9000 only"), (running, "stop it first"),
                             (user, "needs root"), (notebook, "notebook")):
            with self.subTest(why=why):
                code, text = self.run_it(prepare=prepare)
                self.assertEqual(code, 1)
                self.assertIn(why, text)
                self.assertEqual(self.writes(), [])


if __name__ == "__main__":
    unittest.main()
