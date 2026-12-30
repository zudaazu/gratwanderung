# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""conditions.py: a series notices other settings and another CPU of the same model, in the service and at its start."""

import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import cli, co, conditions, freqwin
from gratwanderung_tune.smu import GRANITE_RIDGE

RANKS = [186, 176, 181, 186, 166, 171]
OTHER = [176, 186, 181, 171, 166, 186]


class Machine:
    def __init__(self, ranks=RANKS):
        root = tempfile.mkdtemp(prefix="gw-cond-")
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.engine = fakes.FakeEngine(self.t, [-20] * 6, crash_depth=100)
        self.sysfs = fakes.fake_sysfs_cpus(root)
        fakes.fake_sysfs_cpufreq(root)
        fakes.fake_ranking(self.sysfs, ranks)
        self.lines, self.launched = [], []
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=self.engine,
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None,
                           windows=freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.sysfs),
                           probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})
        self.app.launch = lambda: self.launched.append(1)

    def search(self, phase="search", **state):
        st = co.new_state(fakes.co_params(), fakes.CORES_9600X, fakes.SLOTS_9600X, GRANITE_RIDGE.name, "2026-12-25 09:00:00")
        st.update(phase=phase, **state)
        if phase != "search":
            for c in st["cores"]:
                c["search"].update({"pass": -20, "fail": -21, "confirmed": -20, "tested": [[-20, "confirm", True]]})
                c["end_passed"] = -20
        self.ctx.store.save("co", st)
        self.ctx.store.set_active("co")
        return st

    def record(self):
        """What the service records at its first start."""
        st = self.st()
        conditions.record(st, conditions.read(self.ctx.system, self.sysfs, self.app.open_smu(lambda msg: None)))
        self.ctx.store.save("co", st)

    def service(self):
        self.app.series("co").service()

    def st(self):
        return self.ctx.store.load("co")

    def log(self, n=5):
        return "\n".join(self.ctx.log("co").tail(n))

    def main(self, *argv):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                cli.main(list(argv), app=self.app)
            except SystemExit as e:
                return e.code, err.getvalue()
        raise AssertionError("main() returned")


class Reading(unittest.TestCase):
    def test_what_is_read(self):
        m = Machine()
        ch = [mock.Mock(problem=None, t={"speed": 5600}), mock.Mock(problem=None, t={"speed": 5600})]
        with mock.patch.object(conditions.memory, "read_channels", return_value=ch):
            now = conditions.read(m.ctx.system, m.sysfs, m.app.open_smu(lambda msg: None))
        self.assertEqual(now, {"serial": None, "ranking": RANKS, "board": "Fake Boards Inc. B650 TEST", "bios": "1001",
                               "memory": [5600, 5600], "max_khz": 5_678_948})
        self.assertEqual(conditions.text(now), "board Fake Boards Inc. B650 TEST, BIOS 1001, memory 2 x DDR5-5600, maximum "
                                               "clock 5.679 GHz")

    def test_a_ranking_that_is_switched_off_says_nothing(self):
        m = Machine(ranks=[166] * 6)
        self.assertIsNone(conditions.read(m.ctx.system, m.sysfs)["ranking"])

    def test_the_serial_number_is_kept_as_a_hash(self):
        m = Machine()
        path = os.path.join(m.sysfs, "cpu0", "topology", "ppin")
        with open(path, "w") as f:
            f.write("0x2b4f1ac0de55aa\n")
        serial = conditions.read(m.ctx.system, m.sysfs)["serial"]
        self.assertRegex(serial, r"^[0-9a-f]{16}$")
        self.assertNotIn("2b4f1ac0de55aa", serial)
        with open(path, "w") as f:
            f.write("0x0\n")
        self.assertIsNone(conditions.read(m.ctx.system, m.sysfs)["serial"])


class Comparing(unittest.TestCase):
    def test_changes(self):
        st = {"conditions": {"bios": "4004", "memory": [5600, 5600], "max_khz": 5_678_948, "board": None}}
        same = {"bios": "4004", "memory": [5600, 5600], "max_khz": 5_680_000, "board": "x"}
        self.assertEqual(conditions.changes(st, same), [])
        self.assertEqual(conditions.changes(st, {**same, "bios": "4010", "memory": [4800, 4800], "max_khz": 5_450_000}),
                         ["BIOS 4004 -> 4010", "memory 2 x DDR5-5600 -> 2 x DDR5-4800",
                          "maximum clock 5.679 GHz -> 5.450 GHz"])
        self.assertEqual(conditions.changes(st, {"bios": None, "memory": None}), [])      # not readable: not compared
        self.assertEqual(conditions.changes({}, same), [])                                 # a search that recorded none

    def test_the_serial_number_decides_when_there_is_one(self):
        st = {"conditions": {"serial": "a", "ranking": RANKS}}
        self.assertEqual(conditions.other_cpu(st, {"serial": "a", "ranking": OTHER}), (None, True))
        self.assertEqual(conditions.other_cpu(st, {"serial": "b", "ranking": RANKS}),
                         ("the CPU has another serial number", True))
        why, sure = conditions.other_cpu(st, {"serial": None, "ranking": OTHER})
        self.assertIn("ranks the cores", why)
        self.assertFalse(sure)

    def test_the_record_keeps_what_it_has(self):
        st = {}
        self.assertTrue(conditions.record(st, {"bios": "1", "memory": None}))
        self.assertTrue(conditions.record(st, {"bios": "2", "memory": [5600]}))
        self.assertFalse(conditions.record(st, {"bios": "3", "memory": [4800]}))
        self.assertEqual(st["conditions"], {"bios": "1", "memory": [5600]})


class Service(unittest.TestCase):
    def test_the_first_start_records(self):
        m = Machine()
        m.search()
        m.service()
        self.assertEqual(m.st()["conditions"]["ranking"], RANKS)
        self.assertEqual(m.st()["phase"], "done")
        self.assertIn("tested with: board Fake Boards Inc. B650 TEST, BIOS 1001", "\n".join(m.ctx.log("co").lines()))

    def test_other_settings_pause_the_search(self):
        """A BIOS that lost its settings in the crash: the crash counts, then nothing runs and nothing is written."""
        m = Machine()
        m.search()
        m.record()
        st = m.st()
        st["testing"] = fakes.crashed_in(st, "step", core=2, value=-30, load="storm")
        m.ctx.store.save("co", st)
        m.ctx.system.dmi["bios"] = "1002"
        m.t.values = {0: -7}
        m.service()
        st = m.st()
        self.assertIn("BIOS 1001 -> 1002", st["note"])
        self.assertEqual((st["phase"], st["crashes"], st["cores"][2]["search"]["fail"]), ("search", 1, -30))
        self.assertEqual((m.engine.runs, m.t.values), ([], {0: -7}))
        self.assertIn("remove", m.ctx.systemd.calls)
        self.assertIn("`sudo gratwanderung-tune co start` goes on", m.log())

    def test_the_old_settings_back_and_it_goes_on_with_what_passed(self):
        m = Machine()
        m.search("final", jump_passed=[-20] * 6)
        m.record()
        m.ctx.system.dmi["bios"] = "1002"
        m.service()
        m.ctx.system.dmi["bios"] = "1001"
        self.assertEqual(m.main("co", "start")[0], 0)
        st = m.st()
        self.assertNotIn("note", st)
        self.assertEqual((st["jump_passed"], st["cores"][0]["end_passed"]), ([-20] * 6, -20))

    def test_the_start_command_accepts_the_new_settings_and_repeats_the_end(self):
        m = Machine()
        m.search("final", jump_passed=[-20] * 6, together_passed=[-20] * 6)
        m.record()
        m.ctx.system.dmi["bios"] = "1002"
        m.service()
        self.assertEqual(m.main("co", "start")[0], 0)
        st = m.st()
        self.assertEqual((st["conditions"]["bios"], m.launched), ("1002", [1]))
        self.assertNotIn("note", st)
        self.assertFalse({"jump_passed", "together_passed"} & set(st))
        self.assertTrue(all("end_passed" not in c for c in st["cores"]))
        self.assertEqual([co.value(c) for c in st["cores"]], [-20] * 6)
        self.assertIn("BIOS 1001 -> 1002", m.log(8))
        m.service()
        self.assertEqual((m.st()["phase"], m.st()["result"]), ("done", [-20] * 6))

    def test_a_finished_search_goes_on_with_the_new_settings(self):
        """`--cores` and `--final-only` accept them. The end test of every core runs again after `--cores`; `--final-only`
        tests no core alone, as it says."""
        for argv, kept in ((("--cores", "3"), None), (("--final-only",), -20)):
            with self.subTest(argv=argv):
                m = Machine()
                m.search("done", result=[-20] * 6, jump_passed=[-20] * 6)
                m.record()
                m.ctx.system.dmi["bios"] = "1002"
                self.assertEqual(m.main("co", "start", *argv)[0], 0)
                st = m.st()
                self.assertEqual((st["phase"], st["conditions"]["bios"], m.launched), ("search", "1002", [1]))
                self.assertEqual({st["cores"][k].get("end_passed") for k in (0, 1, 2, 4, 5)}, {kept})
                self.assertNotIn("jump_passed", st)
                m.service()                                                    # the new settings are the search's own now
                self.assertEqual((m.st()["phase"], m.st()["result"]), ("done", [-20] * 6))

    def test_another_cpu_with_the_same_cores(self):
        """The firmware ranks the cores in another order: the search starts from the beginning, or the user says that it is the
        same CPU."""
        m = Machine()
        m.search()
        m.record()
        fakes.fake_ranking(m.sysfs, OTHER)
        m.service()
        self.assertIn("looks like another CPU", m.st()["note"])
        self.assertEqual(m.engine.runs, [])
        self.assertIn("co start --fresh", m.log())
        code, err = m.main("co", "start")
        self.assertEqual(code, 1)
        self.assertIn("--same-cpu", err)
        self.assertEqual((m.launched, m.st()["conditions"]["ranking"]), ([], RANKS))
        self.assertEqual(m.main("co", "start", "--same-cpu")[0], 0)
        self.assertEqual(m.st()["conditions"]["ranking"], OTHER)
        m.service()
        self.assertEqual(m.st()["phase"], "done")

    def test_another_cpu_with_other_cores_fused_off(self):
        m = Machine()
        m.search()
        m.t.smn[fakes.CORE_FUSE[23]] = 0b00110000               # slots 4 and 5 instead of 2 and 3
        m.service()
        self.assertIn("SMU slots [0, 1, 2, 3, 6, 7]", m.st()["note"])
        self.assertEqual((m.engine.runs, m.t.values), ([], {}))
        code, err = m.main("co", "start", "--same-cpu")         # no option overrules the fuses
        self.assertEqual(code, 1)
        self.assertIn("another CPU", err)

    def test_a_finished_result_of_another_cpu_is_no_base(self):
        m = Machine()
        m.search("done", result=[-20] * 6)
        m.record()
        fakes.fake_ranking(m.sysfs, OTHER)
        for argv in (("co", "start", "--final-only"), ("co", "start", "--cores", "3"), ("curve", "start")):
            with self.subTest(argv=argv):
                code, err = m.main(*argv)
                self.assertEqual(code, 1)
                self.assertIn("another CPU", err)
        self.assertEqual(m.launched, [])


if __name__ == "__main__":
    unittest.main()
