# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""BIOS series (VSOC, DRAM): the advice for every state, the caps, the service against a fake machine."""

import copy
import os
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import bios_series as bs
from gratwanderung_tune import co
from gratwanderung_tune import engine as eng
from gratwanderung_tune.bios_series import DRAM, SOC, next_step
from gratwanderung_tune.context import Stopped
from gratwanderung_tune.smu import GRANITE_RIDGE
from gratwanderung_tune.state import TuneError


def state(start, steps=(), minutes=30, **kw):
    st = {"start_mv": start, "minutes": minutes, "phase": "active", "testing": None, "pending": None,
          "steps": [{"mv": mv, "ok": ok, "why": None, "t": 0} for mv, ok in steps], "rail": "vdd+vddq"}
    st.update(kw)
    return st


class Advice(unittest.TestCase):
    def advise(self, st, cfg):
        before = copy.deepcopy(st)
        a = next_step(st, cfg)
        self.assertEqual(st, before, "next_step must not change the state")
        return a

    def test_no_step(self):
        for cfg in (SOC, DRAM):
            a = self.advise(state(1200), cfg)
            self.assertEqual((a.next_mv, a.done), (1200, False))

    def test_pass_only(self):
        a = self.advise(state(1350, [(1350, True)]), DRAM)
        self.assertEqual((a.next_mv, a.done), (1330, False))
        a = self.advise(state(1200, [(1200, True), (1180, True)]), SOC)
        self.assertEqual(a.next_mv, 1160)

    def test_pass_at_dram_floor(self):
        a = self.advise(state(1250, [(1100, True)]), DRAM)
        self.assertTrue(a.done)
        self.assertIsNone(a.next_mv)
        self.assertEqual(a.daily_mv, 1130)
        a = self.advise(state(1250, [(1110, True)]), DRAM)
        self.assertEqual(a.next_mv, 1100)                       # not below 1.10 V

    def test_fail_only(self):
        a = self.advise(state(1350, [(1290, False)]), DRAM)
        self.assertEqual((a.next_mv, a.done), (1330, False))    # 40 mV up
        a = self.advise(state(1350, [(1330, False)]), DRAM)
        self.assertEqual(a.next_mv, 1350)                       # capped at the start value
        a = self.advise(state(1200, [(1140, False)]), SOC)
        self.assertEqual(a.next_mv, 1170)                       # 30 mV up

    def test_start_value_fails(self):
        for cfg in (SOC, DRAM):
            a = self.advise(state(1200, [(1200, False)]), cfg)
            self.assertTrue(a.done)
            self.assertIsNone(a.next_mv)
            self.assertIn("already FAILS", a.text)

    def test_both_bisects(self):
        a = self.advise(state(1200, [(1200, True), (1180, True), (1140, False)]), SOC)
        self.assertEqual((a.next_mv, a.done), (1160, False))
        a = self.advise(state(1200, [(1165, True), (1150, False)]), SOC)
        self.assertTrue(1150 < a.next_mv < 1165)                # not the passed value again: it would repeat a test
        self.assertEqual(a.next_mv % 5, 0)

    def test_done(self):
        a = self.advise(state(1350, [(1350, True), (1300, True), (1290, False)]), DRAM)
        self.assertTrue(a.done)
        self.assertEqual(a.daily_mv, 1330)
        self.assertIn("ram --duration 2h", a.text)

    def test_inconsistent(self):
        a = self.advise(state(1350, [(1300, True), (1320, False)]), DRAM)
        self.assertTrue(a.done)
        self.assertIn("not repeatable", a.text)

    def test_vsoc_caps(self):
        # daily advice: never above the start value ...
        a = self.advise(state(1200, [(1190, True), (1180, False)]), SOC)
        self.assertEqual(a.daily_mv, 1200)
        # ... and never above 1.30 V
        a = self.advise(state(1300, [(1290, True), (1280, False)]), SOC)
        self.assertEqual(a.daily_mv, 1300)
        # after a failure: never above the start value
        a = self.advise(state(1200, [(1190, False)]), SOC)
        self.assertLessEqual(a.next_mv, 1200)
        # nothing at all above 1.30 V, for any state: `start` refuses a start value above it, and the advice does not rely on that
        for start in range(1100, 1351, 10):
            for lo in range(1000, min(start, 1300) + 1, 10):
                for hi in range(980, min(start, 1300) + 1, 10):
                    for steps in ([(lo, True)], [(hi, False)], [(lo, True), (hi, False)]):
                        a = next_step(state(start, steps), SOC)
                        for v in (a.next_mv, a.daily_mv):
                            if v is not None:
                                self.assertLessEqual(v, min(start, 1300), (start, steps, a))

    def test_dram_never_above_start(self):
        for start in range(1150, 1451, 25):
            for lo in range(1100, start + 1, 15):
                for hi in range(1080, start + 1, 15):
                    for steps in ([(lo, True)], [(hi, False)], [(lo, True), (hi, False)]):
                        a = next_step(state(start, steps), DRAM)
                        for v in (a.next_mv, a.daily_mv):
                            if v is not None:
                                self.assertLessEqual(v, start, (start, steps, a))

    def test_series_converges(self):
        """Following the advice from a stable start reaches a pass/fail pair within done_gap."""
        for limit in range(1100, 1300, 5):
            st = state(1300)
            for _ in range(30):
                a = next_step(st, DRAM)
                if a.done:
                    break
                st["steps"].append({"mv": a.next_mv, "ok": a.next_mv >= limit, "why": None, "t": 0})
            self.assertTrue(a.done, limit)
            if limit > 1100:
                self.assertLessEqual(abs(a.daily_mv - min(limit + 30, 1300)), 10, limit)   # capped at the start
                self.assertGreaterEqual(a.daily_mv, limit)

    def test_not_testable(self):
        st = state(1250, [(1250, True), (1200, False)])
        self.assertIn("already tested", bs.not_testable(st, DRAM, 1250))
        self.assertIn("below a value that already failed", bs.not_testable(st, DRAM, 1190))
        self.assertIn("above", bs.not_testable(st, DRAM, 1260))
        self.assertIsNone(bs.not_testable(st, DRAM, 1225))


class Service(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.engine = fakes.FakeEngine(fakes.FakeTransport(), [0] * 6)
        self.launched = 0

    def launch(self):
        self.launched += 1

    def dram_series(self, limit):
        """A fake engine where the RAM test passes at or above `limit` mV of the value under test."""
        series = bs.BiosSeries(DRAM, self.ctx, self.engine)

        def outcome():
            mv = self.ctx.store.load("dram")["testing"]["mv"]
            if mv >= limit:
                return eng.Result(eng.Outcome.PASS, status={"schema": 1, "sensors_max": {"dimm": [41.0, 39.5]}})
            return eng.Result(eng.Outcome.FAIL, "gratwanderung: memory: RAM ERROR #1 ...",
                              status={"schema": 1, "errors": {"total": 3}, "sensors_max": {"dimm": [44.0, 42.0]},
                                      "ram": {"transient": 2, "persistent": 1, "by_test": {"march-up": 3}}})
        self.engine.outcomes = [outcome] * 50
        return series

    def test_dram_series_end_to_end(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        self.assertEqual(self.launched, 1)
        series = self.dram_series(1255)
        for _ in range(20):
            series.service()
            st = self.ctx.store.load("dram")
            if st["phase"] == "done":
                break
            bs.enter_volts(self.ctx, DRAM, None, self.launch)      # set the advised value in the BIOS, reboot
        self.assertEqual(st["phase"], "done")
        passed = min(s["mv"] for s in st["steps"] if s["ok"])
        failed = max(s["mv"] for s in st["steps"] if not s["ok"])
        self.assertLessEqual(passed - failed, DRAM.done_gap)
        self.assertGreaterEqual(passed, 1255)
        self.assertEqual(st["result"], min(passed + 30, 1350))
        self.assertIn("remove", self.ctx.systemd.calls)
        f = next(s for s in st["steps"] if not s["ok"])
        self.assertIn("persistent 1", f["why"])
        self.assertEqual(f["dimm_max"], 44.0)
        self.assertTrue(all(r["tag"].startswith("dram-") for r in self.engine.runs))

    def test_minutes_below_1_are_refused(self):
        with self.assertRaisesRegex(TuneError, "--minutes"):
            bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35, minutes=0), self.launch)
        self.assertIsNone(self.ctx.store.load("dram"))

    def test_an_unfinished_series_keeps_its_settings(self):
        """What passed so far passed with those: other ones are refused, not ignored. The same ones, or none, go on."""
        for cfg, first, same, other in (
                (DRAM, {"volts": 1.35, "rail": None}, {"minutes": 30.0, "rail": "vdd+vddq"},
                 (({"minutes": 60.0}, "--minutes"), ({"rail": "vdd"}, "--rail"))),
                (SOC, {"volts": 1.2}, {"minutes": 30.0},
                 (({"minutes": 60.0}, "--minutes"), ({"with_co": True}, "--with-co"), ({"no_gpu": True}, "--no-gpu")))):
            bs.start(self.ctx, cfg, fakes.bios_args(minutes=None, **first), self.launch, gpu_usable=lambda: True)
            self.ctx.store.set_stop(True)
            before, launched = self.ctx.store.load(cfg.kind), self.launched
            for kw, option in other:
                with self.assertRaisesRegex(TuneError, f"keeps the settings it started with: leave out {option} to resume it"):
                    bs.start(self.ctx, cfg, fakes.bios_args(**{"minutes": None, "rail": None, **kw}), self.launch)
            self.assertEqual((self.ctx.store.load(cfg.kind), self.launched), (before, launched))
            for kw in ({"minutes": None, "rail": None}, {"rail": None, **same}):
                bs.start(self.ctx, cfg, fakes.bios_args(**kw), self.launch)
            self.assertEqual(self.launched, launched + 2)
            self.ctx.store.set_stop(True)

    def test_fresh_archives_the_old_series(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        with open(self.ctx.paths.state("dram"), "rb") as f:
            old = f.read()
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30, fresh=True), self.launch)
        names = os.listdir(self.ctx.paths.archive)
        self.assertEqual(len(names), 1)
        with open(os.path.join(self.ctx.paths.archive, names[0]), "rb") as f:
            self.assertEqual(f.read(), old)
        self.assertEqual(self.ctx.store.load("dram")["start_mv"], 1300)

    def test_dram_crash_counts_as_failure(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        with fakes.changed_state(self.ctx, "dram") as st:
            st["steps"].append({"mv": 1350, "ok": True, "why": None, "t": 0})
            st["testing"] = {"mv": 1330, "boot": "earlier", "t": 0}
            st["pending"] = 1330
        bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        st = self.ctx.store.load("dram")
        self.assertEqual([(s["mv"], s["ok"]) for s in st["steps"]], [(1350, True), (1330, False)])
        self.assertIn("machine crashed", st["steps"][-1]["why"])
        self.assertIsNone(st["pending"])                        # 1330 is not tested again
        self.assertEqual(self.engine.runs, [])

    def test_fail_entered_by_hand(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30), self.launch)
        a = bs.enter_fail(self.ctx, DRAM, 1.22)
        self.assertEqual(a.next_mv, 1260)
        st = self.ctx.store.load("dram")
        self.assertEqual(st["steps"][-1]["mv"], 1220)

    def test_fail_entry_is_checked(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30), self.launch)
        with fakes.changed_state(self.ctx, "dram") as st:
            st["steps"].append({"mv": 1260, "ok": True, "why": None, "t": 0})
        calls = len(self.ctx.systemd.calls)
        for v in (1.35, 1.26, 1.28):            # above the start value; at or above a value that passed
            with self.assertRaises(TuneError):
                bs.enter_fail(self.ctx, DRAM, v)
        self.assertEqual(len(self.ctx.systemd.calls), calls)     # nothing stopped for a refused entry
        bs.enter_fail(self.ctx, DRAM, 1.24)
        self.assertEqual(self.ctx.systemd.calls[calls], "stop")  # the service is stopped before the write

    def test_a_fail_entry_leaves_another_series_alone(self):
        """`dram fail` while a CO search runs: refused, with nothing stopped and nothing written. The service is that search's.
        With the search paused the entry is taken, and the service is still not this series' to stop or to remove."""
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30), self.launch)
        self.ctx.store.save("co", co.new_state(fakes.co_params(fakes.co_plan()), fakes.CORES_9600X, fakes.SLOTS_9600X,
                                               GRANITE_RIDGE.name, "now"))
        self.ctx.store.set_active("co")
        calls = list(self.ctx.systemd.calls)
        with self.assertRaisesRegex(TuneError, "a co series is running; stop it first .* Nothing was changed"):
            bs.enter_fail(self.ctx, DRAM, 1.22)
        self.assertEqual((self.ctx.systemd.calls, self.ctx.store.load("dram")["steps"]), (calls, []))
        self.ctx.store.set_stop(True)
        with fakes.changed_state(self.ctx, "dram") as st:
            st["steps"].append({"mv": 1300, "ok": True, "why": None, "t": 0})
        self.assertTrue(bs.enter_fail(self.ctx, DRAM, 1.29).done)          # 10 mV below a pass: the series is finished
        self.assertEqual((self.ctx.systemd.calls, self.ctx.store.active()), (calls, "co"))
        st = self.ctx.store.load("dram")
        self.assertEqual((st["steps"][-1]["mv"], st["phase"]), (1290, "done"))

    def test_an_error_of_the_tool_is_no_crash_of_the_machine(self):
        """The test ends with an error that is the tool's own (here the disk is full when the engine starts). The record of
        the running test must not stay: after a reboot it would count as a crash, and the voltage as failed."""
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        self.engine.outcomes = [OSError(28, "No space left on device")]
        with self.assertRaises(OSError):
            bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        st = self.ctx.store.load("dram")
        self.assertEqual((st["testing"], st["steps"], st["pending"]), (None, [], 1350))
        self.ctx.system.new_boot()
        self.engine.outcomes = [eng.Result(eng.Outcome.PASS)]
        bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        self.assertEqual([(s["mv"], s["ok"]) for s in self.ctx.store.load("dram")["steps"]], [(1350, True)])

    def test_refused_start_leaves_the_service_alone(self):
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.20, no_gpu=True), self.launch, sensor=lambda: None)
        calls = list(self.ctx.systemd.calls)
        for kw in ({"fresh": True}, {"fresh": True, "volts": 1.35}):
            with self.assertRaises(TuneError):
                bs.start(self.ctx, SOC, fakes.bios_args(**kw), self.launch, sensor=lambda: None)
        self.assertEqual(self.ctx.systemd.calls, calls)

    def test_start_keeps_a_result_saved_meanwhile(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        ctx = self.ctx

        class Systemd(fakes.FakeSystemd):
            def stop(self):                     # the running test saves its result as it stops
                with fakes.changed_state(ctx, "dram") as st:
                    st["steps"].append({"mv": 1350, "ok": True, "why": None, "t": 0})
        ctx.systemd = Systemd()
        bs.start(ctx, DRAM, fakes.bios_args(volts=1.33), self.launch)
        st = ctx.store.load("dram")
        self.assertEqual([s["mv"] for s in st["steps"]], [1350])
        self.assertEqual(st["pending"], 1330)

    def test_volts_needs_advice_or_value(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30), self.launch)
        mv = bs.enter_volts(self.ctx, DRAM, None, self.launch)
        self.assertEqual(mv, 1300)                              # nothing tested yet: the start value
        self.assertEqual(bs.enter_volts(self.ctx, DRAM, 1.28, self.launch), 1280)
        with self.assertRaises(TuneError):
            bs.enter_volts(self.ctx, DRAM, 2.5, self.launch)

    def test_start_needs_volts(self):
        with self.assertRaises(TuneError):
            bs.start(self.ctx, DRAM, fakes.bios_args(), self.launch)

    def test_soc_start_above_130_refused(self):
        with self.assertRaises(TuneError):
            bs.start(self.ctx, SOC, fakes.bios_args(volts=1.35), self.launch, sensor=lambda: None)

    def test_soc_with_sensor(self):
        readings = [1190]
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.20), self.launch, sensor=lambda: readings[0], gpu_usable=lambda: True)
        st = self.ctx.store.load("soc")
        self.assertEqual((st["sensor"], st["offset"], st["gpu"]), (True, 10, True))
        series = bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: readings[0])
        self.engine.outcomes = [eng.Result(eng.Outcome.PASS, status={"schema": 1, "sensors_min": low})
                                for low in ({"vsoc_mv": 1185}, {"vsoc_mv": 1170}, {})]
        series.service()
        st = self.ctx.store.load("soc")
        self.assertEqual([(s["mv"], s["ok"], s["sensor_mv"]) for s in st["steps"]], [(1200, True, 1190)])
        self.assertEqual(st["steps"][0]["vsoc_min"], 1170)              # the lowest of the three parts, not the last one's
        self.assertRegex("\n".join(bs.status_lines(st, SOC, self.ctx.system.boot)), r"1\.200 V  pass .*sensor min 1\.170 V")
        tags = [r["tag"] for r in self.engine.runs]
        self.assertEqual(tags, ["soc-mixed-1200", "soc-max-1200", "soc-jumps-1200"])
        self.assertEqual([r["gpu"].mode for r in self.engine.runs], ["mixed", "steady", "burst"])
        self.assertEqual(self.engine.runs[1]["phases"], ("full",))
        self.assertEqual(self.engine.runs[1]["mix"], "mem")
        # the same reading after the next boot: already tested, nothing runs
        series.service()
        self.assertEqual(len(self.engine.runs), 3)
        # the next BIOS value: 1.180 V reads 1171 (rounds to the 5 mV step 1180 with the offset)
        readings[0] = 1171
        self.engine.outcomes = [eng.Result(eng.Outcome.FAIL, "gratwanderung-gpu: GPU MEMORY ERROR xor 0x200")]
        series.service()
        st = self.ctx.store.load("soc")
        self.assertEqual([(s["mv"], s["ok"], s.get("vsoc_min")) for s in st["steps"]], [(1200, True, 1170), (1180, False, None)])
        self.assertIn("mixed load with process storms + iGPU", st["steps"][-1]["why"])

    def test_a_reading_some_mv_above_the_start_is_the_starting_value(self):
        """The sensor reads 3 mV more than at the start, at the same BIOS value: with the offset that rounds to the next step,
        5 mV above the series' limit. It is still the starting value, and it is tested. A whole step more is another value."""
        readings = [1190]
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.20), self.launch, sensor=lambda: readings[0], gpu_usable=lambda: True)
        series = bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: readings[0])
        readings[0] = 1198                                              # 1.210 V with the offset: someone raised it
        series.service()
        self.assertEqual((self.ctx.store.load("soc")["steps"], self.engine.runs), ([], []))
        self.assertIn("above the series' limit 1.200 V", "\n".join(self.ctx.log("soc").tail(3)))
        readings[0] = 1193
        self.engine.outcomes = [eng.Result(eng.Outcome.PASS)] * 3
        series.service()
        st = self.ctx.store.load("soc")
        self.assertEqual([(s["mv"], s["ok"], s["sensor_mv"]) for s in st["steps"]], [(1200, True, 1193)])

    def test_a_sensor_that_fails_some_reads(self):
        """While the GPU resets its driver answers a read with an error. The reading is the median of the reads that came, and
        no reading at all is "no sensor", not a traceback."""
        some = [OSError(16, "Device or resource busy"), "x\n"] + ["1190\n"] * (bs.VSOC_SAMPLES - 2)
        for reads, want in ((some, 1190), ([OSError(16, "Device or resource busy")] * bs.VSOC_SAMPLES, None)):
            with mock.patch.object(bs, "hwmon_input", return_value="in1_input"), \
                 mock.patch.object(bs, "read_value", side_effect=reads):
                self.assertEqual(bs.read_vsoc(sleep=lambda s: None), want)

    def test_volts_outside_the_range_name_the_range(self):
        for cfg, volts, text in ((SOC, 12.0, "the VSOC must be between 0.9 and 1.4 V"),
                                 (DRAM, 0.135, "the DRAM voltage must be between 1 and 1.7 V")):
            with self.assertRaisesRegex(TuneError, text):
                bs.start(self.ctx, cfg, fakes.bios_args(volts=volts, no_gpu=True), self.launch, sensor=lambda: None)

    def test_soc_without_sensor_is_manual(self):
        st = bs.start(self.ctx, SOC, fakes.bios_args(volts=1.20, no_gpu=True), self.launch, sensor=lambda: None)
        self.assertFalse(st["sensor"])
        self.assertEqual(st["pending"], 1200)
        series = bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: None)
        series.service()
        st = self.ctx.store.load("soc")
        self.assertEqual(st["steps"][0]["mv"], 1200)
        self.assertIsNone(self.engine.runs[0]["gpu"])

    def test_a_test_that_says_nothing_about_its_value(self):
        """Interrupted by `stop`, the machine asleep meanwhile, or another CO than at its start: no pass, no failure, no crash.
        The value stays and is tested at the next start."""
        co = mock.Mock(**{"current.side_effect": lambda: list(values)})

        def stopped():
            raise Stopped("stop requested")

        def slept():
            self.ctx.system.suspended += 600

        def co_changed():
            values[0] = 0
        for what, line in ((stopped, "interrupted (stop requested)"), (slept, "IGNORED: the machine was suspended for 600 s"),
                           (co_changed, "IGNORED: the CO values changed during the test")):
            with self.subTest(line=line):
                values = [-5] * 6
                bs.start(self.ctx, SOC, fakes.bios_args(volts=1.2, no_gpu=True, fresh=True), self.launch, sensor=lambda: None)
                self.engine.outcomes = [what]
                series = bs.BiosSeries(SOC, self.ctx, self.engine, co=co)
                series.service()
                st = self.ctx.store.load("soc")
                self.assertEqual((st["steps"], st["testing"], st["pending"]), ([], None, 1200))
                self.assertIn(line, self.ctx.log("soc").tail(1)[0])
                self.ctx.system.new_boot()
                series.service()
                self.assertEqual([(s["mv"], s["ok"]) for s in self.ctx.store.load("soc")["steps"]], [(1200, True)])

    def test_nothing_runs_without_a_value_to_test(self):
        """The STOP file, or the sensor that gave the value is gone (the iGPU switched off in the BIOS)."""
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.2), self.launch, sensor=lambda: 1190, gpu_usable=lambda: True)
        self.ctx.store.set_stop(True)
        bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: 1190).service()
        self.assertIn("STOP file present, not running", self.ctx.log("soc").tail(1)[0])
        self.ctx.store.set_stop(False)
        bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: None).service()
        self.assertIn("the VSOC sensor is gone", self.ctx.log("soc").tail(1)[0])
        self.assertEqual((self.engine.runs, self.ctx.store.load("soc")["steps"]), ([], []))

    def test_a_corrected_memory_error_fails_a_vsoc_step(self):
        """The memory controller is on that rail. (In a CO search such an error says nothing about the core.)"""
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.2, no_gpu=True), self.launch, sensor=lambda: None)
        bs.BiosSeries(SOC, self.ctx, self.engine).service()
        self.assertEqual([r["ecc_fails"] for r in self.engine.runs], [True] * 3)

    def test_not_tested_repeats_then_records(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        nt = eng.Result(eng.Outcome.NOT_TESTED, "killed by SIGKILL")
        self.engine.outcomes = [nt, nt, eng.Result(eng.Outcome.PASS)]
        bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        st = self.ctx.store.load("dram")
        self.assertEqual([(s["mv"], s["ok"]) for s in st["steps"]], [(1350, True)])
        self.assertEqual(len(self.engine.runs), 3)

    def test_not_tested_limit(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        nt = eng.Result(eng.Outcome.NOT_TESTED, "killed by SIGKILL")
        self.engine.outcomes = [nt] * 10
        bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        st = self.ctx.store.load("dram")
        self.assertEqual(st["steps"], [])
        self.assertEqual(len(self.engine.runs), 4)              # 1 + 3 repeats
        self.assertIn("killed 4 times", st["note"])
        self.assertEqual(st["pending"], 1350)                   # tested again at the next start

    def test_a_hot_dimm_ends_the_service_and_keeps_the_step(self):
        """The RAM test stopped itself at its temperature limit (exit 4, an EngineError): no result for the voltage, no
        repeat while the DIMMs are hot, and `status` says why the series stands still."""
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        self.engine.outcomes = [eng.EngineError("gratwanderung stopped itself (exit 4): a DIMM reached the temperature limit")]
        with self.assertRaisesRegex(TuneError, "temperature limit"):
            bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        st = self.ctx.store.load("dram")
        self.assertEqual((st["steps"], st["pending"], st["testing"]), ([], 1350, None))
        self.assertEqual(len(self.engine.runs), 1)
        self.assertIn("temperature limit", st["note"])
        self.engine.outcomes = [eng.Result(eng.Outcome.PASS)]       # with more air: the same value, and the note is gone
        bs.BiosSeries(DRAM, self.ctx, self.engine).service()
        st = self.ctx.store.load("dram")
        self.assertEqual([(s["mv"], s["ok"]) for s in st["steps"]], [(1350, True)])
        self.assertNotIn("note", st)

    def test_finished_series_needs_fresh(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30), self.launch)
        with fakes.changed_state(self.ctx, "dram") as st:
            st["phase"] = "done"
        with self.assertRaises(TuneError):
            bs.start(self.ctx, DRAM, fakes.bios_args(), self.launch)
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.30, fresh=True), self.launch)

    def test_status_lines(self):
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), self.launch)
        st = self.ctx.store.load("dram")
        text = "\n".join(bs.status_lines(st, DRAM, "boot-0"))
        self.assertIn("DRAM voltage series", text)
        self.assertIn("1.350 V  entered", text)

    def test_mem_gib(self):
        self.assertEqual(bs.mem_gib(30.0, 1.0), 19.5)
        self.assertEqual(bs.mem_gib(100.0), 22.0)
        self.assertEqual(bs.mem_gib(1.0), 1.0)


if __name__ == "__main__":
    unittest.main()
