# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The whole CO service loop against a fake machine: per-core limits, a crash is a new boot ID."""

import argparse
import errno
import json
import os
import signal
import tempfile
import time
import unittest
from unittest import mock

import fakes
from fakes import MachineReset
from gratwanderung_tune import cli, co, context, loads, plan, runtime, search, watch
from gratwanderung_tune import engine as eng
from gratwanderung_tune.context import Stopped
from gratwanderung_tune.smu import GRANITE_RIDGE, RAPHAEL, Smu, SmuError

FIRST = -25            # the first test of a core with a flat prior over -50..0 (bisection)
FIELD = [-25, -29, -18, -25, -35, -38]
HOT_CYCLES, END_HOT_CYCLES = 4, 8       # the storms on a hot CPU in the built-in plans


def finished(limit, lo=-50, hi=0):
    """A kernel state that found `limit` (with its long test)."""
    s = search.new(lo, hi)
    while not search.done(s):
        v, level = search.candidate(s)
        search.record(s, v, level, v >= limit)
    return s


def located(limit):
    """A kernel state whose short tests found `limit`: its long test is due."""
    s = search.new(-50, 0)
    search.record(s, limit, search.PROBE, True)
    search.record(s, limit - 1, search.PROBE, False)
    return s


def all_located(st, limits):
    """Every core of st located at its limit: the long tests begin with core 0."""
    for c, v in zip(st["cores"], limits, strict=True):
        c["search"] = located(v)


def found(limits, **more):
    """The cores of a state whose searches ended at `limits`; more: other keys of every core."""
    return [{"search": finished(v), "history": [], **more} for v in limits]


def end_passed(limits):
    """The same, and every core has passed its end test at its limit."""
    return [{**c, "end_passed": v} for c, v in zip(found(limits), limits, strict=True)]


def fail(cpu, text="gratwanderung: child_crash: signal 11"):
    return eng.Result(eng.Outcome.FAIL, text, cpu, from_status=True)


PASS = eng.Result(eng.Outcome.PASS)


HEAD = "core  cpus  pass  fail  search  tests in their order (X: failed), the highest clock of the last"

class Harness:
    def __init__(self, limits, **engine_kw):
        """engine_kw: for fakes.FakeEngine (mce, idle: failures as machine checks, idle cores judged too)."""
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.engine = fakes.FakeEngine(self.t, limits, **engine_kw)
        self.sysfs = fakes.fake_sysfs_cpus(tempfile.mkdtemp())
        self.boots = 0
        self.crashes = 0

    def smu(self):
        return Smu(self.t, GRANITE_RIDGE, self.ctx.lock)

    def new_search(self, known=None, changes=None, **params):
        """changes: to the plan (fakes.co_plan)."""
        st = co.new_state(fakes.co_params(fakes.co_plan(**changes or {}), **params), fakes.CORES_9600X, fakes.SLOTS_9600X,
                          GRANITE_RIDGE.name, "now", known)
        self.ctx.store.save("co", st)
        self.ctx.store.set_active("co")
        return st

    def series(self):
        return co.CoSeries(self.ctx, self.smu(), self.engine, self.sysfs)

    def run(self, max_boots=400):
        """Runs the service, reboots after every machine crash, until the service returns."""
        for _ in range(max_boots):
            self.boots += 1
            try:
                self.series().service()
            except MachineReset:
                self.crashes += 1
                self.t.reset()
                self.ctx.system.new_boot()
                continue
            return self.ctx.store.load("co")
        raise AssertionError("the search did not end")

    def reboot(self):
        """What a crash leaves: another boot, the CO at 0, and the service counts it. Returns the state after that."""
        self.t.crash_on_write = None
        self.t.reset()
        self.ctx.system.new_boot()
        st = self.ctx.store.load("co")
        self.series().account_crash(st)
        return st

    def apply_passed(self, st):
        """The CO that the step before the next one left (CoSeries.restore)."""
        self.t.values = dict(zip(fakes.SLOTS_9600X, co.held_values(st), strict=True))

    def values(self):
        return [self.t.values.get(s, 0) for s in fakes.SLOTS_9600X]

    def log(self, n=4000):
        """The last n lines of the search's log."""
        return "\n".join(self.ctx.log("co").tail(n))


class ServiceLoop(unittest.TestCase):
    def test_converges_without_crashes(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["result"], FIELD)
        self.assertEqual(h.crashes, 0)
        self.assertEqual(h.values(), [0] * 6)                # CO back to 0: the result goes into the BIOS
        self.assertIn("CO back to 0 on every core", h.log(3))
        self.assertIn("remove", h.ctx.systemd.calls)         # the unit goes away at the end
        self.assertEqual(h.t.unlocked_calls, 0)              # every SMU call held the lock
        self.assertEqual(h.engine.runs[-1]["tag"], "final")
        self.assertIsNone(h.engine.runs[-1]["cpus"])

    def test_result_shows_limits_offset_and_bios_values(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        st = h.run()
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn(f"Limits found {co.fmt(FIELD)}, offset +0.", text)
        self.assertIn(f"RESULT (enter in the BIOS, Curve Optimizer per core 0..5): {co.fmt(FIELD)}", text)
        self.assertIn("For daily use, 3 steps of margin are advised", text)
        done = next(line for line in h.ctx.log("co").tail(10) if "DONE." in line)
        self.assertIn("offset +0", done)
        self.assertIn("back at the BIOS values", done)
        h = Harness(FIELD, crash_depth=100)
        h.new_search(margin=2)
        st = h.run()
        self.assertEqual(st["result"], [v + 2 for v in FIELD])
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn(f"Limits found {co.fmt(FIELD)}, offset +2.", text)
        self.assertNotIn("advised", text)

    def test_step_parts(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.run()
        first = h.engine.runs[0]                                          # a short test: nothing but storms
        self.assertEqual((first["tag"], first["phases"], first["cpus"]), ("core0-storm", ("stormstart",), [0, 6]))
        self.assertAlmostEqual(first["seconds"], 3 * 60)
        long = next(r for r in h.engine.runs if r["tag"] == "core0-storm" and round(r["seconds"]) == 15 * 60)
        self.assertEqual((long["phases"], long["cpus"], long["mix"]), (("stormstart",), [0, 6], "heavy"))    # the same, longer
        self.assertEqual(long["values"], [-25, -24, -13, -20, -30, -33])     # the others passed short tests only
        self.assertEqual((first["mix"], h.engine.runs[-1]["mix"]), ("heavy", None))     # the final check: every load
        self.assertEqual([r["tag"] for r in h.engine.runs if r["cpus"] is None], ["final"])     # the last test of all

    def test_crashes_resume_and_converge(self):
        h = Harness(FIELD, crash_depth=3)
        h.new_search()
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["result"], FIELD)
        self.assertGreater(h.crashes, 0)
        self.assertEqual(st["crashes"], h.crashes)
        why = [hh["why"] for c in st["cores"] for hh in c["history"] if not hh["ok"]]
        self.assertTrue(any("machine crashed (reboot)" in w for w in why))

    def test_a_search_with_many_crashes_comes_to_its_end(self):
        """Every failure is a crash: each one raises a value, so their number needs no limit."""
        h = Harness([-1] * 6, crash_depth=0)
        h.new_search()
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [-1] * 6))
        self.assertGreater(st["crashes"], 15)

    def test_a_machine_that_crashes_at_every_write(self):
        """No value was in effect, so no core is charged at 0 or above and the test is repeated: 4 times in a row, then the search
        halts. Its start command resumes it."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"] = found([0, *FIELD[1:]])
        st["phase"] = "final"
        for n in range(1, 5):
            st["testing"] = {"kind": "end", "core": 0, "value": 0, "values": [0] * 6, "before": [0] * 6, "written": False,
                             "boot": "an-earlier-boot", "t": 0}
            h.ctx.store.save("co", st)
            self.assertEqual(h.series().account_crash(st), n < 4)
        self.assertEqual((st["phase"], st["crashes"], st["cores"][0]["history"]), ("final", 4, []))
        self.assertIn("crashed 4 times in a row while values were being written", st["note"])
        self.assertIn("remove", h.ctx.systemd.calls)
        self.assertIn("halted: the machine crashed 4 times", h.ctx.log("co").tail(1)[0])
        st["ignored"] = 3
        st["testing"] = fakes.crashed_in(st, "end", core=1, value=FIELD[1], values=FIELD)
        self.assertTrue(h.series().account_crash(st))                           # this one counts: the row ends
        self.assertEqual((st["ignored"], st["cores"][1]["backoff"]), (0, 1))

    def test_blame_of_another_core(self):
        """A machine check of core 1's own bank while core 3 is tested is charged to core 1."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        state = {}

        def named_core1():
            vals = h.values()
            if vals[1] < 0 and "done" not in state:
                state["done"] = vals
                return eng.kernel_result(fakes.mce_lines(7, "Load Store Unit"), None, None)   # cpu 7: the SMT sibling of core 1
            return None
        h.engine.by_tag["core3-storm"] = [named_core1] * 5
        st = h.run()
        self.assertEqual(st["phase"], "done")
        blames = [hh for hh in st["cores"][1]["history"] if hh.get("kind") == "blame"]
        self.assertEqual(len(blames), 1)
        self.assertEqual(blames[0]["value"], state["done"][1])
        # core 1 now has a failure at that value, so its limit is one above it; the others are unchanged
        self.assertEqual(st["result"][1], state["done"][1] + 1)
        self.assertEqual([v for k, v in enumerate(st["result"]) if k != 1], [v for k, v in enumerate(FIELD) if k != 1])
        self.assertFalse(any(not hh["ok"] and hh.get("kind") == "step" and "cpu 7" in (hh["why"] or "")
                             for hh in st["cores"][3]["history"]))

    def test_blame_of_a_core_that_moved_up_in_its_end_test(self):
        """Core 1 fails its end test twice (backoff 2), then core 3's end test names it: one above that, not three."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["final-core1-storm"] = [fail(1), fail(1)]
        h.engine.by_tag["final-core3-storm"] = [eng.kernel_result(fakes.mce_lines(7, "Load Store Unit"), None, None)]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        blames = [hh["value"] for hh in st["cores"][1]["history"] if hh.get("kind") == "blame"]
        self.assertEqual(blames, [FIELD[1] + 2])
        self.assertEqual(st["result"], [v + 3 if k == 1 else v for k, v in enumerate(FIELD)])

    def test_blame_step_repeats_core_under_test(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        all_located(st, FIELD)
        st["cores"][2]["search"] = finished(-18)
        h.ctx.store.save("co", st)
        h.engine.outcomes = [eng.kernel_result(fakes.mce_lines(8, "Load Store Unit"), None, None)]        # cpu 8: core 2
        s = h.series()
        s.search_step(st)
        c2 = st["cores"][2]
        self.assertEqual((co.value(c2), co.fail_of(c2), co.done(c2)), (-14, -15, False))     # it was 3 steps up there
        self.assertFalse(co.done(st["cores"][0]))             # nothing recorded for core 0
        self.assertEqual(st["cores"][0]["history"], [])
        self.assertIn("Load Store Unit of cpu 8", c2["history"][-1]["why"])
        self.assertIn("names cpu 8 of core 2", h.log(3))
        self.assertEqual(h.values(), [*FIELD[:2], -14, *FIELD[3:]])   # back to the values that passed
        h.engine.outcomes = []
        want = co.next_test(st)
        self.assertEqual(want[0], 0)                          # core 0's step is repeated
        s.search_step(st)
        self.assertEqual(st["cores"][0]["history"][-1]["value"], want[1])
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["result"][2], -14)               # core 2 confirmed one above the value that was named
        self.assertIn({"value": -14, "ok": True, "kind": "confirm", "why": None, "load": "storm"},
                      c2["history"] + st["cores"][2]["history"])

    def test_no_blame_from_kernel_lines_or_the_engine(self):
        """A kernel line of any process, or the engine's own error, moves no other core."""
        for outcomes in ([eng.Result(eng.Outcome.FAIL, "kernel: segfault ... likely on CPU 8", 8)],      # kernel line
                         [eng.Result(eng.Outcome.FAIL, "gratwanderung: x", 8, from_status=True)]):     # storm segment
            h = Harness(FIELD, crash_depth=100)
            st = h.new_search()
            st["cores"][2]["search"] = finished(-18)
            h.engine.outcomes = list(outcomes)
            want = co.next_test(st)[1]
            h.series().search_step(st)
            self.assertEqual(co.value(st["cores"][2]), -18)
            self.assertEqual(st["cores"][0]["history"][-1]["value"], want)
            self.assertFalse(st["cores"][0]["history"][-1]["ok"])

    def test_a_machine_check_of_a_shared_bank_names_no_core(self):
        """L3: the failure stays with core 0, the one under test."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"][2]["search"] = finished(-18)
        h.engine.outcomes = [eng.kernel_result(fakes.mce_lines(8, "L3 Cache"), None, None)]
        want = co.next_test(st)[1]
        h.series().search_step(st)
        self.assertEqual(co.value(st["cores"][2]), -18)
        self.assertEqual((st["cores"][0]["history"][-1]["value"], st["cores"][0]["history"][-1]["ok"]), (want, False))

    def test_machine_checks_of_several_other_cores_do_not_count(self):
        """They say nothing about the core under test, and no one core is to blame: the test is repeated, and after more than
        MAX_NOT_TESTED such results in a row the search halts with a note."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        two = eng.kernel_result(fakes.mce_lines(2) + fakes.mce_lines(4, "Execution Unit"), None, None)
        h.engine.outcomes = [two]
        h.series().search_step(st)
        self.assertEqual([c["history"] for c in st["cores"]], [[]] * 6)
        self.assertEqual((st["ignored"], [co.value(c) for c in st["cores"]]), (1, [0] * 6))
        self.assertIn("name cores 2, 4, not core 0", h.log(3))
        h.engine.outcomes = [two] * 10
        st = h.run()
        self.assertEqual(st["phase"], "search")
        self.assertIn("4 results in a row did not count", st["note"])

    def test_a_crash_after_which_every_core_logs_a_machine_check(self):
        """After a hang every core may log a watchdog timeout in its own bank: that names no one core. In a step the
        crash is the step's; in the final check it is a freeze (every core +1), not core 0's."""
        every = "\n".join(line for cpu in range(12)
                          for line in fakes.mce_lines(cpu, "Execution Unit", corrected=False, prefix="Dec 11 kernel: "))
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"] = [*found(FIELD[:5]), {"search": search.new(-50, 0), "history": []}]
        st["testing"] = fakes.crashed_in(st, "step", core=5, value=-25, values=[0] * 5 + [-25])
        h.ctx.system.kernel_log = every
        h.series().account_crash(st)
        self.assertEqual(co.fail_of(st["cores"][5]), -25)
        self.assertEqual([co.value(c) for c in st["cores"][:5]], FIELD[:5])
        st["cores"][5]["search"] = finished(FIELD[5])
        st["cores"][0]["search"] = finished(-1)
        st["phase"], st["params"]["margin"] = "final", 3                  # core 0 at 0 in the final check
        st["testing"] = fakes.crashed_in(st, "final", values=co.final_values(st, 3))
        h.series().account_crash(st)
        self.assertFalse(co.unstable(st["cores"][0]))
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1] * 6)

    def test_a_core_whose_result_changed_gets_its_end_test_again(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"] = end_passed(FIELD)
        st["phase"] = "final"
        co.record_blame(st["cores"][2], 0)                               # named at 0 while it idled: now +1
        self.assertNotIn("end_passed", st["cores"][2])
        co.record(st["cores"][2], 1, search.CONFIRM, True)
        self.assertEqual(co.ends_due(st, 0)[0], 2)

    def test_crash_with_a_core_bank_machine_check_in_the_boot_log(self):
        """The reset left a machine check in a per-core bank of core 2: the crash is core 2's, not the step's."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"][2]["search"] = finished(-18)
        st["testing"] = fakes.crashed_in(st, "step", core=0, value=-25)
        h.ctx.store.save("co", st)
        h.ctx.system.kernel_log = "\n".join(fakes.mce_lines(2, "L2 Cache", corrected=False, prefix="Dec 11 kernel: "))
        self.assertTrue(h.series().account_crash(st))
        self.assertEqual(st["crashes"], 1)
        self.assertEqual((co.value(st["cores"][2]), co.fail_of(st["cores"][2])), (-17, -18))
        self.assertEqual(st["cores"][0]["history"], [])                  # core 0's step runs again
        self.assertIn("boot log names core 2", st["cores"][2]["history"][-1]["why"])
        # without it (or with a shared bank) the crash is the step's, as before
        for log in ("x86/amd: Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric "
                    "sync flood event", "\n".join(fakes.mce_lines(2, "L3 Cache", corrected=False))):
            st = h.new_search()
            st["cores"][2]["search"] = finished(-18)
            st["testing"] = fakes.crashed_in(st, "step", core=0, value=-25)
            h.ctx.system.kernel_log = log
            h.series().account_crash(st)
            self.assertEqual(co.value(st["cores"][2]), -18)
            self.assertEqual(co.fail_of(st["cores"][0]), -25)

    def test_final_crash_names_the_core_of_a_core_bank_machine_check(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"] = found(FIELD)
        st["phase"] = "final"
        st["testing"] = fakes.crashed_in(st, "final", values=FIELD)
        h.ctx.system.kernel_log = "\n".join(fakes.mce_lines(10, "Floating Point Unit", corrected=False))
        h.series().account_crash(st)
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0, 0, 0, 0, 1, 0])
        st = h.new_search()
        st["cores"] = found(FIELD)
        st["phase"] = "final"
        st["testing"] = fakes.crashed_in(st, "final", values=FIELD)
        h.ctx.system.kernel_log = "\n".join(fakes.mce_lines(10, "Unified Memory Controller", corrected=False))
        h.series().account_crash(st)
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1] * 6)       # names no core: a freeze

    def test_the_other_cores_during_a_test(self):
        """In every short and long test the other cores are above their last values that passed, at most at 0: 5 steps, or
        3 when that was the long test; in the end test and the final check at their results."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        self.assertEqual(h.run()["phase"], "done")
        passed, confirmed, seen, rooms = [0] * 6, set(), set(), set()
        for r in h.engine.runs:
            tag = r["tag"]
            if tag.startswith("final"):
                self.assertEqual(r["values"], FIELD, tag)
                continue
            k = int(tag[4])
            self.assertEqual([v for j, v in enumerate(r["values"]) if j != k],
                             [min(0, v + (3 if j in confirmed else 5)) for j, v in enumerate(passed) if j != k], tag)
            rooms.add(len(confirmed - {k}))
            seen.add((tag[6:], round(r["seconds"])))
            if r["values"][k] >= FIELD[k]:
                passed[k] = min(passed[k], r["values"][k])
                if round(r["seconds"]) == 900:
                    confirmed.add(k)
        self.assertEqual(rooms, {0, 1, 2, 3, 4, 5})                                        # both kinds of room were seen
        hot = {(x.name, loads.HOT_MINUTES * 60) for x in loads.HOT}                         # they begin every long test
        self.assertEqual(seen, {("storm", 180), ("storm", 900)} | hot)                     # short tests and long ones

    def test_the_result_holds_beside_the_other_results(self):
        """From the field (9600X, 2026-12-11): beside cores at 0 each core holds values 2 to 9 steps past its limit.
        Every result must hold with the other cores at theirs, and no core may lose many steps for another one's
        failure (up to 2: a failure beside a core that was set too low for a while counts, on the safe side)."""
        mask = [.25, .06, .33, .27, .18, .15]
        for depth in (100, 2):                               # failures as errors of the engine, or as resets
            h = Harness(FIELD, crash_depth=depth, mask=mask)
            h.new_search()
            st = h.run()
            self.assertEqual(st["phase"], "done")
            for v, limit in zip(st["result"], FIELD, strict=True):
                self.assertIn(v - limit, (0, 1, 2), (depth, st["result"]))

    def test_each_set_of_values_is_recorded_before_it_is_written(self):
        """A crash inside a write is charged to the step, with the values of that part."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"][0]["search"] = finished(FIELD[0])
        h.ctx.store.save("co", st)
        seen = []

        def crash(slot, v):
            saved = h.ctx.store.load("co")["testing"]
            if saved and saved["core"] == 1 and v < 0 and not seen:
                seen.append(saved)
                return True
            return False
        h.t.crash_on_write = crash
        with self.assertRaises(MachineReset):
            h.series().service()
        t = seen[0]
        self.assertEqual((t["kind"], t["core"], t["load"]), ("step", 1, "gentle"))       # its first part
        self.assertEqual(t["values"], [FIELD[0] + 3, t["value"], 0, 0, 0, 0])
        h.ctx.system.next_boot_log = "\n".join(fakes.mce_lines(0, "L2 Cache", corrected=False))
        st = h.reboot()
        # the boot log names core 0, which was 3 above its last pass in that part: core 0 failed there
        self.assertEqual((co.value(st["cores"][0]), co.fail_of(st["cores"][0])), (FIELD[0] + 4, FIELD[0] + 3))
        self.assertEqual(st["cores"][1]["history"], [])

    def test_lost_values_make_the_step_invalid(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()

        def lose_values():
            h.t.reset()
            return PASS
        h.engine.outcomes = [lose_values]
        h.series().search_step(st)
        self.assertEqual(st["cores"][0]["history"], [])
        self.assertEqual(co.next_test(st)[:2], (0, FIRST))
        self.assertIn("CO values changed during the test", h.log(3))

    def test_a_machine_check_of_an_idle_core_at_0(self):
        """A core not tested yet is at 0: a machine check of core 2's own bank beside core 0's test means core 2 fails
        at the BIOS baseline. It is unstable at stock; core 0 is tested again."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        h.engine.outcomes = [eng.kernel_result(fakes.mce_lines(8, "Load Store Unit"), None, None)]
        h.series().search_step(st)
        c2 = st["cores"][2]
        self.assertEqual((co.value(c2), co.fail_of(c2), co.done(c2), co.unstable(c2)), (1, 0, False, True))
        self.assertEqual(st["cores"][0]["history"], [])
        self.assertIn("core 2 failed at 0, at or above the BIOS baseline 0: it is UNSTABLE AT STOCK",
                      h.log(3))
        # from now on core 2 idles at +1, its positive value, not at 0 (which fails for it)
        self.assertEqual(co.target_values(st, 0, -25), [-25, 0, 1, 0, 0, 0])

    def test_end_test_runs_each_core_alone_before_the_final_check(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search(margin=2, changes={"end": {"minutes": 4}})
        st = h.run()
        self.assertEqual(st["result"], [v + 2 for v in FIELD])
        runs = h.engine.runs
        first_end = next(i for i, r in enumerate(runs) if r["tag"].startswith("final-core"))
        self.assertTrue(all(not r["tag"].startswith("final") for r in runs[:first_end]))
        end = runs[first_end:-1]
        hot = [x.name for x, _ in loads.hot_parts(END_HOT_CYCLES)]          # storms on a hot CPU come first
        n = len(hot) + 2
        self.assertEqual([r["tag"] for r in end], [f"final-core{k}-{p}" for k in range(6) for p in (*hot, "storm", "alone")])
        for k in range(6):
            *storms, storm, alone = end[n * k:n * (k + 1)]
            self.assertEqual((storm["cpus"], storm["phases"], alone["phases"]), (fakes.CORES_9600X[k], ("stormstart",), None))
            self.assertAlmostEqual(storm["seconds"] + alone["seconds"], 4 * 60)
            self.assertEqual(storm["values"], [v + 2 for v in FIELD])
            self.assertEqual({(r["seconds"], tuple(r["cpus"]), tuple(r["values"])) for r in storms},
                             {(loads.HOT_MINUTES * 60, tuple(fakes.CORES_9600X[k]), tuple(v + 2 for v in FIELD))})
        self.assertEqual(runs[-1]["tag"], "final")
        self.assertEqual([c["end_passed"] for c in st["cores"]], [v + 2 for v in FIELD])

    def test_an_end_test_failure_backs_off_that_core_only(self):
        """A failure in the end test names the core: only it moves up, and it is tested alone again. No freeze
        rule (every core +1)."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["final-core4-storm"] = [fail(None)]
        h.engine.by_tag["final-core2-alone"] = [MachineReset()]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        want = list(FIELD)
        want[4] += 1
        want[2] += 1
        self.assertEqual(st["result"], want)
        self.assertEqual((h.crashes, st["crashes"]), (1, 1))
        tags = [r["tag"] for r in h.engine.runs]
        self.assertEqual(tags.count("final-core4-storm"), 2)
        self.assertEqual(tags.count("final-core0-storm"), 1)
        why = [hh["why"] for hh in st["cores"][2]["history"] if hh.get("kind") == "end" and not hh["ok"]]
        self.assertIn("machine crashed", why[0])
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("backed off after failures in the tests at the end", text)
        result = [watch.as_row(r).text for r in dict(co.watch_sections(st, h.ctx.system.boot))["result"]]
        self.assertTrue(result[0].startswith("RESULT (enter in the BIOS"), result[0])     # `status --watch`: the result alone
        self.assertNotIn("Limits found", "\n".join(result))

    def test_between_two_tests_a_core_holds_its_backoff_too(self):
        """A core that failed a test at the end holds its last pass plus its backoff between two tests. The pass alone is the
        value that just failed, or one below it."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["final-core4-storm"] = [fail(None)]
        st = h.run()
        self.assertEqual(st["cores"][4]["backoff"], 1)
        want = [v + (k == 4) for k, v in enumerate(FIELD)]
        self.assertEqual(co.held_values(st), want)
        h.series().restore(st)
        self.assertEqual(h.values(), want)                  # not FIELD: core 4 failed its end test there

    def test_a_named_core_never_moves_down_in_its_turn(self):
        """A crash during the write of a turn one by one counts at the lower of the values before and after (in_effect), which
        can be below the core's result: the core still moves up, by 1."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        st = h.run()
        c = st["cores"][2]
        c["backoff"] = 5
        values = co.final_values(st, 0)
        values[2] = FIELD[2]                                # 5 below its result
        text = co.one_named(st, 2, values, why="machine crashed (reboot)")
        self.assertEqual((c["backoff"], co.final_value(c, 0)), (6, FIELD[2] + 6))
        self.assertIn(f"it moves up to {FIELD[2] + 6:+d}", text)
        values[2] = FIELD[2] + 8                            # 2 above it: one above the value it failed at, as before
        co.one_named(st, 2, values, why="x")
        self.assertEqual(co.final_value(c, 0), FIELD[2] + 9)

    def test_cores_that_hold_less_with_all_cores_loaded(self):
        """An error with all cores loaded that names a core moves that core alone. A freeze names none: then the cores are tested
        one by one, each at its result and the others at +1."""
        allcore = [-25, -27, -18, -24, -35, -37]
        h = Harness(FIELD, crash_depth=100, allcore_limits=allcore)
        h.new_search()
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", allcore))
        self.assertEqual([r["tag"] for r in h.engine.runs if r["cpus"] is None], ["final"])
        # the join test comes first and names the 4 cores, one after the other; the others then pass at once
        tags = [r["tag"] for r in h.engine.aside]
        self.assertEqual((tags.count("final-join"), tags.count("final-jump"), tags.count("final-together")),
                         (4 + 2, 1, loads.together_runs(75, 10)))
        self.assertEqual(sum(r["tag"] == "final-full-heavy" for r in h.engine.aside), 3)
        h = Harness(FIELD, crash_depth=0, allcore_limits=allcore)
        h.new_search()
        st = h.run()
        # Core 1 needs +2, so it fails in every turn at first (all +1), then in its own only.
        self.assertEqual((st["phase"], st["result"]), ("done", [-24, -27, -17, -24, -34, -37]))

    def at_the_end(self, **kw):
        """A search whose cores have all passed alone at FIELD: the tests of all cores together are left."""
        h = Harness(FIELD, crash_depth=100, **kw)
        st = h.new_search()
        st["cores"] = end_passed(FIELD)
        st["phase"] = "final"
        h.ctx.store.save("co", st)
        return h

    def turns(self, h):
        """The tests one by one that ran, in order: (core, the CO of every core)."""
        out = []
        for r in h.engine.aside:
            if r["tag"].startswith("final-core") and r["tag"].endswith(("-together", "-jump", "-join")):
                turn = (int(r["tag"].split("-")[1][4:]), r["values"])
                if not out or out[-1] != turn:
                    out.append(turn)
        return out

    def test_the_join_test(self):
        """After the end tests one core is busy while the others switch on and off together: 10 minutes per core, half of them
        with the FFT, then every kind of work. The core that stopped first moves up by 1, also after a freeze."""
        h = self.at_the_end()
        h.engine.by_tag["final-join"] = [None, fail(4), MachineReset()]
        named = {"n": 0}

        def logged(st, t):
            named["n"] += 1
            return 4, "; before it, after 3507 s, core 4 stopped first"
        with mock.patch.object(co.CoSeries, "logged_core", side_effect=logged):
            st = h.run()
        want = [*FIELD[:4], FIELD[4] + 2, FIELD[5]]
        self.assertEqual((st["phase"], st["result"], st["join_passed"], named["n"]), ("done", want, want, 1))
        self.assertEqual((sum(x["kind"] == "join" for x in st["cores"][4]["history"]), self.turns(h)), (2, []))
        runs = [r for r in h.engine.aside if r["tag"] == "final-join"]
        self.assertEqual([(r["mix"], r["values"][4] - FIELD[4]) for r in runs],
                         [("fft", 0), (None, 0), ("fft", 1), ("fft", 2), (None, 2)])
        self.assertEqual({(r["seconds"], r["cpus"], r["phases"], r["mem"], r["stop_on_error"]) for r in runs},
                         {(1800, None, ("join",), 1, True)})
        tags = [r["tag"] for r in h.engine.aside]
        self.assertLess(tags.index("final-join"), tags.index("final-jump"))
        self.assertIn("-35X(join)", "\n".join(co.status_lines(st, h.ctx.system.boot)))
        log = h.log(60)
        self.assertIn(f"JOIN TEST at {co.fmt(FIELD)}: one core busy, all others switch on and off together", log)
        self.assertIn("(all cores, join test)", log)
        self.assertIn("CRASH during the join test with", log)
        self.assertIn("join test: the failure was on core 4; core 4 moves up by 1", log)
        self.assertIn(f"PASS join test at {co.fmt(want)}", log)

    def test_a_freeze_in_the_join_test_that_names_no_core(self):
        h = self.at_the_end()
        h.engine.by_tag["final-join"] = [MachineReset()]
        h.engine.by_tag["final-core4-join"] = [MachineReset()]
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [*FIELD[:4], FIELD[4] + 1, FIELD[5]]))
        turns = [(r["tag"], r["seconds"], r["mix"]) for r in h.engine.aside if r["tag"].startswith("final-core")]
        self.assertEqual(turns, [(f"final-core{k}-join", 450, mix) for k in range(6) for mix in ("fft", None)
                                 if (k, mix) != (4, None)])

    def test_a_result_of_all_cores_that_does_not_count(self):
        """The CO got lost or the machine slept during a test of all cores or the final check: it runs again. Without that a
        search could end with a result that was never tested."""
        for tag in ("final-join", "final-jump", "final-together", "final"):
            for what, why in (("lost", "CO values changed"), ("slept", "suspended for 60 s")):
                with self.subTest(tag=tag, what=what):
                    h = self.at_the_end()

                    def hit(h=h, what=what):
                        if what == "lost":
                            h.t.reset()
                        else:
                            h.ctx.system.suspended += 60
                        return PASS
                    h.engine.by_tag[tag] = [hit]
                    st = h.run()
                    self.assertEqual((st["phase"], st["result"], h.log().count("IGNORED")), ("done", FIELD, 1))
                    self.assertRegex(h.log(), f"IGNORED .*{why}")

    def test_a_crash_while_the_values_of_a_test_of_all_cores_are_written(self):
        """The load never ran, so it is no freeze that the turns one by one could repeat: every core moves up by 1."""
        for kind in ("join", "jump", "together"):
            with self.subTest(kind=kind):
                h = self.at_the_end()
                st = h.ctx.store.load("co")
                st["testing"] = fakes.crashed_in(st, kind, values=FIELD, before=[0] * 6, written=False)
                h.ctx.store.save("co", st)
                st = h.reboot()
                self.assertNotIn("one_by_one", st)
                self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1] * 6)
                self.assertIn("(while they were being written)", h.log(5))

    def test_only_the_test_that_did_not_pass_is_due(self):
        h = self.at_the_end()
        st = h.ctx.store.load("co")
        st["jump_passed"] = st["together_passed"] = FIELD
        h.ctx.store.save("co", st)
        st = h.run()
        tags = [r["tag"] for r in h.engine.aside]
        self.assertEqual((st["phase"], tags.count("final-join"), tags.count("final-jump")), ("done", 2, 0))

    def test_the_jump_test(self):
        """After the end tests a small storm jumps between the cores, which are all at their results: 10 minutes per core. An
        error names its core, which moves up by 1. At higher values it is not repeated."""
        h = self.at_the_end()
        h.engine.by_tag["final-jump"] = [fail(11), None]                                       # cpu 11: core 5
        h.engine.by_tag["final"] = [fail(0)]
        st = h.run()
        want = [-24, -29, -18, -25, -35, -37]
        self.assertEqual((st["phase"], st["result"], st["jump_passed"]), ("done", want, [-25, *want[1:]]))
        runs = [r for r in h.engine.aside if r["tag"] == "final-jump"]
        self.assertEqual([(r["seconds"], r["cpus"], r["phases"], r["mix"], r["fixed_storm"], r["mem"], r["stop_on_error"],
                           r["values"]) for r in runs],
                         [(3600, None, ("jump",), None, None, 1, True, v) for v in (FIELD, [-25, *want[1:]])])
        tags = [r["tag"] for r in h.engine.aside]
        self.assertLess(tags.index("final-jump"), tags.index("final-together"))
        self.assertEqual([(x["value"], x["ok"], x["kind"]) for x in st["cores"][5]["history"]], [(-38, False, "jump")])
        self.assertIn("-38X(jump)", "\n".join(co.status_lines(st, h.ctx.system.boot)))
        self.assertIn("jump: -38X", dict(co.watch_sections(st, h.ctx.system.boot))["cores"][6].text)
        log = h.log(60)
        self.assertIn(f"JUMP TEST at {co.fmt(FIELD)}: a small storm jumps to another core at random after 0.2 to 3 s (60 min)",
                      log)
        self.assertIn("(all cores, jump test)", log)
        self.assertIn("jump test: the failure was on core 5; core 5 moves up by 1", log)
        self.assertIn(f"PASS jump test at {co.fmt([-25, *want[1:]])}", log)

    def test_a_freeze_in_the_jump_test(self):
        """It names no core: the cores are tested one by one with the storm that jumps, and then all of them again. An error that
        the engine logged before the reset names the core, without any turn."""
        h = self.at_the_end()
        h.engine.by_tag["final-jump"] = [MachineReset()]
        h.engine.by_tag["final-core5-jump"] = [MachineReset()]
        st = h.run()
        self.assertEqual((st["phase"], st["result"], st["crashes"]), ("done", [-25, -29, -18, -25, -35, -37], 2))
        turns = [r for r in h.engine.aside if r["tag"].startswith("final-core")]
        self.assertEqual([(r["tag"], r["seconds"], r["phases"]) for r in turns],
                         [(f"final-core{k}-jump", 900, ("jump",)) for k in range(6)])
        self.assertEqual(turns[5]["values"], [-24, -28, -17, -24, -34, -38])
        log = h.log(80)
        self.assertIn("CRASH during the jump test with", log)
        self.assertIn("one core after the other is at its result for 15 min with a storm that jumps between the cores, the "
                      "others at +1", log)
        self.assertIn("CRASH during the test of core 5 at its result with a storm that jumps between the cores", log)
        h = self.at_the_end()
        h.engine.by_tag["final-jump"] = [MachineReset()]
        with mock.patch.object(co.CoSeries, "logged_core", return_value=(5, "; before it: an error")):
            st = h.run()
        self.assertEqual((st["result"], self.turns(h)), ([-25, -29, -18, -25, -35, -37], []))
        self.assertEqual(st["cores"][5]["history"][-1]["kind"], "jump")

    def test_the_long_test_of_all_cores(self):
        """Before the final check one load runs on all cores at their results, again and again, each time from idle. It is not
        repeated when the final check raises the cores: they ask for more voltage then, not for less."""
        h = self.at_the_end()
        h.engine.by_tag["final"] = [MachineReset()]
        st = h.run()
        self.assertEqual((st["phase"], st["result"], st["together_passed"]), ("done", [v + 1 for v in FIELD], FIELD))
        runs = [r for r in h.engine.aside if r["tag"].endswith("together")]
        self.assertEqual(len(runs), 310)                                                        # 75 minutes
        self.assertEqual({(r["tag"], r["seconds"], r["cpus"], r["phases"], r["mix"], r["stop_on_error"]) for r in runs},
                         {("final-together", 10, None, ("full",), "bigmul", True)})
        self.assertTrue(all(r["values"] == FIELD for r in runs))
        self.assertLess([r["tag"] for r in h.engine.aside].index("final-together"),
                        [r["tag"] for r in h.engine.aside].index("final-full-heavy"))
        log = h.log(60)
        self.assertIn(f"LONG TEST OF ALL CORES at {co.fmt(FIELD)}: full-bigmul 310 times, each from idle (75 min)", log)
        self.assertIn(f"PASS long test of all cores at {co.fmt(FIELD)}", log)

    def test_one_by_one_finds_the_core(self):
        """The PC freezes with all cores loaded and nothing names the core: each core has a turn at its result with the others at
        +1, at the load that failed. Only core 2 fails in its turn, and only core 2 moves up."""
        h = self.at_the_end()
        h.engine.by_tag["final-together"] = [None] * 17 + [MachineReset()]                      # in the 18th run
        h.engine.by_tag["final-core2-together"] = [None] * 40 + [MachineReset()]
        st = h.run()
        want = [-25, -29, -17, -25, -35, -38]
        self.assertEqual((st["phase"], st["result"], st["crashes"], st.get("final_tries", 0)), ("done", want, 2, 0))
        self.assertEqual(self.turns(h), [(k, [v if j == k else v + 1 for j, v in enumerate(FIELD)]) for k in range(6)])
        counts = [sum(r["tag"] == f"final-core{k}-together" for r in h.engine.aside) for k in range(6)]
        self.assertEqual(counts, [62, 62, 41, 62, 62, 62])                                      # 15 minutes for a turn
        self.assertNotIn("one_by_one", st)
        self.assertEqual(st["together_passed"], want)                                           # it ran again at the new values
        self.assertEqual([(x["value"], x["ok"]) for x in st["cores"][2]["history"]], [(-18, False)])
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("-18X(one by one)", text)
        self.assertIn("core 2 at -18: machine crashed (reboot)", text)
        log = h.log(200)
        self.assertIn("the failure names no core: now one core after the other is at its result for 15 min with all cores "
                      "loaded, the others at +1: core(s) 0, 1, 2, 3, 4, 5", log)
        self.assertIn("one by one: core(s) 2 failed in their turn and move up by 1; all cores are tested together again", log)

    def test_the_others_can_be_higher_in_the_turns(self):
        """`others-lift` in the plan: core 1 needs two steps more with all cores loaded. With the others at +3 it fails in its own
        turn only, and it alone moves up, twice."""
        limits = [-25, -27, -18, -25, -35, -38]
        h = self.at_the_end(allcore_limits=limits)
        h.engine.crash_depth = 0
        st = h.ctx.store.load("co")
        st["params"]["plan"]["freeze"]["others_lift"] = 3
        h.ctx.store.save("co", st)
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", limits))
        turns = self.turns(h)
        self.assertEqual([k for k, _ in turns], [0, 1, 2, 3, 4, 5, 1, 0, 2, 3, 4, 5])
        self.assertEqual(turns[0], (0, [-25, -26, -15, -22, -32, -35]))

    def test_one_by_one_without_a_failure(self):
        """No core fails in its turn: the others at +1 may have hidden it, since the cores share one voltage. No core is known,
        so every core moves up by 1. The next time the core that failed before has the first turn."""
        h = self.at_the_end()
        h.engine.by_tag["final-together"] = [MachineReset()]
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [v + 1 for v in FIELD]))
        self.assertIn("no core failed in its turn; long test of all cores: the failure names no core (a freeze); every core "
                      "moves up by 1", h.log(60))
        h = self.at_the_end()
        h.engine.by_tag["final-together"] = [MachineReset()] * 2
        h.engine.by_tag["final-core4-together"] = [MachineReset()]
        st = h.run()
        self.assertEqual([k for k, _ in self.turns(h)], [0, 1, 2, 3, 4, 5, 4, 0, 1, 2, 3, 5])
        self.assertEqual(st["result"], [-24, -28, -17, -24, -33, -37])

    def test_an_error_in_a_turn_names_the_core(self):
        """In core 0's turn the error names core 3, which ran one step above its result: it moves up above that, and the turns
        end. An error in the long test itself moves the core it names, without any turn."""
        h = self.at_the_end()
        h.engine.by_tag["final-together"] = [MachineReset()]
        h.engine.by_tag["final-core0-together"] = [fail(9)]                                     # cpu 9: core 3
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [-25, -29, -18, -23, -35, -38]))
        self.assertEqual([k for k, _ in self.turns(h)], [0])
        self.assertEqual([(x["value"], x["ok"], x["kind"]) for x in st["cores"][3]["history"]], [(-24, False, "one")])
        h = self.at_the_end()
        h.engine.by_tag["final-together"] = [fail(8)]                                           # cpu 8: core 2
        st = h.run()
        self.assertEqual((st["result"], self.turns(h)), ([-25, -29, -17, -25, -35, -38], []))

    def test_a_crash_in_a_turn_whose_boot_log_names_another_core(self):
        """As an error that names it: core 3 moves up to one above the -24 it ran at in core 0's turn; core 0 is not charged."""
        h = self.at_the_end()

        def crash():
            h.ctx.system.next_boot_log = "\n".join(fakes.mce_lines(3, corrected=False))
            raise MachineReset
        h.engine.by_tag["final-together"] = [MachineReset()]
        h.engine.by_tag["final-core0-together"] = [crash]
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [-25, -29, -18, -23, -35, -38]))
        self.assertEqual(([k for k, _ in self.turns(h)], st["cores"][0]["history"]), ([0], []))
        self.assertEqual([(x["value"], x["kind"]) for x in st["cores"][3]["history"]], [(-24, "one")])

    def test_a_crash_before_the_values_of_a_turn_are_in_effect(self):
        """Then the load never ran at these values: no core is charged, and the turn is repeated."""
        h = self.at_the_end()
        st = h.ctx.store.load("co")
        st["one_by_one"] = {"values": FIELD, "cores": [4, 5], "failed": [1], "test": "together"}
        st["testing"] = {"kind": "one", "core": 4, "value": -35, "test": "together", "values": co.one_values(st, 4, FIELD),
                         "before": [0] * 6, "written": False, "boot": "before", "t": 0}
        h.ctx.store.save("co", st)
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [-25, -28, -18, -25, -35, -38]))
        self.assertEqual([k for k, _ in self.turns(h)], [4, 5])
        self.assertIn("before the values were in effect, so core 4 is not charged; the test is repeated",
                      h.log(60))

    def test_a_core_at_0_has_no_turn(self):
        """It can not move up, and the others stay at most at 0."""
        h = self.at_the_end()
        st = h.ctx.store.load("co")
        values = [0, -1, -18, -25, -35, -38]
        st["cores"] = end_passed(values)
        self.assertEqual(co.one_values(st, 2, values), [0, 0, -18, -24, -34, -37])
        self.assertIn("core(s) 1, 2, 3, 4, 5", co.long_test_froze(st, values, "x", co.test_of(st, "together")))
        self.assertEqual(st["one_by_one"]["cores"], [1, 2, 3, 4, 5])
        st["cores"] = end_passed([0] * 6)
        st.pop("one_by_one")
        self.assertIn("names no core", co.long_test_froze(st, [0] * 6, "x", co.test_of(st, "jump")))
        self.assertNotIn("one_by_one", st)

    def test_the_status_of_the_tests_of_all_cores(self):
        h = self.at_the_end()
        st, boot = h.ctx.store.load("co"), h.ctx.system.boot
        t = time.mktime((2026, 12, 24, 20, 0, 0, 0, 0, -1))
        self.assertEqual(co.stage(st), "join test")
        st["testing"] = {"kind": "join", "values": FIELD, "boot": boot, "t": t}
        self.assertEqual(co.final_lines(st, boot),
                         [f"join test since 20:00: all cores at their results, {co.fmt(FIELD)}.",
                          "One core busy, all others switch on and off together; another busy core every few seconds, with the "
                          "mixes fft, all: it ends about 21:00 when nothing fails."])
        st["join_passed"] = FIELD
        self.assertEqual(co.stage(st), "jump test")
        st["testing"] = {"kind": "jump", "values": FIELD, "boot": boot, "t": t}
        self.assertEqual(co.final_lines(st, boot),
                         [f"jump test since 20:00: all cores at their results, {co.fmt(FIELD)}.",
                          "A small storm jumps to another core at random after 0.2 to 3 s: it ends about 21:00 when nothing "
                          "fails."])
        self.assertIn("the machine crashed in the jump test with", co.final_lines(st, "another")[0])
        st["jump_passed"] = FIELD
        self.assertEqual(co.stage(st), "long test of all cores")
        st["testing"] = {"kind": "together", "values": FIELD, "boot": boot, "t": t}
        self.assertEqual(co.final_lines(st, boot),
                         [f"long test of all cores since 20:00: all cores at their results, {co.fmt(FIELD)}.",
                          "Full-bigmul 310 times, each from idle: it ends about 21:15 when nothing fails."])
        self.assertEqual(co.final_lines(st, "another"),
                         [f"the machine crashed in the long test of all cores with {co.fmt(FIELD)} (counted at the next service "
                          f"start)"])
        st.update(testing=None, together_passed=FIELD)
        self.assertEqual(co.stage(st), "final check")

    def test_the_status_of_the_turns_one_by_one(self):
        h = self.at_the_end()
        st, boot = h.ctx.store.load("co"), h.ctx.system.boot
        t = time.mktime((2026, 12, 24, 20, 0, 0, 0, 0, -1))
        st["join_passed"] = st["jump_passed"] = FIELD
        st["one_by_one"] = {"values": FIELD, "cores": [2, 4, 5], "failed": [1], "test": "together"}
        st["testing"] = {"kind": "one", "core": 2, "value": -18, "test": "together", "values": co.one_values(st, 2, FIELD),
                         "boot": boot, "t": t}
        self.assertEqual(co.stage(st), "one core after the other at its result, with all cores loaded")
        st["one_by_one"]["test"] = "jump"
        self.assertEqual(co.stage(st), "one core after the other at its result, with a storm that jumps between the cores")
        st["one_by_one"]["test"] = "together"
        self.assertEqual(co.final_lines(st, boot),
                         ["All cores together failed and nothing named the core: each one is now at its result for 15 min, the "
                          "others at +1. After core 2: core(s) 4, 5."])
        by = dict(co.watch_sections(st, boot))
        self.assertEqual([r.text.split("<- ")[-1] for r in by["cores"][1:] if "<-" in r.text],
                         ["at its result -18 with all cores loaded since 20:00"])
        self.assertIn("<- crashed at its result -18 with all cores loaded (counted at the next service start)",
                      "\n".join(co.status_lines(st, "another")))

    def test_a_long_test_runs_on_a_hot_cpu(self):
        """A long test and an end test begin with storms on a hot CPU: all cores are loaded before each of these storms, every
        core 8 steps above its last value that passed, and the storm follows at once. The other loads of the test follow the
        last storm. A short test has none."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        order, real = [], h.engine.cpu

        def cpu(seconds, tag, **kw):
            order.append((tag, round(seconds / 60), [h.t.values.get(s, 0) for s in fakes.SLOTS_9600X]))
            h.ctx.system.clock += seconds
            return real(seconds, tag, **kw)
        h.engine.cpu = cpu
        self.assertEqual(h.run()["result"], FIELD)
        at = [i for i, x in enumerate(order) if x[0] == "heat"]
        self.assertEqual({tuple(order[i][2]) for i in at}, {tuple(v + runtime.HEAT_LIFT for v in FIELD)})
        heats = [r for r in h.engine.aside if r["tag"] == "heat"]
        self.assertEqual({(r["seconds"], r["settle_s"]) for r in heats}, {(20, 1)})        # short, and the storm 1 s after it
        self.assertEqual({r["settle_s"] for r in h.engine.runs}, {None})                   # every test waits its whole time
        names = tuple("-" + x.name for x in loads.HOT)
        hot = [i for i, x in enumerate(order) if x[1] == loads.HOT_MINUTES and x[0].endswith(names)]
        self.assertEqual([i - 1 for i in hot], at)                        # a heat before every storm, and no other heat
        long = [i for i, x in enumerate(order) if x[1] == 15 and x[0].endswith("-storm")]
        end = [i for i, x in enumerate(order) if x[0].startswith("final-core") and x[0].endswith("-storm")]
        self.assertEqual((len(long), len(end)), (6, 6))
        for first, cycles in [(i, HOT_CYCLES) for i in long] + [(i, END_HOT_CYCLES) for i in end]:
            before = range(first - 2 * cycles, first)                     # heat, storm, heat, storm ... then the test
            self.assertEqual([j in at for j in before], [True, False] * cycles, order[first][0])
            self.assertEqual({tuple(order[j][2]) for j in before if j not in at}, {tuple(order[first][2])})    # at its values
        self.assertLess(max(i for i, x in enumerate(order) if x[1] == 3 and not x[0].startswith("final")), at[-1])
        self.assertFalse(any(order[i + 1][1] == 3 and not order[i + 1][0].startswith("final") for i in at))

    def test_heating_never_stops_a_search(self):
        """The machine crashes while all cores are loaded: no value is charged. Near the cores' values first: from then on
        they are loaded at CO 0. There the CPU is unstable at stock, and after the second crash it is not heated."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["heat"] = [MachineReset()] * 5
        st = h.run()
        self.assertEqual((st["phase"], st["result"], st["crashes"], st["heat_crashes"], st["heat_stock"]),
                         ("done", FIELD, 3, 2, True))
        log = h.log()
        near = runtime.fmt(runtime.heat_values(FIELD))
        self.assertEqual(log.count(f"CRASH while all cores were loaded at CO {near} for core 0 at -25 (long test)"), 1)
        self.assertIn("no value is charged, since with all cores loaded a freeze names no core. From now on they are loaded at "
                      "CO 0 before a storm on a hot CPU", log)
        self.assertEqual(log.count("CRASH while the CPU was heated at CO 0"), 2)
        self.assertEqual([r["values"] for r in h.engine.aside if r["tag"] == "heat"],
                         [runtime.heat_values(FIELD), [0] * 6, [0] * 6])
        self.assertTrue(all(x["ok"] for c, v in zip(st["cores"], FIELD, strict=True) for x in c["history"] if x["value"] >= v))
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["heat"] = [fail(5), fail(5)]
        st = h.run()
        self.assertEqual((st["phase"], st["result"], st["heat_stock"], st.get("heat_crashes", 0)), ("done", FIELD, True, 0))
        log = h.log()
        self.assertEqual(log.count(f"NOTE: the CPU failed while all cores were loaded at CO {near} ("), 1)
        self.assertIn("No value is charged: with all cores loaded nothing here names the core whose value is too low. From now "
                      "on all cores are loaded at CO 0 before a storm on a hot CPU", log)
        self.assertEqual(log.count("WARNING: the CPU failed while it was heated at CO [0 0 0 0 0 0]"), 1)     # the second one
        heats = [r["values"] for r in h.engine.aside if r["tag"] == "heat"]
        self.assertEqual(heats[0], runtime.heat_values(FIELD))
        self.assertEqual({tuple(v) for v in heats[1:]}, {(0,) * 6})                     # and the search went on heating
        self.assertEqual(len(heats), 6 * (HOT_CYCLES + END_HOT_CYCLES))

    def test_a_reset_between_the_load_on_all_cores_and_its_storm(self):
        """The CPU is hot and has just lost its load, at the values of that load. A freeze then, before the record of the storm
        is written, is a crash in that load: it is counted, and no value is charged."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        real, resets = co.CoSeries.record_write, []

        def record_write(series, st, testing, values):
            if testing.get("hot") and not resets:
                resets.append(testing)
                raise MachineReset()
            return real(series, st, testing, values)
        with mock.patch.object(co.CoSeries, "record_write", record_write):
            st = h.run()
        self.assertEqual((st["phase"], st["result"], st["crashes"], st.get("heat_stock")), ("done", FIELD, 1, True))
        near = runtime.fmt(runtime.heat_values(FIELD))
        self.assertIn(f"CRASH while all cores were loaded at CO {near} for core 0 at -25 (long test)", h.log())

    def test_an_engine_that_was_killed_while_all_cores_were_loaded(self):
        """The kernel kills the engine for lack of memory during the load before a storm: nothing failed. No note about the
        CPU, the next loads run at the cores' values as before, and the search ends as without it."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["heat"] = [eng.Result(eng.Outcome.NOT_TESTED, "gratwanderung was killed by signal 9 (SIGKILL) without "
                                              "a stop request (out of memory?)")]
        st = h.run()
        self.assertEqual((st["phase"], st["result"], st.get("heat_stock"), st.get("heat_crashes", 0), st["testing"]),
                         ("done", FIELD, None, 0, None))
        log = h.log()
        self.assertNotIn("the CPU failed", log)
        self.assertEqual(log.count("the load on all cores for core 0 at -25 (long test) did not run to its end (gratwanderung "
                                   "was killed by signal 9"), 1)
        heats = [r["values"] for r in h.engine.aside if r["tag"] == "heat"]
        self.assertEqual({tuple(v) for v in heats}, {tuple(runtime.heat_values(FIELD))})

    def test_the_crash_of_2026_12_17(self):
        """Core 4 passed `storm` down to -36 and crashed in 10 s of 3 processes at a time at -31; the PC froze when all cores
        ran one kernel after the other. The default loads and the final check find both, and the storms on a hot CPU find
        the first whatever the loads of the search are."""
        h = Harness(FIELD, crash_depth=100)
        real = h.engine.margin

        def margin(k, v, single, phases):
            run = (h.engine.aside if phases == ("full",) else h.engine.runs)[-1]
            if k == 4 and run["fixed_storm"] == "3,0":
                return v + 29
            if k == 1 and not single and phases == ("full",) and run["mix"] == "ntt":
                return v + 26
            return real(k, v, single, phases)
        h.engine.margin = margin
        h.new_search(changes={"loads": ["storm", "storm-full"]})
        self.assertEqual(h.run()["result"], [-25, -26, -18, -25, -29, -38])
        h.ctx.store.discard("co")
        h.new_search()
        self.assertEqual(h.run()["result"], [-25, -26, -18, -25, -29, -38])               # the hot storms of the long test
        self.assertTrue(any(r["tag"] == "core4-storm-full-gemm" and r["fixed_storm"] == "3,0" for r in h.engine.runs))

    def test_a_backoff_in_the_final_check_does_not_repeat_the_end_test(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["final"] = [MachineReset()]               # a freeze: every core +1
        st = h.run()
        self.assertEqual(st["result"], [v + 1 for v in FIELD])
        self.assertEqual(sum(r["tag"].endswith("-storm") and r["tag"].startswith("final-") for r in h.engine.runs), 6)

    def test_a_core_at_0_that_fails_alone_goes_positive(self):
        """Limit -1, margin 2: its end test runs at 0 and fails. It is unstable at stock: its search goes on above 0
        (a long test at +1, the whole step), then its end test at +1, then the final check."""
        h = Harness(FIELD[:5] + [-1], crash_depth=100)
        h.new_search(margin=2)
        h.engine.by_tag["final-core5-storm"] = [fail(5)]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["result"], [v + 2 for v in FIELD[:5]] + [1])     # no margin on top of a positive value
        c5 = st["cores"][5]
        self.assertEqual((co.value(c5), co.fail_of(c5), c5["search"]["hi"]), (1, 0, co.POSITIVE_TOP))
        self.assertIn({"value": 1, "ok": True, "kind": "confirm", "why": None, "load": "alone"}, c5["history"])
        log = h.log(200)
        self.assertIn("end test: core 5 failed alone at 0; core 5 failed at 0, at or above the BIOS baseline 0: it is "
                      "UNSTABLE AT STOCK SETTINGS", log)
        self.assertIn("PBO limits, a memory overclock, VSOC", log)
        done = next(line for line in h.ctx.log("co").tail(20) if "DONE." in line)
        self.assertIn("core 5: unstable at stock settings", done)
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("UNSTABLE AT STOCK", text)
        self.assertIn("a workaround", text)
        by = dict(co.watch_sections(st, h.ctx.system.boot))                      # in `status --watch`: red
        self.assertEqual([(r.bad, "stock!" in r.text) for r in by["cores"][1:]], [(k == 5, k == 5) for k in range(6)])
        self.assertEqual([r.bad for r in by["result"] if r.text.startswith("WARNING")], [True])
        self.assertEqual(h.values(), [0] * 6)

    def test_a_late_machine_check_stays_with_the_run_that_failed(self):
        """Core 5's limit is -1. The first storm of its end test at -1 ends with an engine crash; the machine check of that
        failure comes 2 s later, in the wait after the run. It belongs to the end test at -1 (core 5 backs off to 0), not to the
        end test at 0 that starts at once: that passes, and core 5 does not go positive. (The real engine, on fake
        processes and a fake kernel log.)"""
        limits = FIELD[:5] + [-1]
        h = Harness(limits)
        st = h.new_search()
        for k, c in enumerate(st["cores"]):
            c["search"] = finished(limits[k])
            if k < 5:
                c["end_passed"] = limits[k]
        st.update(phase="final", final_margin=0)
        h.ctx.store.save("co", st)
        now = [0.0]
        fakes.TimedKmsg.lines, fakes.TimedKmsg.timed = [], []

        def crash(cmd):
            fakes.TimedKmsg.timed = [(now[0] + 1.5 + 2.0, line) for line in fakes.mce_lines(5)]
            return {"rc": -signal.SIGSEGV, "polls": 3, "status": None}
        ok = {"rc": 0, "polls": 20, "status": None}
        e = fakes.run_engine(now, [ok, crash, ok, ok])      # all cores loaded, the storm at -1; then the end test at 0
        s = co.CoSeries(h.ctx, h.smu(), e, h.sysfs)
        st = h.ctx.store.load("co")
        s.step(st)                     # end test of core 5 at -1: the engine crashes, its machine check comes late
        self.assertEqual(co.final_values(st, 0)[5], 0)
        s.step(st)                     # end test of core 5 at 0
        self.assertFalse(co.unstable(st["cores"][5]))
        self.assertEqual(st["cores"][5]["end_passed"], 0)
        log = h.log(30)
        self.assertNotIn("UNSTABLE AT STOCK", log)
        self.assertIn("PASS end test core 5 at +0", log)
        why = st["cores"][5]["history"][-2]["why"]
        self.assertIn("crashed", why)
        self.assertIn("L2 Cache of cpu 5", why)

    def end_at_0(self, line_results):
        """Core 5's limit is -2, --margin 3: its end test runs at 0, and its storm part gets these results."""
        limits = FIELD[:5] + [-2]
        h = Harness(limits, crash_depth=100)
        st = h.new_search(margin=3)
        for k, c in enumerate(st["cores"]):
            c["search"] = finished(limits[k])
            if k < 5:
                c["end_passed"] = min(0, limits[k] + 3)
        st.update(phase="final", final_margin=3)
        h.ctx.store.save("co", st)
        h.engine.by_tag["final-core5-storm"] = list(line_results)
        return h, h.ctx.store.load("co")

    def test_a_kernel_line_of_another_kind_does_not_make_a_core_positive(self):
        """The end test at 0 fails by a kernel line that is not a machine check of core 5's own bank: a fault of
        another process on a CPU of core 1, a shared-bank (L3, memory controller) machine check, an EDAC line. None is
        evidence from core 5: the test is repeated, and core 5 does not go positive."""
        lines = (["traps: firefox[4242] general protection fault ip:7f0 sp:7ff error:0 likely on CPU 7 (core 1, "
                  "socket 0)"],
                 ["firefox[4242]: segfault at 0 ip 00007f0 sp 00007ff error 4 likely on CPU 11 (core 5, socket 0)"],
                 fakes.mce_lines(11, "L3 Cache"),
                 fakes.mce_lines(5, "Unified Memory Controller", corrected=False),
                 ["EDAC MC0: 1 UE on mc#0csrow#1channel#0 (csrow:1 channel:0 page:0x8d2f1 offset:0x0 grain:64)"])
        for hits in lines:
            h, st = self.end_at_0([eng.kernel_result(hits, None, None)])
            s = h.series()
            s.step(st)
            self.assertFalse(co.unstable(st["cores"][5]), hits[0])
            self.assertIsNone(st["cores"][5].get("end_passed"))
            self.assertEqual(st["ignored"], 1)
            self.assertIn("IGNORED end test of core 5 at +0: core 5 is at 0, and the failure is no evidence from core 5",
                          h.log(3))
            s.step(st)                                  # repeated: it passes
            self.assertEqual(st["cores"][5]["end_passed"], 0)
            self.assertEqual(st["ignored"], 0)
            self.assertEqual(co.final_values(st, 3)[5], 0)

    def test_evidence_from_the_core_itself_makes_it_positive(self):
        """A machine check of core 5's own bank, the engine's error on a CPU of core 5, and an engine crash or hang
        that names no CPU are evidence from core 5: it is unstable at stock."""
        hang = eng.Result(eng.Outcome.FAIL, "gratwanderung hung (still running 300 s after its duration)")
        for r in (eng.kernel_result(fakes.mce_lines(11), None, None), fail(11), fail(None), hang):
            h, st = self.end_at_0([r])
            h.series().step(st)
            self.assertTrue(co.unstable(st["cores"][5]), r.why)
            self.assertIn("UNSTABLE AT STOCK", h.log(3))

    def test_the_engine_naming_another_core_does_not_make_a_core_positive(self):
        """The engine's status puts the error on a CPU of core 1 while core 5 runs alone at 0: not core 5's evidence."""
        h, st = self.end_at_0([fail(7)])
        h.series().step(st)
        self.assertFalse(co.unstable(st["cores"][5]))
        self.assertEqual(st["ignored"], 1)

    def test_machine_checks_of_several_other_cores_in_an_end_test(self):
        """Core 0's end test, below 0: they say nothing about core 0, which keeps its value, and the test is repeated."""
        h, st = self.end_at_0([])
        st["cores"][0].pop("end_passed")
        two = eng.kernel_result(fakes.mce_lines(2) + fakes.mce_lines(4, "Execution Unit"), None, None)
        h.engine.by_tag["final-core0-storm-full-gemm"] = [two]
        h.series().step(st)
        self.assertEqual((st["ignored"], [c.get("backoff", 0) for c in st["cores"]]), (1, [0] * 6))
        self.assertIn("IGNORED end test of core 0", h.log(3))

    def test_the_final_check_at_0(self):
        """Core 5 is at 0 and fails with all cores loaded: its search goes on above 0. Only a machine check of the core's own
        bank shows it unstable at stock there, no error of the engine: the other cores are at their results."""
        for r, stock in ((eng.kernel_result(fakes.mce_lines(5), None, None), True), (fail(11), False)):
            h, st = self.end_at_0([])
            st["cores"][5]["end_passed"] = 0
            st["join_passed"] = st["jump_passed"] = st["together_passed"] = co.final_values(st, 3)
            h.engine.by_tag["final"] = [r]
            h.series().step(st)
            c5 = st["cores"][5]
            self.assertEqual((co.unstable(c5), co.beside_only(c5), co.value(c5), co.fail_of(c5)), (True, not stock, 1, 0))
            self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0] * 6)
            self.assertEqual("UNSTABLE AT STOCK SETTINGS" in h.log(3), stock)
            self.assertEqual("final check: the failure was on core 5, at 0; core 5 failed at 0, at or above the BIOS baseline "
                             "0, beside the other cores at their results. Alone it passed, so this does not show it unstable "
                             "at stock settings" in h.log(3), not stock)
            self.assertEqual((st["phase"], co.next_test(st)), ("final", (5, 1, search.CONFIRM)))

    def test_no_number_of_failures_stops_a_test_of_all_cores(self):
        """Core 4 holds 12 steps less with all cores loaded than alone. The join test moves it up 12 times and the search ends
        with a result: it stopped after 8 failures of one core in one test."""
        allcore = [*FIELD[:4], FIELD[4] + 12, FIELD[5]]
        h = self.at_the_end(allcore_limits=allcore)
        st = h.run()
        self.assertEqual((st["phase"], st.get("note"), st["result"]), ("done", None, allcore))
        c4 = st["cores"][4]
        self.assertEqual(sum(x["kind"] == "join" and not x["ok"] for x in c4["history"]), 12)
        self.assertEqual((c4["backoff"], [k for k in [*st, *c4] if "tries" in k]), (12, []))

    def test_a_core_at_0_that_fails_with_all_cores_loaded_goes_above_0(self):
        """Core 5 passes alone at -3 and needs +2 with all cores loaded. The join test moves it up to 0 and then above it, with
        a long test and an end test alone at each step. It is not called unstable at stock: alone it passed."""
        limits, allcore = [*FIELD[:5], -3], [*FIELD[:5], 2]
        h = Harness(limits, crash_depth=100, allcore_limits=allcore)
        st = h.new_search()
        st["cores"] = end_passed(limits)
        st["phase"] = "final"
        h.ctx.store.save("co", st)
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", allcore))
        c5 = st["cores"][5]
        self.assertEqual((co.value(c5), co.fail_of(c5), co.unstable(c5), co.beside_only(c5)), (2, 1, True, True))
        self.assertEqual([(x["value"], x["kind"], x.get("beside")) for x in c5["history"] if not x["ok"]],
                         [(-3, "join", None), (-2, "join", None), (-1, "join", None), (0, "join", True), (1, "join", True)])
        self.assertEqual([(x["value"], x["kind"]) for x in c5["history"] if x["ok"]],
                         [(1, "confirm"), (1, "end"), (2, "confirm"), (2, "end")])
        log = h.log(400)
        self.assertIn("join test: the failure was on core 5, at 0; core 5 failed at 0, at or above the BIOS baseline 0, beside "
                      "the other cores at their results.", log)
        self.assertIn("join test: the failure was on core 5, at +1; its search goes on above it", log)
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("ABOVE 0 WITH ALL CORES LOADED", text)
        self.assertIn("WARNING: core 5: failed at 0, the BIOS baseline, with all cores loaded and the others at their results "
                      "(alone it passed), needs +2. A positive value raises that core's voltage", text)
        self.assertNotIn("UNSTABLE", log + text)
        self.assertNotIn("unstable at stock settings (it failed", text)
        self.assertEqual(h.values(), [0] * 6)

    def above_0(self, limits):
        """A search at the end whose cores are at these values: one above 0 has failed alone below it and passed there."""
        h = Harness(limits, crash_depth=100)
        st = h.new_search()
        st["cores"] = end_passed([min(v, 0) for v in limits])
        for c, top in zip(st["cores"], limits, strict=True):
            for v in range(top):
                co.record(c, v, "end", False)
                c["history"].append({"value": v, "ok": False, "kind": "end", "why": "x"})
            if top > 0:
                co.record(c, top, search.CONFIRM, True)
                c["end_passed"] = top
        st["phase"] = "final"
        self.assertEqual(co.final_values(st, 0), limits)
        return h, st

    def test_a_crash_before_a_core_above_0_had_its_value(self):
        """Core 5 needs +3 and the machine resets while the values of a test are written, core 5 still at 0, and the boot log
        names it. It failed where it is known to fail: nothing can move, so that crash charges no core, and the fourth in a row
        halts the search. Without that it could go on for ever, since no number of failures ends a search. In every kind of
        test: of all cores, in a turn one by one, and in a test of another core, which the boot log takes it from."""
        limits = [*FIELD[:5], 3]
        boot_log = "\n".join(fakes.mce_lines(11, corrected=False, prefix="Dec 11 kernel: "))
        for kind in ("join", "final", "one", "end", "confirm", "step"):
            with self.subTest(kind=kind):
                h, st = self.above_0(limits)
                more = {"values": limits}
                if kind == "one":
                    st["one_by_one"] = {"values": limits, "cores": [0, 1, 2, 3, 4], "failed": [], "test": "join"}
                    more = {"core": 0, "value": limits[0], "test": "join", "values": co.one_values(st, 0, limits)}
                elif kind in ("end", "confirm", "step"):
                    more = {"core": 0, "value": limits[0], "values": co.target_values(st, 0, limits[0])}
                self.assertEqual(more["values"][5], 3)
                for n in range(1, 5):
                    st["testing"] = fakes.crashed_in(st, kind, **more, before=[0] * 6, written=False)
                    h.ctx.store.save("co", st)
                    h.ctx.system.next_boot_log = boot_log
                    st = h.reboot()
                    self.assertEqual((st["ignored"], co.final_values(st, 0), co.fail_of(st["cores"][5])), (n, limits, 2))
                    self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0] * 6)
                    self.assertEqual("note" in st, n == 4)
                self.assertIn("core 5 was still at 0, below its value +3, where it is known to fail: no core is charged; the "
                              "test is repeated", h.log(6))
                self.assertIn("the machine crashed 4 times in a row while values were being written", st["note"])
                # the same crash with the values in effect is the core's failure at +3: its search goes on above it
                st.pop("note")
                st.update(ignored=0, testing=fakes.crashed_in(st, kind, **more))
                h.ctx.store.save("co", st)
                h.ctx.system.next_boot_log = boot_log
                st = h.reboot()
                c5 = st["cores"][5]
                self.assertEqual((st.get("ignored", 0), co.value(c5), co.fail_of(c5), co.done(c5)), (0, 4, 3, False))
                self.assertEqual((c5["history"][-1]["value"], "beside" in c5["history"][-1]), (3, False))
                self.assertFalse(co.beside_only(c5))
                if kind in ("join", "final", "one"):        # a turn one by one names the test whose load it ran
                    name = "final check" if kind == "final" else "join test"
                    self.assertIn(f"{name}: a machine check of core 5's own bank at +3; its search goes on above it", h.log(6))
                    self.assertEqual(c5["history"][-1]["kind"], "final" if kind == "final" else "join")

    def test_a_crash_of_a_core_above_0_inside_its_own_write(self):
        """Core 5 failed at 0 and has its long test at +1. The machine resets while the values are written, and the boot log
        names core 5: it was still at 0, where it is known to fail, so +1 is not charged. Ten such resets ended a search with
        "failed even at +10". With +1 in effect before the write, the same crash is its failure at +1."""
        boot_log = "\n".join(fakes.mce_lines(11, corrected=False, prefix="Dec 11 kernel: "))
        for before, charged in (([0] * 6, False), ([0] * 5 + [1], True)):
            h, st = self.above_0([*FIELD[:5], 0])
            c5 = st["cores"][5]
            co.record(c5, 0, "end", False)
            c5["history"].append({"value": 0, "ok": False, "kind": "end", "why": "x"})
            self.assertEqual(co.next_test(st), (5, 1, search.CONFIRM))
            st["testing"] = fakes.crashed_in(st, "confirm", core=5, value=1, values=co.target_values(st, 5, 1), before=before,
                                             written=False)
            h.ctx.store.save("co", st)
            h.ctx.system.next_boot_log = boot_log
            st = h.reboot()
            c5 = st["cores"][5]
            self.assertEqual((co.value(c5), co.fail_of(c5), st.get("ignored", 0)), (2, 1, 0) if charged else (1, 0, 1))
            self.assertEqual("CRASH while the values of the test of core 5 at +1 were being written" in h.log(4)
                             and "core 5 was still at 0, below its value +1, where it is known to fail" in h.log(4), not charged)

    def test_a_crash_that_names_no_core_while_values_above_0_are_written(self):
        """No core is below 0, and the machine resets while the values of a test of all cores are written. They were not in
        effect, and a core above 0 may still have been at 0, where it is known to fail: no core is charged. With the values in
        effect the same crash is a freeze, and the search of every core goes on above its value."""
        limits = [0, 0, 0, 0, 0, 3]
        for kind in ("join", "final"):
            with self.subTest(kind=kind):
                h, st = self.above_0(limits)
                st["testing"] = fakes.crashed_in(st, kind, values=limits, before=[0] * 6, written=False)
                h.ctx.store.save("co", st)
                st = h.reboot()
                self.assertEqual((co.final_values(st, 0), st["ignored"]), (limits, 1))
                self.assertIn("no core is below 0, and the values were not in effect yet: no core is charged; the test is "
                              "repeated", h.log(3))
                st["testing"] = fakes.crashed_in(st, kind, values=limits)
                h.ctx.store.save("co", st)
                st = h.reboot()
                self.assertEqual(([co.value(c) for c in st["cores"]], st.get("ignored", 0)), ([1, 1, 1, 1, 1, 4], 0))

    def test_a_kernel_line_moves_no_value_above_0_with_all_cores_loaded(self):
        """A fault of another process, a machine check of a shared bank and an EDAC line are no core's evidence. Below 0 such a
        line moves a core up as every failure does. It moves no value above 0: the test is repeated, as an end test at 0 is.
        A machine check of the core's own bank counts there."""
        fault = ["traps: x[1] general protection fault ip:0 sp:0 error:0 likely on CPU 11"]
        shared = fakes.mce_lines(5, "Unified Memory Controller", corrected=False)
        edac = ["EDAC MC0: 1 UE on mc#0csrow#1channel#0 (csrow:1 channel:0 page:0x8d2f1 offset:0x0 grain:64)"]
        for tag in ("final-join", "final", "final-core0-join"):
            for limits, lines, who in (([*FIELD[:5], 0], fault, "core 5 is at 0"), ([0] * 6, shared, "no core is below 0"),
                                       ([0] * 6, edac, "no core is below 0"), ([0, 0, 0, 0, 0, 2], shared, "no core is below 0")):
                if tag == "final-core0-join" and lines is not fault:
                    continue                            # a turn one by one has a core below 0, the one whose turn it is
                with self.subTest(tag=tag, limits=limits, line=lines[0][:20]):
                    h, st = self.above_0(limits)
                    if tag == "final":
                        st["join_passed"] = st["jump_passed"] = st["together_passed"] = limits
                    if tag == "final-core0-join":
                        st["one_by_one"] = {"values": limits, "cores": [0, 1, 2, 3, 4], "failed": [], "test": "join"}
                    h.engine.by_tag[tag] = [eng.kernel_result(lines, None, None)]
                    h.series().step(st)
                    self.assertEqual((st["ignored"], co.final_values(st, 0), [co.unstable(c) for c in st["cores"]][:5]),
                                     (1, limits, [False] * 5))
                    self.assertEqual([len(c["history"]) for c in st["cores"]][:5], [0] * 5)
                    self.assertIn(f"{who}, and a kernel line that is no machine check of a core's own bank moves no value "
                                  f"above 0: kernel: ", h.log(3))
                    self.assertIn("the test is repeated", h.log(3))
        # below 0 the fault of another process is a failure of the core it names, as before
        h, st = self.above_0([*FIELD[:5], -2])
        h.engine.by_tag["final-join"] = [eng.kernel_result(fault, None, None)]
        h.series().step(st)
        self.assertEqual((st.get("ignored", 0), co.final_values(st, 0)), (0, [*FIELD[:5], -1]))
        h, st = self.above_0([*FIELD[:5], 0])                  # and a line that names none is a freeze while a core is below 0
        h.engine.by_tag["final-join"] = [eng.kernel_result(shared, None, None)]
        h.series().step(st)
        self.assertEqual((st.get("ignored", 0), st["one_by_one"]["cores"]), (0, [0, 1, 2, 3, 4]))
        # and a machine check of the core's own bank counts at 0, in each of the three: unstable at stock
        for tag in ("final-join", "final", "final-core0-join"):
            with self.subTest(tag=tag, own=True):
                h, st = self.above_0([*FIELD[:5], 0])
                if tag == "final":
                    st["join_passed"] = st["jump_passed"] = st["together_passed"] = co.final_values(st, 0)
                if tag == "final-core0-join":
                    st["one_by_one"] = {"values": co.final_values(st, 0), "cores": [0, 1, 2, 3, 4], "failed": [], "test": "join"}
                h.engine.by_tag[tag] = [eng.kernel_result(fakes.mce_lines(11), None, None)]
                h.series().step(st)
                c5 = st["cores"][5]
                self.assertEqual((st.get("ignored", 0), co.value(c5), co.fail_of(c5), co.beside_only(c5)), (0, 1, 0, False))
                self.assertNotIn("beside", c5["history"][-1])
                self.assertIn(f"{'final check' if tag == 'final' else 'join test'}: a machine check of core 5's own bank at 0; "
                              f"core 5 failed at 0, at or above the BIOS baseline 0: it is UNSTABLE AT STOCK SETTINGS", h.log(3))

    def test_the_fourth_such_failure_in_a_row_halts(self):
        line = eng.kernel_result(["traps: x[1] general protection fault ip:0 sp:0 error:0 likely on CPU 7"], None, None)
        h, st = self.end_at_0([line] * 4)
        h.run()
        st = h.ctx.store.load("co")
        self.assertIn("results in a row did not count", st["note"])
        self.assertFalse(co.unstable(st["cores"][5]))
        self.assertEqual(h.values(), [0] * 6)

    def test_a_test_at_a_positive_value_takes_the_same_evidence(self):
        """A core unstable at stock is searched at +1: a kernel line of another process does not push it to +2."""
        limits = FIELD[:5] + [-2]
        h = Harness(limits, crash_depth=100)
        st = h.new_search()
        for k, c in enumerate(st["cores"]):
            c["search"] = finished(limits[k])
        co.record(st["cores"][5], 0, "end", False)         # failed its end test at 0: unstable at stock
        h.ctx.store.save("co", st)
        st = h.ctx.store.load("co")
        self.assertEqual(co.next_test(st)[:2], (5, 1))
        line = eng.kernel_result(["traps: x[1] general protection fault ip:0 sp:0 error:0 likely on CPU 7"], None, None)
        h.engine.by_tag["core5-storm"] = [line]
        h.series().step(st)
        self.assertEqual(co.next_test(st)[:2], (5, 1))
        self.assertEqual(st["ignored"], 1)
        h.engine.by_tag["core5-storm"] = [fail(11)]          # the engine's own error on core 5: +1 failed
        h.series().step(st)
        self.assertEqual(co.next_test(st)[:2], (5, 2))

    def test_end_test_status(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["cores"] = found(FIELD)
        st["phase"] = "final"
        st["testing"] = {"kind": "end", "core": 3, "value": -25, "boot": h.ctx.system.boot, "t": 0, "values": []}
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("; end minutes=20 loads=storm hot-storms=8; ", text)
        self.assertIn("<- end test alone at -25 since", text)
        self.assertNotIn("all-core test", text)
        self.assertIn("CO search: end tests   started", text)         # the stage in words, not the name of the phase
        self.assertTrue(co.watch_sections(st, h.ctx.system.boot)[0].rows[0].startswith("end tests   started"))

    def test_final_check_status(self):
        """From the field (2026-12-22): every core said "done" and a test ran, named "final check running with ...". The status
        says what runs on all cores, and about when it ends."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        boot = h.ctx.system.boot
        st["cores"] = found(FIELD, end_passed=-100)
        st["phase"] = "final"
        st["join_passed"] = st["jump_passed"] = st["together_passed"] = FIELD
        st["testing"] = {"kind": "final", "values": FIELD, "boot": boot, "t": time.mktime((2026, 12, 22, 11, 28, 45, 0, 0, -1))}
        lines = [f"final check since 11:28: all cores together at {co.fmt(FIELD)}.",
                 "Every kind of work in turn (about 15 min), then 1 h of the default test: it ends about 12:43 when "
                 "nothing fails."]
        by = dict(co.watch_sections(st, boot))
        self.assertTrue(by[""][0].startswith("final check   started "))
        self.assertEqual(by["test"], lines)
        head, *rows = by["cores"]
        self.assertEqual(head, HEAD)                                                                # what is done: its search
        self.assertEqual([r.text[head.index("search"):][:6] for r in rows], ["done  "] * 6)
        self.assertFalse(any("<-" in r.text for r in rows))                                          # it is no core's test
        text = co.status_lines(st, boot)
        self.assertTrue(text[0].startswith("CO search: final check   started "))
        self.assertEqual(text[text.index(lines[0]) - 1:][:3], ["", *lines])
        st["testing"]["boot"] = "another"                                                           # a crash ended it
        crashed = [f"the machine crashed in the final check with {co.fmt(FIELD)} (counted at the next service start)"]
        self.assertEqual(dict(co.watch_sections(st, boot))["test"], crashed)
        self.assertIn(crashed[0], co.status_lines(st, boot))
        st.update(testing=None, phase="done")
        self.assertEqual((co.stage(st), co.final_lines(st, boot)), ("done", []))

    def test_the_search_in_status_watch(self):
        """The sections of `status --watch`: the test that runs, and the cores as a table with their tests in order. What
        the table shows is not said again: no list of the failures, no line on the limits."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        boot = h.ctx.system.boot
        watchdog = ("machine crashed (reboot); boot log: x86/amd: Previous system reset reason [0x02000800]: hardware "
                    "watchdog timer expired")
        st["cores"][3]["history"] = [{"value": -25, "ok": False, "kind": "step", "why": watchdog},
                                     {"value": -12, "ok": True, "kind": "step", "why": None},
                                     {"value": -22, "ok": False, "kind": "confirm", "why": "gratwanderung crashed: " + "x" * 300},
                                     {"value": -21, "ok": True, "kind": "confirm", "why": None},
                                     {"value": -21, "ok": True, "kind": "end", "why": None},
                                     {"value": -30, "ok": True, "why": None}]
        st["testing"] = {"kind": "confirm", "core": 3, "value": -22, "boot": boot, "t": 0}
        sections = co.watch_sections(st, boot)
        self.assertEqual([sec.title for sec in sections], ["", "test", "cores", "settings"])
        by = dict(sections)
        self.assertEqual(by[""][0], f"search   started {st['created'][:16]}   crashes 0")
        self.assertEqual(by["test"], [])                    # the test that runs: at the end of its core's line, once
        head, *rows = by["cores"]
        self.assertEqual(head, HEAD)
        self.assertEqual(["<-" in r.text for r in rows], [k == 3 for k in range(6)])               # the core under test
        passed = f"{co.shown_bounds(st['cores'][3])[0]:+d}".rjust(4)
        self.assertEqual(rows[3].text[:32], "   3  3,9   " + passed + "   -22" + " " * 10)
        self.assertRegex(rows[3].text[32:],
                         r"^-25X -12  long: -22X -21  end: -21  short: -30   <- long test -22 since \d\d:\d\d$")
        # the highest clock of a core's last test stands right of it, before what runs now
        st["cores"][3]["history"][-1]["fmax"] = 5.617
        st["cores"][0]["history"] = [{"value": -25, "ok": True, "kind": "step", "why": None, "fmax": 5.4},
                                     {"value": -38, "ok": False, "kind": "step", "why": watchdog}]     # a crash leaves none
        st["cores"][1]["history"] = [{"value": -25, "ok": True, "kind": "step", "why": None, "fmax": 5.4}]
        rows = dict(co.watch_sections(st, boot))["cores"][1:]
        self.assertRegex(rows[3].text[32:], r"  short: -30  5\.62 GHz   <- long test -22 since \d\d:\d\d$")
        self.assertEqual([rows[k].text[32:] for k in (0, 1, 2)], ["-25 -38X", "-25  5.40 GHz", ""])
        self.assertEqual((rows[3].hang, head.index("tests")), (32, 32))                             # further lines: under them
        self.assertTrue(by["settings"][0].startswith("plan test: short minutes=3 loads=storm; long "))
        st["testing"] = {**st["testing"], "boot": "another"}                                       # a crash ended that test
        by = dict(co.watch_sections(st, boot))
        self.assertEqual(by["test"], [])
        self.assertTrue(by["cores"][4].text.endswith("   <- crashed in long test -22 (counted at the next service start)"))
        st.update(testing=None, note="3 results in a row did not count")
        by = dict(co.watch_sections(st, boot))
        self.assertEqual((by[""][1], by["test"]), (watch.Row("note: 3 results in a row did not count", bad=True), []))

    def test_an_idle_core_unstable_at_stock(self):
        """Core 2 needs +2 even when it idles (it is unstable at stock). Its machine checks name it while the other
        cores are tested alone: it goes up from 0 one long test at a time, the others keep their limits."""
        for depth in (100, 1):                                         # machine checks while running; crashes
            limits = FIELD[:2] + [2] + FIELD[3:]
            h = Harness(limits, crash_depth=depth, mce=True, idle=True)
            h.engine.system = h.ctx.system
            h.new_search()
            st = h.run()
            self.assertEqual(st["phase"], "done", depth)
            self.assertEqual(st["result"], limits, depth)
            self.assertTrue(co.unstable(st["cores"][2]))
            self.assertEqual([co.unstable(c) for k, c in enumerate(st["cores"]) if k != 2], [False] * 5)
            if depth == 1:
                self.assertGreater(st["crashes"], 0)
            log = h.log(1000)
            self.assertIn("core 2 failed at 0, at or above the BIOS baseline 0: it is UNSTABLE AT STOCK SETTINGS", log)
            runs = [r for r in h.engine.runs if r["tag"].startswith("core3-")]
            self.assertTrue(all(r["values"][2] == 2 for r in runs))           # once found, it idles at +2

    def test_beyond_plus_10_stops_the_search(self):
        h = Harness(FIELD[:5] + [11], crash_depth=100, mce=True, idle=True)
        h.new_search()
        st = h.run()
        self.assertEqual(st["phase"], "aborted")
        self.assertIn("core 5 failed even at CO +10", st["note"])
        self.assertEqual(co.fail_of(st["cores"][5]), 10)
        self.assertEqual(max(max(r["values"]) for r in h.engine.runs), 10)     # never more than +10 written
        self.assertEqual(h.values(), [0] * 6)
        self.assertIn("remove", h.ctx.systemd.calls)
        self.assertIn("STOPPED: core 5 failed even at CO +10", h.log(5))
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("pass none", text)
        self.assertIn("WARNING: core 5: unstable at stock settings", text)

    def test_the_end_test_of_a_positive_core(self):
        """A core that went positive gets the end test at its positive value, with no margin on top."""
        h = Harness(FIELD[:5] + [3], crash_depth=100, mce=True, idle=True)
        h.new_search(margin=2)
        st = h.run()
        self.assertEqual(st["result"], [v + 2 for v in FIELD[:5]] + [3])
        end = [r for r in h.engine.runs if r["tag"] == "final-core5-storm"]
        self.assertEqual(end[-1]["values"], [0] * 5 + [3])
        self.assertEqual(h.engine.runs[-1]["values"], st["result"])

    def test_aborted_final_check_sets_co_back_to_0(self):
        """The final check fails again and again and names no core. Every core moves up, to 0 and then above it with a long
        test and an end test alone at each step, and only the failure at +10 ends the search: no number of failures does."""
        h = Harness([-1] * 6, crash_depth=100)
        h.new_search()
        h.engine.by_tag["final"] = [fail(None)] * 12
        st = h.run()
        self.assertEqual((st["phase"], st["note"]), ("aborted", "core 0 failed even at CO +10 with all cores loaded, beyond "
                                                                "what a positive value works around"))
        self.assertEqual([r["values"] for r in h.engine.runs if r["tag"] == "final"], [[v] * 6 for v in range(-1, 11)])
        self.assertEqual(max(max(r["values"]) for r in h.engine.runs), 10)      # never more than +10 written
        self.assertEqual(h.values(), [0] * 6)                # the limits do not stay applied either
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("back at the BIOS values", text)
        self.assertIn("final check: the failure names no core (a freeze), and no core is below 0 any more; the search of every "
                      "core goes on above its value, up to +10.", h.log(2000))
        self.assertNotIn("UNSTABLE", text)

    def test_no_number_of_freezes_stops_the_final_check(self):
        """It fails 10 times and names no core: every core moves up by 1 each time, and the search ends with a result. It
        stopped at the eighth such failure."""
        h = self.at_the_end()
        h.engine.by_tag["final"] = [fail(None)] * 10
        st = h.run()
        self.assertEqual((st["phase"], st.get("note"), st["result"]), ("done", None, [v + 10 for v in FIELD]))
        self.assertEqual([r["values"][0] - FIELD[0] for r in h.engine.runs if r["tag"] == "final"], list(range(11)))

    def test_final_check_backoff_named_core(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["final"] = [fail(4)]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        want = list(FIELD)
        want[4] += 1
        self.assertEqual(st["result"], want)

    def test_final_check_freeze_backs_off_every_core(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search(margin=2)
        h.engine.by_tag["final"] = [MachineReset()]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["result"], [v + 3 for v in FIELD])
        self.assertEqual(st["crashes"], 1)

    def test_not_tested_is_repeated(self):
        """An engine killed by SIGKILL without a stop request is not a result; the step runs again."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        nt = eng.Result(eng.Outcome.NOT_TESTED, "gratwanderung was killed by signal 9 (SIGKILL) without a stop request")
        h.engine.by_tag["core0-storm"] = [nt, nt, nt]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["result"], FIELD)
        self.assertFalse(any("SIGKILL" in (hh["why"] or "") for c in st["cores"] for hh in c["history"]))

    def test_not_tested_limit_halts(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        nt = eng.Result(eng.Outcome.NOT_TESTED, "killed by SIGKILL")
        h.engine.by_tag["core0-storm"] = [nt] * 4
        st = h.run()
        self.assertEqual(st["phase"], "search")                # kept: `co start` resumes it
        self.assertIn("4 times", st["note"])
        self.assertIn("remove", h.ctx.systemd.calls)
        self.assertEqual(h.values(), [0] * 6)
        # co start resumes and clears the note
        a = cli.build_parser().parse_args(["co", "start"])
        launched = []
        sysfs = fakes.fake_sysfs_cpus(tempfile.mkdtemp())
        co.start(h.ctx, lambda log: Smu(h.t, GRANITE_RIDGE, h.ctx.lock), h.engine, a, lambda: launched.append(1), lambda: True,
                 probe_kw={"sysfs": sysfs})
        st = h.ctx.store.load("co")
        self.assertNotIn("note", st)
        self.assertEqual((st["not_tested"], launched), (0, [1]))
        self.assertEqual(h.run()["phase"], "done")

    def test_suspend_makes_the_step_invalid(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()

        def sleep_now():
            h.ctx.system.suspended += 60
            return None
        h.engine.by_tag["core0-storm"] = [sleep_now]
        st = h.run()
        self.assertEqual(st["result"], FIELD)
        self.assertEqual(st["cores"][0]["history"][0]["value"], FIRST)  # the step was repeated, not recorded
        self.assertEqual(sum(1 for r in h.engine.runs if r["tag"] == "core0-storm"),
                         sum(1 for hh in st["cores"][0]["history"] if hh["kind"] in ("step", "confirm")) + 1)

    def test_stop_request(self):
        """A plain `systemctl stop` (or a shutdown) during a test: CO back to 0, not to the values that passed;
        only `gratwanderung-tune stop` would write 0 otherwise. The next step writes every core's value again."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["core1-storm"] = [Stopped("stop requested")]
        st = h.run()
        self.assertEqual(st["phase"], "search")
        self.assertIsNone(st["testing"])
        self.assertEqual(h.values(), [0] * 6)
        self.assertEqual(st["cores"][1]["history"], [])          # a stop is not a failure
        self.assertIn("CO back to 0 on every core", h.log(3))
        self.assertEqual(h.run()["result"], FIELD)
        storm = [r for r in h.engine.runs if r["tag"] == "core1-storm"][1]
        self.assertEqual(storm["values"][0], FIELD[0] + 5)                  # core 0's value written again

    def test_stop_file_between_steps_sets_co_back_to_0(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.by_tag["core1-storm"] = [lambda: h.ctx.store.set_stop(True)]
        st = h.run()
        self.assertEqual(st["phase"], "search")
        self.assertEqual(h.values(), [0] * 6)
        self.assertIn("STOP file: paused", h.log(3))

    def test_stop_file(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.ctx.store.set_stop(True)
        h.run()
        self.assertEqual(h.engine.runs, [])

    def test_crash_during_step_is_counted_at_next_boot(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["testing"] = fakes.crashed_in(st, "step", core=2, value=-10)
        h.ctx.store.save("co", st)
        h.ctx.system.kernel_log = "kernel: x86/amd: Previous system reset reason [0x02000800]: hardware watchdog timer expired"
        s = h.series()
        self.assertTrue(s.account_crash(st))
        self.assertEqual(st["crashes"], 1)
        self.assertEqual(co.fail_of(st["cores"][2]), -10)
        self.assertIn("hardware watchdog timer expired", st["cores"][2]["history"][-1]["why"])
        self.assertIsNone(st["testing"])

    def test_crash_inside_the_co_write_is_charged_to_the_step(self):
        """The step is recorded before its value is written: a value that crashes the machine at once is counted
        at the next boot, so the same step does not repeat at every boot."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        crashes = []

        def crash(slot, v):
            if slot == 0 and v == FIRST and not crashes:
                crashes.append(v)
                return True
            return False
        h.t.crash_on_write = crash
        st = h.run()
        self.assertEqual((h.crashes, st["crashes"]), (1, 1))
        first = st["cores"][0]["history"][0]
        self.assertEqual((first["value"], first["ok"]), (FIRST, False))
        self.assertIn("machine crashed", first["why"])
        self.assertEqual(st["result"], [FIRST + 1] + FIELD[1:])          # its limit was -25: now one above

    def test_a_crash_inside_a_write_blames_a_core_at_the_value_it_still_had(self):
        """Core 1 is tested at 0, with the others at 0; the step before left every core at its pass (restore). The
        machine resets as core 1 is written. Core 4 was not written yet, still at -35, and the boot log has a machine
        check of core 4's bank: it failed at -35, not at the 0 it was to get (which would make it unstable at stock)."""
        limits = FIELD[:4] + [-35, -2]
        h = Harness(limits, crash_depth=100)
        st = h.new_search()
        for k, c in enumerate(st["cores"]):
            c["search"] = finished(limits[k])
        c1 = st["cores"][1]["search"]
        c1.update({"pass": 0, "fail": -1, "confirmed": None, "tested": []})
        search.extend(c1, co.POSITIVE_TOP)                         # its next test is at 0
        h.ctx.store.save("co", st)
        h.apply_passed(st)
        k, cand, _ = co.next_test(st)
        self.assertEqual((k, cand), (1, 0))
        h.t.crash_on_write = lambda slot, v: slot == fakes.SLOTS_9600X[1] and v == cand
        h.ctx.system.next_boot_log = "\n".join(fakes.mce_lines(4, corrected=False, prefix="Dec 11 kernel: "))
        with self.assertRaises(MachineReset):
            h.series().service()
        t = h.ctx.store.load("co")["testing"]
        self.assertEqual((t["written"], t["before"], t["values"]),
                         (False, co.passed_values(st), [cand if j == 1 else 0 for j in range(6)]))
        st = h.reboot()
        c4 = st["cores"][4]
        self.assertFalse(co.unstable(c4))
        self.assertEqual((co.fail_of(c4), c4["history"][-1]["value"]), (-35, -35))
        self.assertIn("core 4 failed at -35", h.log(3))

    def test_a_write_that_completed_is_recorded(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        seen = []
        h.engine.outcomes = [lambda: seen.append(dict(h.ctx.store.load("co")["testing"])) or PASS]
        h.series().step(st)
        self.assertEqual((seen[0]["written"], seen[0]["before"], seen[0]["values"]),
                         (True, [0] * 6, [FIRST] + [0] * 5))

    def test_a_crash_inside_the_write_of_an_end_test_at_0_does_not_make_the_core_positive(self):
        """Core 5 (limit -2, --margin 3) is to run its end test at 0; the machine resets while the values are written,
        and the boot log names no core. 0 may not have been in effect yet: core 5 is not charged (the crash is
        counted) and the end test is repeated. A machine check of its own bank in the boot log does charge it."""
        for boot_log, positive in (("", False), ("\n".join(fakes.mce_lines(5, corrected=False)), True)):
            h, st = self.end_at_0([])
            h.t.crash_on_write = lambda slot, v: slot == fakes.SLOTS_9600X[0] and v == 0
            h.apply_passed(st)
            h.ctx.system.next_boot_log = boot_log
            with self.assertRaises(MachineReset):
                h.series().service()
            st = h.reboot()
            self.assertEqual(co.unstable(st["cores"][5]), positive, boot_log)
            self.assertEqual(st["crashes"], 1)
            if not positive:
                self.assertIn("core 5 is not charged at 0; the test is repeated", h.log(3))
                self.assertEqual(co.ends_due(st, 3)[0], 5)

    def test_a_crash_inside_the_final_write_charges_a_core_at_the_value_it_still_had(self):
        """Core 5 (limit -2, --margin 3) gets 0 in the final check. The machine resets while the values are written,
        before core 5's slot, and the boot log names core 5: it was still at -2, so it backs off, and does not go
        positive."""
        limits = FIELD[:5] + [-2]
        h = Harness(limits, crash_depth=100)
        st = h.new_search(margin=3)
        for k, c in enumerate(st["cores"]):
            c["search"] = finished(limits[k])
            c["end_passed"] = min(0, limits[k] + 3)
        st.update(phase="final", final_margin=3)
        h.ctx.store.save("co", st)
        h.apply_passed(st)
        h.t.crash_on_write = lambda slot, v: slot == fakes.SLOTS_9600X[0]
        h.ctx.system.next_boot_log = "\n".join(fakes.mce_lines(11, corrected=False))
        with self.assertRaises(MachineReset):
            h.series().service()
        st = h.reboot()
        self.assertFalse(co.unstable(st["cores"][5]))
        self.assertEqual(st["cores"][5]["backoff"], 1)

    def crashed(self, h, st, tag, lines, **testing):
        """The service after a reset that ended the engine run `tag`, whose log holds `lines`. No status file: it is
        not synced while a test runs, and a reset often takes it."""
        t = h.ctx.system.time()
        st["testing"] = dict(testing, boot="an-earlier-boot", t=t, written=True)
        h.ctx.store.save("co", st)
        os.makedirs(h.ctx.paths.logdir, exist_ok=True)
        path = os.path.join(h.ctx.paths.logdir, f"20261211-223947-{tag}.log")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.utime(path, (t + 60, t + 60))
        st = h.ctx.store.load("co")
        h.series().account_crash(st)
        return st

    CRASH_0 = ("23:10:07.161 +00:30:19 PHASE storm on core 0 (cpus 0,6): 3 short processes at a time",
               "23:10:07.779 +00:30:19 !!! STORM PROCESS CRASHED pid=392586 signal=11 (SIGSEGV) cpu=6",
               "23:18:49.988 +00:39:02 HB act= 1/12")

    def final_state(self, h):
        st = h.new_search()
        for k, c in enumerate(st["cores"]):
            c["search"] = finished(FIELD[k])
        st.update(phase="final", final_margin=0)
        return st

    def test_an_error_logged_before_a_reset_names_the_core_in_the_final_check(self):
        """From the field (2026-12-11): a storm process crashed on cpu 6, the machine froze later, and every core moved
        up by 1 because the evidence was only in the engine's log."""
        h = Harness(FIELD, crash_depth=100)
        st = self.crashed(h, self.final_state(h), "final", self.CRASH_0, kind="final", values=list(FIELD))
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1, 0, 0, 0, 0, 0])
        self.assertIn("cpu=6", h.log(5))

    def test_the_core_that_stopped_first_is_named(self):
        """From the field (2026-12-24): the PC froze in the final check, no error named a core, and every core moved up by 1. The
        engine had logged for two more seconds; now it says in that time which CPUs stood still first."""
        silent = "22:58:36.000 +00:14:38 SILENT cpus=3,9 for 0.31 s: their time counters stand still while the other CPUs go on"
        lines = ("22:58:24.501 +00:14:26 PHASE storm (9 short processes at a time, 0 pinned threads busy) mix=heavy", silent,
                 "22:58:36.638 +00:14:39 HB act= 0/12")
        h = Harness(FIELD, crash_depth=100)
        st = self.crashed(h, self.final_state(h), "final", lines, kind="final", values=list(FIELD))
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0, 0, 0, 1, 0, 0])
        self.assertIn("before it, after 879 s, core 3 stopped first (cpu 3, 9), while the others went on",
                      h.log(5))
        h = Harness(FIELD, crash_depth=100)                                   # in the long test: no tests one by one
        st = self.crashed(h, self.final_state(h), "final-together", lines, kind="together", values=list(FIELD))
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0, 0, 0, 1, 0, 0])
        self.assertNotIn("one_by_one", st)
        h = Harness(FIELD, crash_depth=100)                                   # CPUs of two cores at once: no core is known
        st = self.crashed(h, self.final_state(h), "final", [silent.replace("3,9", "3,4")], kind="final", values=list(FIELD))
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1] * 6)

    def test_a_reset_without_a_logged_error_still_moves_every_core(self):
        """No phase names a core, not even one that loads a single core: that would be a guess."""
        for phase in ("storm (24 very short processes at a time, 3 pinned threads busy) mix=heavy",
                      "storm on core 3 (cpus 3,9): 3 very short processes at a time", "single cpu=8 steady mix=fft",
                      "square period=2.0ms duty=21% mix=heavy"):
            h = Harness(FIELD, crash_depth=100)
            lines = (self.CRASH_0[0], f"23:33:00.000 +00:05:48 PHASE {phase}", "23:33:01.132 +00:05:49 HB act= 0/12")
            st = self.crashed(h, self.final_state(h), "final", lines, kind="final", values=list(FIELD))
            self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1] * 6, phase)

    def test_every_run_stops_at_its_first_error(self):
        h = Harness(FIELD)
        h.new_search()
        h.run()
        runs = h.engine.runs + h.engine.aside                       # aside: gentle, heat and the tests of all cores
        self.assertGreater(len({r["tag"] for r in runs}), 20)
        self.assertEqual([r["tag"] for r in runs if not r["stop_on_error"]], [])

    def test_crash_inside_the_final_write_is_charged_to_the_final_check(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        armed = []

        def crash(slot, v):
            if (h.ctx.store.load("co")["testing"] or {}).get("kind") == "final" and not armed:
                armed.append(v)
                return True
            return False
        h.t.crash_on_write = crash
        st = h.run()
        self.assertEqual(st["crashes"], 1)
        self.assertEqual(st["result"], [v + 1 for v in FIELD])             # a freeze backs every core off

    def test_same_boot_is_not_a_crash(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["testing"] = {"kind": "step", "core": 2, "value": -10, "boot": h.ctx.system.boot, "t": 0}
        self.assertTrue(h.series().account_crash(st))
        self.assertEqual(st["crashes"], 0)

    def test_an_error_in_the_middle_of_a_search_sets_co_back_to_0(self):
        """SmuError, EngineError, OSError: the service exits (no Restart=) and the watchdog goes with it, so the CO
        must not stay at the values that passed, nor at the candidate."""
        for error in (eng.EngineError("gratwanderung exited with 4 (tool problem)"), OSError(5, "Input/output error"),
                      co.TuneError("SMU status 0xfe")):
            h = Harness(FIELD, crash_depth=100)
            h.new_search()
            h.engine.by_tag["core1-storm"] = [error]
            with self.assertRaises(type(error)):
                h.series().service()
            st = h.ctx.store.load("co")
            self.assertEqual(co.value(st["cores"][0]), FIELD[0])      # core 0 had passed: it was applied
            self.assertIsNone(st["testing"])
            self.assertEqual(h.values(), [0] * 6, error)

    def test_a_co_that_cannot_be_set_back(self):
        """At the end of a search: said in the log with what helps, and no error hides why the search ended."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        with mock.patch.object(Smu, "apply_values", side_effect=SmuError("SMU status 0xfe")):
            h.series().release(st)
        self.assertIn("could not set CO back to 0 (SMU status 0xfe); reboot to get the BIOS values back", h.log(1))

    def test_a_log_that_cannot_be_written_does_not_leave_the_candidate_applied(self):
        """The CO goes back to 0 before anything else in the error path, even before its log line."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        real = context.Log.__call__

        def call(log, msg):
            if msg.startswith(("TEST core 1", "ERROR")):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(log, msg)
        with mock.patch.object(context.Log, "__call__", call), self.assertRaises(OSError):
            h.series().service()
        self.assertEqual(h.values(), [0] * 6)
        self.assertIsNone(h.ctx.store.load("co")["testing"])          # not taken for a crash at the next boot

    def test_an_error_in_the_hand_over_to_the_shaper_stage_sets_co_back_to_0(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search(chain=True)                            # no options for the stage: begin_from fails
        with self.assertRaisesRegex(co.TuneError, "has no options"):
            h.run()
        self.assertEqual(h.ctx.store.load("co")["phase"], "done")
        self.assertEqual(h.values(), [0] * 6)

    def test_another_machine_halts_the_search(self):
        """A CPU swapped between two boots: the stored core->slot map is not used at all. A note, and the
        service ends; no test runs, no crash is counted, and nothing is written to the SMU (after a power cycle the
        BIOS values are in effect; the stored map is not this CPU's)."""
        def eight_cores(h):
            h.sysfs = fakes.fake_sysfs_cpus(tempfile.mkdtemp(), cores=fakes.smt_cores(8))

        def raphael(h):
            st = h.ctx.store.load("co")
            st["platform"] = RAPHAEL.name
            h.ctx.store.save("co", st)

        def two_ccds(h):
            st = h.ctx.store.load("co")
            st["slots"] = [0, 1, 4, 8, 9, 12]
            h.ctx.store.save("co", st)
        for change, why in ((eight_cores, "Linux shows the cores"), (raphael, "this CPU is Granite Ridge"),
                            (two_ccds, "this CPU has 1 CCD(s), the series started on 2")):
            h = Harness(FIELD, crash_depth=100)
            st = h.new_search()
            st["testing"] = fakes.crashed_in(st, "step", core=2, value=-10)
            h.ctx.store.save("co", st)
            change(h)
            h.t.values = {0: -7}
            h.series().service()
            st = h.ctx.store.load("co")
            self.assertIn("not the machine the series started on", st["note"])
            self.assertIn(why, st["note"])
            self.assertEqual((st["phase"], st["crashes"], st["cores"][2]["history"]), ("search", 0, []))
            self.assertEqual(h.engine.runs, [])
            self.assertEqual(h.t.values.get(0), -7)                         # untouched: no write at all
            self.assertIn("remove", h.ctx.systemd.calls)
            self.assertIn("start over with --fresh", h.log(2))


class StartCase(unittest.TestCase):
    """What the tests of `co start` need, here and in test_plan.py."""

    def setUp(self):
        self.h = Harness(FIELD, crash_depth=100)
        self.sysfs = fakes.fake_sysfs_cpus(tempfile.mkdtemp())
        self.launched = []

    def args(self, **kw):
        a = cli.build_parser().parse_args(["co", "start"])
        self.assertLessEqual(set(kw), set(vars(a)))
        return argparse.Namespace(**{**vars(a), **kw})

    def start(self, **kw):
        h = self.h
        co.start(h.ctx, lambda log: Smu(h.t, GRANITE_RIDGE, h.ctx.lock, log), h.engine, self.args(**kw),
                 lambda: self.launched.append(1), lambda: False, probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})


class Start(StartCase):
    def test_new_search(self):
        self.start(known_fail="-42,-48,-42,-26,-49,-49")
        st = self.h.ctx.store.load("co")
        self.assertEqual((st["phase"], st["slots"], st["cpus"]), ("search", fakes.SLOTS_9600X, fakes.CORES_9600X))
        self.assertEqual(st["params"]["floor"], -50)
        self.assertEqual([co.fail_of(c) for c in st["cores"]], [-42, -48, -42, -26, -49, -49])
        self.assertEqual(st["params"]["plan"], plan.built_in("zen5"))
        self.assertEqual(set(st["params"]), {"floor", "co_min", "plan", "margin", "chain", "stage2"})
        self.assertEqual(self.launched, [1])
        self.assertEqual(self.h.ctx.store.active(), "co")
        self.assertEqual(self.h.values(), [0] * 6)            # the write test left everything at 0
        log = self.h.log(100)
        self.assertIn("write test passed", log)
        self.assertIn("no hardware watchdog", log)
        self.assertIn("curve start", log)                    # Ryzen 9000: the Curve Shaper stage is pointed out
        self.assertIn("run `sudo gratwanderung ram` first (recommended, not required", log)
        self.assertEqual(self.h.run()["result"], FIELD)

    def test_the_plan_of_a_ryzen_7000(self):
        h = self.h
        h.ctx.system.cpuinfo_text = fakes.cpuinfo("AMD Ryzen 5 7600X 6-Core Processor", 25, 97)
        h.t.smn[fakes.CORE_FUSE[20]] = h.t.smn[fakes.CORE_FUSE[23]]            # the same cores, at Raphael's address
        co.start(h.ctx, lambda log: Smu(h.t, RAPHAEL, h.ctx.lock, log), h.engine, self.args(),
                 lambda: self.launched.append(1), lambda: False, probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})
        self.assertEqual(h.ctx.store.load("co")["params"]["plan"], plan.built_in("zen4"))
        self.assertNotIn("curve start", h.log())                       # no Curve Shaper there

    def test_bad_parameters(self):
        for kw in ({"margin": -1}, {"floor": -60}, {"floor": 0}, {"known_fail": "-42,x"}, {"loads": "strom"},
                   {"plan": "nothing"}):
            with self.assertRaises(co.TuneError, msg=kw):
                self.start(**kw)
        self.assertIsNone(self.h.ctx.store.load("co"))

    def test_fresh_while_running_is_refused(self):
        st = self.h.new_search()
        st["cores"][0]["history"].append({"value": FIRST, "ok": True, "kind": "step", "why": None})
        self.h.ctx.store.save("co", st)
        with self.assertRaisesRegex(co.TuneError, "stop it first"):
            self.start(fresh=True)
        self.h.ctx.store.set_stop(True)
        self.start(fresh=True)
        self.assertEqual(self.h.ctx.store.load("co")["cores"][0]["history"], [])

    def test_the_ram_note_only_for_a_new_search(self):
        """A resume does not repeat it; a refused start does not print it."""
        with self.assertRaises(co.TuneError):
            self.start(floor=-60)
        self.assertNotIn("gratwanderung ram", self.h.log(50))
        self.h.new_search()
        self.start(margin=1)
        self.assertNotIn("gratwanderung ram", self.h.log(50))

    def test_resume_with_new_margin(self):
        self.h.new_search()
        self.start(margin=3)
        st = self.h.ctx.store.load("co")
        self.assertEqual((st["params"]["margin"], st["final_margin"]), (3, 3))
        self.assertIn("final check margin set to +3", self.h.log(10))
        self.assertIn("stop", self.h.ctx.systemd.calls)       # the service was stopped before the edit

    def test_resume_refuses_a_bad_option_before_it_stops_anything(self):
        self.h.new_search()
        with self.assertRaisesRegex(co.TuneError, "--margin must be 0 or more"):
            self.start(margin=-1)
        self.assertEqual(self.h.ctx.systemd.calls, [])

    def test_an_unfinished_search_keeps_its_floor_and_its_known_values(self):
        """An option that the search under way cannot take is refused by name; the value it has already is none."""
        known = "-42,-48,-42,-26,-49,-49"
        self.start(known_fail=known)
        before = self.h.ctx.store.load("co")
        other = known.replace("-42", "-41")
        for kw, named in (({"floor": -45}, "leave out --floor to"), ({"known_fail": other}, "leave out --known-fail to"),
                          ({"floor": -45, "known_fail": other}, "leave out --floor, --known-fail to")):
            with self.assertRaisesRegex(co.TuneError, f"an unfinished CO search keeps .*{named}.*co start --fresh"):
                self.start(**kw)
        self.assertEqual((self.h.ctx.store.load("co"), self.launched), (before, [1]))
        self.start(floor=-50, known_fail=known)
        self.assertEqual(self.launched, [1, 1])

    def test_a_start_command_on_a_search_that_runs_restarts_nothing(self):
        """`co start` once more while the service runs a test: a restart would end that test, and it would begin again. A
        search that halted is resumed as before."""
        self.start()
        self.h.ctx.systemd.active = True
        before = self.h.ctx.store.load("co")
        self.start()
        self.assertEqual((self.launched, self.h.ctx.systemd.calls, self.h.ctx.store.load("co")), ([1], [], before))
        self.assertIn("the search is running: nothing to resume, and nothing was changed", self.h.log(3))
        with fakes.changed_state(self.h.ctx, "co") as st:
            st["note"] = "halted, for this test"
        self.start()
        self.assertEqual((self.launched, self.h.ctx.systemd.calls), ([1, 1], ["stop"]))
        self.assertNotIn("note", self.h.ctx.store.load("co"))

    def test_a_resume_on_another_machine_is_refused(self):
        st = self.h.new_search()
        st["cpus"] = fakes.smt_cores(8)[:6]
        self.h.ctx.store.save("co", st)
        self.h.ctx.store.set_stop(True)
        with self.assertRaisesRegex(co.TuneError, "started on another machine.*co start --fresh"):
            self.start(margin=3)
        self.assertEqual((self.h.ctx.systemd.calls, self.launched), ([], []))
        self.assertEqual(self.h.ctx.store.load("co")["params"]["margin"], 0)

    def finished_search(self, **params):
        """A search that ran to its end, then a reboot (the CO is at the BIOS values, 0)."""
        self.h.new_search(**params)
        st = self.h.run()
        self.assertEqual(st["phase"], "done")
        self.h.ctx.system.new_boot()
        self.h.engine.runs.clear()
        return st

    def test_a_search_over_a_finished_one_counts_its_own_memory_errors(self):
        """The finished search had one one-bit memory error. In the search over it the first such error is repeated like
        every first one: the old one does not make it the second, which halts."""
        self.finished_search()
        with fakes.changed_state(self.h.ctx, "co") as st:
            st["memory_errors"] = [{"t": 0, "bit": 41, "lane": 9, "cpu": 11, "during": "core 0 at -25"}]
        self.start(cores="3")
        self.assertEqual(self.h.ctx.store.load("co")["memory_errors_seen"], 1)
        self.h.engine.outcomes = [MemoryErrors.word(None, "ba473318ec6ebe77", "ba473118ec6ebe77")]
        st = self.h.run()
        self.assertEqual((st["phase"], st.get("note"), len(st["memory_errors"])), ("done", None, 2))

    def test_cores_reopens_only_those_cores(self):
        old = self.finished_search()
        old_bytes = fakes.read_bytes(self.h.ctx.paths.state("co"))
        self.h.engine.limits = FIELD[:3] + [-20] + FIELD[4:]          # core 3 got worse since
        self.start(cores="3,5")
        self.assertEqual(self.launched, [1])
        self.assertEqual(list(self.archived().values()), [old_bytes])  # archived as every replace does
        st = self.h.ctx.store.load("co")
        self.assertEqual((st["phase"], st["reopened"], st["crashes"]), ("search", [3, 5], 0))
        self.assertNotIn("result", st)
        for k in (3, 5):
            self.assertEqual(st["cores"][k], {"search": search.new(-50, 0), "history": []})
        for k in (0, 1, 2, 4):
            self.assertEqual(st["cores"][k], old["cores"][k])           # search, history and end test kept
        self.assertEqual(co.prior_for(st, 3), search.Prior(-27, co.PRIOR_SIGMA))      # from the others
        text = "\n".join(co.status_lines(st, self.h.ctx.system.boot))
        self.assertIn("re-search of core(s) 3, 5 (--cores)", text)
        log = self.h.log(60)
        self.assertIn("core(s) 0, 1, 2, 4 keep their results [-25 -29 -18 -35]", log)
        self.assertIn("write test passed", log)                        # the core map was checked again
        self.assertIn("sudo gratwanderung ram", log)
        st = self.h.run()
        self.assertEqual(st["result"], FIELD[:3] + [-20] + FIELD[4:])

        def whose(tag):                 # "core3-storm-full-gemm" -> "core3", "final-core3-alone" -> "final-core3"
            parts = tag.split("-")
            return "-".join(parts[:2 if parts[0] == "final" and parts[1:2] and parts[1].startswith("core") else 1])
        self.assertEqual({whose(r["tag"]) for r in self.h.engine.runs}, {"core3", "core5", "final-core3", "final-core5", "final"})

    def test_final_only_runs_the_tests_of_all_cores_again(self):
        """`--final-only` over a finished search: every core keeps its result, no core is tested alone, and the values of all
        cores together are found from there."""
        old = self.finished_search()
        self.h.engine.runs.clear()
        self.h.engine.aside.clear()
        self.h.engine.allcore = [-25, -29, -16, -25, -35, -38]                             # core 2 holds less with all loaded
        shorter = fakes.co_plan(together={"minutes": 30}, jump={"minutes_per_core": 2}, join={"minutes_per_core": 3})
        self.start(final_only=True, plan=fakes.plan_file(shorter))
        st = self.h.ctx.store.load("co")
        self.assertEqual((st["phase"], st["reopened"], st["crashes"], co.test_of(st, "together")["minutes"]),
                         ("search", [], 0, 30))
        self.assertEqual([c["search"] for c in st["cores"]], [c["search"] for c in old["cores"]])
        self.assertFalse({"result", "join_passed", "jump_passed", "together_passed"} & set(st))
        self.assertEqual(len(self.archived()), 1)
        self.assertIn("only the tests of all cores together (--final-only); every core keeps its result of the search started",
                      "\n".join(co.status_lines(st, self.h.ctx.system.boot)))
        self.assertIn(f"every core keeps its result, {co.fmt(old['result'])}: the join test (18 min), the jump test (12 min), "
                      f"the long test of all cores (30 min), then the final check", self.h.log(5))
        st = self.h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", self.h.engine.allcore))
        self.assertEqual([r["tag"] for r in self.h.engine.runs], ["final"])
        self.assertEqual([r["seconds"] for r in self.h.engine.aside if r["tag"] == "final-join"], [540] * 4)      # core 2: twice
        self.assertEqual([r["seconds"] for r in self.h.engine.aside if r["tag"] == "final-jump"], [720])
        self.assertEqual(sum(r["tag"] == "final-together" for r in self.h.engine.aside), loads.together_runs(30, 10))

    def test_final_only_refused(self):
        with self.assertRaisesRegex(co.TuneError, "--final-only goes on from a finished search, and there is none"):
            self.start(final_only=True)
        self.h.new_search()
        self.h.ctx.store.set_stop(True)
        with self.assertRaisesRegex(co.TuneError, "not finished .phase search.: --final-only goes on from a finished search"):
            self.start(final_only=True)
        self.h.ctx.store.set_stop(False)
        self.finished_search()
        for kw, text in (({"cores": "1"}, "searches no core again"), ({"fresh": True}, "--fresh starts a whole new search"),
                         ({"loads": "storm"}, "--final-only tests no core alone"),
                         ({"known_fail": "-1,-1,-1,-1,-1,-1"}, "with --final-only")):
            with self.assertRaisesRegex(co.TuneError, text):
                self.start(final_only=True, **kw)
        self.assertEqual(self.launched, [])

    def weak_to(self, k, storm, limit):
        """Core k holds less under the load with these fixed storm parameters."""
        e, real = self.h.engine, self.h.engine.margin

        def margin(core, v, single, phases):
            return v - limit if core == k and e.runs[-1]["fixed_storm"] == storm else real(core, v, single, phases)
        e.margin = margin

    def test_loads(self):
        """`--loads`: every load has the whole length of a test, the one that failed a core goes first on it, and the limit
        of a core is where its hardest load stops failing."""
        self.weak_to(3, "2,0,fma,mb=256", -20)
        self.start(loads="storm,storm-fma-mem256")
        self.assertEqual(co.loads_of(self.h.ctx.store.load("co")), ["storm", "storm-fma-mem256"])
        self.assertIn("new CO search, plan zen5: short minutes=2 loads=storm,storm-fma-mem256; long minutes=30 ",
                      self.h.log(5))
        st = self.h.run()
        self.assertEqual(st["result"], [*FIELD[:3], -20, *FIELD[4:]])
        runs = [(r["tag"], round(r["seconds"] / 60)) for r in self.h.engine.runs]
        self.assertEqual(runs[:2], [("core0-storm", 2), ("core0-storm-fma-mem256", 2)])
        long = [t for t in runs if t[0].startswith("core3-") and t[1] == 30]
        self.assertEqual(long[-2:], [("core3-storm-fma-mem256", 30), ("core3-storm", 30)])      # it had failed there
        end = [t for t in runs if t[0].startswith("final-core0-")]
        hot = [(f"final-core0-{x.name}", minutes) for x, minutes in loads.hot_parts(END_HOT_CYCLES)]
        self.assertEqual(end, [*hot, ("final-core0-storm", 17), ("final-core0-storm-fma-mem256", 17), ("final-core0-alone", 3)])
        text = "\n".join(co.status_lines(st, self.h.ctx.system.boot))
        self.assertIn("settings: plan zen5: short minutes=2 loads=storm,storm-fma-mem256; long minutes=30 "
                      "loads=storm,storm-fma-mem256 hot-storms=4; end minutes=20 loads=storm,storm-fma-mem256 hot-storms=8; "
                      "join minutes-per-core=10 mixes=fft,all; jump minutes-per-core=10 mixes=all; together minutes=75 "
                      "load=full-bigmul seconds=10; final rounds=3 hours=1; freeze minutes=15 others-lift=1; floor -50; "
                      "margin +0", text)
        self.assertIn("for 4 min", self.h.log(500))                     # 2 loads of 2 minutes
        self.assertIn("(load storm-fma-mem256)", text)

    def test_a_crash_is_charged_with_the_load_that_ran(self):
        self.h.engine.crash_depth = 0
        self.weak_to(3, "2,0,fma,mb=256", -20)
        self.start(loads="storm,storm-fma-mem256")
        st = self.h.run()
        self.assertEqual(st["result"][3], -20)
        loads_ = {h["load"] for h in st["cores"][3]["history"] if not h["ok"] and h["value"] >= -25}
        self.assertEqual(loads_, {"storm-fma-mem256"})

    def test_an_unfinished_search_keeps_its_loads(self):
        self.h.new_search()
        self.h.ctx.store.set_stop(True)
        with self.assertRaisesRegex(co.TuneError, r"keeps the loads of .* \(short storm; long storm\).*--fresh"):
            self.start(loads="storm,switch")
        with self.assertRaisesRegex(co.TuneError, "unknown load.s. nope; the loads are: storm, "):
            self.start(loads="nope")
        self.assertEqual(self.launched, [])
        self.start(loads="storm")
        self.assertEqual(self.launched, [1])

    def test_cores_keeps_the_margin_and_the_floor(self):
        """A re-search without these options goes on with those of the finished search: its result goes into the BIOS."""
        self.finished_search(margin=2, floor=-45)
        self.start(cores="3")
        p = self.h.ctx.store.load("co")["params"]
        self.assertEqual((p["margin"], p["floor"]), (2, -45))
        self.assertEqual(self.h.run()["result"], [v + 2 for v in FIELD])

    def test_final_only_needs_every_core_s_result(self):
        """A search that stopped at a limit of its own, before core 2 was finished."""
        self.finished_search()
        st = self.h.ctx.store.load("co")
        st["cores"][2]["search"] = located(-18)
        st.update(phase="aborted", note="stopped")
        self.h.ctx.store.save("co", st)
        with self.assertRaisesRegex(co.TuneError, "--final-only needs a result for every core"):
            self.start(final_only=True)
        self.assertEqual((self.launched, self.h.ctx.store.load("co")), ([], st))

    def test_cores_with_other_loads(self):
        """What `rank` advises after a finished search: only the cores that need them are searched with the new loads."""
        self.finished_search()
        self.weak_to(3, "2,0,fma,mb=256", -20)
        self.start(cores="3", loads="storm,storm-fma-mem256")
        self.assertIn("core(s) 3: they are searched again with storm, storm-fma-mem256", self.h.log(5))
        st = self.h.run()
        self.assertEqual(st["result"], [*FIELD[:3], -20, *FIELD[4:]])
        self.assertEqual({r["tag"].split("-")[0] for r in self.h.engine.runs} - {"final"}, {"core3"})

    def test_cores_refused(self):
        with self.assertRaisesRegex(co.TuneError, "there is none"):
            self.start(cores="3")
        self.h.new_search()
        with self.assertRaisesRegex(co.TuneError, "not finished.*Resume it.*--fresh"):
            self.start(cores="3")                                      # a running search: its resume is the way
        self.h.ctx.store.set_stop(True)
        with self.assertRaisesRegex(co.TuneError, "not finished"):
            self.start(cores="3")                                      # paused: the same
        self.assertEqual((self.h.ctx.systemd.calls, self.launched), ([], []))
        self.h = Harness(FIELD, crash_depth=100)
        self.finished_search()
        for kw, why in (({"cores": "6"}, "core numbers from 0 to 5"),
                        ({"cores": "3,x"}, "--cores takes core numbers"),
                        ({"cores": ""}, "--cores takes core numbers"),
                        ({"cores": "3", "fresh": True}, "do not go together"),
                        ({"cores": "3", "known_fail": "-30,-30,-30,-30,-30,-30"}, "leave it out with --cores"),
                        ({"cores": "3", "margin": -1}, "--margin")):
            with self.assertRaisesRegex(co.TuneError, why, msg=kw):
                self.start(**kw)
        self.assertEqual(self.h.ctx.store.load("co")["phase"], "done")
        self.assertEqual((self.archived(), self.launched), ({}, []))

    def test_cores_checks_the_machine(self):
        self.finished_search()
        st = self.h.ctx.store.load("co")
        st["cpus"] = fakes.smt_cores(8)[:6]
        self.h.ctx.store.save("co", st)
        with self.assertRaisesRegex(co.TuneError, "started on another machine"):
            self.start(cores="3")
        self.h = Harness(FIELD, crash_depth=100)
        self.finished_search()
        self.h.ctx.system.chassis = 10
        with self.assertRaisesRegex(co.TuneError, "no Curve Optimizer writes on a notebook"):
            self.start(cores="3")

    def test_cores_needs_co_0_and_the_same_core_map(self):
        self.finished_search()
        self.h.t.values = {fakes.SLOTS_9600X[2]: -10}                  # a result entered in the BIOS
        with self.assertRaisesRegex(co.TuneError, "not all 0"):
            self.start(cores="3")
        self.h.t.values = {}
        st = self.h.ctx.store.load("co")
        st["slots"] = [0, 1, 2, 5, 6, 7]
        self.h.ctx.store.save("co", st)
        with self.assertRaisesRegex(co.TuneError, r"another CPU .*slots \[0, 1, 4, 5, 6, 7\], the series started with \[0, 1, 2"):
            self.start(cores="3")
        self.assertEqual(self.h.ctx.store.load("co")["phase"], "done")

    def archived(self):
        d = self.h.ctx.paths.archive
        return {n: fakes.read_bytes(os.path.join(d, n)) for n in sorted(os.listdir(d))} if os.path.isdir(d) else {}

    def test_a_new_search_archives_the_finished_one(self):
        """`co start` over a finished search: the old result is archived byte for byte, then a new search begins."""
        self.h.new_search()
        self.assertEqual(self.h.run()["phase"], "done")
        old = fakes.read_bytes(self.h.ctx.paths.state("co"))
        self.h.ctx.system.new_boot()
        self.start()
        arch = self.archived()
        self.assertEqual(list(arch.values()), [old])
        name = next(iter(arch))
        self.assertRegex(name, r"^co-\d{4}-\d\d-\d\d-\d{6}-done\.json$")
        st = self.h.ctx.store.load("co")
        self.assertEqual((st["phase"], st["cores"][0]["history"]), ("search", []))
        self.assertIn(os.path.join(self.h.ctx.paths.archive, name), self.h.log(50))
        self.assertEqual(self.h.ctx.store.newest_archived(), (os.path.join(self.h.ctx.paths.archive, name), 1))

    def test_fresh_archives_the_running_search(self):
        self.h.new_search()
        old = fakes.read_bytes(self.h.ctx.paths.state("co"))
        self.h.ctx.store.set_stop(True)
        self.start(fresh=True)
        arch = self.archived()
        self.assertEqual(list(arch.values()), [old])
        self.assertTrue(next(iter(arch)).endswith("-search.json"))

    def test_an_unreadable_state_is_archived_too(self):
        os.makedirs(self.h.ctx.paths.var, exist_ok=True)
        with open(self.h.ctx.paths.state("co"), "w") as f:
            f.write("{broken")
        self.start(fresh=True)
        arch = self.archived()
        self.assertEqual(list(arch.values()), [b"{broken"])
        self.assertTrue(next(iter(arch)).endswith("-unreadable.json"))


    def test_a_search_that_an_older_version_stopped_at_the_default_test_goes_on(self):
        """As on a Ryzen 9 9950X: the version before stopped at the eighth failed end test of one core, seven of them in the
        default test. `--final-only` goes on from there: the cores keep their values, that core's end test begins with the
        default test, and no number of failures stops the search."""
        self.finished_search()
        with fakes.changed_state(self.h.ctx, "co") as st:
            st.pop("result")
            st.update(phase="aborted", note="core 2 failed the end test 8 times")
            c = st["cores"][2]
            c.pop("end_passed")
            c.update(backoff=8, end_tries=8)
            c["history"] += [{"value": FIELD[2] + n, "ok": False, "kind": "end", "why": "x",
                              "load": "alone" if n else "storm-full"} for n in range(8)]
            for k in (3, 4, 5):
                st["cores"][k].pop("end_passed")                       # their end tests had not run yet
        self.h.engine.by_tag["final-core2-alone"] = [fail(None)] * 2       # it fails twice more
        self.h.engine.by_tag["final-core2-storm"] = [fail(None)]           # and then once in a load
        self.start(final_only=True)
        st = self.h.run()
        self.assertEqual((st["phase"], st.get("note")), ("done", None))
        self.assertEqual(st["result"], [*FIELD[:2], FIELD[2] + 11, *FIELD[3:]])
        ends = [r["tag"] for r in self.h.engine.runs if r["tag"].startswith("final-core")]
        self.assertEqual(ends[:3], ["final-core2-alone"] * 3)               # first, at -10, -9 and -8
        self.assertEqual({t.split("-")[1] for t in ends}, {"core2", "core3", "core4", "core5"})     # cores 0 and 1 had passed
        self.assertNotIn("end_tries", st["cores"][2])                       # the old count is gone

    def test_the_running_time_of_a_start(self):
        """A new search has run for as long as its start command took: the checks before the service belong to it. It does
        not count before the service has it, so a start whose service does not come up leaves nothing running. A search over a
        finished one is a search of its own: what the old one ran stays with the archived state."""
        h = self.h

        def start(launch, **kw):
            co.start(h.ctx, lambda log: Smu(h.t, GRANITE_RIDGE, h.ctx.lock, log), h.engine, self.args(**kw), launch,
                     lambda: False, probe_kw={"sysfs": self.sysfs, "sleep": h.ctx.system.sleep})

        def no_service():
            raise co.TuneError("systemctl failed")

        t0 = h.ctx.system.time()
        with self.assertRaisesRegex(co.TuneError, "systemctl failed"):
            start(no_service)
        checks = h.ctx.system.time() - t0
        self.assertGreater(checks, 0)                                      # the probe waited on the fake clock
        st = h.ctx.store.load("co")
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("search", checks, None))
        h.ctx.system.clock += 500                                          # nothing runs: nothing counts
        self.assertEqual(runtime.run_seconds(h.ctx.store.load("co"), h.ctx.system.time()), checks)
        t1 = h.ctx.system.time()
        st = h.run()
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("done", checks + h.ctx.system.time() - t1, None))
        with fakes.changed_state(h.ctx, "co") as st:
            st.update(run_s=5000.0, run_partial=1.0)
        h.ctx.system.new_boot()
        h.ctx.system.clock += 3600
        t2 = h.ctx.system.time()
        start(lambda: None, cores="3")
        st = h.ctx.store.load("co")
        self.assertEqual((st["run_s"], st["run_from"], "run_partial" in st), (h.ctx.system.time() - t2, None, False))
        self.assertGreater(st["run_s"], 0)
        old, = (json.loads(b) for b in self.archived().values())
        self.assertEqual((old["run_s"], old["run_partial"], old["phase"]), (5000.0, 1.0, "done"))


class LightLoadFirst(unittest.TestCase):
    """Before the first storm at a new value: 2 s of light code on the core (loads.GENTLE)."""

    def test_every_short_test_begins_with_it(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.run()
        gentle = [r for r in h.engine.aside if r["tag"].endswith("-gentle")]
        short = [r for r in h.engine.runs if r["seconds"] == fakes.SHORT_MINUTES * 60]
        self.assertEqual([(r["tag"].split("-")[0], r["values"]) for r in gentle],
                         [(r["tag"].split("-")[0], r["values"]) for r in short])
        self.assertEqual({(r["seconds"], r["phases"], r["mix"], r["stop_on_error"]) for r in gentle},
                         {(2, ("steady",), "light", True)})

    def test_a_failure_in_it_counts_and_saves_the_storm(self):
        h = Harness(FIELD, crash_depth=3)
        h.engine.gentle_depth = 3           # as deep as a storm needs to reset the PC: the light load finds it first
        h.new_search()
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", FIELD))
        self.assertEqual(st["crashes"], 0)
        self.assertIn("gentle", {e.get("load") for c in st["cores"] for e in c["history"] if not e["ok"]})


class LoadOrder(unittest.TestCase):
    """The loads of a test, the one that failed the core last first (loads.first_to_fail). A failure in a storm on a hot CPU
    does not count for it, also when that storm has the name of one of the loads: on a hot CPU it is another test."""

    NAMES = ["storm", "storm-full"]

    def search(self):
        """A search with the two default loads whose short tests are done: the long tests begin with core 0."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search(changes={"loads": self.NAMES})
        all_located(st, FIELD)
        h.ctx.store.save("co", st)
        return h

    @staticmethod
    def whole(h, prefix, seconds):
        """The loads of the runs with this tag prefix that were asked to run this long, in their order."""
        return [r["tag"][len(prefix):] for r in h.engine.runs if r["tag"].startswith(prefix) and r["seconds"] == seconds]

    @staticmethod
    def failures(st, k):
        return [(h["value"], h["kind"], h.get("load"), h.get("hot", False)) for h in st["cores"][k]["history"] if not h["ok"]]

    def test_first_to_fail(self):
        cool = {"value": -30, "ok": False, "kind": "step", "why": "x", "load": "storm-full"}
        hot = dict(cool, value=-28, kind="confirm", hot=True)
        order = loads.first_to_fail
        self.assertEqual(order(self.NAMES, []), self.NAMES)
        self.assertEqual(order(self.NAMES, [cool]), ["storm-full", "storm"])
        self.assertEqual(order(self.NAMES, [hot]), self.NAMES)
        self.assertEqual(order(self.NAMES, [cool, hot]), ["storm-full", "storm"])           # what it failed cool still counts
        self.assertEqual(order(self.NAMES, [dict(cool, load="storm"), hot, hot]), self.NAMES)
        self.assertEqual(order(self.NAMES, [dict(hot, ok=True), dict(cool, ok=True)]), self.NAMES)      # a pass says nothing
        # the search of 2026-12-19: core 1 had failed three short tests in `storm` and two hot storms of `storm-full`
        core1 = [dict(cool, value=v, load="storm") for v in (-38, -31, -30)] + [dict(hot, value=v) for v in (-29, -28)]
        self.assertEqual(order(self.NAMES, core1), self.NAMES)
        self.assertEqual(order(self.NAMES, [dict(h, hot=False) for h in core1]), ["storm-full", "storm"])     # as it ran then
        # core 5 had failed short tests in `storm-full`: its tests go on beginning with it
        core5 = [dict(cool, value=-44, load="storm"), dict(cool, value=-41), dict(cool, value=-39), dict(hot, value=-38)]
        self.assertEqual(order(self.NAMES, core5), ["storm-full", "storm"])

    def test_a_failure_in_a_hot_storm_does_not_set_the_order_of_the_loads(self):
        h = self.search()
        long = fakes.LONG_MINUTES * 60
        # `core0-storm-full` runs first as hot storm no. 2 of the long test of core 0: an error there, and for core 2 a reset
        h.engine.by_tag["core0-storm-full"] = [fail(0)]
        h.engine.by_tag["core2-storm-full"] = [MachineReset()]
        # core 1 passes its hot storms no. 2 and 4 and fails the cool `storm-full` of the same long test
        h.engine.by_tag["core1-storm-full"] = [None, None, fail(1)]
        st = h.run()
        self.assertEqual(st["result"], [FIELD[0] + 1, FIELD[1] + 1, FIELD[2] + 1, *FIELD[3:]])
        self.assertEqual(h.crashes, 1)
        self.assertEqual(self.failures(st, 0), [(FIELD[0], "confirm", "storm-full", True)])
        self.assertEqual(self.failures(st, 2), [(FIELD[2], "confirm", "storm-full", True)])
        self.assertEqual(self.failures(st, 1), [(FIELD[1], "confirm", "storm-full", False)])
        self.assertEqual(self.whole(h, "core0-", long), self.NAMES)                 # one step up: the order as given
        self.assertEqual(self.whole(h, "core2-", long), self.NAMES)
        self.assertEqual(self.whole(h, "core1-", long), [*self.NAMES, "storm-full", "storm"])      # what it failed cool, first
        for k in range(6):                                                           # the end tests keep these orders
            first = "storm-full" if k == 1 else "storm"
            self.assertEqual(self.whole(h, f"final-core{k}-", 1000)[0], first, k)

    def test_the_end_test_too(self):
        h = self.search()
        h.engine.by_tag["final-core3-storm-full"] = [fail(3)]                        # hot storm no. 2 of its end test
        st = h.run()
        self.assertEqual(st["result"], [*FIELD[:3], FIELD[3] + 1, *FIELD[4:]])
        self.assertEqual(self.failures(st, 3), [(FIELD[3], "end", "storm-full", True)])
        self.assertEqual(self.whole(h, "final-core3-", 1000), self.NAMES)            # the end test one step up


    def test_the_default_test_runs_first_once_it_failed_an_end_test(self):
        """An error and a reset in the default test on the core alone: from then on it runs before the storms on a hot CPU
        and the loads of that core's end test, and each such failure costs its own time only."""
        h = self.search()
        h.engine.by_tag["final-core2-alone"] = [fail(None), MachineReset()]
        st = h.run()
        self.assertEqual((st["phase"], h.crashes), ("done", 1))
        self.assertEqual(st["result"], [*FIELD[:2], FIELD[2] + 2, *FIELD[3:]])
        self.assertEqual(self.failures(st, 2), [(FIELD[2], "end", "alone", False), (FIELD[2] + 1, "end", "alone", False)])
        hot = [x.name for x, _ in loads.hot_parts(END_HOT_CYCLES)]
        tags = [r["tag"][len("final-core2-"):] for r in h.engine.runs if r["tag"].startswith("final-core2-")]
        self.assertEqual(tags, [*hot, *self.NAMES, "alone",          # as every first end test
                                "alone",                             # one step up: nothing else ran before the reset
                                "alone", *hot, *self.NAMES])         # and at the value that passed
        self.assertEqual(self.whole(h, "final-core3-", 1000), self.NAMES)            # the other cores as before
        self.assertEqual([r["tag"] for r in h.engine.runs if r["tag"].startswith("final-core3-")][-1], "final-core3-alone")
        lines = [x for x in h.log().splitlines() if "END TEST core 2" in x]
        self.assertEqual(len(lines), 3)
        self.assertNotIn("first the default test", lines[0])
        for line in lines[1:]:
            self.assertIn("first the default test on this core, which failed it last (16.7 min), then 8 storms on a hot CPU "
                          "(18.7 min), then 33.3 min", line)
        alone = [r["seconds"] for r in h.engine.runs if r["tag"] == "final-core2-alone"]
        self.assertEqual([round(s) for s in alone], [200, 1000, 1000])       # a load's time once it has failed the core
        self.assertEqual({round(r["seconds"]) for r in h.engine.runs if r["tag"] == "final-core3-alone"}, {200})

    def test_no_number_of_failures_stops_an_end_test(self):
        """One core of a Ryzen 9 9950X failed the default test at eight values and more, far above the limit of its loads, and
        the search stopped at the eighth. Now a core moves up as often as its end test fails, in that part or in a load."""
        h = self.search()
        n = 11
        h.engine.by_tag["final-core4-alone"] = [fail(None)] * n
        st = h.run()
        self.assertEqual((st["phase"], st.get("note")), ("done", None))
        self.assertEqual(st["result"], [*FIELD[:4], FIELD[4] + n, FIELD[5]])
        tags = [r["tag"] for r in h.engine.runs]
        self.assertEqual(tags.count("final-core4-alone"), n + 1)
        # the loads ran at the first value and at the last, the default test for a load's time from its second run on
        self.assertEqual(self.whole(h, "final-core4-", 1000), [*self.NAMES, *["alone"] * n, *self.NAMES])
        self.assertEqual(st["cores"][4]["backoff"], n)
        h = self.search()
        h.engine.by_tag["final-core4-storm"] = [fail(None)] * n
        st = h.run()
        self.assertEqual((st["phase"], st.get("note")), ("done", None))
        self.assertEqual(st["result"], [*FIELD[:4], FIELD[4] + n, FIELD[5]])

    def test_a_reset_while_the_values_are_written_is_no_failure_of_the_default_test(self):
        """The default test runs first, and the machine resets inside the write before it: no part had begun. The history
        names no load for that failure: it is not one that the default test found."""
        h = self.search()
        st = h.ctx.store.load("co")
        st["cores"] = end_passed(FIELD)
        st["phase"] = "final"
        st["cores"][2].pop("end_passed")
        st["cores"][2]["history"].append({"value": FIELD[2], "ok": False, "kind": "end", "why": "x", "load": "alone"})
        st["cores"][2]["backoff"] = 1
        h.ctx.store.save("co", st)
        h.apply_passed(st)
        h.t.crash_on_write = lambda slot, v: slot == fakes.SLOTS_9600X[2] and v == FIELD[2] + 1
        with self.assertRaises(MachineReset):
            h.series().service()
        self.assertEqual((h.ctx.store.load("co")["testing"]["load"], h.ctx.store.load("co")["testing"]["written"]),
                         ("alone", False))
        st = h.reboot()
        self.assertEqual(self.failures(st, 2)[-1], (FIELD[2] + 1, "end", None, False))
        self.assertEqual(st["cores"][2]["backoff"], 2)


class HeatRun(unittest.TestCase):
    """The load on all cores right before a storm on a hot CPU (runtime.RuntimeSeries.heat): 20 s, every core 8 above its
    last value that passed, and the storm 1 s after it."""

    def search(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        all_located(st, FIELD)
        h.ctx.store.save("co", st)
        return h

    @staticmethod
    def heats(h):
        return [r["values"] for r in h.engine.aside if r["tag"] == "heat"]

    def test_heat_values(self):
        self.assertEqual((runtime.HEAT_S, runtime.HEAT_LIFT, runtime.HEAT_SETTLE_S), (20, 8, 1))
        self.assertLess(runtime.HEAT_SETTLE_S, eng.KMSG_SETTLE_S)
        self.assertEqual(runtime.heat_values([-25, -3, 0, 2, -50, -8]), [-17, 0, 0, 2, -42, 0])     # never above 0; +2 stays

    def test_the_cores_are_loaded_8_above_what_they_passed(self):
        """In the long tests above the values the short tests passed, in the end tests above the results so far: a core
        that an end test raised is loaded that much higher."""
        h = self.search()
        h.engine.by_tag["final-core0-storm-full-gemm"] = [fail(0)]          # the first storm of the first end test
        st = h.run()
        self.assertEqual(st["result"], [FIELD[0] + 1, *FIELD[1:]])
        heats, long = self.heats(h), 6 * HOT_CYCLES
        self.assertEqual(heats[:long + 1], [[v + 8 for v in FIELD]] * (long + 1))
        self.assertEqual({tuple(v) for v in heats[long + 1:]}, {(FIELD[0] + 9, *(v + 8 for v in FIELD[1:]))})
        self.assertEqual(len(heats), long + 1 + 6 * END_HOT_CYCLES)
        self.assertNotIn("heat_stock", st)
        self.assertNotIn("the load on all cores", "\n".join(co.status_lines(st, h.ctx.system.boot)))

    def test_a_core_near_0_and_one_that_fails_at_0(self):
        """A core that passed only -3 is loaded at 0, and one that needs +2 at +2: never higher than the baseline."""
        h = Harness([-25, -3, -18, 2, -35, -38], crash_depth=100)
        st = h.new_search()
        all_located(st, [-25, -3, -18, -25, -35, -38])
        st["cores"][3]["search"] = finished(2, hi=co.POSITIVE_TOP)
        h.ctx.store.save("co", st)
        h.run()
        self.assertEqual({tuple(v) for v in self.heats(h)}, {(-17, 0, -10, 2, -27, -30)})
        h.engine.aside.clear()
        st = h.new_search()
        all_located(st, [-25, -3, -18, -25, -35, -38])
        st["cores"][3]["search"], st["heat_stock"] = finished(2, hi=co.POSITIVE_TOP), True      # after a failure in that load
        h.ctx.store.save("co", st)
        h.run()
        self.assertEqual({tuple(v) for v in self.heats(h)}, {(0, 0, 0, 2, 0, 0)})

    @staticmethod
    def line_of_core_0(doubt):
        """A machine check of core 0 fails a storm; doubt: it came so early that it may be the load's before it."""
        r = eng.kernel_result(fakes.mce_lines(0), None, None)
        r.doubt = doubt
        return r

    def test_a_kernel_line_right_after_that_load_is_charged_to_nobody(self):
        """The kernel reports a machine check up to its next poll late, and the storm starts 1 s after the load on all
        cores: a line that fails the storm in its first seconds may be that load's. The test does not count and is
        repeated; the load runs at CO 0 from then on."""
        h = self.search()
        h.engine.by_tag["core0-storm-full-gemm"] = [self.line_of_core_0(doubt=True)]     # the first hot storm of core 0
        st = h.run()
        self.assertEqual((st["result"], st["heat_stock"], st["crashes"]), (FIELD, True, 0))
        self.assertTrue(all(x["ok"] for x in st["cores"][0]["history"]))
        log = h.log()
        self.assertIn("NOTE: a hardware error line of the kernel came right after all cores were loaded at CO [-17 -21 -10 -17 "
                      "-27 -30] (", log)
        self.assertIn("IGNORED core 0 at -25: a hardware error line of the kernel came within 4 s of the load on all cores, and "
                      "the kernel reports such an error late: it may belong to that load; the test is repeated", log)
        heats = self.heats(h)
        self.assertEqual((heats[0], {tuple(v) for v in heats[1:]}), ([v + 8 for v in FIELD], {(0,) * 6}))
        self.assertEqual(len(heats), 1 + 6 * (HOT_CYCLES + END_HOT_CYCLES))                  # the storm again, heated
        self.assertIn("note: the load on all cores before a storm on a hot CPU failed once near the cores' values; it runs at "
                      "CO 0 since then", "\n".join(co.status_lines(st, h.ctx.system.boot)))

    def test_such_a_line_after_a_load_at_co_0_is_the_core_s_own_failure(self):
        """That load ran where the CPU is stable, so the line is the storm's and the test counts. A repeat would be the same
        load, the same wait and the same doubt."""
        h = self.search()
        st = h.ctx.store.load("co")
        st["heat_stock"] = True
        h.ctx.store.save("co", st)
        h.engine.by_tag["core0-storm-full-gemm"] = [self.line_of_core_0(doubt=True)]
        st = h.run()
        self.assertEqual(st["result"], [FIELD[0] + 1, *FIELD[1:]])
        log = h.log()
        self.assertEqual((log.count("IGNORED"), log.count("NOTE: ")), (0, 0))
        self.assertRegex(log, r"FAIL core 0 at -25: kernel: [^\n]* \(within 4 s of the load on all cores, which ran at CO "
                              r"\[0 0 0 0 0 0\]: the line counts for this test\)")
        self.assertEqual({tuple(v) for v in self.heats(h)}, {(0,) * 6})
        self.assertEqual([x["why"].endswith("the line counts for this test)") for x in st["cores"][0]["history"] if not x["ok"]],
                         [True])

    def test_the_second_such_line_in_a_row_counts(self):
        """The first one moves the load to CO 0, and the test is repeated. The second one came after a load at CO 0."""
        h = self.search()
        h.engine.by_tag["core0-storm-full-gemm"] = [self.line_of_core_0(doubt=True), self.line_of_core_0(doubt=True)]
        st = h.run()
        self.assertEqual((st["result"], st["heat_stock"]), ([FIELD[0] + 1, *FIELD[1:]], True))
        log = h.log()
        self.assertEqual((log.count("IGNORED core 0 at -25: a hardware error line"), log.count("IGNORED")), (1, 1))
        self.assertEqual(log.count("the line counts for this test"), 1)

    def test_such_a_line_in_every_storm_does_not_halt_the_search(self):
        """Four results in a row that did not count halted the search, and a resume ran into the same four."""
        h = self.search()
        h.engine.by_tag["core0-storm-full-gemm"] = [self.line_of_core_0(doubt=True) for _ in range(6)]
        st = h.run()
        self.assertEqual((st["phase"], st["result"][1:], st.get("note")), ("done", FIELD[1:], None))
        self.assertEqual(st["result"][0], FIELD[0] + 5)             # the first one did not count, five did
        self.assertNotIn("halted", h.log())

    def test_a_later_line_is_the_core_s_own_failure(self):
        h = self.search()
        h.engine.by_tag["core0-storm-full-gemm"] = [self.line_of_core_0(doubt=False)]
        st = h.run()
        self.assertEqual(st["result"], [FIELD[0] + 1, *FIELD[1:]])
        self.assertNotIn("heat_stock", st)


class TopClock(unittest.TestCase):
    """The highest clock of a core's test is kept with the test, for `status --watch` (co.last_clock)."""

    def test_the_tests_of_one_core_keep_their_highest_clock(self):
        """A short test here is the light load and one storm. A long test begins with storms on a hot CPU, which ran
        faster in this fake: the highest clock of all runs of the test. The end tests ran slower than the tests before
        them: each test has its own clock. A load on all cores is no run of the core."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        run = h.engine.cpu

        def cpu(seconds, tag, **kw):
            one = 5.2 if tag.startswith("final-") else {"gentle": 5.1, "storm": 5.31}.get(tag.split("-")[-1], 5.62)
            h.engine.fmax_ghz = one if kw.get("cpus") else 5.9
            return run(seconds, tag, **kw)
        h.engine.cpu = cpu
        st = h.run()
        want = {"step": 5.31, "confirm": 5.62, "end": 5.2}
        seen = {(x.get("kind"), x.get("fmax")) for c in st["cores"] for x in c["history"]}
        self.assertEqual(seen, set(want.items()))
        self.assertEqual({co.last_clock(c) for c in st["cores"]}, {5.2})
        rows = dict(co.watch_sections(st, h.ctx.system.boot))["cores"][1:]
        self.assertTrue(all(r.text.endswith("  5.20 GHz") for r in rows), [r.text for r in rows])

    def test_a_run_without_a_clock_and_a_core_without_a_test(self):
        self.assertEqual([co.top_clock(r) for r in (eng.Result(eng.Outcome.PASS), eng.Result(eng.Outcome.PASS, status={}),
                                                    eng.Result(eng.Outcome.PASS, status={"sensors_max": {"fmax_ghz": None}}),
                                                    eng.Result(eng.Outcome.PASS, status={"sensors_max": {"fmax_ghz": 5.5}}))],
                         [None, None, None, 5.5])
        self.assertEqual((co.last_clock({"history": []}), co.last_clock({"history": [{"value": -3, "ok": True}]})), (None, None))
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        st = h.run()                                            # the fake engine reports no clock: no key in any test
        self.assertFalse(any("fmax" in x for c in st["cores"] for x in c["history"]))


class HotStormCount(unittest.TestCase):
    """The storms of a test that begins on a hot CPU count by the temperature they ran at (runtime.HotStorms)."""

    def count(self, need, temps, **kw):
        """The temperatures the storms ran at, in their order: how many storms the test runs, and its counter."""
        storms, given = runtime.HotStorms(need, **kw), list(temps)
        while storms.more():
            storms.add(given.pop(0) if given else None)
        return len(storms.temps), storms

    def test_a_warm_cooler_needs_no_more_storms_than_planned(self):
        # the five long tests of the search of 2026-12-20 that ran all their storms
        for temps in ([89.5, 90.0, 88.8, 90.0], [88.0, 86.3, 87.2, 87.5], [88.0, 89.2, 89.3, 89.6], [88.5, 88.8, 89.1, 88.7],
                      [91.2, 92.0, 91.5, 91.9]):
            n, storms = self.count(4, temps)
            self.assertEqual((n, storms.hot()), (4, 4), temps)
            self.assertIn("4 of 4 within 2 °C of the hottest", storms.text())
            self.assertNotIn("more than planned", storms.text())

    def test_a_cold_cooler_gets_more_storms(self):
        n, storms = self.count(4, [81.0, 86.0, 89.5, 90.2, 90.0, 90.4, 90.1])
        self.assertEqual((n, storms.hot()), (6, 4))
        self.assertEqual(storms.text(), "hot storms at 81.0 86.0 89.5 90.2 90.0 90.4 °C: 4 of 6 within 2 °C of the hottest (2 "
                                        "more than planned: the cooler was not warm yet)")
        # a water loop warms slowly: the storms count once the temperature has stopped rising
        slow = [80.0, 81.5, 82.8, 83.9, 84.8, 85.5, 86.1, 86.6, 87.0, 87.3, 87.5, 87.7]
        n, storms = self.count(4, slow)
        self.assertEqual((n, storms.hot()), (8, 4))
        self.assertLessEqual(max(slow[:n]) - sorted(slow[:n])[-4], runtime.HOT_BAND_C)

    def test_storms_that_never_settle_end_at_a_limit(self):
        n, storms = self.count(4, [60.0 + 3 * i for i in range(40)])
        self.assertEqual((n, storms.hot()), (4 + runtime.HOT_EXTRA, 1))
        self.assertTrue(storms.text().startswith("note: hot storms at 60.0 63.0 "), storms.text())
        self.assertIn("1 of 12 within 2 °C of the hottest, 4 were wanted. The temperature did not settle in 12 storms",
                      storms.text())

    def test_without_a_reading_every_storm_counts(self):
        for kw, temps in (({}, []), ({"check": False}, [70.0, 90.0, 90.0, 90.0, 90.0])):
            n, storms = self.count(4, temps, **kw)
            self.assertEqual((n, storms.hot()), (4, 4))
        self.assertIsNone(self.count(4, [])[1].text())                    # nothing to say
        self.assertEqual(self.count(0, [90.0])[0], 0)                     # a test without hot storms
        n, storms = self.count(1, [70.0])                                 # one storm has nothing to be compared with
        self.assertEqual((n, storms.hot()), (1, 1))
        n, storms = self.count(4, [90.0, None, 90.2, 90.1])               # a storm without a reading counts
        self.assertEqual((n, storms.hot()), (4, 4))
        self.assertIn("90.0 ? 90.2 90.1", storms.text())

    def test_the_search_runs_another_storm_after_a_cold_one(self):
        """The first long test of this search begins on a cold cooler: 6 storms instead of 4, each after its heat."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        cold = iter([81.0, 86.0, 89.5, 90.2, 90.0, 90.4])
        h.engine.temp = lambda run: next(cold, 90.0) if run["after_heat"] else None
        self.assertEqual(h.run()["result"], FIELD)
        log = h.log()
        self.assertIn("hot storms at 81.0 86.0 89.5 90.2 90.0 90.4 °C: 4 of 6 within 2 °C of the hottest (2 more than planned: "
                      "the cooler was not warm yet)", log)
        self.assertEqual(log.count("°C: 4 of 4 within 2 °C of the hottest"), 5)          # the other long tests
        self.assertEqual(log.count("°C: 8 of 8 within 2 °C of the hottest"), 6)          # the end tests
        heats = sum(r["tag"] == "heat" for r in h.engine.aside)
        self.assertEqual(heats, 6 + 5 * HOT_CYCLES + 6 * END_HOT_CYCLES)         # one before every storm
        hot = [r for r in h.engine.runs if r["after_heat"]]
        self.assertEqual(len(hot), heats)
        self.assertEqual([r["tag"].split("-", 1)[1] for r in hot[:6]], [x.name for x, _ in loads.hot_parts(6)])    # in turn

    def test_the_heating_says_whose_turn_it_is(self):
        """While all cores are loaded, the log and the status name the test and the core the heat is for."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        st = h.run()
        log = h.log()
        for k, v in enumerate(FIELD):
            self.assertEqual(log.count(f"HEAT for core {k} at {v:+d} (long test): all cores loaded at CO [-17 -21 -10 -17 -27 "
                                       f"-30] for 20 s, so that it runs on a hot CPU"), HOT_CYCLES, k)
            self.assertEqual(log.count(f"HEAT for core {k} at {v:+d} (end test): all cores loaded at CO"), END_HOT_CYCLES, k)
        self.assertNotIn("HEAT: ", log)
        boot = h.ctx.system.boot
        st["testing"] = {"kind": "heat", "boot": h.ctx.system.boot_id(), "t": 0, "before": "core 4 at -35 (long test)", "core": 4,
                         "values": runtime.heat_values(FIELD), "lifted": True}
        text = co.status_lines(st, boot)
        self.assertIn("now: all cores loaded at CO [-17 -21 -10 -17 -27 -30] for core 4 at -35 (long test), so that it runs on "
                      "a hot CPU", text)
        by = dict(co.watch_sections(st, boot))                              # `status --watch` says it once: at the core
        self.assertEqual(by["test"], [])
        self.assertEqual([r.text.endswith("   <- all cores are loaded now, then its next storm") for r in by["cores"][1:]],
                         [k == 4 for k in range(6)])
        st["testing"].update(values=[0] * 6, lifted=False)                               # after a failure near the values
        self.assertIn("now: all cores loaded at CO 0 for core 4 at -35 (long test), so that it runs on a hot CPU",
                      co.status_lines(st, boot))
        crashed = ("the machine crashed while all cores were loaded at CO 0 for core 4 at -35 (long test) (counted at the next "
                   "service start)")
        self.assertIn(crashed, co.status_lines(st, "a later boot"))
        self.assertEqual(dict(co.watch_sections(st, "a later boot"))["test"], [crashed])
        rows = [line for line in text if line.startswith("core ")]
        self.assertEqual([line.endswith("<- all cores are loaded now, then its next storm") for line in rows],
                         [k == 4 for k in range(6)])

    def test_a_cpu_that_is_not_heated_any_more_gets_the_planned_storms(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        st["heat_crashes"] = runtime.HEAT_CRASHES
        h.ctx.store.save("co", st)
        n = [0]

        def rising(run):
            n[0] += 1
            return 60.0 + n[0]
        h.engine.temp = rising
        self.assertEqual(h.run()["result"], FIELD)
        self.assertEqual(h.engine.aside, [r for r in h.engine.aside if r["tag"] != "heat"])        # no heating at all
        tags = [r["tag"] for r in h.engine.runs if r["tag"].startswith("core0-") and r["seconds"] == loads.HOT_MINUTES * 60]
        self.assertEqual(tags.count("core0-storm-full-gemm"), HOT_CYCLES // 2)                  # not one storm more


class MemoryErrors(unittest.TestCase):
    """One flipped bit in a memory word is the RAM path, not a core: the test does not count (runtime.memory_suspect)."""

    def word(self, got, want, cpu=11, pid=4711):
        """A failed run as the engine reports a storm process that found a wrong word in its fresh memory: the process
        wrote the word to the log itself."""
        path = os.path.join(tempfile.mkdtemp(), "run.log")
        with open(path, "w") as f:
            f.write(f"10:57:34.455 +00:21:45 storm process pid={pid} cpu={cpu}: MEMORY ERROR at word 20574781 of its own 171 "
                    f"MiB: got={got} want={want} age=262ms for=3ms\n")
        return eng.Result(eng.Outcome.FAIL, f"gratwanderung: child_error: CHILD MEMORY ERROR #1 pid={pid} cpu={cpu} (the "
                          f"process wrote the details to the log)", cpu, log=path, from_status=True)

    def test_one_flipped_bit_is_charged_to_no_core(self):
        """The error of 2026-12-12: core 5 lost a step to it. Now the test is repeated, and the search ends as without it."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.outcomes = [self.word("ba473318ec6ebe77", "ba473118ec6ebe77")]          # the first test: core 0 at -25
        st = h.run()
        self.assertEqual((st["phase"], st["result"], st.get("note")), ("done", FIELD, None))
        self.assertEqual([(e["bit"], e["lane"], e["cpu"], e["during"]) for e in st["memory_errors"]],
                         [(41, 9, 11, "core 0 at -25")])
        first = st["cores"][0]["history"][0]
        self.assertEqual((first["value"], first["ok"]), (-25, True))                     # the repeated test is what counts
        self.assertFalse(any("MEMORY" in (x["why"] or "") for c in st["cores"] for x in c["history"]))
        self.assertEqual([r["tag"] for r in h.engine.runs[:2]], ["core0-storm", "core0-storm"])      # repeated at once
        log = h.log()
        self.assertIn("MEMORY ERROR during core 0 at -25, charged to no core: one flipped bit in a memory word (bit 41, data "
                      "line 9, read on cpu 11)", log)
        self.assertIn("IGNORED core 0 at -25: one flipped bit in a memory word (bit 41, data line 9, read on cpu 11): the RAM "
                      "path, not a core; the test is repeated", log)
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("memory errors, charged to no core (1)", text)
        self.assertIn("bit 41 (data line 9), read on cpu 11, during core 0 at -25", text)

    def test_the_second_one_halts_the_search(self):
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.outcomes = [self.word("ba473318ec6ebe77", "ba473118ec6ebe77"),
                             self.word("88283d5241dcc80d", "88283d5241dcca0d", cpu=2)]
        st = h.run()
        self.assertEqual(st["phase"], "search")                                          # not done, and nothing charged
        self.assertIn("the memory made 2 one-bit errors during this series (data lines 9, 9)", st["note"])
        self.assertIn("sudo gratwanderung ram", st["note"])
        self.assertEqual(h.values(), [0] * 6)                                            # nothing stays applied
        self.assertTrue(all(not c["history"] for c in st["cores"]))
        self.assertIn("note: the memory made 2 one-bit errors", "\n".join(co.status_lines(st, h.ctx.system.boot)))
        self.assertIn("halted: the memory made 2 one-bit errors", h.log(10))
        a = cli.build_parser().parse_args(["co", "start"])                               # resumed: the count begins again
        co.start(h.ctx, lambda log: h.smu(), h.engine, a, lambda: None, lambda: True, probe_kw={"sysfs": h.sysfs})
        h.engine.outcomes = [self.word("ba473318ec6ebe77", "ba473118ec6ebe77")]
        self.assertEqual(h.run()["phase"], "done")

    def test_more_than_one_bit_is_the_core(self):
        """A core that is too low loses a byte: several bits of one word. That stays a failure of the core under test."""
        h = Harness(FIELD, crash_depth=100)
        h.new_search()
        h.engine.outcomes = [self.word("ab9858008489f38c", "ab9858918489f38c", cpu=0)]
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertNotIn("memory_errors", st)
        first = st["cores"][0]["history"][0]
        self.assertEqual((first["value"], first["ok"]), (-25, False))
        self.assertIn("CHILD MEMORY ERROR", first["why"])

    def test_a_word_that_cannot_be_read_stays_a_failure(self):
        for r in (eng.Result(eng.Outcome.FAIL, "gratwanderung: child_error: CHILD MEMORY ERROR #1 pid=1 cpu=0 (the process "
                             "wrote the details to the log)", 0, from_status=True),                      # no log
                  eng.Result(eng.Outcome.FAIL, "gratwanderung: child_error: CHILD COMPUTE OR MEMORY ERROR #1 pid=1 cpu=0", 0,
                             from_status=True)):
            h = Harness(FIELD, crash_depth=100)
            h.new_search()
            h.engine.outcomes = [r]
            st = h.run()
            self.assertNotIn("memory_errors", st)
            self.assertFalse(st["cores"][0]["history"][0]["ok"])


class RunningTime(unittest.TestCase):
    """How long a series has run (runtime.timer_*): while the service has it, through a freeze and the boot after it, and not
    while it is stopped or after its end."""

    def search(self):
        """A new search as `co start` leaves it."""
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        runtime.timer_new(st)
        h.ctx.store.save("co", st)
        return h

    @staticmethod
    def takes(h, seconds, then=None):
        """A forced outcome: the run takes so many seconds, then ends as `then` (None: as the engine judges it)."""
        def run():
            h.ctx.system.clock += seconds
            if isinstance(then, BaseException):
                raise then
            return then
        return run

    def test_the_timer(self):
        st = {}
        self.assertIsNone(runtime.run_seconds(st, 50))
        self.assertEqual(runtime.timer_text(st, 50), "")                  # a state of a version without it: nothing is shown
        runtime.timer_new(st)
        self.assertEqual((st, runtime.run_seconds(st, 50)), ({"run_s": 0.0, "run_from": None}, 0.0))
        self.assertFalse(runtime.timer_stop(st, 60))
        runtime.timer_start(st, 100)
        runtime.timer_start(st, 130)                                      # it runs already: the spell goes on
        self.assertEqual((st["run_from"], runtime.run_seconds(st, 160)), (100, 60.0))
        self.assertEqual(runtime.run_seconds(st, 90), 0.0)                # a clock that was set back
        self.assertEqual(runtime.timer_text(st, 160), "   running 0:01:00")
        self.assertTrue(runtime.timer_stop(st, 170))
        self.assertEqual((st, runtime.run_seconds(st, 9999)), ({"run_s": 70.0, "run_from": None}, 70.0))
        self.assertEqual(runtime.timer_text(st, 9999), "   ran 0:01:10")
        runtime.timer_start(st, 1000)
        self.assertEqual(runtime.run_seconds(st, 1030), 100.0)
        self.assertEqual([runtime.hms(s) for s in (0, 59.9, 3599, 3600, 213272.9)],
                         ["0:00:00", "0:00:59", "0:59:59", "1:00:00", "59:14:32"])
        st["run_partial"] = 7
        runtime.timer_new(st, 5)                                          # what the start command did before the service
        self.assertEqual(st, {"run_s": 5, "run_from": None})
        runtime.timer_new(st, -3)
        self.assertEqual(st["run_s"], 0.0)

    def test_a_search_counts_until_it_ends(self):
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 600)]
        h.engine.by_tag["final-core1-alone"] = [self.takes(h, 200)]
        st = h.run()
        ran = h.ctx.system.time() - t0
        self.assertGreaterEqual(ran, 800)
        self.assertEqual((st["phase"], st["run_s"], st["run_from"], "run_partial" in st), ("done", ran, None, False))
        h.ctx.system.clock += 5000                                        # nothing counts after the end
        now = h.ctx.system.time()
        self.assertEqual(runtime.run_seconds(h.ctx.store.load("co"), now), ran)
        self.assertIn(f"   started now   ran {runtime.hms(ran)}   crashes: 0", co.status_lines(st, h.ctx.system.boot, now)[0])
        head = watch.as_row(dict(co.watch_sections(st, h.ctx.system.boot, now))[""][0]).text
        self.assertIn(f"   started now   ran {runtime.hms(ran)}   crashes 0", head)

    def test_it_runs_while_a_test_runs(self):
        h = self.search()
        t0 = h.ctx.system.time()
        seen = []

        def look():
            h.ctx.system.clock += 75
            now = h.ctx.system.time()
            seen.append((co.status_lines(h.ctx.store.load("co"), h.ctx.system.boot, now)[0], now - t0))

        h.engine.by_tag["core0-storm"] = [look]
        h.run()
        line, ran = seen[0]
        self.assertGreaterEqual(ran, 75)
        self.assertIn(f"   started now   running {runtime.hms(ran)}   crashes: 0", line)

    def test_a_stop_stops_it_and_the_next_start_goes_on(self):
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 300)]
        h.engine.by_tag["core1-storm"] = [self.takes(h, 100, Stopped("stop requested"))]
        st = h.run()
        first = h.ctx.system.time() - t0
        self.assertGreaterEqual(first, 400)
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("search", first, None))
        self.assertEqual(h.ctx.store.load("co")["run_from"], None)        # saved so
        h.ctx.system.clock += 7200                                        # stopped for two hours
        self.assertEqual(runtime.run_seconds(h.ctx.store.load("co"), h.ctx.system.time()), first)
        t1 = h.ctx.system.time()
        h.engine.by_tag["core1-storm"] = [self.takes(h, 50), lambda: h.ctx.store.set_stop(True)]
        st = h.run()                                                       # paused by the STOP file between two tests
        second = h.ctx.system.time() - t1
        self.assertGreaterEqual(second, 50)
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("search", first + second, None))
        self.assertEqual(h.ctx.store.load("co")["run_s"], first + second)
        h.ctx.system.clock += 600
        h.ctx.store.set_stop(False)
        t2 = h.ctx.system.time()
        st = h.run()
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("done", first + second + h.ctx.system.time() - t2, None))

    def test_a_freeze_does_not_stop_it(self):
        """The reset and the boot after a freeze are time the search takes. The state on the disk says that it runs: it was
        saved before the first write."""
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 120, MachineReset())]
        with self.assertRaises(MachineReset):
            h.series().service()
        self.assertEqual((h.ctx.store.load("co")["run_s"], h.ctx.store.load("co")["run_from"]), (0.0, t0))
        h.t.reset()
        h.ctx.system.new_boot()
        h.ctx.system.clock += 90
        st = h.run()
        self.assertEqual((st["phase"], st["crashes"]), ("done", 1))
        self.assertEqual((st["run_s"], st["run_from"]), (h.ctx.system.time() - t0, None))
        self.assertGreaterEqual(st["run_s"], 210)

    def test_a_halt_and_an_error_stop_it(self):
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 40, ValueError("broken"))]
        with self.assertRaises(ValueError):
            h.series().service()
        st = h.ctx.store.load("co")
        self.assertEqual((st["run_s"], st["run_from"]), (h.ctx.system.time() - t0, None))
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 40, runtime.Halt())]
        st = h.run()
        self.assertIn("halted: ", h.log(2))
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("search", h.ctx.system.time() - t0, None))
        self.assertEqual(h.ctx.store.load("co")["run_from"], None)

    def test_an_error_while_a_crash_is_counted_keeps_the_crash(self):
        """After an error the time stops in the state on the disk. The one in memory had the crash taken out and not charged
        yet: saved, the value that froze the machine would be tested again as if nothing had happened."""
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 120, MachineReset())]
        with self.assertRaises(MachineReset):
            h.series().service()
        h.t.reset()
        h.ctx.system.new_boot()
        h.ctx.system.clock += 90
        before = h.ctx.store.load("co")
        self.assertEqual((before["testing"]["core"], before["run_from"]), (0, t0))
        with mock.patch.object(co.CoSeries, "charge_crash", side_effect=KeyError("a record of another version")), \
                self.assertRaises(KeyError):
            h.series().service()
        st = h.ctx.store.load("co")
        self.assertEqual((st["testing"], st["crashes"], st["cores"][0]["history"]), (before["testing"], 0, []))
        self.assertEqual((st["run_s"], st["run_from"]), (h.ctx.system.time() - t0, None))
        st = h.run()
        self.assertEqual((st["phase"], st["crashes"]), ("done", 1))
        self.assertFalse(st["cores"][0]["history"][0]["ok"])

    def test_the_save_that_ends_a_search_stops_its_time(self):
        """A reset right after it, while the unit is removed, must not leave a finished search counting: the next service
        start finds nothing to run and would never stop it."""
        h = self.search()
        t0 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 300)]
        with mock.patch.object(type(h.ctx), "finish_service", side_effect=MachineReset()), self.assertRaises(MachineReset):
            h.series().service()
        st = h.ctx.store.load("co")
        self.assertEqual((st["phase"], st["run_s"], st["run_from"]), ("done", h.ctx.system.time() - t0, None))
        h.ctx.system.new_boot()
        h.ctx.system.clock += 4000
        h.series().service()                                               # no search to run
        self.assertEqual(runtime.run_seconds(h.ctx.store.load("co"), h.ctx.system.time()), st["run_s"])

    def test_a_search_of_a_version_without_the_timer_counts_from_its_next_start(self):
        h = Harness(FIELD, crash_depth=100)
        st = h.new_search()
        self.assertNotIn("   ran", co.status_lines(st, h.ctx.system.boot, h.ctx.system.time())[0])
        self.assertNotIn("running", co.status_lines(st, h.ctx.system.boot, h.ctx.system.time())[0])
        h.ctx.system.clock += 1000
        t1 = h.ctx.system.time()
        h.engine.by_tag["core0-storm"] = [self.takes(h, 60, Stopped("stop requested"))]
        st = h.run()
        ran = h.ctx.system.time() - t1
        self.assertEqual((st["run_partial"], st["run_s"], st["run_from"]), (t1, ran, None))
        since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t1))
        self.assertEqual(runtime.timer_text(st, h.ctx.system.time()), f"   ran {runtime.hms(ran)} (counted since {since[:16]})")
        self.assertEqual(runtime.timer_text(st, h.ctx.system.time(), 19), f"   ran {runtime.hms(ran)} (counted since {since})")
        st = h.run()
        self.assertEqual((st["phase"], st["run_partial"]), ("done", t1))


if __name__ == "__main__":
    unittest.main()
