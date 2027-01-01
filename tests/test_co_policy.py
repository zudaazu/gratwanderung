# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""CO search policy: pure functions on the state."""

import copy
import math
import os
import tempfile
import unittest

import fakes
from gratwanderung_tune import co, plan, search
from gratwanderung_tune import engine as eng

FIELD = [-25, -29, -18, -25, -35, -38]


def new(known=None, **params):
    return co.new_state(fakes.co_params(**params), fakes.CORES_9600X, fakes.SLOTS_9600X, "test", "now", known)


def simulate(limits, known=None):
    """Runs the policy alone: a value passes when it is >= the core's limit. Returns (state, tests, order)."""
    st = new(known)
    tests, order = 0, []
    for _ in range(1000):
        nxt = co.next_test(st)
        if nxt is None:
            return st, tests, order
        k, v, level = nxt
        order.append(k)
        co.record(st["cores"][k], v, level, v >= limits[k])
        tests += 1
    raise AssertionError("the search did not end")


class LowestBand(unittest.TestCase):
    """The bands that the tests of all cores ran in, from the engine's logs (the clocks of the bands: up to these edges)."""
    TOPS = [3_600_000, 4_200_000, 4_800_000, 5_300_000, 5_679_000]

    def band(self, logs, created="2026-12-27 16:00:19"):
        d = tempfile.mkdtemp(prefix="gw-bands-")
        for name, clocks in logs.items():
            with open(os.path.join(d, name), "w") as f:
                f.writelines(f"16:00:00.000 +00:00:01 HB act=12/12 units/s=1 | Tctl=90.0 fmax={c:.2f}GHz favg=2.00GHz\n"
                             for c in clocks)
        return co.lowest_band(d, {"created": created}, self.TOPS)

    def test_a_band_counts_from_a_tenth_of_the_readings(self):
        self.assertEqual(self.band({"20261227-160020-final-join.log": [4.7] * 9 + [5.1] * 91}), 3)
        self.assertEqual(self.band({"20261227-160020-final-join.log": [4.7] * 10 + [5.1] * 90}), 2)
        self.assertEqual(self.band({"20261227-160020-final.log": [4.5] * 60 + [5.6] * 40,            # a CPU at its power limit
                                    "20261227-170020-final-together.log": [4.6] * 100}), 2)
        self.assertEqual(self.band({"20261227-160020-final-full-heavy.log": [5.8] * 5}), 4)         # above the last edge: Max

    def test_only_the_tests_of_all_cores_of_this_search(self):
        logs = {"20261227-160020-final-jump.log": [5.5] * 10, "20261226-160020-final-jump.log": [4.0] * 99,
                "20261227-160020-final-core3-storm.log": [4.0] * 99, "20261227-160020-verify-join.log": [4.0] * 99,
                "20261227-160020-final-join.status.json": [4.0] * 99, "co.log": [4.0] * 99}
        self.assertEqual(self.band(logs), 4)

    def test_without_logs(self):
        self.assertIsNone(self.band({}))
        self.assertIsNone(co.lowest_band("/nonexistent", {"created": "2026-12-27 16:00:19"}, self.TOPS))


class Convergence(unittest.TestCase):
    def test_field_result(self):
        st, tests, order = simulate(FIELD)
        self.assertEqual(co.passed_values(st), FIELD)
        self.assertTrue(all(co.done(c) for c in st["cores"]))
        self.assertEqual(order[:12], list(range(6)) * 2)       # in rounds, not one core after the other
        self.assertLessEqual(tests, 6 * (math.ceil(math.log2(51)) + 1))

    def test_every_limit(self):
        for lim in range(-50, 1):
            st, tests, _ = simulate([lim] * 6)
            self.assertEqual(co.passed_values(st), [lim] * 6, lim)
            self.assertLessEqual(tests, 6 * 7, lim)

    def test_prior(self):
        st = new()
        self.assertEqual(co.prior_for(st, 0), search.FLAT)
        for c, v in zip(st["cores"][:3], (-20, -30, -25), strict=True):
            for _ in range(10):
                if co.done(c):
                    break
                x, lvl = search.candidate(c["search"])
                search.record(c["search"], x, lvl, x >= v)
        self.assertEqual(co.prior_for(st, 3), search.Prior(-25, co.PRIOR_SIGMA))

    def test_known_fail(self):
        known = [-42, -48, -42, -26, -49, -49]
        st, _, _ = simulate(FIELD, known=known)
        self.assertEqual(co.passed_values(st), FIELD)
        self.assertTrue(all(c["history"][0]["kind"] == "known" for c in st["cores"]))
        st = new(known)
        self.assertEqual(co.prior_for(st, 3), search.Prior(-26 + co.KNOWN_FAIL_ABOVE, co.PRIOR_SIGMA))
        k, v, _ = co.next_test(st)
        self.assertGreater(v, -42)                              # never at or below the known failure

    def test_known_fail_validation(self):
        with self.assertRaises(co.TuneError):
            new([-10] * 5)
        with self.assertRaises(co.TuneError):
            new([-60] * 6)


class TimeLeft(unittest.TestCase):
    """minutes_left(): the tests that are left when nothing more fails at the end."""
    END = 18.7 + 36.7               # 8 hot storms with their heating, then five sixths of 20 min per load and 3.3 min alone
    LONG = 60 + 9.3                 # 30 min per load, 4 hot storms
    ALL = 60 + 60 + 75 + 15 + 60    # join test, jump test, long test, every kind of work, 1 h

    def test_a_new_search(self):
        short = math.ceil(math.log2(51)) * 4
        self.assertAlmostEqual(co.minutes_left(new(p=plan.built_in("zen5"))), 6 * (short + self.LONG + self.END) + self.ALL, 3)

    def finished(self):
        st = new(p=plan.built_in("zen5"))
        for c in st["cores"]:
            c["search"].update({"pass": -20, "fail": -21, "confirmed": -20})
        st["phase"] = "final"
        return st

    def test_it_shrinks_with_every_part_that_passed(self):
        st = self.finished()
        self.assertAlmostEqual(co.minutes_left(st), 6 * self.END + self.ALL, 3)
        for c in st["cores"]:
            c["end_passed"] = -20
        self.assertAlmostEqual(co.minutes_left(st), self.ALL, 3)
        st["jump_passed"] = [-20] * 6
        self.assertAlmostEqual(co.minutes_left(st), self.ALL - 60, 3)
        st["one_by_one"] = {"values": [-20] * 6, "cores": [1, 4], "failed": [], "test": "together"}
        self.assertAlmostEqual(co.minutes_left(st), self.ALL - 60 + 30, 3)

    def test_the_running_test_counts_what_is_left_of_it(self):
        st = self.finished()
        for c in st["cores"]:
            c["end_passed"] = -20
        st["testing"] = {"kind": "jump", "values": [-20] * 6, "boot": "b", "t": 1000}
        self.assertAlmostEqual(co.minutes_left(st, 20), self.ALL - 20, 3)
        self.assertAlmostEqual(co.minutes_left(st, 500), self.ALL - 60, 3)         # it takes longer than planned
        self.assertAlmostEqual(co.minutes_left(st, -5), self.ALL, 3)

    def test_the_status_line(self):
        st = self.finished()
        for c in st["cores"]:
            c["end_passed"] = -20
        self.assertEqual(co.left_line(st, "b"), ["about 4.5 h of tests left, when nothing more fails at the end"])
        st["testing"] = {"kind": "jump", "values": [-20] * 6, "boot": "b", "t": 1_800_000_000}
        line = co.left_line(st, "b", 1_800_000_000 + 1800)[0]
        self.assertRegex(line, r"^about 4\.0 h of tests left, until about [-0-9: ]+, when nothing more fails at the end$")
        self.assertNotIn("until", co.left_line(st, "another boot", 1_800_000_000)[0])      # crashed: nothing runs
        st["params"]["chain"] = True
        self.assertTrue(co.left_line(st, "b", 1_800_000_000)[0].endswith("; then the Curve Shaper stage"))
        st["testing"]["kind"] = "final"                     # final_lines() has its end
        self.assertEqual(co.left_line(st, "b"), [])
        st["phase"] = "done"
        self.assertEqual(co.left_line(st, "b"), [])


class Records(unittest.TestCase):
    def finished(self, v):
        c = {"search": search.new(-50, 0), "history": []}
        while not co.done(c):
            x, lvl = search.candidate(c["search"])
            co.record(c, x, lvl, x >= v)
        return c

    def test_confirm_failure_moves_up_by_one(self):
        c = {"search": search.new(-50, 0, fail=-21), "history": []}
        co.record(c, -20, search.PROBE, True)
        self.assertEqual(search.candidate(c["search"]), (-20, search.CONFIRM))
        co.record(c, -20, search.CONFIRM, False)
        self.assertEqual((co.value(c), co.fail_of(c), co.done(c)), (-19, -20, False))
        self.assertEqual(search.candidate(c["search"]), (-19, search.CONFIRM))
        co.record(c, -19, search.CONFIRM, True)
        self.assertTrue(co.done(c))

    def test_blame_is_a_failure_at_the_current_value(self):
        c = self.finished(-30)
        co.record_blame(c)
        self.assertEqual((co.value(c), co.fail_of(c), co.done(c)), (-29, -30, False))

    def test_pick_core_in_rounds(self):
        """The short tests first, the core with the fewest next; then the long tests."""
        st = new()
        st["cores"][0] = self.finished(-20)
        co.record(st["cores"][1], -25, search.PROBE, True)
        self.assertEqual(co.pick_core(st), 2)
        for k in (2, 3, 4, 5):
            co.record(st["cores"][k], -25, search.PROBE, True)
        self.assertEqual(co.pick_core(st), 1)
        co.record_blame(st["cores"][0])                                  # due for a long test: after the short ones
        self.assertEqual(co.pick_core(st), 1)
        for k in range(1, 6):
            st["cores"][k] = self.finished(-20)
        self.assertEqual(co.pick_core(st), 0)
        self.assertEqual(co.next_test(st), (0, -19, search.CONFIRM))

    def test_parts_and_values_of_a_test(self):
        """The loads of the search on the target core. The others are above their last passes, at most at 0: by 3 steps when
        they passed the long test, by 5 when they passed short ones only: such a value may sit at the edge, and its failure
        would count against the core under test. For a test at or above 0 they are at 0."""
        st = new()
        for k in (0, 2):
            st["cores"][k] = self.finished(FIELD[k])
        co.record(st["cores"][3], -3, search.PROBE, True)               # 5 above its pass would be positive: 0
        co.record(st["cores"][4], -25, search.PROBE, True)              # short tests only
        self.assertEqual((co.LIFT_DONE, co.LIFT), (3, 5))
        self.assertEqual(co.target_values(st, 1, -20), [FIELD[0] + 3, -20, FIELD[2] + 3, 0, -20, 0])
        self.assertEqual(co.target_values(st, 1, 1), [0, 1, 0, 0, 0, 0])
        self.assertEqual(co.target_values(st, 1, 0), [0] * 6)
        self.assertEqual(self.parts(co.test_parts(st, 1, 180)), [("storm", 180)])
        self.assertEqual(self.parts(co.test_parts(st, 1, 180, end=True)), [("storm", 150), ("alone", 30)])

    @staticmethod
    def parts(parts):
        return [(load.name, round(seconds)) for load, seconds in parts]

    def test_every_load_has_the_whole_length_and_the_one_that_failed_goes_first(self):
        st = new(p=fakes.co_plan(["storm", "switch", "veryshort"]))
        self.assertEqual(self.parts(co.test_parts(st, 1, 180)), [("storm", 180), ("switch", 180), ("veryshort", 180)])
        st["cores"][1]["history"] += [{"value": -9, "ok": False, "kind": "step", "why": "x", "load": "veryshort"},
                                      {"value": -8, "ok": True, "kind": "step", "why": None, "load": "veryshort"},
                                      {"value": -9, "ok": False, "kind": "blame", "why": "x"}]
        self.assertEqual(self.parts(co.test_parts(st, 1, 180)), [("veryshort", 180), ("storm", 180), ("switch", 180)])
        self.assertEqual(self.parts(co.test_parts(st, 0, 60, end=True)),
                         [("storm", 50), ("switch", 50), ("veryshort", 50), ("alone", 10)])

    def test_the_room_of_a_core_the_end_raised_counts_from_where_it_is_now(self):
        """The end test raises a core by a backoff and leaves its search as it is (`co start --cores` keeps both)."""
        c = self.finished(-30)
        self.assertEqual(co.lifted(c), -27)
        c["backoff"] = 2
        self.assertEqual(co.lifted(c), -25)
        co.record_blame(c)                                              # failed at -30: -29 is due for a long test
        self.assertFalse(co.done(c))
        self.assertEqual((co.value(c), c["backoff"], co.lifted(c)), (-29, 1, -23))

    def test_blamed_core(self):
        """Only a machine check from a per-core bank names another core: the hardware sets the CPU. The engine runs on
        the core under test, and any other kernel line may come from any process."""
        st = new()
        st["cores"][2] = self.finished(-20)
        st["cores"][4] = self.finished(-30)

        def mce(*cpus):
            return eng.Result(eng.Outcome.FAIL, "kernel: x", cpus[0], mce_cpus=cpus)
        self.assertEqual(co.blamed_core(st, 0, mce(8)), 2)               # cpu 8 = core 2's SMT sibling
        self.assertIsNone(co.blamed_core(st, 2, mce(8)))                 # it names the core under test
        self.assertIsNone(co.blamed_core(st, 0, mce(8, 4)))              # two other cores: not one to blame
        self.assertEqual(co.blamed_core(st, 0, mce(2, 8)), 2)            # both threads of one core
        self.assertEqual(co.blamed_core(st, 0, mce(3)), 3)               # at 0: it fails at the BIOS baseline
        self.assertIsNone(co.blamed_core(st, 0, mce(99)))                # not a CPU of this machine
        self.assertIsNone(co.blamed_core(st, 0, eng.Result(eng.Outcome.FAIL, "kernel: x", 8)))
        self.assertIsNone(co.blamed_core(st, 0, eng.Result(eng.Outcome.FAIL, "x", 8, from_status=True)))
        self.assertIsNone(co.blamed_core(st, 0, eng.Result(eng.Outcome.PASS)))

    def test_crash_blame(self):
        st = new()
        st["cores"][2] = self.finished(-20)
        boot = fakes.mce_lines(8, "Execution Unit", corrected=False, prefix="Dec 11 kernel: ")
        self.assertEqual(co.crash_blame(st, 0, boot), 2)
        self.assertIsNone(co.crash_blame(st, 2, boot))
        self.assertIsNone(co.crash_blame(st, 0, fakes.mce_lines(8, "L3 Cache", corrected=False)))
        self.assertIsNone(co.crash_blame(st, 0, ["x86/amd: Previous system reset reason [0x08000800]"]))

    def test_final_failed(self):
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        co.final_failed(st, 4)
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0, 0, 0, 0, 1, 0])
        co.final_failed(st, None)
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [1, 1, 1, 1, 2, 1])
        for _ in range(co.FINAL_MAX_TRIES - 2):
            co.final_failed(st, 0)
        self.assertEqual(st["phase"], "aborted")

    def test_the_tests_of_all_cores_count_for_each_core(self):
        """They find one core after the other, so their failures are counted as those of the end test: many cores that need a step
        do not stop the search, one that fails again and again does. A failure that moves no core counts as before."""
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        join, jump, together = co.all_core_tests(st)
        for k in range(6):
            for _ in range(2):
                self.assertIn(f"jump test: the failure was on core {k}", co.final_failed(st, k, t=jump))
        self.assertEqual((st["phase"], st.get("final_tries", 0)), ("search", 0))
        self.assertEqual([c["backoff"] for c in st["cores"]], [2] * 6)
        self.assertEqual({h["kind"] for c in st["cores"] for h in c["history"]}, {"jump"})
        for _ in range(co.CORE_MAX_TRIES - 2):
            self.assertIn("join test: the failure was on core 4", co.final_failed(st, 4, t=join))    # each for itself
            self.assertIn("long test of all cores: the failure was on core 4", co.final_failed(st, 4, t=together))
            st["cores"][4]["backoff"] = 0                                                            # so that it can move
            text = co.final_failed(st, 4, t=jump)
        self.assertIn("It failed 8 times: stopping", text)
        self.assertEqual((st["phase"], st["note"]), ("aborted", "core 4 failed the jump test 8 times"))
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        for t, name in ((jump, "jump test"), (join, "join test"), (together, "long test of all cores"), (None, "final check")):
            self.assertIn(f"{name}: the failure names no core", co.final_failed(st, None, t=t))
        self.assertEqual(st["final_tries"], 4)

    def test_shown_bounds(self):
        """The status counts the failures of the tests at the end, which are in the history and in no search."""
        st = new(known=[-26, -31, -19, -26, -36, -39])
        c = st["cores"][1]
        self.assertEqual(co.shown_bounds(new()["cores"][0]), (0, None))
        self.assertEqual(co.shown_bounds(c), (0, -31))
        c["search"] = self.finished(-30)["search"]
        self.assertEqual(co.shown_bounds(c), (-30, -31))
        for v, kind in ((-30, "end"), (-29, "final")):
            c["history"].append({"value": v, "ok": False, "kind": kind, "why": "x"})
            self.assertEqual(co.shown_bounds(c), (v + 1, v))
        c["history"].append({"value": -28, "ok": True, "kind": "end", "why": None})
        self.assertEqual(co.shown_bounds(c), (-28, -29))
        c["backoff"] = 2
        co.final_failed(st, 1, why="cpu 1")                                    # named in the final check: in its history too
        self.assertEqual(c["history"][-1], {"value": -28, "ok": False, "kind": "final", "why": "cpu 1"})
        self.assertEqual(co.shown_bounds(c), (-27, -28))
        co.final_failed(st, None)                                              # a freeze names no core: no failed value
        self.assertEqual(co.shown_bounds(c), (-27, -28))
        c["history"].append({"value": 0, "ok": False, "kind": "final", "why": "x"})      # no evidence at 0: not counted
        self.assertEqual(co.shown_bounds(c), (-27, -28))

    def test_a_failure_of_the_search_uses_up_the_backoff(self):
        """The backoff counts from the old limit: kept in full on the raised one, the core would end too high."""
        for failed, want, backoff in ((-28, -27, 0),        # at its final value: one above it, not three
                                      (-30, -28, 1),        # at its old limit: the final value stays
                                      (-33, -28, 2),        # already known: nothing changes
                                      (-20, -19, 0), (0, 1, 0)):
            c = dict(self.finished(-30), backoff=2)
            self.assertEqual(co.final_value(c, 0), -28)
            co.record_blame(c, failed)
            self.assertEqual((co.final_value(c, 0), c["backoff"]), (want, backoff), failed)
        c = dict(self.finished(-30), backoff=2)
        co.record_blame(c, -25)                             # --margin 3: the new limit is -24, the margin comes on top
        self.assertEqual(co.final_value(c, 3), -21)

    def test_final_values(self):
        st = new()
        st["cores"] = [self.finished(v) for v in [-25, -29, -18, -25, -35, -1]]
        st["cores"][4]["backoff"] = 2
        self.assertEqual(co.final_values(st, 3), [-22, -26, -15, -22, -30, 0])

    def test_end_test_due(self):
        """Each core once alone at its final value; again only when that value went down (a lower --margin), not
        after a backoff, which makes it safer."""
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        self.assertEqual(co.ends_due(st, 0)[0], 0)
        for k in range(6):
            st["cores"][k]["end_passed"] = FIELD[k] + 2
        self.assertEqual(co.ends_due(st, 2), [])
        st["cores"][3]["backoff"] = 1
        self.assertEqual(co.ends_due(st, 2), [])                 # higher than what passed: no new test
        self.assertEqual(co.ends_due(st, 0)[0], 0)                    # a lower margin: every core again

    def test_end_values(self):
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        self.assertEqual(co.end_values(st, 2, -16), [*FIELD[:2], -16, *FIELD[3:]])
        st["cores"][1]["backoff"] = 2                                    # the others at their final values
        self.assertEqual(co.end_values(st, 2, -16), [FIELD[0], FIELD[1] + 2, -16, *FIELD[3:]])
        self.assertEqual(co.end_values(st, 2, 0), [0] * 6)

    def test_end_failed(self):
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        st["phase"] = "final"
        st["cores"][4]["end_passed"] = -34
        text = co.end_failed(st, 4, -35)
        self.assertIn("core 4 moves up by 1", text)
        self.assertEqual([c.get("backoff", 0) for c in st["cores"]], [0, 0, 0, 0, 1, 0])
        self.assertNotIn("end_passed", st["cores"][4])
        self.assertEqual(st["phase"], "final")

    def test_an_end_test_moves_a_core_up_as_often_as_it_fails(self):
        """No number of failures stops the search in an end test, as 8 do in a test of all cores: a core's limit alone can lie
        many steps above the one its search found. The backoff ends at 0, where the end test decides on a positive value. Also
        for a core of a version that counted them and stopped at 8 (`end_tries`)."""
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        st["phase"] = "final"
        c = st["cores"][4]
        c["end_tries"] = co.CORE_MAX_TRIES
        for n in range(1, -FIELD[4] + 5):
            v = co.final_values(st, 0)[4]
            self.assertEqual(v, min(0, FIELD[4] + n - 1))
            if v == 0:
                break
            text = co.end_failed(st, 4, v)
            self.assertEqual(text, f"end test: core 4 failed alone at {v:+d}; core 4 moves up by 1 and is tested alone again")
            self.assertEqual((st["phase"], st.get("note"), c["backoff"]), ("final", None, n))
        self.assertEqual((n, co.final_values(st, 0)), (-FIELD[4] + 1, [*FIELD[:4], 0, FIELD[5]]))
        self.assertFalse(co.unstable(c))
        self.assertIn("UNSTABLE AT STOCK SETTINGS", co.end_failed(st, 4, 0))          # from there on: +1 to +10
        self.assertTrue(co.unstable(c))
        self.assertEqual(st["phase"], "final")

    def test_the_default_test_goes_first_once_it_has_failed_the_core(self):
        """What fails a core mostly fails it within seconds, so the default test on the core alone runs first when it ended the
        last failed test of this core: one core passed 52 minutes of storms seven times before that part failed it. A storm on
        a hot CPU that failed later does not change the order, a load that failed later does. And once it has failed a core,
        it runs there for as long as a load, first or last: in a sixth of the time it passes by luck a step or two too low."""
        st = new(p=fakes.co_plan(["storm", "switch"]))
        h = st["cores"][1]["history"]
        h += [{"value": -9, "ok": False, "kind": "step", "why": "x", "load": "switch"},
              {"value": -8, "ok": True, "kind": "end", "why": None, "load": "alone"}]                 # it passed: nothing
        self.assertEqual(self.parts(co.test_parts(st, 1, 60, end=True)), [("switch", 50), ("storm", 50), ("alone", 10)])
        self.assertEqual(co.end_test_minutes(st, 1), co.end_test_minutes(st, 0))
        h.append({"value": -8, "ok": False, "kind": "end", "why": "x", "load": "alone"})
        self.assertEqual(self.parts(co.test_parts(st, 1, 60, end=True)), [("alone", 50), ("switch", 50), ("storm", 50)])
        self.assertEqual(self.parts(co.test_parts(st, 0, 60, end=True)), [("storm", 50), ("switch", 50), ("alone", 10)])
        self.assertEqual(self.parts(co.test_parts(st, 1, 60)), [("switch", 60), ("storm", 60)])     # no such part in a short test
        first, rest = co.alone_first(st, 1, co.test_parts(st, 1, 60, end=True))
        self.assertEqual((self.parts(first), self.parts(rest)), ([("alone", 50)], [("switch", 50), ("storm", 50)]))
        minutes = co.end_minutes(st)
        self.assertAlmostEqual(co.end_test_minutes(st, 1) - co.end_test_minutes(st, 0), minutes * 4 / 6, places=1)
        h += [{"value": -7, "ok": True, "kind": "end", "why": None},                                  # a pass says nothing
              {"value": -7, "ok": False, "kind": "end", "why": "x", "load": "storm", "hot": True}]
        self.assertEqual(self.parts(co.test_parts(st, 1, 60, end=True)), [("alone", 50), ("switch", 50), ("storm", 50)])
        h.append({"value": -6, "ok": False, "kind": "end", "why": "x", "load": "storm"})
        parts = co.test_parts(st, 1, 60, end=True)
        self.assertEqual(self.parts(parts), [("storm", 50), ("switch", 50), ("alone", 50)])         # last again, and still long
        self.assertEqual((co.alone_first(st, 1, parts)[0], self.parts(co.alone_first(st, 1, parts)[1])), ([], self.parts(parts)))

    def test_the_time_left_counts_the_longer_end_test_of_such_a_core(self):
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        st["phase"] = "final"
        before = co.minutes_left(st)
        st["cores"][3]["history"].append({"value": -30, "ok": False, "kind": "end", "why": "x", "load": "alone"})
        self.assertAlmostEqual(co.minutes_left(st) - before, co.end_minutes(st) * 4 / 6, places=1)
        st["testing"] = {"kind": "end", "core": 3, "value": -29, "boot": "b", "t": 0}
        whole = co.end_test_minutes(st, 3)
        self.assertGreater(whole, co.end_test_minutes(st, 0))
        self.assertAlmostEqual(co.minutes_left(st, elapsed=10_000), co.minutes_left(st) - whole, places=1)     # all of it done

    def test_the_default_test_as_a_load_of_the_search_is_a_load(self):
        """A plan can name it (`--loads alone,storm`, as `rank` may advise). Then it is searched with like every load: it does
        not run before the storms on a hot CPU, not even as the first load of a core that nothing failed, and the part at the
        end keeps its sixth."""
        st = new(p=fakes.co_plan(["alone", "storm"]))
        st["cores"] = [self.finished(v) for v in FIELD]
        st["phase"] = "final"
        parts = co.test_parts(st, 1, 60, end=True)
        self.assertEqual(self.parts(parts), [("alone", 50), ("storm", 50), ("alone", 10)])
        self.assertEqual((co.alone_first(st, 1, parts)[0], self.parts(co.alone_first(st, 1, parts)[1])), ([], self.parts(parts)))
        st["cores"][1]["history"] += [{"value": -20, "ok": False, "kind": "end", "why": "x", "load": "storm"},
                                      {"value": -19, "ok": False, "kind": "end", "why": "x", "load": "alone"}]
        parts = co.test_parts(st, 1, 60, end=True)
        self.assertEqual(self.parts(parts), [("alone", 50), ("storm", 50), ("alone", 10)])
        self.assertEqual(co.alone_first(st, 1, parts)[0], [])

    def test_positive_only_after_a_failure_at_0(self):
        """A failure at or above 0 extends the range to +10; the margin, a backoff and a freeze never go positive."""
        c = self.finished(-2)
        self.assertFalse(co.unstable(c))
        self.assertEqual(co.final_value(dict(c, backoff=5), 3), 0)            # -2 + 3 + 5, but never above 0
        self.assertFalse(co.record(c, -1, search.PROBE, False))                # below 0: nothing extends
        self.assertTrue(co.record(c, 0, "end", False))                         # at 0: unstable at stock
        self.assertEqual((co.value(c), co.fail_of(c), co.unstable(c)), (1, 0, True))
        self.assertFalse(co.record(c, 1, search.CONFIRM, False))               # already: not "new" again
        self.assertEqual(search.candidate(c["search"]), (2, search.CONFIRM))
        co.record(c, 2, search.CONFIRM, True)
        self.assertEqual((co.value(c), co.done(c)), (2, True))
        self.assertEqual(co.final_value(dict(c, backoff=3), 3), 2)             # a positive value gets no margin
        self.assertEqual(co.idle_value(c), 2)                                  # idles at +2, not at 0

    def test_beyond_plus_10_halts(self):
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD]
        c = st["cores"][5]
        co.record(c, 0, "end", False)
        for v in range(1, co.POSITIVE_MAX):
            co.record(c, v, search.CONFIRM, False)
        self.assertIsNone(co.halt_beyond(st))
        self.assertEqual(co.next_test(st), (5, 10, search.CONFIRM))           # +10 is tested
        co.record(c, 10, search.CONFIRM, False)
        self.assertEqual(co.beyond(st), [5])
        self.assertEqual(co.passed_values(st)[5], co.POSITIVE_MAX)             # never written above +10
        text = co.halt_beyond(st)
        self.assertEqual(st["phase"], "aborted")
        self.assertIn("failed even at CO +10", text)
        self.assertIn("PBO limits, a memory overclock, VSOC", text)
        self.assertIn("failed even at CO +10", st["note"])

    def test_final_failed_at_the_top(self):
        st = new()
        st["cores"] = [self.finished(v) for v in FIELD[:5] + [-1]]
        st["params"]["margin"] = 2                                             # core 5 at 0 in the final check
        text = co.final_failed(st, 5)                                          # named by the engine: nothing moves
        self.assertIn("cannot move on that evidence", text)
        self.assertEqual((co.value(st["cores"][5]), st["cores"][5].get("backoff", 0)), (-1, 0))
        text = co.final_failed(st, 5, hard=True)                               # its own bank: unstable at stock
        self.assertIn("UNSTABLE AT STOCK", text)
        self.assertEqual((co.value(st["cores"][5]), co.done(st["cores"][5])), (1, False))
        self.assertEqual(st["final_tries"], 2)

    def test_the_prior_leaves_out_unstable_cores(self):
        st = new()
        st["cores"][:3] = [self.finished(v) for v in (-20, -30, -25)]
        co.record(st["cores"][2], 0, "end", False)
        co.record(st["cores"][2], 1, search.CONFIRM, True)
        self.assertEqual(co.prior_for(st, 3), search.Prior(-25, co.PRIOR_SIGMA))      # median of -20 and -30

    def test_policy_does_not_touch_other_cores(self):
        st = new()
        before = copy.deepcopy(st["cores"][1:])
        co.record(st["cores"][0], -10, search.PROBE, False)
        self.assertEqual(st["cores"][1:], before)


if __name__ == "__main__":
    unittest.main()
