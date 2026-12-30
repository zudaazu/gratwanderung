# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The Curve Shaper written at runtime: the phase `table` between the search and the BIOS (shaper.py, shaper_policy.py), the
check at `curve start` that this works on the machine, and the check of the BIOS fields at `curve verify`."""

import json
import os
import re
import unittest
from unittest import mock

import fakes
from fakes import MachineReset
from gratwanderung_tune import cli, curve, freqwin, points, results, shaper, shaper_policy, watch
from gratwanderung_tune import engine as eng
from gratwanderung_tune.context import Stopped
from gratwanderung_tune.smu import shaper_rows
from gratwanderung_tune.state import TuneError
from test_shaper_service import BASE, DEFAULT_WINDOW, HIGH, LOW, MED, MIN, SHAPER, Machine, band_limits, fail_named_none

ZERO = [[0, 0, 0]] * 5
RAISED = [SHAPER[MIN], SHAPER[LOW] + 2, *SHAPER[MED:]]          # what Low +2 makes of the search's table


class TableTest(unittest.TestCase):
    def setUp(self):
        self.m = self.machine()

    def machine(self, **kw):
        return Machine(msrs=fakes.FollowingMsrs, **kw)

    def start(self, *argv):
        self.m.co_done()
        self.assertEqual(self.m.curve("start", *argv), 0)

    def nothing_applied(self):
        self.assertEqual((self.m.values(), self.m.t.shaper), ([0] * 6, ZERO))
        self.assertEqual(fakes.read_window(self.m.sysfs, 0), DEFAULT_WINDOW)

    def low_needs_more(self, n=2):
        """The Low band needs n more than it showed in the search, from the end of the search on."""
        m, real = self.m, self.m.ctx.store.save

        def save(kind, st, **kw):
            real(kind, st, **kw)
            if kind == "shaper" and st["phase"] == "table":
                m.engine.band_limits[LOW] = [v + n for v in low]
        low = list(m.engine.band_limits[LOW])
        m.ctx.store.save = save

    def table_runs(self):
        """The runs with the whole table in effect, after the search: its own tests, and the load on all cores before them."""
        return [r for r in [*self.m.engine.runs, *self.m.engine.aside]
                if r["tag"].startswith(("verify", "locate")) or r["tag"] == "heat" and any(r["table"])]

    def enter_in_bios(self, cs=None):
        m, st = self.m, self.m.shaper()
        m.t.bios = dict(zip(fakes.SLOTS_9600X, st["result"]["co"], strict=True))
        m.t.bios_shaper = shaper_rows(cs or st["result"]["cs"])
        m.reboot()


class DirectSearch(TableTest):
    """Every test of the search writes the table: no value of it is emulated with the CO."""

    def searched(self):
        self.start()
        self.m.service()
        return [r for r in [*self.m.engine.runs, *self.m.engine.aside] if not r["tag"].startswith(("verify", "locate"))]

    def test_the_core_runs_at_its_co_and_the_table_has_the_value(self):
        m = self.m
        runs = self.searched()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("enter", SHAPER, BASE))
        self.assertTrue(st["live"])
        seen = set()
        for r in runs:
            if r["tag"] == "heat" or not r["window"] or r["window"] == DEFAULT_WINDOW:
                continue
            band = r["tag"].split("-")[0]
            seen.add(band)
            for k, cpus in enumerate(fakes.CORES_9600X):
                if r["cpus"] and set(r["cpus"]) <= set(cpus):
                    given = r["table"][{"high": HIGH, "med": MED, "slope": MED, "low": LOW, "min": MIN}[band]]
                    self.assertEqual(r["values"][k], BASE[k], r["tag"])
                    self.assertGreaterEqual(BASE[k] + given, -50)
            self.assertLessEqual(max(r["values"]), 0)
        self.assertEqual(seen, {"high", "med", "slope", "low", "min"})
        low = [r["table"] for r in runs if r["tag"].startswith("low-core")]
        self.assertTrue(all(t[MIN] == t[LOW] and t[MED:] == SHAPER[MED:] for t in low), low)     # what was found stays in it
        self.assertGreater(len({t[LOW] for t in low}), 1)
        self.assertIn("the search writes the Curve Shaper itself for every test", "\n".join(
            curve.status_lines(st, m.ctx.system.boot)))
        self.assertIn("every test writes the Curve Shaper itself, and the whole table is tested after the search", self.m.log())

    def test_the_cpu_is_heated_without_a_table(self):
        runs = self.searched()
        heat = [r for r in runs if r["tag"] == "heat" and r["values"] != BASE]          # with BASE: the test of the whole table
        self.assertGreater(len(heat), 20)
        self.assertEqual({(tuple(r["table"]), tuple(r["values"])) for r in heat}, {((0,) * 5, tuple(v + 8 for v in BASE))})

    def test_the_points_of_the_cpu_lie_elsewhere(self):
        """Med at 4775 and High at 5525 MHz, as on a 9600X, and a core that holds only half of Med's value further up: the value
        that is entered holds in every window, with the curve as the CPU has it."""
        limits = band_limits(BASE, [-9, -9, -9, -3, 0, 0, -3])
        m = self.m = Machine(limits=limits, msrs=fakes.FollowingMsrs)
        m.engine.points_khz = [3_600_000, 4_200_000, 4_775_000, 5_525_000, 5_678_948]
        self.searched()
        st = m.shaper()
        self.assertEqual((st["phase"], st["table_rounds"]), ("enter", 1))
        cs = st["result"]["cs"]
        slope = st["slope"]["hi_khz"]

        def at_slope(med):
            return med * (5_525_000 - slope) / 750_000
        self.assertGreaterEqual(at_slope(cs[MED]), -3)
        self.assertLess(at_slope(cs[MED] - 1), -3)
        self.assertLess(cs[MED], -6)                    # emulated, with High's point anywhere, it would be -6
        self.assertEqual(cs[HIGH:], [0, 0])

    def test_a_value_above_meds_point_also_takes_the_join_step(self):
        """Every test of a core in the window Slope ends with the core as the busy core of the join phase, with the FFT, at
        clocks that are free from Med's point up; the table and the CO are those of the test."""
        m = self.m
        runs = self.searched()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["table_rounds"]), ("enter", SHAPER, 1))
        joins = [r for r in runs if r["tag"].endswith("-join")]
        self.assertEqual({r["tag"] for r in joins}, {f"slope-core{k}-join" for k in range(6)})       # High is at 0: none there
        for r in joins:
            k = int(r["tag"][len("slope-core")])
            self.assertEqual((r["cpus"], r["anchor"], r["phases"], r["mix"], r["mem"], r["stop_on_error"]),
                             (None, fakes.CORES_9600X[k], ("join",), "fft", 1, True))
            self.assertEqual(r["window"], (4_800_000, DEFAULT_WINDOW[1]))
            d = r["table"][MED]
            self.assertLess(d, 0)
            self.assertEqual(r["table"], [d, d, d, 0, 0])
            self.assertEqual(r["values"], [v if j == k else v + 2 for j, v in enumerate(BASE)])
        self.assertEqual({r["seconds"] for r in joins}, {60, 12 * 60})                               # short and long tests
        self.assertEqual(sorted(r["tag"] for r in joins if r["seconds"] == 720), sorted(f"slope-core{k}-join" for k in range(6)))
        log = m.log()
        self.assertIn("long test, 73.3 min: 4 storms on a hot CPU, then the other loads, then 12 min of the join step (this core "
                      "busy, the others on and off together) at free clocks from 4800 MHz up", log)
        self.assertNotIn("join step", "\n".join(x for x in log.splitlines() if "BAND Med" in x or "BAND Low" in x))
        self.assertIn("above Med's point a value below 0 also takes the join step (the core busy, the others on and off "
                      "together), at free clocks: 1 min short, 12 min long", "\n".join(curve.status_lines(st, m.ctx.system.boot)))
        self.nothing_applied()

    def a_9600x(self, busy):
        """A CPU with High's point at 5.5 GHz, whose cores hold Med -9 in every window (at 5.3 GHz, where Med takes 29 % of
        its value, they hold 3 below their CO). busy: {core: n}: as the busy core of the join phase that core holds only n
        below its CO, at 5.34 GHz, where Med takes 23 %."""
        m = self.m = Machine(limits=band_limits(BASE, [-9, -9, -9, -3, 0, 0, -99]), msrs=fakes.FollowingMsrs)
        m.engine.points_khz = [3_600_000, 4_200_000, 4_800_000, 5_500_000, 5_678_948]
        m.engine.busy_limits = [v - busy.get(k, 50) for k, v in enumerate(BASE)]
        return m

    def test_the_freezes_of_2026_12_29(self):
        """From the field: core 4 held Med -24 in every window, and froze the PC within 6 s as the busy core of the join phase
        in the tests of the whole table, four times, a step of 1 and an hour apart. Now the search itself runs that step:
        it finds the Med that holds, and the table passes its tests the first time."""
        m = self.a_9600x({4: 2})
        runs = self.searched()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("enter", [-9, -9, -8, 0, 0], BASE))
        self.assertEqual((st["table_rounds"], st["crashes"]), (1, 0))                   # Med -9 takes 2.06 steps there: too much
        failed = [h for h in st["bandstate"][6]["cores"][4]["history"] if not h["ok"]]
        self.assertEqual([(h["value"], h["load"]) for h in failed], [(-9, "join")])
        self.assertIn("FAIL core 4 at -9 in band Slope: gratwanderung: child_crash: signal 11 on cpu 4 (load join, band Slope, "
                      "free clocks); the band needs more than -9", m.log())
        # what failed the core last comes first: right after the light load, before the CPU is heated for the storms
        beside = [r["tag"] for r in runs if r["tag"] in ("heat", "slope-core4-gentle", "slope-core4-join")]
        first = beside.index("slope-core4-join")
        again = beside.index("slope-core4-gentle", first)
        self.assertEqual(beside[again:again + 3], ["slope-core4-gentle", "slope-core4-join", "heat"])
        self.assertEqual(beside[first - 1], "heat")                                       # the first time it came last
        self.assertEqual(beside.count("slope-core4-join"), beside.count("slope-core4-gentle"))   # once in every test
        verify = [r for r in m.engine.aside if r["tag"] == "verify-join"]
        self.assertTrue(verify and all(r["anchor"] is None for r in verify))             # there the engine walks the cores

    def test_without_a_weak_busy_core_the_join_step_changes_nothing(self):
        m = self.a_9600x({})
        self.searched()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["table_rounds"]), ("enter", [-9, -9, -9, 0, 0], 1))

    def test_a_freeze_in_the_join_step_is_charged_to_the_test(self):
        """The PC freezes with core 2 as the busy core: the value failed for the band, by the load `join`, and the search goes
        on one higher."""
        m = self.m
        m.engine.by_tag["slope-core2-join"] = [MachineReset()]
        self.searched()
        st = m.shaper()
        self.assertEqual((m.crashes, st["crashes"], st["phase"]), (1, 1, "enter"))
        failed = [h for h in st["bandstate"][6]["cores"][2]["history"] if not h["ok"]]
        self.assertEqual([(h["load"], h["why"]) for h in failed], [("join", "machine crashed (reboot)")])
        self.assertEqual(st["result"]["cs"][MED], max(SHAPER[MED], failed[0]["value"] + 1))
        self.assertRegex(m.log(), r"CRASH during core 2 at -\d+ in band Slope: the band needs more than -\d+")
        self.nothing_applied()

    def test_the_join_step_does_not_run_after_a_load_that_failed(self):
        """A storm fails core 1 in the window Slope: the test ends there, as a failure by that load. The join step after it
        would pass, and its result would stand for the test."""
        m = self.m
        m.engine.by_tag["slope-core1-storm"] = [eng.Result(eng.Outcome.FAIL, "gratwanderung: child_crash: signal 11", 1,
                                                           from_status=True)]
        runs = self.searched()
        st = m.shaper()
        history = st["bandstate"][6]["cores"][1]["history"]
        failed = [h for h in history if not h["ok"]]
        self.assertEqual([h["load"] for h in failed], ["storm"])
        self.assertIn(f"FAIL core 1 at {failed[0]['value']:+d} in band Slope", m.log())
        gentle, joins = (sum(r["tag"] == f"slope-core1-{x}" for r in runs) for x in ("gentle", "join"))
        self.assertEqual(joins, gentle - 1)                      # every test of the core but that one
        self.assertEqual(st["phase"], "enter")

    def test_a_table_below_the_co_limit(self):
        """Core 5 at -38 holds Low -20 and Min -25: -58 and -63 together. The stage finds them, tests them and asks for them; no
        CO below the CPU's limit is ever written."""
        m = self.m = Machine(limits=[[v + o for v in BASE] for o in (-25, -20, -4, 0, 0, 0, -99)], msrs=fakes.FollowingMsrs)
        self.searched()
        st = m.shaper()
        self.assertEqual((st["phase"], st["table_rounds"]), ("enter", 1))
        self.assertEqual((st["result"]["cs"], st["result"]["co"]), ([-25, -20, -4, 0, 0], BASE))
        self.assertGreaterEqual(min(v for values, _ in m.t.history for v in values.values()), -50)
        self.assertGreaterEqual(min(v for _, table in m.t.history for v in table), -30)

    def test_a_crash_while_the_table_is_written(self):
        """It is charged to the test the values are for: its core, its value."""
        m = self.m
        self.start()
        armed = []

        def crash(tier):
            t = m.shaper()["testing"] or {}
            if t.get("kind") == "band" and t["band"] == MED and t["core"] == 1 and not armed:
                armed.append(t["value"])
                return True
            return False
        m.t.crash_on_shaper = crash
        m.service()
        st = m.shaper()
        self.assertEqual((len(armed), st["crashes"], st["phase"]), (1, 1, "enter"))
        history = st["bandstate"][MED]["cores"][1]["history"]
        self.assertEqual([h["value"] for h in history if not h["ok"]][:1], armed)
        self.assertGreater(st["result"]["cs"][MED], armed[0])

    def test_stop_in_the_search_takes_the_table_back(self):
        m = self.m
        self.start()

        def killed():
            self.assertTrue(any(any(t) for t in m.t.shaper))
            raise KeyboardInterrupt
        m.engine.by_tag["low-core1-switch"] = [killed]
        with self.assertRaises(KeyboardInterrupt):
            m.service()
        m.app.stop_series()
        self.nothing_applied()
        self.assertEqual(m.curve("start"), 0)
        m.service()
        self.assertEqual((m.shaper()["phase"], m.shaper()["result"]["cs"]), ("enter", SHAPER))


class Search(TableTest):
    def test_the_table_is_tested_before_it_goes_into_the_bios(self):
        m = self.m
        self.start()
        self.assertTrue(m.shaper()["live"])
        self.nothing_applied()                                                          # after the check
        self.assertIn([1] * 5, [table for _, table in m.t.history])                      # it wrote every point
        self.assertGreaterEqual(min(min(table) for _, table in m.t.history), -2)
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"], st["table_rounds"]), ("enter", SHAPER, BASE, 1))
        self.nothing_applied()
        self.assertEqual(m.t.unlocked_calls, 0)
        runs = self.table_runs()
        self.assertEqual({(tuple(r["table"]), tuple(r["values"])) for r in runs}, {(tuple(SHAPER), tuple(BASE))})
        # the same tests as `curve verify`, in the same order
        first = next(i for i, r in enumerate(m.engine.runs) if r["tag"].startswith("verify"))
        tags = [r["tag"] for r in m.engine.runs[first:]]
        self.assertEqual(len(tags), 60)
        self.assertEqual((tags[0], tags[53], tags[54]), ("verify-core0-storm-full-gemm", "verify-core5-alone", "verify"))
        self.assertEqual(tags[55:], ["verify-max", "verify-high", "verify-med", "verify-low", "verify-min"])
        self.assertTrue(any(r["tag"] == "verify-jump" for r in runs) and any(r["tag"] == "verify-together" for r in runs))
        log = self.m.log()
        self.assertIn("now the table itself is tested, written at runtime", log)
        self.assertIn("CORE ALONE 0 with the table written at runtime", log)
        self.assertIn("THE TABLE PASSED, written at runtime (round 1)", log)
        self.assertIn("ENTER IN THE BIOS", log.splitlines()[-1])
        self.assertIn("This table passed every test when it was written at runtime (round 1).",
                      "\n".join(curve.status_lines(st, m.ctx.system.boot)))
        self.assertIn("passed when written at runtime, not verified in the BIOS", "\n".join(results.lines(m.ctx.paths)))

    def test_a_table_that_is_too_low_is_raised_without_the_bios(self):
        """Low needs 2 more than the search found: every band alone shows it, Low +2, and the next round follows at once. In the
        BIOS the whole verification runs, from round 1."""
        m = self.m
        self.start()
        self.low_needs_more()
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["table_rounds"], st["verify"]["round"]), ("enter", RAISED, 2, 1))
        self.nothing_applied()
        self.assertIn("the raised table is tested next", self.m.log())
        self.enter_in_bios()
        m.engine.runs.clear()
        writes = m.smu_writes()
        self.assertEqual(m.curve("verify"), 0)
        m.service()
        self.assertEqual((m.shaper()["phase"], len(m.engine.runs)), ("done", 60))
        self.assertEqual(m.smu_writes(), writes)               # it writes nothing
        self.assertIn("VERIFIED", self.m.log(5))

    def test_what_passed_at_a_lower_table_is_not_tested_again(self):
        """Core 2 freezes the machine alone, and again inside the window of Low. After the reset the raised table is written
        again; core 2 goes first, cores 0 and 1 are left out. Later one band fails alone: only the bands run again."""
        m = self.m
        self.start()
        m.engine.by_tag["verify-core2-storm-full"] = [MachineReset()]
        m.engine.by_tag["locate-low-core2-storm-full"] = [fail_named_none()]
        m.engine.by_tag["verify-min"] = [fail_named_none()]
        m.service()
        st = m.shaper()
        self.assertEqual((m.crashes, st["crashes"], st["phase"], st["table_rounds"]), (1, 1, "enter", 3))
        self.assertEqual((st["result"]["cs"], st["result"]["co"]), ([RAISED[MIN] + 2, *RAISED[LOW:]], BASE))
        self.nothing_applied()
        runs = [r for r in m.engine.runs if r["tag"].startswith(("verify", "locate"))]
        alone = [r["tag"].split("-")[1] for r in runs if r["tag"].startswith("verify-core")]
        self.assertEqual(list(dict.fromkeys(alone)), ["core0", "core1", "core2", "core3", "core4", "core5"])
        self.assertEqual([alone.count(f"core{k}") for k in range(6)], [9, 9, 2 + 9, 9, 9, 9])
        self.assertEqual({tuple(r["table"]) for r in runs if r["tag"].startswith("verify-core2")}, {tuple(SHAPER), tuple(RAISED)})
        tags = [r["tag"] for r in runs]
        self.assertEqual(tags.count("verify"), 1)
        self.assertEqual(tags[-10:], ["verify-max", "verify-high", "verify-med", "verify-low", "verify-min"] * 2)
        self.assertIn("CRASH while core 2 was tested alone with the table written at runtime", self.m.log())
        self.enter_in_bios()                                                # there every core and every part runs again
        m.engine.runs.clear()
        m.curve("verify")
        m.service()
        self.assertEqual((m.shaper()["phase"], len(m.engine.runs)), ("done", 60))
        self.assertEqual({r["tag"].split("-")[1] for r in m.engine.runs[:54]}, {f"core{k}" for k in range(6)})

    def core_2_alone_needs(self, need):
        """From the end of the search on, core 2 needs more than the search's table in these bands, but only when it runs alone
        (as on a hot CPU): {band: steps}."""
        m = self.m
        real = m.engine.margin

        def margin(k, v, single, phases):
            base = real(k, v, single, phases)
            if not single or k != 2 or m.shaper()["phase"] != "table":
                return base
            b = m.engine.band_of(k)
            return min([base, *(v - BASE[2] + m.t.shaper[x][2] - SHAPER[x] - n for x, n in need.items() if b in (None, x))])
        m.engine.margin = margin

    def test_a_core_that_is_short_in_two_bands(self):
        """The band is looked for after every failure: with the one of the round before, Med would go up to its end while Low is
        the one that is too low now. High stays at 0: from there on it is the core's own CO."""
        for need, cs, co, rounds in (({MED: 2, LOW: 2}, [3, -1, -2, 0, 0], -18, 3), ({MED: 2, LOW: 4}, [3, 1, -2, 0, 0], -18, 4),
                                     ({HIGH: 2, LOW: 2}, [3, -3, 0, 0, 0], -16, 5)):
            with self.subTest(need=need):
                self.setUp()
                self.start()
                self.core_2_alone_needs(need)
                self.m.service()
                st = self.m.shaper()
                self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"], st["table_rounds"]),
                                 ("enter", cs, [co if k == 2 else v for k, v in enumerate(BASE)], rounds))
                self.assertNotIn("located", st["verify"])                 # in the BIOS the search for a band begins anew

    def busy_core_freezes(self, core=4, ghz=(5.13, 5.08, 5.17, 5.06, 5.31), how="freeze"):
        """The join test of the whole table fails once: this core stops as the busy core, as the engine's log has it, and the PC
        freezes. how "error": the engine reports an error of the core's second CPU instead; "unnamed": the log names no CPU."""
        m = self.m
        a, b = fakes.CORES_9600X[core]
        lines = [f"19:16:08.035 +00:00:08 PHASE join anchor cpus={a},{b} busy, 10 other threads on and off together "
                 f"period=12.4ms duty=74% mix=fft",
                 *(f"19:16:{9 + i:02d}.043 +00:00:{9 + i:02d} HB act= 2/12 units/s=1 | Tctl=96.9 fmax={f:.2f}GHz favg=4.83GHz | j"
                   for i, f in enumerate(ghz)),
                 *{"freeze": [f"19:16:13.934 +00:00:13 SILENT cpus={a} for 0.40 s: their time counters stand still while the "
                               f"other CPUs go on"],
                   "error": [f"19:16:13.934 +00:00:13 !!! COMPUTE ERROR #1 cpu={b} kernel=fft"], "unnamed": []}[how],
                 *(["19:16:14.035 +00:00:14 PHASE join anchor cpus=1,7 busy, 10 other threads on and off together "
                    "period=3.9ms duty=70% mix=fft"] if how != "unnamed" else [])]       # unnamed: the PC froze in that phase

        def fail():
            os.makedirs(m.ctx.paths.logdir, exist_ok=True)
            path = os.path.join(m.ctx.paths.logdir, "20261229-191559-verify-join.log")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            t = m.ctx.system.time() + 60
            os.utime(path, (t, t))
            if how == "error":
                return eng.Result(eng.Outcome.FAIL, "gratwanderung: compute error", b, log=path)
            raise MachineReset()
        m.engine.by_tag["verify-join"] = [fail]

    def test_a_busy_core_that_freezes_the_pc_raises_only_the_bands_that_act_at_its_clock(self):
        """From the field (2026-12-29): core 4 stopped as the busy core of the join phase, at 5.06 GHz and above. After each
        freeze Min and Low were tested alone and raised with Med, though they take nothing above 4.8 GHz."""
        m = self.m
        self.start()
        self.busy_core_freezes()
        m.service()
        st = m.shaper()
        self.assertEqual((m.crashes, st["crashes"], st["phase"], st["table_rounds"]), (1, 1, "enter", 2))
        self.assertEqual((st["result"]["cs"], st["result"]["co"]), ([SHAPER[MIN], SHAPER[LOW], SHAPER[MED] + 1, 0, 0], BASE))
        bands = ["verify-max", "verify-high", "verify-med", "verify-low", "verify-min"]
        alone = [r["tag"] for r in m.engine.runs if r["tag"] in bands]
        self.assertEqual(alone, [*bands[:3], *bands])           # after the freeze, and in the round that passed
        log = m.log()
        self.assertIn("before it, after 14 s, core 4 stopped first (cpu 4), while the others went on", log)
        self.assertIn("all cores together failed; the core that failed ran no slower than 5.06 GHz, and Min and Low take "
                      "nothing there: now Max, High, Med are tested alone, each inside its window, with the table written at "
                      "runtime", log)
        self.assertIn("there): Med +1; the raised table is tested next", log)
        self.nothing_applied()

    def test_an_error_of_a_busy_core_counts_as_its_freeze(self):
        """No freeze: the engine reports an error of the busy core's CPU. The same bands are left."""
        m = self.m
        self.start()
        self.busy_core_freezes(how="error")
        m.service()
        st = m.shaper()
        self.assertEqual((m.crashes, st["phase"], st["table_rounds"]), (0, "enter", 2))
        self.assertEqual(st["result"]["cs"], [SHAPER[MIN], SHAPER[LOW], SHAPER[MED] + 1, 0, 0])
        self.assertIn("ran no slower than 5.06 GHz, and Min and Low take nothing there", m.log())

    def test_a_freeze_that_names_no_core_clears_no_band(self):
        """Core 0 was the busy core, but neither the engine's log nor a machine check says that it stopped."""
        m = self.m
        self.start()
        self.busy_core_freezes(core=0, how="unnamed")
        m.service()
        st = m.shaper()
        self.assertEqual((m.crashes, st["phase"], st["table_rounds"]), (1, "enter", 2))
        self.assertEqual(st["result"]["cs"], [SHAPER[MIN], SHAPER[LOW] + 1, SHAPER[MED] + 1, 0, 0])
        self.assertIn("all cores together failed: every band is now tested alone inside its window", m.log())

    def test_a_core_that_stops_while_it_switches_on_and_off_clears_no_band(self):
        """The core that stopped was not the busy one: it idled in between, and on its way up it passes every clock."""
        m = self.m
        self.start()
        self.busy_core_freezes()
        by = m.engine.by_tag["verify-join"][0]

        def other_core():
            try:
                by()
            except MachineReset:
                path = os.path.join(m.ctx.paths.logdir, "20261229-191559-verify-join.log")
                with open(path) as f:
                    text = f.read().replace("SILENT cpus=4 ", "SILENT cpus=2 ")
                t = os.path.getmtime(path)
                with open(path, "w") as f:
                    f.write(text)
                os.utime(path, (t, t))
                raise
        m.engine.by_tag["verify-join"] = [other_core]
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["table_rounds"]), ("enter", 2))
        self.assertEqual(st["result"]["cs"], [SHAPER[MIN], SHAPER[LOW] + 1, SHAPER[MED] + 1, 0, 0])       # Min is above 0 already
        self.assertIn("core 2 stopped first", m.log())
        self.assertIn("all cores together failed: every band is now tested alone inside its window", m.log())

    def test_the_status_shows_the_bands_that_are_left(self):
        m = self.m
        self.start()
        m.service()
        st = m.shaper()
        st["phase"] = "table"
        shaper_policy.begin_verify(st)
        st["verify"].update(stage="run", passed=["cores"])
        shaper_policy.record_verify(st, False, 4, 5_060_000)
        lines = curve.verify_lines(st, m.ctx.system.boot)
        title = "TEST OF THE TABLE, written at runtime, round 1: about {} min left to find the band that failed"
        self.assertEqual(lines[0], title.format(30))
        self.assertEqual(lines[2], "   Med to Max alone, 10 min each:  Max next   High -   Med -")
        shaper_policy.record_diagnosis(st, 4, True)
        self.assertEqual(curve.verify_lines(st, m.ctx.system.boot)[2],
                         "   Med to Max alone, 10 min each:  Max ok   High next   Med -")
        shaper_policy.record_verify(st, False, 4)                   # no clock: all five, as before
        lines = curve.verify_lines(st, m.ctx.system.boot)
        self.assertEqual(lines[0], title.format(50))
        self.assertEqual(lines[2], "   every band alone, 10 min each:  Max next   High -   Med -   Low -   Min -")

    def test_the_core_that_stopped_first_gets_the_step(self):
        """All cores together fail and name core 4: by an error, by a machine check alone, or as the one that stopped first before
        a freeze. Then High fails alone and names none; the table takes nothing there: core 4 moves up, and no other."""
        for how in ("error", "machine check", "freeze"):
            with self.subTest(how=how):
                m = self.m = self.machine(limits=band_limits(BASE, [3, -3, 0, 0, 0]))
                self.start()
                m.engine.by_tag["verify"] = [{"error": eng.Result(eng.Outcome.FAIL, "gratwanderung: x", 4),
                                              "machine check": eng.Result(eng.Outcome.FAIL, "mce", None, mce_cpus=(10,)),
                                              "freeze": MachineReset()}[how]]
                m.engine.by_tag["verify-high"] = [fail_named_none()]
                with mock.patch.object(shaper.ShaperSeries, "logged_core", return_value=(4, "; core 4 stopped first")):
                    m.service()
                st = m.shaper()
                self.assertEqual((st["phase"], st["crashes"], st["table_rounds"]), ("enter", how == "freeze", 2))
                self.assertEqual(st["result"]["cs"], [3, -3, 0, 0, 0])
                self.assertEqual([v - b for v, b in zip(st["result"]["co"], BASE, strict=True)], [0, 0, 0, 0, 1, 0])
                self.assertIn("the table takes nothing there, so CO +1 for core(s) 4; the raised table is tested next",
                              self.m.log())
                self.nothing_applied()

    def test_a_core_that_fails_in_no_band_ends_too(self):
        """It fails alone every time and in no window: the bands below 0 go up to 0, then its CO, up to 0."""
        m = self.m
        self.start()
        real = m.engine.cpu

        def cpu(seconds, tag, **kw):
            r = real(seconds, tag, **kw)
            return fail_named_none() if tag.startswith("verify-core2") else r
        m.engine.cpu = cpu
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"]), ("aborted", [max(0, v) for v in SHAPER]))
        self.assertGreater(st["result"]["co"][2], BASE[2])
        self.assertEqual([v for k, v in enumerate(st["result"]["co"]) if k != 2], [v for k, v in enumerate(BASE) if k != 2])
        self.nothing_applied()

    def test_a_crash_inside_a_write_of_the_table(self):
        """Values that reset the machine as they are written are charged to the test they were written for."""
        m = self.m
        self.start()
        armed = []

        def crash(tier):
            t = m.shaper()["testing"]                   # None: the last test of the search takes its table back
            if tier == MED and m.shaper()["phase"] == "table" and t and not armed:
                armed.append(t["kind"])
                return True
            return False
        m.t.crash_on_shaper = crash
        m.service()
        st = m.shaper()
        self.assertEqual((armed, st["crashes"], st["phase"]), (["core"], 1, "enter"))
        self.assertIn("core 0 failed alone at its free-running clocks", self.m.log())
        self.assertEqual(st["table_rounds"], 2)

    def test_an_error_and_a_stop_take_the_table_back(self):
        for end in ("error", "stop", "signal"):
            with self.subTest(end=end):
                self.setUp()
                m = self.m
                self.start()
                if end == "error":
                    m.engine.by_tag["verify-core1-switch"] = [eng.EngineError("gratwanderung exited with 4 (tool problem)")]
                    with self.assertRaises(eng.EngineError):
                        m.service()
                elif end == "signal":
                    m.engine.by_tag["verify-core1-switch"] = [Stopped("stop requested")]          # as the engine does it
                    m.service()
                else:                               # `stop` from another terminal, the service killed in the middle of a test
                    def killed():
                        raise KeyboardInterrupt
                    m.engine.by_tag["verify-core1-switch"] = [killed]
                    with self.assertRaises(KeyboardInterrupt):
                        m.service()
                    self.assertEqual(m.t.shaper, shaper_rows(SHAPER))
                    m.app.stop_series()
                    self.assertIn("CO and Curve Shaper back to 0", self.m.log(3))
                self.nothing_applied()
                st = m.shaper()
                self.assertEqual((st["phase"], st["verify"]["held"], st["testing"]), ("table", [0], None))
                with self.assertRaisesRegex(TuneError, "not ready for the BIOS"):
                    m.curve("verify")
                self.assertEqual(m.curve("start"), 0)                          # resumes where it was
                m.service()
                self.assertEqual((m.shaper()["phase"], m.shaper()["table_rounds"]), ("enter", 1))

    def test_the_rounds_end(self):
        m = self.m
        self.start()
        m.engine.by_tag["verify"] = [fail_named_none() for _ in range(99)]
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "aborted")
        self.assertIn(f"{shaper_policy.TABLE_ROUNDS} times", st["note"])
        self.assertEqual(99 - len(m.engine.by_tag["verify"]), shaper_policy.TABLE_ROUNDS)
        self.nothing_applied()
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot))
        self.assertIn("NOT for the BIOS: it did not pass", text)
        self.assertNotIn("enter in the BIOS", text)

    def test_a_last_round_that_ends_with_a_crash(self):
        m = self.m
        self.start()
        with mock.patch.object(shaper_policy, "TABLE_ROUNDS", 0):
            m.engine.by_tag["verify-min"] = [MachineReset()]
            m.engine.by_tag["verify"] = [fail_named_none()]
            m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["crashes"]), ("aborted", 1))
        self.assertIn("the table failed its tests", st["note"])

    def test_a_table_that_changed_does_not_count(self):
        """A value gets lost or is set during a test, in the search or after it: the test is repeated, with the right values. When
        the table cannot be written, the service ends, and the CO is at 0."""
        m = self.m
        self.start()

        def set_low(v):
            def run():
                m.t.shaper[LOW] = [v] * 3
            return run
        m.engine.by_tag["verify-core1-switch"] = [set_low(0)]
        m.engine.by_tag["high-core1-switch"] = [set_low(-7)]
        m.engine.by_tag["verify"] = [set_low(0)]
        m.service()
        self.assertEqual((m.shaper()["phase"], m.shaper()["table_rounds"], m.shaper()["result"]["cs"]), ("enter", 1, SHAPER))
        self.assertEqual(self.m.log().count("IGNORED"), 3)
        self.assertIn("IGNORED verification: the Curve Shaper in effect is Min +3, Low 0, ", self.m.log())
        self.assertIn("IGNORED core 1 alone: the Curve Shaper in effect is Min +3, Low 0, ", self.m.log())
        self.assertRegex(self.m.log(), r"IGNORED core 1 at \+0 in band High: .* Low -7, .* instead of Min 0, Low 0, Med 0")
        self.setUp()
        m = self.m
        self.start()
        real = m.t._run
        m.t._run = lambda box, msg, arg, slot: (1, (0,) * 6) if msg == 0xA6 else real(box, msg, arg, slot)
        m.t.shaper[LOW] = [-7] * 3
        with self.assertRaisesRegex(TuneError, "read back"):
            m.service()
        self.assertEqual(m.values(), [0] * 6)

    def test_status_and_panel(self):
        m = self.m
        self.start()
        seen, real = [], m.ctx.store.save

        def save(kind, st, **kw):
            real(kind, st, **kw)
            if kind == "shaper" and st["phase"] == "table":
                rows = [watch.as_row(r).text for s in curve.watch_sections(st, m.ctx.system.boot) for r in s.rows]
                seen.append("\n".join([*curve.status_lines(st, m.ctx.system.boot), "PANEL", *rows]))
        m.ctx.store.save = save
        m.engine.by_tag["verify-core2-switch"] = [fail_named_none()]
        m.service()
        text = "\n".join(seen)
        for want in ("TEST OF THE TABLE, written at runtime, round 1: about", "NOT for the BIOS yet: it is still tested",
                     "Not for the BIOS yet, being tested: Curve Optimizer",
                     "testing core 0 alone with the table written at runtime",
                     "testing core 2 inside the window of Low with the table written at runtime",
                     "testing all cores with the table written at runtime since"):
            self.assertIn(want, text)
        row = r" +every core alone, 27.3 min each: +"
        self.assertRegex(text, r"round 2: about .*\n" + row + "0 ok   1 ok   2 testing   3 -   4 -   5 -")
        self.assertRegex(text, row + r"0 ok   1 ok   2 ok   3 ok   4 ok   5 ok\n +all cores together.*testing")
        self.assertNotIn("BIOS values", text)


class Start(TableTest):
    def test_where_it_does_not_work_the_stage_is_as_before(self):
        def no_voltage(m):
            m.app.msrs = fakes.FollowingMsrs(m.t, follows=False)

        def no_msr(m):
            m.app.msrs = fakes.NoMsrs()

        def no_read(m):
            m.t.shaper_reads = False

        def zeros(m):
            real = m.t._run
            m.t._run = lambda box, msg, arg, slot: (1, (0,) * 6) if msg == 0x84 else real(box, msg, arg, slot)

        def no_max(m):
            real = m.t._run
            m.t._run = lambda box, msg, arg, slot: (0xFF, (0,) * 6) if msg == 0xA6 and arg & 7 == 4 else real(box, msg, arg, slot)
        for prepare, why in ((no_max, "Max = [+1 +1 +1]: SMU status 0xff (failed)"), (no_voltage, "did not follow a write"),
                             (no_msr, "modprobe msr"), (no_read, "unknown command"), (zeros, "no Curve Shaper table")):
            with self.subTest(why=why):
                self.setUp()
                m = self.m
                prepare(m)
                self.start()
                self.assertIn(why, "\n".join(m.lines))
                self.assertFalse(m.shaper()["live"])
                self.nothing_applied()
                writes = sum(c[1] == 0xA6 for c in m.t.calls)
                m.service()
                self.assertEqual((m.shaper()["phase"], m.shaper().get("table_rounds"), m.shaper()["result"]["cs"]),
                                 ("enter", None, SHAPER))
                self.assertEqual(sum(c[1] == 0xA6 for c in m.t.calls), writes)
                m.t.bios = dict(zip(fakes.SLOTS_9600X, BASE, strict=True))
                m.reboot()
                m.engine.shaper[:5] = SHAPER                               # a table that the SMU does not show
                self.assertEqual(m.curve("verify"), 0)                     # nothing to compare: as before
                m.service()
                self.assertEqual(m.shaper()["phase"], "done")

    def test_the_msr_driver_is_loaded_for_the_check(self):
        for path, loads in (("/nonexistent/msr", 1), ("/dev/null", 0)):
            self.setUp()
            with mock.patch.object(cli, "MSR_FILE", path):
                self.start()
            self.assertEqual(self.m.ctx.system.runs.count(["modprobe", "msr"]), loads)

    def test_a_shaper_that_is_not_0_in_the_bios_is_refused(self):
        m = self.m
        m.t.bios_shaper = shaper_rows([0, 0, -7, 0, 0])
        m.reboot()
        m.t.loaded = True
        with self.assertRaisesRegex(TuneError, r"not 0 \(Min 0, Low 0, Med -7, High 0, Max 0\).*Nothing was changed"):
            self.start()
        self.assertEqual((m.shaper(), m.launched, sum(c[1] == 0xA6 for c in m.t.calls)), (None, [], 0))

    def test_not_beside_another_series(self):
        m = self.m
        m.co_done()
        m.ctx.store.save("soc", {"phase": "active", "created": "now"})
        m.ctx.store.set_active("soc")
        m.ctx.systemd.active = True
        with self.assertRaisesRegex(TuneError, "stop it first"):
            m.curve("start")
        self.assertEqual(sum(c[1] == 0xA6 for c in m.t.calls), 0)

    def test_an_unfinished_series_that_does_not_run_is_no_reason(self):
        """The service of a CO search ended by itself (halted, an error) without a `stop`: `curve start` resumes it, and adds the
        stage."""
        m = self.m
        m.app.cmd_co(cli.build_parser().parse_args(["co", "start"]))
        m.ctx.systemd.active = False
        self.assertEqual(m.curve("start"), 0)
        p = m.ctx.store.load("co")["params"]
        self.assertEqual((p["chain"], p["stage2"]["live"]), (True, True))

    def test_a_table_that_does_not_go_back_after_the_check(self):
        m = self.m
        real, n = m.t._run, []

        def run(box, msg, arg, slot):
            if msg == 0xA6:
                n.append(1)
                if len(n) == 3:                                     # the way back: accepted, but nothing happens
                    return 1, (0,) * 6
            return real(box, msg, arg, slot)
        m.t._run = run
        with self.assertRaisesRegex(TuneError, "did not go back to 0.*not started"):
            self.start()
        self.assertEqual((m.shaper(), m.launched), (None, []))

    def test_a_range_above_what_the_shaper_takes(self):
        self.start("--range", "40")
        self.assertFalse(self.m.shaper()["live"])

    def test_after_a_co_search_in_the_same_run(self):
        """The check runs at the start of the search, and its answer goes with the stage's options."""
        m = self.m
        self.assertEqual(m.curve("start"), 0)
        self.assertTrue(m.ctx.store.load("co")["params"]["stage2"]["live"])
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["live"], st["table_rounds"]), ("enter", True, 1))
        self.nothing_applied()


class InTheBios(TableTest):
    def searched(self):
        self.start()
        self.m.service()
        self.assertEqual(self.m.shaper()["phase"], "enter")
        self.m.engine.runs.clear()

    def test_a_forgotten_field_is_noticed(self):
        m = self.m
        self.searched()
        self.enter_in_bios([SHAPER[MIN], 0, *SHAPER[MED:]])
        with self.assertRaisesRegex(TuneError, r"Low 0, .*the result is .*Low -3.*--table-entered"):
            m.curve("verify")
        self.assertEqual((m.shaper()["phase"], len(m.launched)), ("enter", 1))
        self.enter_in_bios()
        self.assertEqual(m.curve("verify"), 0)
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")

    def test_a_table_that_the_smu_does_not_show(self):
        m = self.m
        self.searched()
        self.enter_in_bios([0] * 5)
        m.engine.shaper[:5] = SHAPER                                    # it is in effect all the same
        with self.assertRaisesRegex(TuneError, "--table-entered"):
            m.curve("verify")
        self.assertEqual(m.curve("verify", "--table-entered"), 0)
        self.assertIn("the BIOS shows the result, so the verification goes on", self.m.log(3))
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")

    def test_a_table_that_fails_in_the_bios_after_it_passed_at_runtime(self):
        """It is raised as before, and entered again: with a table in the BIOS nothing is written at runtime."""
        m = self.m
        self.searched()
        self.enter_in_bios()
        m.engine.by_tag["verify-low"] = [fail_named_none()]
        writes = m.smu_writes()
        m.curve("verify")
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["verify"]["round"]), ("enter", RAISED, 2))
        for text in ("\n".join(curve.status_lines(st, m.ctx.system.boot)), "\n".join(results.lines(m.ctx.paths))):
            self.assertNotIn("written at runtime", text)                    # the raised table was not
        self.assertEqual(m.smu_writes(), writes)
        self.assertEqual(m.t.shaper, shaper_rows(SHAPER))
        self.enter_in_bios()
        m.curve("verify")
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")

    def test_a_table_that_changes_during_the_verification(self):
        """Nothing is written here, so it stays wrong: the results do not count, and the verification halts."""
        m = self.m
        self.searched()
        self.enter_in_bios()
        m.curve("verify")

        def lost():
            m.t.shaper[LOW] = [0] * 3
        m.engine.by_tag["verify-core1-switch"] = [lost]
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["pos"]), ("verify", 1))
        self.assertIn("results in a row did not count: the Curve Shaper in effect is Min +3, Low 0", st["note"])

    def test_a_crash_in_the_verification(self):
        """It raises the table, at once in the test of one band, and in the test of all cores after every band was tested alone.
        That ends the round: the new table has to be entered (else the old one in the BIOS would be tested on, and called
        verified)."""
        for tag in ("verify-min", "verify"):
            with self.subTest(tag=tag):
                self.setUp()
                m = self.m
                self.searched()
                self.enter_in_bios()
                m.curve("verify")
                m.engine.by_tag[tag] = [MachineReset()]
                m.service()
                st = m.shaper()
                self.assertEqual((st["phase"], st["crashes"]), ("enter", 1))
                self.assertNotEqual(st["result"]["cs"], SHAPER)
                if tag == "verify-min":
                    self.assertEqual(st["result"]["cs"][MIN], SHAPER[MIN] + 2)
                self.assertEqual(m.t.shaper, shaper_rows(SHAPER))
                self.assertIn("ENTER IN THE BIOS", m.log(3))
                with self.assertRaisesRegex(TuneError, "--table-entered"):
                    m.curve("verify")                                       # the old table is still there

    def test_stop_leaves_the_bios_values(self):
        m = self.m
        self.searched()
        self.enter_in_bios()
        m.curve("verify")
        m.app.stop_series()
        self.assertEqual((m.values(), m.t.shaper), (BASE, shaper_rows(SHAPER)))


P9600X = [3600, 4200, 4775, 5525, 5900]         # where the fake CPU below has its points; Max lies above its clocks


class MeasuredPoints(unittest.TestCase):
    """`curve points`, and the points a new stage takes (cli.App.stage_points), on a CPU whose points are not the assumed
    ones."""

    def machine(self, truth=P9600X, top=5580):
        m = Machine(msrs=fakes.FollowingMsrs)
        m.app.msrs = fakes.ShapedMsrs(m.t, m.sysfs, truth, top)
        return m

    def near(self, got, want=P9600X, mhz=30):
        self.assertEqual(len(got), 4)
        for g, w in zip(got, want, strict=False):
            self.assertLessEqual(abs(g - w), mhz, (got, want))

    def sweeps(self, m):
        """The cores that were measured, in order."""
        return [cpu for cpu, _, tag, _ in m.engine.loads if tag == "points"]

    def stored(self, m):
        with open(m.ctx.paths.points) as f:
            return json.load(f)

    def test_curve_points(self):
        m = self.machine()
        self.assertEqual(m.curve("points"), 0)
        text = "\n".join(m.lines)
        got = re.search(r"RESULT: the points Min to High of this CPU are (\d+), (\d+), (\d+), (\d+) MHz: `curve start` "
                        r"searches with them", text)
        self.near([int(x) for x in got.groups()])
        self.assertIn("core 0 (cpus [0, 6])", text)
        self.assertEqual(self.sweeps(m), [0])                               # the first core of the one CCD
        doc = self.stored(m)
        self.assertEqual((doc["cpu"]["slots"], list(doc["cores"]), doc["version"]), (fakes.SLOTS_9600X, ["0"], points.VERSION))
        self.assertGreater(len(doc["cores"]["0"]["readings"]), points.MIN_READINGS)        # every reading is kept, for a report
        # nothing stays: the table, the limits, the CO (never written), the register file
        self.assertEqual((m.values(), m.t.shaper, [c for c in m.t.calls if c[1] == 0x35]), ([0] * 6, ZERO, []))
        self.assertEqual(fakes.read_window(m.sysfs, 0), DEFAULT_WINDOW)
        self.assertTrue(m.app.msrs.closed)
        self.assertIn("RESULT: the points Min to High of this CPU are", m.log(3))

    def test_curve_points_of_chosen_cores(self):
        m = self.machine()
        self.assertEqual(m.curve("points", "--cores", "1,4", "--steps", "8"), 0)
        self.assertEqual((self.sweeps(m), list(self.stored(m)["cores"])), ([1, 4], ["1", "4"]))
        self.assertEqual(m.curve("points", "--cores", "all"), 0)
        self.assertEqual((self.sweeps(m)[2:], len(self.stored(m)["cores"])), (list(range(6)), 6))

    def test_curve_points_refused(self):
        m = self.machine()
        for change, argv, text in (
                (lambda: None, ("--steps", "0"), "--steps takes 1 to 20"),
                (lambda: None, ("--cores", "7"), "core"),
                (lambda: m.t.values.update({4: -3}), (), r"the CO in effect is \[0 0 -3 0 0 0\]"),
                (lambda: (m.t.values.clear(), setattr(m.t, "shaper", shaper_rows([0, -2, 0, 0, 0]))), (),
                 "the Curve Shaper is not 0 .* the points are measured from a table of 0")):
            change()
            with self.assertRaisesRegex(TuneError, text):
                m.curve("points", *argv)
        m.t.shaper = [list(r) for r in ZERO]
        m.begin_stage()                                                     # a stage that runs
        with self.assertRaisesRegex(TuneError, "a shaper series is running; stop it first"):
            m.curve("points")
        self.assertEqual((self.sweeps(m), m.t.shaper), ([], ZERO))

    def test_a_new_stage_measures_once_and_searches_with_the_points(self):
        m = self.machine()
        m.co_done()
        self.assertEqual(m.curve("start"), 0)
        st = m.shaper()
        self.near(st["params"]["points"])
        self.assertEqual([b["point_mhz"] for b in st["bands"][:4]], st["params"]["points"])
        self.assertEqual([(b["lo_khz"], b["hi_khz"]) for b in st["bands"][1:4]],
                         [(lo * 1000, hi * 1000) for lo, hi in zip(st["params"]["points"], st["params"]["points"][1:],
                                                                   strict=False)])
        text = "\n".join(m.lines)
        self.assertIn("measuring where the Curve Shaper's points lie on this CPU, once (core(s) 0;", text)
        self.assertIn("the points Min to High, measured on this CPU: " + ", ".join(map(str, st["params"]["points"])), text)
        self.assertEqual((self.sweeps(m), m.t.shaper), ([0], ZERO))
        m.lines.clear()
        m.ctx.store.set_stop(True)
        self.assertEqual(m.curve("start", "--fresh"), 0)                    # the result is kept: no second measurement
        self.assertEqual((self.sweeps(m), m.shaper()["params"]["points"]), ([0], st["params"]["points"]))
        self.assertNotIn("measuring where", "\n".join(m.lines))

    def test_points_given_by_hand_are_taken_as_they_are(self):
        m = self.machine()
        m.co_done()
        self.assertEqual(m.curve("start", "--points", "3500,4100,4700,5200"), 0)
        self.assertEqual((m.shaper()["params"]["points"], self.sweeps(m)), ([3500, 4100, 4700, 5200], []))

    def test_without_a_result_the_stage_keeps_the_assumed_points(self):
        """The voltage follows the table, but the clock does not follow the limits (the fake of the other tests): no points.
        That is no failure of the start."""
        m = Machine(msrs=fakes.FollowingMsrs)
        m.co_done()
        self.assertEqual(m.curve("start"), 0)
        self.assertEqual(m.shaper()["params"]["points"], list(freqwin.DEFAULT_POINTS_MHZ))
        self.assertRegex("\n".join(m.lines), r"no measured points \(core 0: the table moved the voltage by 15 mV or more at "
                         r"only \d+ of the clocks \(12 are needed\)\): the search keeps the assumed ones. `sudo "
                         r"gratwanderung-tune curve points` measures again")
        self.assertEqual(m.t.shaper, ZERO)

    def test_a_measurement_that_fails_is_no_failure_of_the_start(self):
        m = Machine(msrs=fakes.FollowingMsrs)
        follow = m.app.msrs.read

        def read(cpu, reg):                         # the register can be read until the sweep begins
            if m.engine.loads[-1][2] == "points":
                raise OSError(5, "Input/output error")
            return follow(cpu, reg)
        m.app.msrs.read = read
        m.co_done()
        self.assertEqual(m.curve("start"), 0)
        self.assertIn("no measured points ([Errno 5] Input/output error): the search keeps the assumed ones", "\n".join(m.lines))
        self.assertEqual((m.shaper()["params"]["points"], m.t.shaper), (list(freqwin.DEFAULT_POINTS_MHZ), ZERO))
        self.assertEqual(fakes.read_window(m.sysfs, 0), DEFAULT_WINDOW)

    def test_cores_with_other_points_keep_the_assumed_ones(self):
        """Two CCDs whose cores have their points in other places (as an X3D part may): the stage holds all cores in one
        window, so it does not take either."""
        m = self.machine()
        m.co_done()
        self.assertEqual(m.curve("points"), 0)
        other = {"points": [3400, 4000, 4600, 5100, 5700], "problem": None}
        points.save(m.ctx.paths.points, self.stored(m)["cpu"], {3: other}, now=0)
        m.lines.clear()
        self.assertEqual(m.curve("points"), 0)      # core 0 once more: judged with what is kept of core 3, as the start will
        self.assertIn("RESULT: no points for `curve start`, which keeps the assumed ones: the cores do not have the same points",
                      "\n".join(m.lines))
        m.lines.clear()
        self.assertEqual(m.curve("start"), 0)
        self.assertEqual(m.shaper()["params"]["points"], list(freqwin.DEFAULT_POINTS_MHZ))
        self.assertIn("the cores do not have the same points: Min lies between 3400 and 3600 MHz", "\n".join(m.lines))


if __name__ == "__main__":
    unittest.main()
