# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The Curve Shaper stage's policy (shaper_policy.py): one offset per band for all cores, found over the cores with
short and long tests, the ranges, solve_tables, and the verification rounds. Pure functions on the state, driven by an
oracle."""

import copy
import random
import unittest
from fractions import Fraction

import fakes  # noqa: F401 (puts tune/ on sys.path)

from gratwanderung_tune import co, freqwin, search, state
from gratwanderung_tune import shaper_policy as shaper

BASE = [-25, -29, -18, -25, -35, -38]
CPUS = [[k, k + 6] for k in range(6)]
BANDS = freqwin.make_bands(freqwin.DEFAULT_POINTS_MHZ, 615_790, 5_678_948)
SLOPE, BOOST, MAX, HIGH, MED, LOW, MIN = 6, 5, 4, 3, 2, 1, 0


def co_state(base=BASE, slack=0, margin=0):
    """A finished CO search in which every core passed alone down to base + slack (the final check raised them)."""
    cores = [{"search": {"pass": v + slack, "fail": v + slack - 1}, "history": [], "end_passed": v + slack} for v in base]
    return {"platform": "test", "slots": [0, 1, 4, 5, 6, 7], "cpus": CPUS, "result": list(base), "created": "then",
            "cores": cores, "params": {"step_minutes": 2, "confirm_minutes": 30, "co_min": -50, "margin": margin}}


def new(base=BASE, r=30, slack=0, khz=None, bands=BANDS, live=False):
    stage2 = {"range": r, "points": list(freqwin.DEFAULT_POINTS_MHZ), "band_minutes": 10,
              "bands": [b.to_json() for b in bands], "live": live}
    return shaper.new_state(co_state(base, slack), stage2, "now", one_core_khz=khz)


def on_curve(st, table, khz, points=None):
    """What a Curve Shaper (one value per tier) gives at this clock: linear between its points (default: the bands' own)."""
    pts = points or [b["hi_khz"] for b in st["bands"]]
    if khz <= pts[0]:
        return table[0]
    i = next(i for i in range(4) if khz <= pts[i + 1])
    return table[i] + Fraction(khz - pts[i], pts[i + 1] - pts[i]) * (table[i + 1] - table[i])


def table_at(st, b, d):
    """What the table of a test of band b at value d gives at the top of its window: 0 in a search that emulates it."""
    if not st["live"]:
        return 0
    return on_curve(st, shaper.test_table(st, b, d), shaper.band_of(st, b).hi_khz, st.get("true_points"))


def run(st, limits, max_actions=5000, short_slack=0, allcore=None):
    """Runs the search with an oracle: core k passes in band b when its CO >= limits[b][k]; a short test also passes up to
    short_slack steps below that. The all-core test passes when every core is at or above allcore[b][k] (default: limits). Returns
    the list of actions taken."""
    actions = []
    allcore = allcore or limits
    for _ in range(max_actions):
        if st["phase"] != "search":
            return actions
        a = shaper.advance(st)
        if a["kind"] == "settled":  # a band ended without an all-core test
            continue
        actions.append({**a, "base": list(st["base"])})     # the CO that the cores have now: a failure can raise it
        b = a["band"]
        if a["kind"] == "test":
            k, d = a["core"], a["value"]
            slack = 0 if a["level"] == search.CONFIRM else short_slack
            values = shaper.test_values(st, b, k, d)
            given = table_at(st, b, d)
            shaper.record_core(st, b, k, d, a["level"], values[k] + given >= limits[b][k] - slack)
        else:
            vals = shaper.offset_values(st, b, a["G"])
            given = table_at(st, b, a["G"])
            bad = [k for k in range(len(vals)) if vals[k] + given < allcore[b][k]]
            shaper.record_allcore(st, b, not bad, bad[0] if bad else None)
    raise AssertionError("the search did not end")


def band_limits(base, offsets, spread=None, lo=-50):
    """limits[b][k] = base[k] + offsets[b] + spread[k][b], within lo..0: the lowest CO core k holds in band b. A sixth
    offset is for the window Boost (default 0: the CO result is the limit there), a seventh for Slope (default: it holds
    every offset, so Med's own window decides)."""
    offsets = [*offsets, *(0, -99)[len(offsets) - 5:]]
    spread = spread or [[0] * 5 for _ in base]
    return [[min(0, max(lo, base[k] + offsets[b] + (*spread[k], 0, 0)[b])) for k in range(len(base))] for b in range(7)]


def need(st, limits, b):
    """The band's true value from the CO that the search ended with: the largest offset any core needs, within the range. High is
    0 here: no core holds less than its CO result alone (slack 0), and one that needs more got a higher CO."""
    base = st["base"]
    return 0 if b == HIGH else max(-st["params"]["range"], *(max(limits[b][k], -50) - v for k, v in enumerate(base)),
                                   *(-50 - v for v in base))


class Direct(unittest.TestCase):
    """The search with the table itself, where it can be written at runtime (st["live"])."""

    def test_the_table_carries_the_value_and_the_core_runs_at_its_co_result(self):
        st = new(live=True)
        st["cs"][HIGH] = -1
        self.assertEqual(shaper.test_table(st, MED, -12), [-12, -12, -12, -1, 0])       # the lower bands are not found yet
        self.assertEqual(shaper.test_table(st, SLOPE, -7), [-7, -7, -7, -1, 0])         # Med's value
        self.assertEqual(shaper.test_table(st, BOOST, -2), [-2, -2, -2, -2, 0])         # High's
        self.assertEqual(shaper.offset_values(st, MED, -12), BASE)
        self.assertEqual(shaper.test_values(st, MED, 4, -3), [-23, -27, -16, -23, -35, -36])                     # others 2 above
        self.assertEqual(shaper.test_values(st, MED, 4, 17), [-23, -27, -16, -23, -35, -36])      # none below its CO
        st = new([-35] * 6, live=True)                          # +33: the table gives its 30, the CO the rest
        self.assertEqual((shaper.test_table(st, HIGH, 33)[HIGH], shaper.offset_values(st, HIGH, 33)), (30, [-32] * 6))

    def test_both_ways_put_a_core_at_the_same_offset(self):
        rng = random.Random(3)
        for _ in range(300):
            base = [rng.randint(-45, 0) for _ in range(6)]
            emulated, direct = new(base), new(base, live=True)
            b, k = rng.choice((HIGH, MED, LOW, MIN)), rng.randrange(6)
            direct["cs"] = [0] * 5
            d = rng.randint(*shaper.band_range(emulated, HIGH if b == HIGH else MED))
            co, given = shaper.test_values(direct, b, k, d), shaper.test_table(direct, b, d)[b]
            want = shaper.test_values(emulated, b, k, d)
            for j in range(6):
                together = co[j] + given
                # the same; or above CO 0, as with the table in the BIOS; or another core whose CO would be above 0
                self.assertTrue(together == want[j] or together > 0 == want[j] or (j != k and co[j] == 0), (base, b, k, d))
                self.assertTrue(-50 <= co[j] <= 0)
                self.assertGreaterEqual(co[j], base[j])

    def test_the_search_finds_the_lowest_table_that_holds(self):
        """Against limits per window and the table as it is on the curve, wherever the points of the CPU lie: the result holds in
        every window of the search, and a step less of any value does not (or is out of its range). Some cores hold values below
        the CPU's CO limit, together with the table."""
        rng = random.Random(11)
        slopes = boosts = below = 0
        for n in range(200):
            base = [rng.randint(-40, -5) for _ in range(6)]
            slack = rng.choice((0, 0, -4, -9))
            offsets = [rng.randint(-35, 4), rng.randint(-35, 4), rng.randint(-22, 4), rng.randint(-8, 3), 0,
                       rng.randint(-6, 0), rng.randint(-9, 0)]
            offsets[SLOPE] = min(offsets[SLOPE], offsets[HIGH])         # a lower clock needs no more than High's window
            limits = [[min(0, v + o) for v in base] for o in offsets]
            st = new(base, slack=slack, khz=5_550_000, live=True)
            pts = [b["hi_khz"] for b in st["bands"]]
            if n % 2:                                                   # as on the 9600X: High at 5525, Med at 4775
                pts = [pts[0], pts[1], 4_775_000, 5_525_000, pts[4]]
            st["true_points"] = pts
            run(st, limits)
            res = st["result"]
            self.assertEqual(st["phase"], "table")

            def fails(cs, b, base=base, st=st, pts=pts, limits=limits, co=res["co"]):
                """Does a core fail in window b with this table?"""
                give = on_curve(st, cs, shaper.band_of(st, b).hi_khz, pts)
                return any(min(0, c + give) < limits[b][k] for k, c in enumerate(co))
            cs = res["cs"]
            self.assertFalse(fails([cs[HIGH]] * 4 + [0], HIGH) or fails([cs[MED]] * 3 + cs[HIGH:], MED))
            self.assertFalse(fails(cs, LOW) and cs[MED] >= cs[LOW] or fails(cs, MIN))
            self.assertGreaterEqual(min(cs), -30)
            for b in (LOW, MIN):
                m = cs[b] - 1
                if m >= -30:
                    self.assertTrue(any(min(0, c + m) < limits[b][k] for k, c in enumerate(res["co"])), (b, cs, limits))
            below += any(c + min(cs) < -50 for c in res["co"])
            if st["bandstate"][SLOPE]:
                slopes += 1
                self.assertFalse(fails(cs, SLOPE))
                m = cs[MED] - 1
                if m >= max(-30, st["bandstate"][MED]["G"]):
                    self.assertTrue(fails([m] * 3 + cs[HIGH:], SLOPE), (cs, limits))
            if st["bandstate"][BOOST]:
                boosts += 1
                self.assertFalse(fails([cs[HIGH]] * 4 + [0], BOOST))        # as it was tested: Med was not known yet
        self.assertGreater(min(slopes, boosts, below), 20)

    def test_the_search_goes_below_the_co_limit_with_the_table(self):
        """Core 5 at -38: emulated the range ends at -12, where its CO is at -50. With the table itself it goes on to the
        shaper's range, and every CO that is written stays within the CPU's."""
        limits = band_limits(BASE, [-40, -21, -16, 0, 0], lo=-99)
        emulated, direct = new(), new(live=True)
        self.assertEqual((shaper.band_range(emulated, LOW)[0], shaper.band_range(direct, LOW)[0]), (-12, -30))
        run(emulated, limits)
        actions = run(direct, limits)
        self.assertEqual(emulated["result"]["cs"], [-12, -12, -12, 0, 0])
        self.assertEqual((direct["result"]["cs"], direct["result"]["co"]), ([-30, -21, -16, 0, 0], BASE))
        for a in actions:
            if a["kind"] == "test":
                self.assertGreaterEqual(min(shaper.test_values(direct, a["band"], a["core"], a["value"])), -50)

    def test_short_tests_that_pass_too_deep_are_still_safe(self):
        """Short tests that pass up to 6 steps too deep, and tests of all cores that miss it: no core ends below its limit, also
        between the points of the table, wherever they lie. A step of Med or High is less than one there."""
        rng = random.Random(5)
        points = ((4_800_000, 5_300_000), (4_775_000, 5_525_000), (4_800_000, 5_400_000))
        slopes = boosts = 0
        for n in range(240):
            base = [rng.randint(-45, -5) for _ in range(6)]
            offsets = [rng.randint(-25, 4), rng.randint(-25, 4), rng.randint(-22, 0), rng.randint(-8, 2), 0, rng.randint(-6, 0),
                       rng.randint(-9, 0)]
            offsets[SLOPE] = min(offsets[SLOPE], offsets[HIGH])
            limits = [[min(0, v + o - rng.choice((0, 0, 2, 5))) for v in base] for o in offsets]
            st = new(base, slack=rng.choice((0, -4, -9)), khz=5_550_000, live=True)
            pts = [b["hi_khz"] for b in st["bands"]]
            st["true_points"] = pts = [*pts[:2], *points[n % 3], pts[4]]
            run(st, limits, short_slack=6, allcore=[[-199] * 6] * 7)
            res = st["result"]
            cs = res["cs"]

            def gives(b, table, st=st, pts=pts):
                return on_curve(st, table, shaper.band_of(st, b).hi_khz, pts)
            for b, table in ((SLOPE, cs), (BOOST, [cs[HIGH]] * 4 + [0]), (HIGH, [cs[HIGH]] * 4 + [0]), (LOW, [cs[LOW]] * 5),
                             (MIN, [cs[MIN]] * 5)):
                if st["bandstate"][b]:
                    for k, c in enumerate(res["co"]):
                        self.assertGreaterEqual(min(0, c + gives(b, table)), limits[b][k], (n, b, k, cs, limits[b]))
            slopes += bool(st["bandstate"][SLOPE])
            boosts += bool(st["bandstate"][BOOST])
        self.assertGreater(min(slopes, boosts), 30)

    def test_no_core_is_written_below_its_co_result(self):
        """Any base from 0 to the CPU's limit, any range, values above 0 too: outside the window and between two points the table
        may give nothing, and a core has to stand there on its own CO."""
        rng = random.Random(17)
        above = 0
        for _ in range(250):
            n = rng.choice((1, 2, 6))
            base = [rng.choice((0, -2, -30, -48, -50, rng.randint(-50, 0))) for _ in range(n)]
            offsets = [rng.randint(-30, 20) for _ in range(4)] + [0, rng.randint(-6, 6), rng.randint(-9, 6)]
            limits = [[min(0, v + o) for v in base] for o in offsets]
            st = new(base, r=rng.choice((5, 12, 30)), slack=rng.choice((0, -9)), khz=5_550_000, live=True)
            for a in run(st, limits):
                self.assertLessEqual(max(shaper.test_table(st, a["band"], a.get("value", a.get("G")))), st["params"]["range"])
                self.assertTrue(all(now >= was for now, was in zip(a["base"], base, strict=True)), (base, a))
                if a["kind"] == "test":
                    above += a["value"] > 0
                    co = shaper.test_values({**st, "base": a["base"]}, a["band"], a["core"], a["value"])
                    self.assertTrue(all(-50 <= low <= v <= 0 for low, v in zip(a["base"], co, strict=True)), (base, a, co))
        self.assertGreater(above, 100)

    def test_boost_ends_at_0(self):
        """A core at CO 0 needs no test there, every other one a long test."""
        st = new([-3] * 6, live=True)
        st["bandstate"][HIGH]["G"] = -2
        self.assertEqual(shaper.band_range(st, BOOST), (0, 1))
        boost = shaper.new_band(st, BOOST)
        self.assertFalse(shaper.covered(st, boost, 0, 0, search.CONFIRM))
        st["base"][0] = 0
        self.assertTrue(shaper.covered(st, boost, 0, 0, search.CONFIRM))

    def test_a_search_that_emulates_the_table(self):
        st = new()
        self.assertEqual(shaper.offset_values(st, HIGH, -3), [v - 3 for v in BASE])
        st["cs"][HIGH] = 0
        st["bandstate"][MED] = {"G": -12}
        self.assertEqual(shaper.band_range(st, SLOPE), (-6, 0))


class JoinStep(unittest.TestCase):
    """A value below 0 above Med's point also takes the join step: the core busy, the others on and off together, at clocks
    that are free from Med's point up."""

    def test_where_it_runs(self):
        st = new(live=True)
        for b, d, want in ((SLOPE, -1, True), (SLOPE, -30, True), (BOOST, -2, True), (HIGH, -2, True), (HIGH, 0, False),
                           (BOOST, 0, False), (HIGH, 1, False), (MED, -9, False), (LOW, -9, False), (MIN, -9, False),
                           (MAX, -1, False)):
            self.assertIs(shaper.joins(st, b, d), want, (b, d))
        emulated = new()                # the offset is in the CO there, at every clock: free clocks would test Max at it
        self.assertFalse(any(shaper.joins(emulated, b, -3) for b in range(7)))

    def test_its_window_is_free_from_meds_point_up(self):
        st = new(live=True)
        for b, name in ((SLOPE, "Slope"), (HIGH, "High"), (BOOST, "Boost")):
            w = shaper.join_band(st, b)
            self.assertEqual((w.name, w.index, w.lo_khz, w.hi_khz), (name, b, 4_800_000, 5_678_948))
            self.assertEqual(w.point_mhz, shaper.band_of(st, b).point_mhz)
        self.assertEqual(shaper.join_band(st, SLOPE).text(), "Slope (4800-5679 MHz)")

    def test_its_length(self):
        """As one load of a short test, and as one of the other loads of a long one; a test with it is that much longer."""
        st = new(live=True)
        self.assertEqual((shaper.join_minutes(st, search.PROBE), shaper.join_minutes(st, search.CONFIRM)), (1, 12))
        short, long = shaper.core_test_minutes(st, search.PROBE), shaper.core_test_minutes(st, search.CONFIRM)
        self.assertEqual((shaper.core_test_minutes(st, search.PROBE, SLOPE, -3),
                          shaper.core_test_minutes(st, search.CONFIRM, SLOPE, -3)), (short + 1, long + 12))
        self.assertEqual((shaper.core_test_minutes(st, search.PROBE, MED, -3),
                          shaper.core_test_minutes(st, search.CONFIRM, HIGH, 0)), (short, long))
        st["params"].update(minutes=8, core_minutes=104)
        self.assertEqual((shaper.join_minutes(st, search.PROBE), shaper.join_minutes(st, search.CONFIRM)), (2, 24))
        emulated = new()
        self.assertEqual(shaper.core_test_minutes(emulated, search.CONFIRM, SLOPE, -3),
                         shaper.core_test_minutes(emulated, search.CONFIRM))


class ValuesAbove0(unittest.TestCase):
    """The user's rule: a value goes above 0 only in a band that the CO search does not test. What fails elsewhere, where the
    table takes nothing, is a CO that is too low: that core's CO goes up."""
    CO = [-19, -23, -13, -27, -33, -28]

    def table(self, cs, base=CO, r=30):
        st = new(base, r=r, live=True)
        st["bandstate"][:3] = [shaper.new_band(st, b) for b in (MIN, LOW, MED)]
        st.update(phase="table", result={"co": list(base), "cs": list(cs), "passed": []})
        shaper.begin_verify(st)
        st["verify"].update(stage="run", passed=["cores"])
        return st

    def fails(self, st, core=None, bands=(), names=()):
        """All cores together fail, then these bands alone (names: the core each one names)."""
        shaper.record_verify(st, False, core)
        names = dict(names)
        for b in shaper.ORDER:
            text = shaper.record_diagnosis(st, b, b not in bands, names.get(b))
        return st["result"]["cs"], [v - b for v, b in zip(st["result"]["co"], st["base"], strict=True)], text

    def test_the_freeze_of_2026_12_26(self):
        """Core 4 stopped first with all cores loaded, and no band failed alone: High and Max stay at 0."""
        st = self.table([-17, -17, -17, 0, 0])
        cs, co, text = self.fails(st, core=4)
        self.assertEqual((cs, co, st["phase"], st["verify"]["stage"]), ([-16, -16, -16, 0, 0], [0] * 6, "table", "run"))
        self.assertIn("no band failed alone: Med +1; Low +1; Min +1; the raised table is tested next", text)

    def busy_fails(self, st, core, khz, bands=()):
        """All cores together fail, and the core that failed was the busy core of a join phase, no slower than khz. Then the
        bands that are left alone. Returns as fails(), and the bands that were tested alone."""
        first = shaper.record_verify(st, False, core, khz)
        tested = shaper.suspects(st)
        for b in tested:
            text = shaper.record_diagnosis(st, b, b not in bands)
        return st["result"]["cs"], [v - b for v, b in zip(st["result"]["co"], st["base"], strict=True)], text, tested, first

    def test_the_freezes_of_2026_12_29(self):
        """Core 4 stopped four times as the busy core, at 5.06 GHz and above. Every time Min and Low were raised with Med, and
        tested alone for 10 minutes each: Min takes nothing above Low's point (4.2 GHz), Low nothing above Med's (4.8)."""
        st = self.table([-28, -28, -22, 0, 0])
        cs, co, text, tested, first = self.busy_fails(st, 4, 5_060_000)
        self.assertEqual(tested, [MAX, HIGH, MED])
        self.assertEqual((cs, co, st["phase"], st["verify"]["stage"]), ([-28, -28, -21, 0, 0], [0] * 6, "table", "run"))
        self.assertIn("all cores together failed; the core that failed ran no slower than 5.06 GHz, and Min and Low take "
                      "nothing there: now Max, High, Med are tested alone, each inside its window", first)
        self.assertIn("no band failed alone (the core that failed ran no slower than 5.06 GHz, and Min and Low take nothing "
                      "there): Med +1; the raised table is tested next", text)
        self.assertIsNone(st["verify"]["clock"])                # the next round knows nothing of it
        self.assertEqual(shaper.suspects(st), list(shaper.ORDER))
        for stage in ("bands", "run", "cores", "locate"):       # only the search for the band after such a failure
            st["verify"].update(stage=stage, clock=5_060_000)
            self.assertEqual(shaper.suspects(st), list(shaper.ORDER), stage)
        del st["verify"]["clock"]                               # a state of an earlier version
        st["verify"]["stage"] = "diagnose"
        self.assertEqual(shaper.suspects(st), list(shaper.ORDER))

    def test_a_reading_is_not_the_clock_to_the_megahertz(self):
        """The reading is the fastest CPU's of each second: the busy core can have been a little below it. A band counts when
        its value reaches to within 3 % of the reading."""
        for khz, tested in ((5_060_000, [MAX, HIGH, MED]), (4_950_000, [MAX, HIGH, MED]), (4_940_000, [MAX, HIGH, MED, LOW]),
                            (4_330_000, [MAX, HIGH, MED, LOW]), (4_320_000, [MAX, HIGH, MED, LOW, MIN]),
                            (5_678_948, [MAX, HIGH, MED]), (700_000, [MAX, HIGH, MED, LOW, MIN])):
            st = self.table([-28, -28, -22, 0, 0])
            self.assertEqual(self.busy_fails(st, 4, khz)[3], tested, khz)
        st = self.table([-28, -28, -22, 0, 0])                  # every band is left: the text as before
        self.assertEqual(shaper.record_verify(st, False, 4, 700_000),
                         "all cores together failed: every band is now tested alone inside its window with the table written at "
                         "runtime")
        self.assertEqual(shaper.cleared_text(st), "")
        st = self.table([-28, -28, -22, 0, 0])
        cs, _, text, _, first = self.busy_fails(st, 4, 4_940_000)
        self.assertEqual(cs, [-28, -27, -21, 0, 0])
        self.assertIn("and Min takes nothing there: now Max, High, Med, Low are tested alone", first)
        self.assertIn("no band failed alone (the core that failed ran no slower than 4.94 GHz, and Min takes nothing there): "
                      "Med +1; Low +1; the", text)

    def test_a_busy_core_where_the_table_takes_nothing(self):
        """Med is at 0 already: Min and Low are not at fault, so the core's CO is."""
        cs, co, text, tested, _ = self.busy_fails(self.table([-28, -28, 0, 0, 0]), 4, 5_060_000)
        self.assertEqual((cs, co, tested), ([-28, -28, 0, 0, 0], [0, 0, 0, 0, 1, 0], [MAX, HIGH, MED]))
        self.assertIn("the table takes nothing there, so CO +1 for core(s) 4", text)
        cs, co, text, _, _ = self.busy_fails(self.table([-28, -28, -22, -3, 0]), 4, 5_060_000)      # a negative High first
        self.assertEqual((cs, co), ([-28, -28, -22, 0, 0], [0] * 6))
        self.assertIn("High from -3 to 0", text)

    def test_a_band_that_fails_alone_after_a_busy_core(self):
        """What fails alone is raised as ever; the bands that cannot have been it are not tested."""
        cs, co, text, tested, _ = self.busy_fails(self.table([-28, -28, -22, 0, 0]), 4, 5_060_000, bands=[MED])
        self.assertEqual((cs, co, tested), ([-28, -28, -20, 0, 0], [0] * 6, [MAX, HIGH, MED]))
        self.assertIn("bands that failed alone: Med: Med +2", text)

    def test_with_nothing_taken_the_co_goes_up(self):
        cs, co, text = self.fails(self.table([0] * 5), core=4)
        self.assertEqual((cs, co), ([0] * 5, [0, 0, 0, 0, 1, 0]))
        self.assertIn("no band failed alone: the table takes nothing there, so CO +1 for core(s) 4", text)
        cs, co, text = self.fails(self.table([0] * 5))
        self.assertEqual((cs, co), ([0] * 5, [1] * 6))
        self.assertIn("no core was named: CO +1 for every core", text)
        self.assertEqual(self.fails(self.table([3, 0, 0, 1, 0]), core=2)[:2], ([3, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0]))

    def test_a_band_that_fails_alone(self):
        cases = (([-17, -17, -17, 0, 0], [MAX], [-17, -17, -15, 0, 0], 0),          # Med acts up to High's point
                 ([-17, -17, -17, 0, 0], [HIGH, MED], [-17, -17, -15, 0, 0], 0),    # once, not twice
                 ([-17, -17, 0, 0, 0], [HIGH], [-17, -17, 0, 0, 0], 1),             # Low does not act there
                 ([-17, -17, -1, 0, 0], [HIGH], [-17, -17, 0, 0, 0], 0),            # for High: at most to 0
                 ([-17, -17, -1, 0, 0], [MED], [-17, -17, 1, 0, 0], 0),             # in its own window: above 0 too
                 ([-17, -17, -1, 0, 0], [HIGH, MED], [-17, -17, 1, 0, 0], 0),
                 ([-17, 0, 0, 0, 0], [MIN, LOW], [-15, 2, 0, 0, 0], 0),
                 ([-17, 0, 0, 0, 0], [HIGH, LOW], [-17, 2, 0, 0, 0], 1),
                 ([-17, 30, 0, 0, 0], [LOW], [-17, 30, 0, 0, 0], 1),                # the end of the shaper range
                 ([-17, -17, -17, -3, 0], [MAX], [-17, -17, -17, 0, 0], 0))         # a negative High first
        for before, bands, after, up in cases:
            with self.subTest(before=before, bands=bands):
                st = self.table(before)
                cs, co, _ = self.fails(st, bands=bands, names={bands[0]: 1})
                self.assertEqual((cs, co), (after, [0, up, 0, 0, 0, 0]))
                self.assertEqual(st["verify"]["named"], [])                         # each round begins anew
        st = self.table([0] * 5)
        self.assertEqual(self.fails(st, core=4, bands=[HIGH], names={HIGH: 2})[1], [0, 0, 1, 0, 1, 0])

    def test_a_cpu_whose_co_search_tests_med_too(self):
        """At its power limit a CPU runs all cores inside Med: then Med is the CO's as well."""
        for tested, cs, up in ((HIGH, [0, 0, 2, 0, 0], 0), (MED, [0] * 5, 1)):
            st = self.table([0] * 5)
            st["co_tests"] = tested
            self.assertEqual(self.fails(st, bands=[MED], names={MED: 3})[:2], (cs, [0, 0, 0, up, 0, 0]))

    def test_a_core_alone(self):
        for before, band, after, up in (([-17, -17, -17, 0, 0], HIGH, [-17, -17, -15, 0, 0], 0),
                                        ([-17, -17, 0, 0, 0], HIGH, [-17, -17, 0, 0, 0], 1),
                                        ([-17, -17, -1, 0, 0], HIGH, [-17, -17, 0, 0, 0], 0),
                                        ([-17, -1, 0, 0, 0], LOW, [-17, 1, 0, 0, 0], 0),
                                        ([-17, -17, -17, 0, 0], MAX, [-17, -17, -17, 0, 0], 1),
                                        ([2, -17, -17, 0, 0], MIN, [4, -17, -17, 0, 0], 0)):
            with self.subTest(before=before, band=band):
                st = self.table(before)
                shaper.raise_for_core(st, 3, band, "x")
                self.assertEqual((st["result"]["cs"], st["result"]["co"][3] - self.CO[3]), (after, up))

    def test_a_core_that_fails_alone_at_stock_ends_the_stage(self):
        """At CO 0 with no band below 0 there is nothing left to raise."""
        for band in (MAX, None):
            st = self.table([0] * 5, [0] * 6)
            self.assertIn("it is at CO 0 and no band is below 0: stopping", shaper.raise_for_core(st, 3, band, "x"))
            self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("aborted", [0] * 5, [0] * 6))
            self.assertIn("core 3 fails alone at CO 0 without a negative Curve Shaper", st["note"])

    def test_a_core_at_co_0_that_fails_where_the_table_takes_nothing(self):
        """Min and Low are below 0, and the core fails again inside the window of High or Max, at CO 0: no band acts there, so
        none is raised. Raising them would cost the user their values and six visits to the BIOS, for the same end."""
        for band in (HIGH, MAX):
            st = self.table([-12, -12, 0, 0, 0], [0] * 6)
            text = shaper.raise_for_core(st, 3, band, "x")
            self.assertIn("it is at CO 0 and the table takes nothing at these clocks: stopping", text)
            self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("aborted", [-12, -12, 0, 0, 0], [0] * 6))
            self.assertIn(f"core 3 fails at CO 0 inside the window of {shaper.band_of(st, band).name}, where the table takes "
                          f"nothing: it is unstable at stock settings", st["note"])
        st = self.table([-12, -12, 0, 0, 0], [0] * 6)           # in no window: on its way through them, so they are raised
        self.assertIn("every band below 0 is raised: Low -10, Min -10", shaper.raise_for_core(st, 3, None, "x"))
        self.assertEqual((st["phase"] == "aborted", st["result"]["cs"]), (False, [-10, -10, 0, 0, 0]))

    def test_it_ends(self):
        """Whatever fails, again and again: High and the CO go up to 0 and never above, the low bands to the end of the range;
        then the stage stops."""
        rng = random.Random(4)
        for _ in range(60):
            base = [rng.randint(-6, 0) for _ in range(3)]
            st = self.table([rng.randint(-4, 0) for _ in range(4)] + [0], base, r=5)
            for _ in range(200):
                if st["phase"] == "aborted":
                    break
                st["verify"]["round"] = 1
                self.fails(st, rng.choice((None, 0, 1, 2)), rng.sample(range(5), rng.randint(0, 3)))
                self.assertLessEqual(max(st["result"]["cs"][HIGH:] + st["result"]["co"]), 0)
                self.assertLessEqual(max(st["result"]["cs"]), 5)
            self.assertEqual((st["phase"], st["result"]["co"]), ("aborted", [0] * 3))
            self.assertIn("unstable at stock settings", st["note"])


class CoTooLow(unittest.TestCase):
    """The search finds a core that fails at its CO result, at clocks that the CO search tests: its CO goes up, not the band."""

    def test_only_the_core_that_fails_moves(self):
        for live in (False, True):
            st = new(live=live)
            limits = band_limits(BASE, [0, 0, 0, 0, 0])
            limits[HIGH][3] += 2
            limits[BOOST] = [-99] * 6
            actions = [a for a in run(st, limits) if a["band"] == HIGH]
            want = [v + 2 * (k == 3) for k, v in enumerate(BASE)]
            self.assertEqual((st["result"]["co"], st["result"]["cs"][HIGH], st["base"], st["co_result"]), (want, 0, want, BASE))
            self.assertEqual({a.get("value", a.get("G")) for a in actions}, {0})
            self.assertEqual(sum(a["kind"] == "allcore" for a in actions), 1)
            short = [a["core"] for a in actions if a.get("level") == search.PROBE]
            self.assertEqual(short, [0, 1, 2, 3, 3, 3, 4, 5])               # the same core again; no other one twice

    def test_the_text_and_the_state_at_the_new_co(self):
        st = new()
        self.assertEqual(shaper.record_core(st, HIGH, 3, 0, search.CONFIRM, False),
                         "the table takes nothing there, so CO +1 for core(s) 3: [-25 -29 -18 -24 -35 -38]")
        bs = st["bandstate"][HIGH]
        self.assertEqual((bs["search"]["fail"], bs["first"], st["base"][3]), (None, 3, -24))

    def test_the_low_bands_are_the_tables(self):
        st = new()
        st["bandstate"][LOW] = shaper.new_band(st, LOW)
        self.assertIsNone(shaper.record_core(st, LOW, 3, 0, search.CONFIRM, False))
        self.assertEqual((st["base"], st["bandstate"][LOW]["search"]["fail"]), (BASE, 0))
        st = new()
        limits = band_limits(BASE, [3, 2, 1, 0, 0])
        run(st, limits)
        self.assertEqual((st["result"]["cs"], st["result"]["co"]), ([3, 2, 1, 0, 0], BASE))
        st = new()
        st["co_tests"] = MED                                                # a CPU that runs all cores inside Med
        run(st, limits)
        self.assertEqual((st["result"]["cs"], st["result"]["co"]), ([2, 1, 0, 0, 0], [v + 1 for v in BASE]))

    def test_all_cores_together(self):
        """A failure at 0 raises the core it names, or every one. A failure below 0 raises the band."""
        st = new()
        st["bandstate"][HIGH]["G"] = 0
        self.assertEqual(shaper.record_allcore(st, HIGH, False, 5),
                         "all-core test of band High failed at +0 (on core 5): the table takes nothing there, so CO +1 for "
                         "core(s) 5: [-25 -29 -18 -25 -35 -37]")
        self.assertEqual(st["bandstate"][HIGH]["allcore_tries"], 0)
        self.assertEqual((shaper.allcore_minutes(st, HIGH), st["bandstate"][HIGH]["allcore_history"]),
                         (60, [{"value": 0, "ok": False}]))             # no try, but it has failed
        text = [shaper.record_allcore(st, HIGH, False) for _ in range(8)]
        self.assertIn("no core was named: CO +1 for every core: [-24 -28 -17 -24 -34 -36]", text[0])
        self.assertEqual((st["phase"], st["note"]), ("aborted", "the all-core test of band High failed 8 times"))
        self.assertEqual(st["bandstate"][HIGH]["search"]["fail"], None)
        st = new(slack=-3)
        st["bandstate"][HIGH]["G"] = -2
        self.assertIn("the band goes on at -1", shaper.record_allcore(st, HIGH, False, 5))
        self.assertEqual(st["base"], BASE)

    def test_a_core_that_needs_co_0(self):
        """The CO goes up to 0, where nothing has to be tested, and the search ends."""
        st = new([-3, -4])
        actions = run(st, [[0, 0]] * 7)
        self.assertEqual((st["phase"], st["result"]["co"], st["result"]["cs"]), ("enter", [0, 0], [0] * 5))
        self.assertFalse(any(a["kind"] == "allcore" for a in actions))


class Search(unittest.TestCase):
    def check_safe(self, st, limits):
        res = st["result"]
        for k in range(len(st["base"])):
            for b in (HIGH, MED, LOW, MIN):
                self.assertGreaterEqual(res["co"][k] + res["cs"][b], limits[b][k], (k, b, res))

    def test_max_is_fixed_and_the_other_bands_follow_in_order(self):
        st = new()
        self.assertEqual((st["cs"][MAX], st["bandstate"][MAX]["G"], st["bandstate"][MAX]["fixed"]), (0, 0, True))
        limits = band_limits(BASE, [4, 2, -3, 2, 0])
        actions = run(st, limits)
        self.assertEqual(st["phase"], "enter")
        bands = [a["band"] for a in actions]
        self.assertNotIn(MAX, bands)
        self.assertEqual(sorted(set(bands), key=bands.index), [HIGH, MED, SLOPE, LOW, MIN])
        cs = [2, 0, -5, 0, 0]                           # High's +2 is in the CO of every core, and so in every band
        self.assertEqual(st["cs"], cs)
        self.assertEqual(st["result"], {"co": [v + 2 for v in BASE], "cs": cs, "passed": [cs] * 6})

    def test_the_band_takes_the_largest_need_of_any_core(self):
        """One value for all cores: the core that needs most sets it, whichever core that is."""
        rng = random.Random(7)
        for _ in range(40):
            spread = [[rng.randint(-6, 0) for _ in range(5)] for _ in BASE]
            for b in range(5):
                spread[rng.randrange(6)][b] = 0                  # one core per band has no slack
            limits = band_limits(BASE, [rng.randint(-8, 8) for _ in range(5)], spread)
            st = new()
            run(st, limits)
            self.assertEqual(st["phase"], "enter")
            for b in (HIGH, MED, LOW, MIN):
                self.assertEqual(st["cs"][b], need(st, limits, b), (b, limits))
            self.check_safe(st, limits)

    def test_a_failure_forgets_a_short_pass_at_or_below_it(self):
        """Core 2 passed the short test in High at -6 and then fails at -4. The pass at -6 says nothing any more: above -4
        it takes the short test again. A short pass above the failure stays."""
        st = new()
        bs = shaper.current_band(st)
        self.assertEqual(bs["band"], HIGH)
        c = bs["cores"][2]
        shaper.record_core(st, HIGH, 2, -6, search.PROBE, True)
        self.assertTrue(shaper.covered(st, bs, 2, -3, search.PROBE))
        shaper.record_core(st, HIGH, 2, -4, search.CONFIRM, False)
        self.assertIsNone(c["short"])
        self.assertFalse(shaper.covered(st, bs, 2, -3, search.PROBE))
        shaper.record_core(st, HIGH, 2, -2, search.PROBE, True)
        shaper.record_core(st, HIGH, 2, -5, search.PROBE, False)
        self.assertEqual(c["short"], -2)

    def test_the_first_test_of_a_band_is_at_the_value_of_the_band_before(self):
        st = new()
        self.assertEqual(shaper.advance(st), {"kind": "test", "band": HIGH, "core": 0, "value": 0, "level": search.PROBE})
        actions = run(st, band_limits(BASE, [0, -2, -4, 3, 0]))         # Min 0, Low -2, Med -4, High +3
        first = [next(a["value"] for a in actions if a["band"] == b) for b in (HIGH, MED, LOW, MIN)]
        self.assertEqual(first, [0, 0, -7, -5])                         # High's +3 is in every core's CO

    def test_a_range_that_ends_close_by_is_searched_from_its_bottom(self):
        """Core 5 at -38 ends every range at -12. A pass at the bottom settles the band, a failure there costs one test."""
        for med, start in ((-7, -7), (-8, -12), (-11, -12), (-12, -12)):
            limits = band_limits(BASE, [-12, -12, med, 0, 0])
            st = new()
            tests = [a for a in run(st, limits) if a["kind"] == "test" and a["band"] == LOW]
            self.assertEqual(tests[0]["value"], start, med)
            self.assertEqual(st["cs"], [-12, -12, med, 0, 0])
            if start == -12:
                self.assertEqual({a["value"] for a in tests}, {-12})            # nothing on the way down
        st = new([-19, -22, -17, -26, -34, -32], slack=-1, khz=5_510_000)       # High not below -1, as on the 9600X
        self.assertEqual(shaper.advance(st)["value"], -1)
        rng = random.Random(11)
        for _ in range(60):                                                     # and it finds the same limits
            offsets = [rng.randint(-14, 4) for _ in range(5)]
            limits, st = band_limits(BASE, offsets), new()
            run(st, limits)
            self.assertEqual([st["cs"][b] for b in (MED, LOW, MIN)], [need(st, limits, b) for b in (MED, LOW, MIN)])

    def test_a_test_goes_over_the_cores_and_stops_at_the_first_failure(self):
        st = new()
        limits = band_limits(BASE, [0, 0, 0, 0, 0])
        limits[HIGH][3] = BASE[3] + 2                                   # core 3 needs +2 in High
        seen = []
        for _ in range(4):
            a = shaper.advance(st)
            seen.append((a["core"], a["value"]))
            shaper.record_core(st, HIGH, a["core"], a["value"], a["level"],
                               shaper.core_co(st, a["core"], a["value"]) >= limits[HIGH][a["core"]])
        self.assertEqual(seen, [(0, 0), (1, 0), (2, 0), (3, 0)])        # core 3 fails at 0: its CO goes up
        a = shaper.advance(st)
        self.assertEqual((a["core"], a["value"], st["base"][3]), (3, 0, BASE[3] + 1))        # and it goes on at the new one

    def test_the_core_that_decided_a_band_goes_first_in_the_next(self):
        limits = band_limits(BASE, [-12] * 5)
        limits[HIGH][3] = BASE[3] + 2                                   # core 3 decides High
        limits[MED][1] = BASE[1] - 4                                    # core 1 decides Med, and nothing fails in Low and Min
        limits[LOW] = limits[MIN] = [-50] * 6
        st = new()
        tests = [a for a in run(st, limits) if a["kind"] == "test"]
        first = {b: next(a["core"] for a in tests if a["band"] == b) for b in (HIGH, MED, LOW, MIN)}
        self.assertEqual(first, {HIGH: 0, MED: 3, LOW: 1, MIN: 1})

    def test_a_core_that_passed_lower_is_not_tested_again(self):
        """After a failure the cores that passed at the failed offset are covered at every higher one. In Med: a value above 0 is
        only for a band that the CO search does not test."""
        st = new()
        limits = band_limits(BASE, [0, 0, 0, 0, 0])
        limits[MED][5] = BASE[5] + 3
        actions = [a for a in run(st, limits) if a["band"] == MED and a["kind"] == "test"]
        short = [(a["core"], a["value"]) for a in actions if a["level"] == search.PROBE]
        self.assertEqual(short[:6], [(k, 0) for k in range(6)])         # cores 0 to 4 pass at 0, core 5 fails
        self.assertTrue(all(k == 5 for k, _ in short[6:]), short)       # then only core 5 is tested above it
        self.assertEqual((st["cs"][MED], st["cs"][HIGH], st["result"]["co"]), (3, 0, BASE))
        long = [(a["core"], a["value"]) for a in actions if a["level"] == search.CONFIRM]
        self.assertEqual(long, [(k, 3) for k in (5, 0, 1, 2, 3, 4)])    # the short passes at 0 prove nothing

    def test_a_long_test_counts_for_short_ones_and_not_the_other_way(self):
        st = new()
        bs = st["bandstate"][HIGH]
        bs["cores"][2]["short"] = -4
        self.assertTrue(shaper.covered(st, bs, 2, -4, search.PROBE))
        self.assertTrue(shaper.covered(st, bs, 2, -1, search.PROBE))
        self.assertFalse(shaper.covered(st, bs, 2, -5, search.PROBE))
        self.assertFalse(shaper.covered(st, bs, 2, -1, search.CONFIRM))
        self.assertFalse(shaper.covered(st, bs, 2, 17, search.CONFIRM))
        bs["cores"][2]["long"] = -2
        self.assertTrue(shaper.covered(st, bs, 2, -1, search.CONFIRM))
        self.assertFalse(shaper.covered(st, bs, 2, -3, search.CONFIRM))
        self.assertTrue(shaper.covered(st, bs, 2, 18, search.CONFIRM))  # base + 18 = CO 0: nothing to test

    def test_short_tests_that_pass_too_deep_are_caught_by_the_long_ones(self):
        """A short test only locates: it passes up to 3 steps past the limit here. Each failed long test moves the band
        up by one and repeats only the cores that have not passed long at that offset or below."""
        limits = band_limits(BASE, [0, -6, -6, 0, 0])
        st = new()
        actions = run(st, limits, short_slack=3)
        self.assertEqual([st["cs"][b] for b in (HIGH, MED, LOW, MIN)], [0, -6, -6, 0])
        long = [a for a in actions if a["band"] == LOW and a["kind"] == "test" and a["level"] == search.CONFIRM]
        self.assertEqual([a["value"] for a in long], [-9, -8, -7] + [-6] * 6)          # three failures on the way up
        self.assertEqual(len({a["core"] for a in long[:4]}), 1)                        # all of the same core: it goes first

    def test_every_core_takes_the_long_test_at_the_value(self):
        """In every band and with any room below it: a short test never proves a value, however low it passed. (On the 9600X
        core 5 passed a short test at -30 and failed the long one at -27.)"""
        rng = random.Random(13)
        for n in range(80):
            live = bool(n % 2)
            spread = [[rng.randint(-12, 0) for _ in range(5)] for _ in BASE]
            limits = band_limits(BASE, [rng.randint(-20, 0) for _ in range(3)] + [0, 0, 0, rng.randint(-9, 0)], spread, lo=-99)
            st = new(live=live)
            actions = run(st, limits, short_slack=rng.choice((0, 3, 6)))
            for b in [x for x in (HIGH, MED, SLOPE, LOW, MIN) if st["bandstate"][x]]:
                bs = st["bandstate"][b]
                if bs["G"] >= shaper.band_range(st, b)[1]:
                    continue                                    # the safe end: nothing is tested there
                self.assertTrue(all(c["long"] is not None and c["long"] <= bs["G"] for c in bs["cores"]), (n, b))
                self.assertFalse([a for a in actions if a["band"] == b and a.get("level") == search.CONFIRM
                                  and a["value"] > bs["G"]], (n, b))

    def test_short_tests_that_pass_far_too_deep_are_still_safe(self):
        """Up to 6 steps too deep: no core ends below its limit."""
        rng = random.Random(21)
        for _ in range(150):
            spread = [[rng.randint(-9, 0) for _ in range(5)] for _ in BASE]
            for b in range(5):
                spread[rng.randrange(6)][b] = 0
            limits = band_limits(BASE, [rng.randint(-10, 6) for _ in range(4)] + [0], spread)
            st = new()
            run(st, limits, short_slack=6)
            self.check_safe(st, limits)

    def test_ranges(self):
        st = new()                                                       # base -38: 12 steps of room to the CO floor
        self.assertEqual(shaper.band_range(st), (-12, 38))
        self.assertEqual(shaper.band_range(new([-5, -10, -8, -5, -12, -9])), (-30, 12))
        self.assertEqual(shaper.band_range(new([-5, -10, -8, -5, -12, -9], r=10)), (-10, 12))
        self.assertEqual(shaper.band_range(new([0] * 6)), (-30, 0))
        st = new()
        self.assertEqual(shaper.offset_values(st, MED, -12), [-37, -41, -30, -37, -47, -50])
        self.assertEqual(shaper.offset_values(st, MED, 27), [0, -2, 0, 0, -8, -11])           # never above CO 0
        self.assertEqual(shaper.test_values(st, MED, 4, -3), [-26, -30, -19, -26, -38, -39])   # the others 2 above it
        self.assertEqual(shaper.test_values(st, MED, 2, 17), [-6, -10, -1, -6, -16, -19])     # never above CO 0
        self.assertEqual(shaper.test_values(st, MED, 4, 17)[2], 0)

    def test_a_band_never_goes_below_the_floor_of_any_core(self):
        st = new()
        limits = band_limits(BASE, [0, -30, -30, -30, 0])               # every core would take far more
        run(st, limits)
        self.assertEqual([st["cs"][b] for b in (HIGH, MED, LOW, MIN)], [0, -12, -12, 0])
        self.assertEqual(st["result"]["co"], BASE)                       # no core's CO had to be raised

    def test_positive_values_and_cores_that_reach_co_0(self):
        """A band that needs +20: cores with a base above -20 are at CO 0 there and are not tested."""
        st = new()
        limits = band_limits(BASE, [20, 0, 0, 0, 0])
        actions = run(st, limits)
        self.assertEqual(st["cs"][MIN], 20)
        tested = {a["core"] for a in actions if a["band"] == MIN and a["kind"] == "test" and a["value"] == 20}
        self.assertEqual(tested, {0, 1, 3, 4, 5})                        # core 2 (base -18) is at 0
        self.assertEqual(st["result"]["passed"][2][MIN], 18)
        self.check_safe(st, limits)

    def test_beyond_the_range_raises_the_co(self):
        st = new(r=10)
        limits = band_limits(BASE, [0, 14, 0, 0, 0])
        run(st, limits)
        self.assertEqual(st["cs"][LOW], 10)
        self.assertEqual(st["result"]["co"], [v + 4 for v in BASE])
        self.check_safe(st, limits)

    def test_a_band_that_needs_everything_ends_at_co_0_without_an_all_core_test(self):
        st = new()
        limits = [[0] * 6 for _ in range(5)]                             # nothing below CO 0 holds in any band
        actions = run(st, limits)
        self.assertEqual(st["phase"], "enter")
        self.assertFalse(any(a["kind"] == "allcore" for a in actions))
        self.assertEqual((st["result"]["co"], st["result"]["cs"]), ([0] * 6, [0] * 5))      # High is the first: all in the CO
        limits[HIGH] = list(BASE)
        st = new()
        run(st, limits)
        self.assertEqual(st["result"]["co"], [max(v, -30) for v in BASE])    # +30 in the shaper, the rest in the CO
        self.assertEqual(st["result"]["cs"], [30, 30, 30, 0, 0])

    def test_an_all_core_failure_raises_the_band_and_repeats_only_that_part(self):
        limits = band_limits(BASE, [0, 0, -5, 0, 0])
        allcore = copy.deepcopy(limits)
        allcore[MED] = [v + 2 for v in limits[MED]]                     # with all cores loaded: 2 steps less
        st = new()
        actions = [a for a in run(st, limits, allcore=allcore) if a["band"] == MED]
        self.assertEqual(st["cs"][MED], -3)
        i = next(n for n, a in enumerate(actions) if a["kind"] == "allcore")
        self.assertEqual([(a["kind"], a.get("G")) for a in actions[i:]], [("allcore", -5), ("allcore", -4), ("allcore", -3)])
        self.assertEqual(st["bandstate"][MED]["allcore_tries"], 2)
        self.assertEqual([(h["value"], h["ok"]) for h in st["bandstate"][MED]["allcore_history"]],
                         [(-5, False), (-4, False), (-3, True)])
        self.assertEqual([shaper.allcore_minutes(st, b) for b in shaper.ORDER], [10, 10, 60, 10, 10])      # of Med only

    def test_all_cores_run_longer_together_once_they_failed_in_the_band(self):
        """The next tests of that band, in the search and in the tests of the table, are at least ALLCORE_AGAIN_MINUTES long."""
        st = new(live=True)
        run(st, band_limits(BASE, [-8, -8, -8, 0, 0]))
        self.assertEqual((st["phase"], [shaper.allcore_minutes(st, b) for b in shaper.ORDER]), ("table", [10] * 5))
        st["verify"].update(stage="bands", passed=["cores", "run"])
        for b in shaper.ORDER:
            shaper.record_diagnosis(st, b, b != LOW)
        self.assertEqual((st["result"]["cs"], [shaper.allcore_minutes(st, b) for b in shaper.ORDER]),
                         ([-8, -6, -8, 0, 0], [10, 10, 10, 60, 10]))
        self.assertEqual(st["bandstate"][LOW]["allcore_history"],
                         [{"value": -8, "ok": True}, {"value": -8, "ok": False, "phase": "table"}])
        self.assertEqual(st["bandstate"][MAX]["allcore_history"], [{"value": 0, "ok": True, "phase": "table"}])
        st["params"]["band_minutes"] = 90                               # --band-minutes: never shorter than that
        self.assertEqual({shaper.allcore_minutes(st, b) for b in shaper.ORDER}, {90})

    def test_a_state_from_before_the_history_of_these_tests(self):
        """What an earlier version noted is enough for it: the values that failed, and the one that passed."""
        limits = band_limits(BASE, [0, 0, -5, 0, 0])
        allcore = copy.deepcopy(limits)
        allcore[MED] = [v + 2 for v in limits[MED]]
        st = new()
        run(st, limits, allcore=allcore)
        old = copy.deepcopy(st)
        for bs in filter(None, old["bandstate"]):
            del bs["allcore_history"]
        state.fill_in_stage(old)
        self.assertEqual(old, st)

    def test_allcore_tries_are_limited(self):
        st = new()
        limits = band_limits(BASE, [0, 0, 0, 0, 0])
        allcore = copy.deepcopy(limits)
        allcore[MED] = [0] * 6
        run(st, limits, allcore=allcore)
        self.assertEqual(st["phase"], "aborted")
        self.assertIn("all-core test of band Med failed 8 times", st["note"])

    def test_number_of_tests(self):
        """With every band at 0: per band one all-core test and one long test of every core, whether no core has any room or all
        but one have 10 steps of it; without room at most 9 short tests, with it 12."""
        spread = [[-10] * 5 for _ in BASE]
        spread[2] = [0] * 5
        for room in (None, spread):
            actions = run(new(), band_limits(BASE, [0] * 5, room))
            for b in (HIGH, MED, LOW, MIN):
                mine = [a for a in actions if a["band"] == b]
                tests = [a for a in mine if a["kind"] == "test"]
                self.assertEqual(sum(a["kind"] == "allcore" for a in mine), 1)
                self.assertEqual(sorted(a["core"] for a in tests if a["level"] == search.CONFIRM), list(range(6)), b)
                self.assertLessEqual(sum(a["level"] == search.PROBE for a in tests), 12 if room else 9, b)

    def test_state_survives_json(self):
        import json
        st = new()
        limits = band_limits(BASE, [3, 1, -2, 1, 0])
        for _ in range(25):
            a = shaper.advance(st)
            if a["kind"] == "test":
                shaper.record_core(st, a["band"], a["core"], a["value"], a["level"],
                                   shaper.core_co(st, a["core"], a["value"]) >= limits[a["band"]][a["core"]])
            else:
                shaper.record_allcore(st, a["band"], True)
            st = json.loads(json.dumps(st))
        run(st, limits)
        self.assertEqual((st["cs"], st["base"]), ([2, 0, -3, 0, 0], [v + 1 for v in BASE]))


class HighUpToMax(unittest.TestCase):
    """High acts on the clocks up to Max, and where its point lies is not known. So a negative High is also held, with its
    whole value, to what one core passed alone there (the CO search) and to what holds in the window Boost."""

    def test_the_value_against_a_brute_force(self):
        """The lowest value that gives every limit wherever High's point lies, from the one given up to the maximum, with Max
        at 0; High's own window is the first limit."""
        rng = random.Random(11)
        high, top = BANDS[HIGH].hi_khz, BANDS[MAX].hi_khz
        seen = set()
        for _ in range(3000):
            st = new(slack=rng.randint(-8, 0), khz=rng.choice([None, rng.randint(high - 50_000, top + 50_000)]))
            held, boost = rng.randint(-12, 0), rng.randint(-12, 0)          # never above 0: the CO goes up then
            st["bandstate"][HIGH] = {"G": held}
            st["bandstate"][BOOST] = {"G": boost}
            limits = [(high, held), (st["boost"]["hi_khz"], boost), (max(high, st["one_core"]["khz"]), st["one_core"]["limit"])]
            if max(held, shaper.high_floor(st)) >= 0:
                del limits[1]                                           # not negative anyway: Boost is not searched
            points = [high, *(khz for khz, _ in limits if khz < top), top - 1]

            def share(khz, point):
                """High's share of the table at a clock at or above its given point, or all of it below its real one."""
                return Fraction(top - khz, top - point) if khz > point else Fraction(1)
            want = next(h for h in range(-30, 31)
                        if all(h * share(min(khz, top - 1), p) >= limit for khz, limit in limits for p in points))
            self.assertEqual(shaper.band_value(st, HIGH), want, (held, boost, st["one_core"]))
            seen.add(want)
        self.assertGreater(len(seen), 7)

    def test_boost_is_searched_after_high_from_the_offset_high_has_there(self):
        """High holds -6 in its window, one core alone -3 at 5.45 GHz: High could be -3. Boost is tested there and no deeper,
        since a lower value would change nothing."""
        st = new(slack=-3)
        actions = run(st, band_limits(BASE, [0, -4, -5, -6, 0, -10]))
        self.assertEqual(shaper.high_floor(st), -3)
        boost = [a for a in actions if a["band"] == BOOST]
        self.assertEqual([(a["kind"], a.get("value"), a.get("G")) for a in boost],
                         [("test", -3, None)] * 12 + [("allcore", None, -3)])
        bands = [a["band"] for a in actions]
        self.assertEqual(sorted(set(bands), key=bands.index), [HIGH, BOOST, MED, SLOPE, LOW, MIN])
        self.assertEqual(st["result"]["cs"], [0, -4, -5, -3, 0])
        self.assertEqual(next(a["value"] for a in actions if a["band"] == MED), -3)        # from what High's window held
        self.assertEqual(min(a["value"] for a in actions if a["band"] == HIGH and a["kind"] == "test"), -3)   # no deeper

    def test_what_boost_holds_raises_high_and_never_max(self):
        for held, want, up in ((-3, -3, 0), (-2, -2, 0), (-1, -1, 0), (0, 0, 0), (2, 0, 2)):      # above 0: in the CO
            st = new(slack=-3)
            run(st, band_limits(BASE, [0, -4, -5, -6, 0, held]))
            self.assertEqual((st["result"]["cs"], st["result"]["co"]),
                             ([0 - up, -4 - up, -5 - up, want, 0], [v + up for v in BASE]), held)

    def test_all_cores_together_in_boost_count(self):
        """The all-core test of Boost runs at the clocks where the CPU runs with every core loaded."""
        limits = band_limits(BASE, [0, 0, 0, -6, 0, -10])
        allcore = copy.deepcopy(limits)
        allcore[BOOST] = [v - 1 for v in BASE]
        st = new(slack=-3)
        run(st, limits, allcore=allcore)
        self.assertEqual((st["bandstate"][BOOST]["G"], st["result"]["cs"][HIGH]), (-1, -1))

    def test_high_is_not_negative_without_evidence(self):
        """No core passed less than its result alone; or High and Max are too close for a window between them; or High
        needs 0 or more in its own window. Then Boost is not searched."""
        near = freqwin.make_bands(freqwin.DEFAULT_POINTS_MHZ, 615_790, 5_450_000)
        self.assertIsNone(freqwin.boost_band(near))
        for st, offset, want in ((new(), -6, 0), (new(slack=-3, bands=near), -6, 0), (new(slack=-3), 0, 0),
                                 (new(slack=-3), 2, 0)):
            actions = run(st, band_limits(BASE, [0, 0, 0, offset, 0]))
            self.assertEqual(st["result"]["cs"][HIGH], want)
            self.assertNotIn(BOOST, {a["band"] for a in actions})
            self.assertEqual(st["bandstate"][HIGH]["G"], want)              # and nothing below that is tested

    def test_the_window(self):
        b = freqwin.boost_band(BANDS)
        self.assertEqual((b.index, b.name, b.lo_khz, b.hi_khz, b.point_mhz), (BOOST, "Boost", 5_300_000, 5_451_580, 5451))

    def test_what_one_core_held_alone(self):
        """own_slack: the core with the least room counts; a failure that named a core later, and the user's margin."""
        self.assertEqual(co.own_slack(co_state(slack=-2)), -2)
        st = co_state(slack=-2)
        st["cores"][5]["history"] = [{"value": BASE[5] - 2, "ok": False}]      # the final check named it: 1 below is left
        self.assertEqual(co.own_slack(st), -1)
        self.assertEqual(co.own_slack(co_state(slack=-2, margin=2)), 0)
        self.assertEqual(co.own_slack(co_state(slack=0)), 0)
        st = co_state(slack=-2)
        st["cores"][1].pop("end_passed")
        self.assertEqual(co.own_slack(st), 0)

    def test_the_9600x(self):
        """The field case of 2026-12-15: every core passed alone 1 or more below its result, the slowest at 5.51 GHz. High
        can be -1 at most, and Boost is tested there. (With High's point taken at 5.3 GHz it was -2; the voltages of
        2026-12-22 put it at 5.5.)"""
        st = new(slack=-1, khz=5_510_000)
        self.assertEqual(shaper.high_floor(st), -1)
        st["bandstate"][HIGH]["G"] = -6
        self.assertEqual((shaper.band_range(st, BOOST)[0], shaper.band_range(st, HIGH)[0]), (-1, -1))
        self.assertIn("High is not entered below -1: alone every core held -1 from its CO result at 5.51 GHz",
                      shaper.high_text(st))


class MedUpToHigh(unittest.TestCase):
    """From Med's point on the table climbs to High's value, and where High's point lies is not known. A Med below High is
    therefore also held to what holds in the window Slope, halfway between Med's point and the CPU's maximum."""

    @staticmethod
    def table(st, high_khz, khz):
        """The table's offset at a clock from Med's point on, with High's point at high_khz and Max at 0."""
        med, top = st["bands"][MED]["hi_khz"], st["bands"][MAX]["hi_khz"]
        m, h = st["cs"][MED], st["cs"][HIGH]
        if khz <= high_khz:
            return m + Fraction((h - m) * (khz - med), high_khz - med)
        return h * Fraction(top - khz, top - high_khz)

    def test_the_table_is_never_below_what_the_window_held(self):
        """With High's point anywhere from the top of the window to the maximum; and a lower Med would be, for some point."""
        rng = random.Random(5)
        raised = 0
        for _ in range(3000):
            st = new()
            top, hi = BANDS[MAX].hi_khz, st["slope"]["hi_khz"]
            high = st["cs"][HIGH] = rng.randint(-6, 5)
            med = rng.randint(-20, high - 1)
            st["bandstate"][MED] = {"G": med}
            lo, safe = shaper.band_range(st, SLOPE)
            self.assertEqual(safe, high)
            self.assertLess(lo, safe)
            held = rng.randint(lo, safe)
            st["bandstate"][SLOPE] = {"G": held}
            st["cs"][MED] = shaper.band_value(st, MED)
            for point in (hi, rng.randint(hi, top), top):
                self.assertGreaterEqual(self.table(st, point, hi), held, (med, high, held, point))
            self.assertTrue(med <= st["cs"][MED] <= high)
            if st["cs"][MED] > med:
                raised += 1
                st["cs"][MED] -= 1
                self.assertLess(self.table(st, top, hi), held)
        self.assertGreater(raised, 500)

    def test_slope_is_searched_after_med_from_the_middle_of_med_and_high(self):
        """Med holds -9 and High 0: the middle is -5, rounded down. The window is tested there and no deeper, core by core and
        with all cores; it holds, so Med stays."""
        st = new()
        actions = run(st, band_limits(BASE, [0, -9, -9, 0, 0]))
        slope = [(a["kind"], a.get("value"), a.get("G")) for a in actions if a["band"] == SLOPE]
        self.assertEqual((set(slope[:-1]), slope[-1]), ({("test", -5, None)}, ("allcore", None, -5)))
        bands = [a["band"] for a in actions]
        self.assertEqual(sorted(set(bands), key=bands.index), [HIGH, MED, SLOPE, LOW, MIN])
        self.assertEqual(st["result"]["cs"], [0, -9, -9, 0, 0])

    def test_what_slope_holds_raises_med_and_never_high(self):
        """High 0, Med -10 in its window: one step less in Slope is two in Med. From High's value on nothing is tested:
        High's own window held it at higher clocks."""
        for held, want in ((-7, -10), (-5, -10), (-4, -8), (-3, -6), (-1, -2), (0, 0), (3, 0)):
            st = new()
            actions = run(st, band_limits(BASE, [0, -4, -10, 0, 0, 0, held]))
            self.assertEqual((st["result"]["cs"], st["result"]["co"]), ([0, -4, want, 0, 0], BASE), held)
            slope = [a["value"] if a["kind"] == "test" else a["G"] for a in actions if a["band"] == SLOPE]
            self.assertLess(max(slope), 0, held)

    def test_all_cores_together_in_slope_count(self):
        """All loaded cores run about there: their test raises Med as one of a single core does."""
        limits = band_limits(BASE, [0, 0, -10, 0, 0])
        allcore = copy.deepcopy(limits)
        allcore[SLOPE] = [v - 3 for v in BASE]
        st = new()
        run(st, limits, allcore=allcore)
        self.assertEqual((st["bandstate"][SLOPE]["G"], st["result"]["cs"][MED]), (-3, -6))

    def test_med_at_or_above_high_needs_no_slope(self):
        for med, high in ((0, 0), (3, 0), (-2, -2)):
            st = new(slack=-3)
            actions = run(st, band_limits(BASE, [0, 0, med, high, 0, -10]))
            self.assertNotIn(SLOPE, {a["band"] for a in actions}, (med, high))
            self.assertEqual(st["result"]["cs"][MED], med)

    def test_the_window(self):
        """It ends halfway between Med and the maximum. With High's point given below that, High's window does not cover
        these clocks and nothing tests them: Med is then not entered below High."""
        b = freqwin.slope_band(BANDS)
        self.assertEqual((b.index, b.name, b.lo_khz, b.hi_khz), (SLOPE, "Slope", 4_800_000, 5_239_474))
        far = freqwin.make_bands((3600, 4200, 4800, 5525), 615_790, 5_678_948)
        self.assertEqual((freqwin.slope_band(far), freqwin.boost_band(far)), (b, None))
        near = freqwin.make_bands((3600, 4200, 4800, 5100), 615_790, 5_678_948)
        self.assertIsNone(freqwin.slope_band(near))
        st = new(bands=near)
        actions = run(st, band_limits(BASE, [0, -4, -10, 0, 0]))
        self.assertNotIn(SLOPE, {a["band"] for a in actions})
        self.assertEqual(st["result"]["cs"], [0, -4, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
