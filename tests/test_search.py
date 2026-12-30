# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The search kernel: pure functions on the state."""

import json
import math
import random
import statistics
import unittest

import fakes  # noqa: F401  (puts tune/ on sys.path)
from gratwanderung_tune import search
from gratwanderung_tune.search import CONFIRM, FLAT, PROBE, Prior

LO, HI = -50, 0                                 # the CO range of a Ryzen 9000 core
FIELD = [-25, -29, -18, -25, -35, -38]          # the 9600X result of 22 Nov 2026


def exact(limit):
    """A test that tells the truth: a value passes when it is >= the limit."""
    return lambda value, level: value >= limit


def noisy(limit, rng):
    """The noise seen in the field: a short test one step below the limit passes half of the time.
    The long test is exact."""
    def test(value, level):
        if level == PROBE and value == limit - 1:
            return rng.random() < 0.5
        return value >= limit
    return test


def drive(case, s, test, prior=FLAT, first=None):
    """Runs one search to its end and checks every proposal. Returns the tests as [(value, level, passed)]."""
    failed, log = set(), []
    for _ in range(1000):
        c = search.candidate(s, prior, first)
        if c is None:
            case.assertTrue(search.done(s))
            return log
        case.assertFalse(search.done(s))
        value, level = c
        fail = s["lo"] - 1 if s["fail"] is None else s["fail"]
        case.assertIn(value, search.remaining(s))                # never outside fail+1 .. pass
        case.assertLess(value, s["hi"])                          # hi is never tested
        case.assertNotIn(value, failed)                          # a failed value is never tested again
        if level == PROBE:
            case.assertLess(value, s["pass"])
        else:
            case.assertEqual((level, value, s["pass"] - fail), (CONFIRM, s["pass"], 1))
        passed = test(value, level)
        if not passed:
            failed.add(value)
        search.record(s, value, level, passed)
        log.append((value, level, passed))
    raise AssertionError("the search did not end")


def probes(log):
    return sum(1 for _, level, _ in log if level == PROBE)


def flat_bound(n):
    """Probes a flat search over n candidates needs at most."""
    return math.ceil(math.log2(n))


class Convergence(unittest.TestCase):
    PRIORS = (("flat", lambda lim: FLAT),
              ("centred on the limit", lambda lim: Prior(lim, 6)),
              ("3 above", lambda lim: Prior(lim + 3, 6)),
              ("30 below", lambda lim: Prior(lim - 30, 6)),
              ("30 above", lambda lim: Prior(lim + 30, 6)),
              ("narrow, on the limit", lambda lim: Prior(lim, 1)),
              ("narrow, 10 off", lambda lim: Prior(lim + 10, 1)),
              ("far outside the range", lambda lim: Prior(1000, 0.5)),
              ("fractional centre", lambda lim: Prior(lim + 0.5, 2.5)))

    def test_every_limit_with_every_prior(self):
        for lo, hi in ((LO, HI), (-7, 7), (-1, 0), (3, 3), (LO, 11), (-3, 11)):     # also ranges across 0
            for name, prior in self.PRIORS:
                for limit in range(lo, hi + 1):
                    s = search.new(lo, hi)
                    log = drive(self, s, exact(limit), prior(limit))
                    self.assertEqual(search.result(s), limit, (lo, hi, name))
                    # every test told the truth: one long test, none when the result is hi
                    self.assertEqual(len(log) - probes(log), 0 if limit == hi else 1, (lo, hi, name, limit))

    def test_flat_prior_is_bisection(self):
        self.assertEqual(search.candidate(search.new(-7, 0)), (-4, PROBE))          # 8 candidates: 4 and 4
        self.assertEqual(search.candidate(search.new(-8, 0)), (-4, PROBE))          # 9: the higher middle
        self.assertEqual(search.candidate(search.new(LO, HI)), (-25, PROBE))        # 51: 26 if it passes, 25 if not
        self.assertEqual(search.candidate(search.new(LO, HI, fail=-42)), (-21, PROBE))    # 42 candidates
        self.assertEqual(search.candidate(search.new(-1, 0)), (-1, PROBE))

    def test_flat_prior_probe_bound(self):
        """n = hi - lo + 1 candidates: at most ceil(log2(n)) probes, and with the long test
        ceil(log2(n)) + 1 tests."""
        for n in range(1, 70):
            lo, hi, worst = 1 - n, 0, 0
            for limit in range(lo, hi + 1):
                log = drive(self, search.new(lo, hi), exact(limit))
                worst = max(worst, probes(log))
                self.assertLessEqual(probes(log), flat_bound(n), (n, limit))
                self.assertLessEqual(len(log), flat_bound(n) + 1, (n, limit))
            self.assertEqual(worst, flat_bound(n), n)       # the bound is reached

    def test_known_failure_shrinks_the_search(self):
        for known in range(LO, HI):
            for limit in range(known + 1, HI + 1):
                s = search.new(LO, HI, fail=known)
                log = drive(self, s, exact(limit))
                self.assertEqual(search.result(s), limit)
                self.assertLessEqual(probes(log), flat_bound(HI - known))
                self.assertTrue(all(value > known for value, _, _ in log))

    def test_a_good_prior_needs_fewer_probes(self):
        def mean(prior):
            return statistics.mean(probes(drive(self, search.new(LO, HI), exact(lim), prior(lim)))
                                   for lim in range(LO, HI + 1))
        flat = mean(lambda lim: FLAT)
        self.assertGreater(flat, 5.5)
        for off in range(-4, 5):
            self.assertLess(mean(lambda lim, off=off: Prior(lim + off, 6)), flat - 1, off)

    def test_a_wrong_prior_costs_two_probes_at_most(self):
        """Measured, not proved: over these centres and widths no search needs more than 2 probes above
        the flat bound (the even floor holds a quarter of the weight: 2 bits)."""
        worst = 0
        for sigma in (0.5, 1, 2, 6, 15):
            for centre in range(LO - 12, HI + 13, 3):
                for limit in range(LO, HI + 1):
                    s = search.new(LO, HI)
                    worst = max(worst, probes(drive(self, s, exact(limit), Prior(centre, sigma))))
                    self.assertEqual(search.result(s), limit)
        self.assertLessEqual(worst, flat_bound(HI - LO + 1) + 2)

    def test_noise_ends_at_the_limit(self):
        rng = random.Random(1)
        for prior in (lambda lim: FLAT, lambda lim: Prior(lim + 2, 6), lambda lim: Prior(lim - 20, 3)):
            for limit in range(LO, HI + 1):
                for _ in range(8):
                    s = search.new(LO, HI)
                    log = drive(self, s, noisy(limit, rng), prior(limit))
                    self.assertEqual(search.result(s), limit)
                    self.assertLessEqual(len(log) - probes(log), 2)      # at most one failed long test


class Weights(unittest.TestCase):
    def test_weights(self):
        s = search.new(LO, HI)
        n = HI - LO + 1
        self.assertEqual(search.weights(s), [1 / n] * n)
        self.assertEqual(search.weights(s, Prior(-20, 0)), [1 / n] * n)             # no width: flat
        for prior in (Prior(-20, 6), Prior(-20, 0.3), Prior(-20.5, 2), Prior(500, 1), Prior(-500, 6)):
            w = search.weights(s, prior)
            self.assertAlmostEqual(sum(w), 1.0)
            self.assertGreaterEqual(min(w), search.PRIOR_FLOOR / n)                 # the even floor
        w = search.weights(s, Prior(-20, 6))
        self.assertEqual(max(w), w[-20 - LO])
        self.assertAlmostEqual(w[-26 - LO], w[-14 - LO])

    def test_a_weight_does_not_change_while_the_search_narrows(self):
        s = search.new(LO, HI)
        before = dict(zip(search.remaining(s), search.weights(s, Prior(-20, 6)), strict=True))
        search.record(s, -30, PROBE, False)
        search.record(s, -10, PROBE, True)
        self.assertEqual(list(search.remaining(s)), list(range(-29, -9)))
        for b, w in zip(search.remaining(s), search.weights(s, Prior(-20, 6)), strict=True):
            self.assertEqual(w, before[b])

    def test_the_probe_goes_where_the_prior_points(self):
        """Nearly all weight on -20: the two probes next to the expected boundary settle it."""
        s = search.new(LO, HI)
        self.assertEqual(search.candidate(s, Prior(-20, 0.3)), (-21, PROBE))    # W(-21) = 0.15, W(-20) = 0.90
        search.record(s, -21, PROBE, False)
        self.assertEqual(search.candidate(s, Prior(-20, 0.3)), (-20, PROBE))
        search.record(s, -20, PROBE, True)
        self.assertEqual(search.candidate(s, Prior(-20, 0.3)), (-20, CONFIRM))
        # a wide curve in the middle of the range: both sides weigh the same, so the higher value, the centre
        self.assertEqual(search.candidate(search.new(LO, HI), Prior(-25, 6)), (-25, PROBE))


class Records(unittest.TestCase):
    def state(self, top, fail, **kw):
        return dict(search.new(LO, HI), **{"pass": top, "fail": fail}, **kw)

    def bounds(self, s):
        return s["pass"], s["fail"], s["confirmed"]

    def test_new(self):
        s = search.new(LO, HI)
        self.assertEqual(s, {"lo": LO, "hi": HI, "pass": HI, "fail": None, "confirmed": None, "tested": []})
        self.assertEqual(list(search.remaining(s)), list(range(LO, HI + 1)))
        self.assertFalse(search.done(s))
        self.assertIsNone(search.result(s))
        self.assertIsNone(search.new(LO, HI, fail=LO - 5)["fail"])           # below the range: says nothing
        one = search.new(3, 3)                                               # nothing below hi to test
        self.assertEqual((search.done(one), search.result(one), search.candidate(one)), (True, 3, None))
        top = search.new(LO, HI, fail=-1)                                    # everything below hi fails
        self.assertEqual((search.result(top), search.candidate(top)), (0, None))
        for bad in ((1, 0, None), (LO, HI, 0), (LO, HI, 5)):
            with self.assertRaises(ValueError, msg=bad):
                search.new(bad[0], bad[1], fail=bad[2])

    def test_probe_results(self):
        s = search.new(LO, HI)
        search.record(s, -25, PROBE, True)
        self.assertEqual(self.bounds(s), (-25, None, None))
        search.record(s, -38, PROBE, False)
        self.assertEqual(self.bounds(s), (-25, -38, None))
        self.assertEqual(s["tested"], [[-25, PROBE, True], [-38, PROBE, False]])

    def test_confirm_failure_moves_up_by_one(self):
        s = self.state(-20, -21)
        self.assertEqual(search.candidate(s), (-20, CONFIRM))
        search.record(s, -20, CONFIRM, False)
        self.assertEqual(self.bounds(s), (-19, -20, None))
        self.assertEqual(search.candidate(s), (-19, CONFIRM))        # that value gets its own long test
        search.record(s, -19, CONFIRM, True)
        self.assertEqual((search.done(s), search.result(s), search.candidate(s)), (True, -19, None))

    def test_confirm_failure_below_hi_ends_at_hi_without_a_test(self):
        s = self.state(-1, -2)
        search.record(s, -1, CONFIRM, False)
        self.assertEqual(self.bounds(s), (0, -1, 0))
        self.assertIsNone(search.candidate(s))

    def test_a_probe_pass_never_finishes(self):
        s = self.state(-20, -22)
        search.record(s, -21, PROBE, True)
        self.assertEqual(self.bounds(s), (-21, -22, None))
        self.assertEqual(search.candidate(s), (-21, CONFIRM))

    def test_failure_of_the_result_reopens_the_search(self):
        """A failure charged to a finished search's value (another core's test named this core)."""
        s = self.state(-30, -31)
        search.record(s, -30, CONFIRM, True)
        self.assertEqual(search.result(s), -30)
        search.record(s, -30, "blame", False)
        self.assertEqual(self.bounds(s), (-29, -30, None))
        self.assertEqual(search.candidate(s), (-29, CONFIRM))

    def test_failure_at_or_above_pass(self):
        s = self.state(-30, -40)
        search.record(s, -30, "blame", False)                        # the value taken to pass
        self.assertEqual(self.bounds(s), (-29, -30, None))
        s = self.state(-30, -40)
        search.record(s, -12, "blame", False)                        # above it
        self.assertEqual(self.bounds(s), (-11, -12, None))
        self.assertEqual(search.candidate(s), (-11, CONFIRM))
        for value in (-1, 0, 7):                                     # no room above: the result is hi
            s = self.state(-30, -40)
            search.record(s, value, "blame", False)
            self.assertEqual(self.bounds(s), (0, -1, 0), value)

    def test_failure_at_or_below_fail_changes_nothing(self):
        for value in (-40, -45, LO - 3):
            s = self.state(-30, -40)
            search.record(s, value, PROBE, False)
            self.assertEqual(self.bounds(s), (-30, -40, None), value)
            self.assertEqual(s["tested"], [[value, PROBE, False]])
        s = search.new(LO, HI)
        search.record(s, LO - 3, PROBE, False)                       # below the range, nothing failed yet
        self.assertEqual(self.bounds(s), (HI, None, None))

    def test_a_pass_never_overrides_a_failure(self):
        for level in (PROBE, CONFIRM):
            for value in (-40, -45):
                s = self.state(-39, -40)
                search.record(s, value, level, True)
                self.assertEqual(self.bounds(s), (-39, -40, None))

    def test_pass_at_or_above_pass_keeps_the_bounds(self):
        s = self.state(-30, -40)
        search.record(s, -30, PROBE, True)
        search.record(s, -5, PROBE, True)
        search.record(s, -5, CONFIRM, True)
        self.assertEqual(self.bounds(s), (-30, -40, None))

    def test_long_test_passed_before_the_boundary_was_located(self):
        s = self.state(-20, -30)
        search.record(s, -25, CONFIRM, True)                         # counts as a pass, the search goes on
        self.assertEqual(self.bounds(s), (-25, -30, None))
        search.record(s, -27, PROBE, False)
        search.record(s, -26, PROBE, False)                          # one candidate left, and it has its long test
        self.assertEqual(self.bounds(s), (-25, -26, -25))
        self.assertIsNone(search.candidate(s))

    def test_an_earlier_long_test_counts_when_pass_comes_back_to_it(self):
        s = self.state(-20, -30)
        search.record(s, -20, CONFIRM, True)
        search.record(s, -22, PROBE, True)
        search.record(s, -23, PROBE, False)
        search.record(s, -22, CONFIRM, False)
        self.assertEqual(self.bounds(s), (-21, -22, None))
        search.record(s, -21, CONFIRM, False)
        self.assertEqual(self.bounds(s), (-20, -21, -20))            # -20 passed its long test at the start

    def test_invariants_under_any_sequence_of_records(self):
        rng = random.Random(7)
        for _ in range(300):
            lo = rng.randint(-20, 0)
            hi = lo + rng.randint(0, 20)
            s = search.new(lo, hi)
            failed = set()
            for _ in range(40):
                value, passed = rng.randint(lo - 3, hi + 3), rng.random() < 0.5
                search.record(s, value, rng.choice((PROBE, CONFIRM, "blame")), passed)
                if not passed:
                    failed.add(value)
                fail = lo - 1 if s["fail"] is None else s["fail"]
                self.assertTrue(lo - 1 <= fail < s["pass"] <= hi, s)
                self.assertTrue(all(v <= fail for v in failed if v < hi), s)     # no failure is forgotten
                c = search.candidate(s, Prior(rng.randint(lo, hi), 3))
                if c is None:
                    self.assertEqual((search.result(s), s["pass"] - fail), (s["pass"], 1), s)
                else:
                    self.assertIsNone(search.result(s))
                    self.assertTrue(fail < c[0] <= s["pass"] and c[0] < hi, (s, c))
                    self.assertEqual(c[1], CONFIRM if s["pass"] - fail == 1 else PROBE)
            self.assertEqual(s, json.loads(json.dumps(s)))

    def test_json_round_trip_in_the_middle_of_a_search(self):
        for limit in (-50, -26, -1, 0):
            s, rng = search.new(LO, HI), random.Random(limit)
            test = noisy(limit, rng)
            while (c := search.candidate(s, Prior(-20, 6))) is not None:
                search.record(s, c[0], c[1], test(*c))
                s = json.loads(json.dumps(s))
            self.assertEqual(search.result(s), limit)


class Extend(unittest.TestCase):
    """A safe end that fails after all: the CO search extends a core's range into positive values (up to +10; hi
    +11 then stands for "fails at +10 too")."""

    def test_a_failure_at_the_old_safe_end(self):
        s = search.new(LO, HI)
        drive(self, s, exact(-1))
        self.assertEqual(search.result(s), -1)
        search.extend(s, 11)
        self.assertTrue(search.done(s))                             # finished with a long test: it stays so
        search.record(s, 0, "end", False)                           # the old safe end fails
        self.assertEqual((s["pass"], s["fail"], s["hi"]), (1, 0, 11))
        self.assertEqual(search.candidate(s, Prior(-25, 6)), (1, CONFIRM))     # one long test per step up

    def test_finished_at_hi_without_a_test_opens_again(self):
        s = search.new(LO, HI, fail=-1)
        self.assertEqual(search.result(s), 0)
        search.extend(s, 11)
        self.assertIsNone(search.result(s))
        self.assertEqual(search.candidate(s), (0, CONFIRM))         # 0 now needs its long test
        search.extend(s, 5)                                         # lower: nothing changes
        self.assertEqual(s["hi"], 11)

    def test_positive_steps_end_at_the_limit_or_beyond(self):
        """Above 0 the search moves up by one long test at a time, and a failure at +10 ends it at +11."""
        for limit in (1, 4, 10, 11):
            s = search.new(LO, HI)
            drive(self, s, exact(-1))
            search.extend(s, 11)
            search.record(s, 0, "end", False)
            log = drive(self, s, exact(limit))
            self.assertEqual(search.result(s), limit)
            self.assertEqual([v for v, _, _ in log], list(range(1, min(limit, 10) + 1)))
            self.assertTrue(all(level == CONFIRM for _, level, _ in log))

    def test_the_prior_across_0(self):
        """A prior centred below 0 on a range that reaches above it: the weights still add up, and a search over the
        whole range ends at every limit (the CO search never probes there, but the kernel must hold)."""
        s = search.new(LO, 11)
        w = search.weights(s, Prior(-25, 6))
        self.assertAlmostEqual(sum(w), 1.0)
        self.assertGreater(w[-25 - LO], w[5 - LO])
        for limit in range(LO, 12):
            s = search.new(LO, 11)
            drive(self, s, exact(limit), Prior(-25, 6))
            self.assertEqual(search.result(s), limit)


class First(unittest.TestCase):
    def test_first_is_the_first_probe(self):
        self.assertEqual(search.candidate(search.new(LO, HI), FLAT, first=-30), (-30, PROBE))
        self.assertEqual(search.candidate(search.new(LO, HI), Prior(-10, 2), first=-30), (-30, PROBE))

    def test_first_is_clamped_into_the_open_range(self):
        self.assertEqual(search.candidate(search.new(LO, HI), FLAT, first=0), (-1, PROBE))       # never hi
        self.assertEqual(search.candidate(search.new(LO, HI), FLAT, first=9), (-1, PROBE))
        self.assertEqual(search.candidate(search.new(LO, HI), FLAT, first=-99), (LO, PROBE))
        self.assertEqual(search.candidate(search.new(LO, HI, fail=-42), FLAT, first=-45), (-41, PROBE))
        self.assertEqual(search.candidate(search.new(-1, 0), FLAT, first=-30), (-1, PROBE))

    def test_first_only_before_the_first_recorded_test(self):
        s = search.new(LO, HI)
        search.record(s, -30, PROBE, False)
        self.assertEqual(search.candidate(s, FLAT, first=-30), search.candidate(s, FLAT))
        self.assertEqual(search.candidate(s, FLAT, first=-10), search.candidate(s, FLAT))

    def test_first_with_one_candidate_left_falls_through(self):
        s = dict(search.new(LO, HI), **{"pass": -20, "fail": -21})
        self.assertEqual(search.candidate(s, FLAT, first=-30), (-20, CONFIRM))
        self.assertIsNone(search.candidate(search.new(LO, HI, fail=-1), FLAT, first=-30))
        self.assertIsNone(search.candidate(search.new(3, 3), FLAT, first=3))

    def test_search_after_first_ends_at_the_limit(self):
        """Stage 2: one probe at the band's value; a failure continues the search above it."""
        for first in (-45, -20, -3):
            for limit in range(LO, HI + 1):
                s = search.new(LO, HI)
                log = drive(self, s, exact(limit), Prior(first, 5), first=first)
                self.assertEqual(search.result(s), limit)
                self.assertEqual(log[0][:2], (first, PROBE))
                if limit > first:
                    self.assertTrue(all(value > first for value, _, _ in log[1:]))


if __name__ == "__main__":
    unittest.main()
