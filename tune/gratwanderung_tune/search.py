# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The search kernel: the boundary of one integer parameter (a core's Curve Optimizer value, a band's offset). A higher value
is safer; the boundary is the lowest value that passes.

The state is a small dict that lives inside the series state and survives a JSON round trip:

    lo, hi      the range. hi is the safe end (CO 0, the BIOS baseline) and is never tested. A caller whose safe
                end turns out to fail raises it with extend() (the CO search: up to a few positive values).
    pass        the lowest value taken to pass; starts at hi.
    fail        the highest value known to fail; None stands for lo - 1 (nothing failed yet).
    confirmed   the result, None until the search is finished.
    tested      every recorded test in order, as [value, level, passed].

Always: lo - 1 <= fail < pass <= hi, and the boundary is one of fail+1 .. pass (the candidates).

  * Locate: while there is more than one candidate, a short test splits them (candidate).
  * Confirm: the last candidate gets the long test. A pass ends the search, a failure moves the candidate up by 1. A short
    test can pass one step below the real boundary by chance; the long test catches that.
  * A failed value is never proposed again, and a pass never overrides a failure.

Pure policy on the state: no I/O, no clock, no randomness."""

import math
from dataclasses import dataclass

PROBE = "probe"         # the short test that locates the boundary
CONFIRM = "confirm"     # the long test at the boundary
LOCATED = "located"     # no test: the caller takes the boundary that the short tests found

PRIOR_FLOOR = 0.25      # share of the prior's weight spread evenly over the whole range
_TIE = 1e-9             # two splits this close to each other count as equally good


@dataclass(frozen=True)
class Prior:
    """Where the boundary is expected: a normal curve around centre; centre None (or sigma <= 0) is flat. It is not stored:
    the caller computes it each time (e.g. the median of the finished cores' limits)."""
    centre: float | None = None
    sigma: float = 0.0


FLAT = Prior()


# ------------------------------------------------------------------ the state


def new(lo, hi, *, fail=None):
    """A fresh search over lo .. hi. fail: a value known to fail without a test here (--known-fail); below lo it says
    nothing."""
    if lo > hi:
        raise ValueError(f"empty range {lo} .. {hi}")
    if fail is not None and fail >= hi:
        raise ValueError(f"the safe end {hi} cannot be a known failure ({fail})")
    s = {"lo": lo, "hi": hi, "pass": hi, "fail": fail if fail is not None and fail >= lo else None,
         "confirmed": None, "tested": []}
    _settle(s)
    return s


def extend(s, hi):
    """Raises the safe end to hi: the old one may fail after all (that failure is recorded next). A search finished at the
    old hi without a test of it is open again; one finished with a long test stays finished. A lower hi changes nothing."""
    if hi > s["hi"]:
        s["hi"] = hi
        _settle(s)


def _fail(s):
    return s["lo"] - 1 if s["fail"] is None else s["fail"]


def _settle(s):
    """Sets the result: one candidate is left, and it is hi, or it has passed the long test or is taken without one."""
    top = s["pass"]
    proven = top == s["hi"] or any([top, level, True] in s["tested"] for level in (CONFIRM, LOCATED))
    s["confirmed"] = top if top - _fail(s) == 1 and proven else None


def remaining(s):
    """The candidates: the values the boundary can still be, fail+1 .. pass, as a range."""
    return range(_fail(s) + 1, s["pass"] + 1)


def done(s):
    return s["confirmed"] is not None


def result(s):
    return s["confirmed"]


# ------------------------------------------------------------------ the prior


def weights(s, prior=FLAT):
    """The prior weight of each candidate (same order as remaining(s)):

        weight(b) = PRIOR_FLOOR / N + (1 - PRIOR_FLOOR) * normal(b; centre, sigma)

    N is the size of the whole range lo .. hi, and the normal curve is normalised over that range. (Over the candidates, a
    centre outside them would pile the weight onto the nearest one, and the search would walk there in single steps.) The even
    floor keeps a wrong centre cheap: where the curve has no weight left the split is plain bisection."""
    lo, hi = s["lo"], s["hi"]
    n = hi - lo + 1
    if prior.centre is None or prior.sigma <= 0:
        return [1 / n] * len(remaining(s))
    c, two_var = prior.centre, 2 * prior.sigma ** 2
    nearest = (min(max(c, lo), hi) - c) ** 2        # keeps the curve's peak in the range at 1: no underflow to 0

    def curve(b):
        return math.exp(-((b - c) ** 2 - nearest) / two_var)

    z = sum(curve(b) for b in range(lo, hi + 1))
    return [PRIOR_FLOOR / n + (1 - PRIOR_FLOOR) * curve(b) / z for b in remaining(s)]


# ------------------------------------------------------------------ policy


def candidate(s, prior=FLAT, first=None):
    """The next test as (value, level), or None when the search is finished.

    One candidate left: (pass, CONFIRM). More: (v, PROBE) with v in fail+1 .. pass-1, where the candidates up to v have the share
    of the weight closest to one half; of two equally close values the higher (safer) one. With a flat prior that is bisection.
    first: the value to probe before anything else (clamped into that range), used only while no test has been recorded."""
    if done(s):
        return None
    fail, top = _fail(s), s["pass"]
    if top - fail == 1:
        return top, CONFIRM
    if first is not None and not s["tested"]:
        return min(max(first, fail + 1), top - 1), PROBE
    w = weights(s, prior)
    total = sum(w)
    best, best_gap, below = None, math.inf, 0.0
    for v, wv in zip(range(fail + 1, top), w[:-1], strict=True):       # without pass: it is never probed
        below += wv
        gap = abs(2 * below - total)
        if gap <= best_gap + _TIE * total:
            best, best_gap = v, min(gap, best_gap)
    return best, PROBE


def record(s, value, level, passed):
    """Records one test result and updates the bounds. A failure counts the same at every level (also a crash, or a failure
    charged to this value from outside). At or above pass it also moves pass up, to value + 1, which gets the long test next; hi
    gets none, it is the result then. A pass at or below fail is ignored, and one at level PROBE never finishes a search."""
    s["tested"].append([value, level, bool(passed)])
    fail, top = _fail(s), s["pass"]
    if passed:
        if fail < value < top:
            s["pass"] = value
    elif value >= top:
        s["fail"] = min(value, s["hi"] - 1)
        s["pass"] = s["fail"] + 1
    elif value > fail:
        s["fail"] = value
    _settle(s)
