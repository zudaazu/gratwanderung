# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Curve Optimizer search (`co start`): each core's CO limit, found at runtime through the SMU, one core's value per step. Its
result can be used alone, on Ryzen 7000 and 9000; on Ryzen 9000 the Curve Shaper stage (`curve start`, shaper.py) builds on it.
The tests of a search in their order: docs/SEARCHES.md.

All cores share one supply voltage, and a core at 0 asks for more of it than a core at -25: beside cores at 0 a core passes
values several steps past the one it holds once the others are at their own limits. But with the others at their limits a freeze
would be as likely another core's. So:

  * The other cores are some steps above their last values that passed, at most at 0 (lifted()): with that room a failure, also
    a freeze, is the core's own. Only the tests at the end have the others at their results. A test at or above 0 has them at 0:
    there a failure makes the value positive, and that takes evidence that can be no other core's.
  * The cores go forward in rounds (pick_core()): one after the other would leave the first ones tested beside cores at 0. In the
    long tests the others come down from LIFT to LIFT_DONE as they pass, so the first cores to pass had it a little easier than
    the last: the end test has all of them beside the others' results.

Also:

  * Each set of values is recorded (with fsync) before it is written, with the values before it, and read back after; the record
    then says the write completed (a crash during it: in_effect()).
  * A failure is charged to the core under test, unless a machine check from a per-core MCA bank, live or in the boot log after
    a crash, names another core: then that core failed at its current value and the step is repeated. In the final check the
    engine's error names the core, or after a reset the error in its log, or the core that stopped first (runtime.logged_core);
    any other freeze names none.
  * After a crash and reboot the BIOS values (CO 0) are active again; the service resumes and counts the crash as a failure of
    the step that ran.
  * Positive values: a core that fails at or above 0, the BIOS baseline. Its range then goes up to +POSITIVE_MAX, one long test
    per step, and failing there too stops the search. Nothing else does: no number of failures ends a search (end_failed(),
    final_failed()). Alone, beside cores at 0, it takes evidence from the core itself (own_evidence()), and the core is unstable
    at stock settings. With all cores loaded the others are at their results, where they ask for less voltage than at 0: a
    failure there that names the core, or that names none when no core is below 0, moves it above 0 and does not show it
    unstable at stock (beside_only()). --margin, the search's own probes and a kernel line that is no per-core machine check
    never make a value positive (not_own_at_stock(), no_evidence_above()).
"""

import bisect
import copy
import itertools
import math
import os
import re
import statistics
import time

from . import conditions, hardware, kernellog, options, plan, runlog, search
from . import loads as ld
from .runtime import (
    HEAT_CRASHES,
    HEAT_S,
    HotStorms,
    RuntimeSeries,
    SuspendWatch,
    check_conditions,
    check_resume,
    check_same_machine,
    core_of_cpu,
    crash_core,
    heat_lines,
    heat_values,
    heating,
    memory_lines,
    named_core,
    resume_runtime,
    storm_temp,
    timer_new,
    timer_text,
    warn_no_watchdog,
)
from .smu import CO_MAX, GRANITE_RIDGE, fmt, probe, signed
from .state import TuneError, claim_series, series_running
from .watch import Row, Section

KIND = "co"
STAGE = "shaper"                # the series that can follow this one (shaper_policy.KIND; it imports this module)

# How far the other cores are above their last pass while one core is under test (lifted()). Their freeze would count against
# the core under test; more room would hide its failures. More of it for a core that passed short tests only: these pass up to
# 6 steps below the limits that the end shows, long ones at most 3 (measured in one search).
LIFT = 5
LIFT_DONE = 3               # for a core that passed its long test
LONG_MINUTES = 30.0         # the long test of a core at or above 0, for each load, when the plan has none
CALIBRATION_LOAD_S = 7
PRIOR_SIGMA = 6             # spread of the prior from the finished cores
KNOWN_FAIL_ABOVE = 5        # with --known-fail the prior is centred this far above the known failure
POSITIVE_MAX = CO_MAX       # the highest value, for a core that failed at 0 only
POSITIVE_TOP = POSITIVE_MAX + 1     # such a core's range ends here: its search reaches it when +POSITIVE_MAX failed
CAUSE = ("The cause is more likely the BIOS or RAM settings (PBO limits, a memory overclock, VSOC) or the hardware "
         "than the Curve Optimizer.")
WORKAROUND = "A positive value raises that core's voltage: it is a workaround, not a tuning result."
STOCK = f"{CAUSE} {WORKAROUND}"

# A test of one core runs each load of the search for its whole length (test_parts()). The end test, and a long test at or
# above 0, run every load for five sixths of their length and, for a sixth, the default test on the core alone: after the
# loads, or before everything else when it failed this core last (alone_failed_last()). Once it has failed a core, it runs
# for as long as a load there (alone_failed()).
END_LOAD_SHARE, END_ALONE_SHARE = 5 / 6, 1 / 6

# The tests, their order, loads and lengths are in the search's plan (plan.py). What a start command sets beside it:

TITLE = "CO search"
RAM_NOTE = ("note: a memory error looks like a CPU error to this search, and it would count against the core under "
            "test. If you have not tested the RAM at these settings yet, run `sudo gratwanderung ram` first "
            "(recommended, not required; the search starts anyway).")
RESUME = "co start"


# ------------------------------------------------------------------ policy (pure)


def plan_of(st):
    """The plan of a search. A finished one from before the plans has none: it ran the tests of the built-in one."""
    return st["params"].get("plan") or plan.built_in("zen5")


def test_of(st, name):
    """The test of this name in the search's plan, or None."""
    return plan.test(plan_of(st), name)


def all_core_tests(st):
    """The tests of all cores before the final check, in their order."""
    return plan.all_core_tests(plan_of(st))


def freeze_of(st):
    """The line `freeze` of the plan: what follows a freeze in a test of all cores that names no core (long_test_froze). Each core
    is at its result for `minutes`, the others `others_lift` steps above theirs. In 15 minutes of the long test (62 runs) a
    failure that comes in 1 of 18 runs is missed 3 times in 100."""
    return plan_of(st)["freeze"]


def minutes_of(st, t):
    return plan.minutes(t, len(st["cores"]))


def value(c):
    return c["search"]["pass"]


def fail_of(c):
    return c["search"]["fail"]


def shown_bounds(c):
    """(pass, fail) for the status. The tests at the end move a core by a backoff and leave its search as it is, so the
    highest failed value of the history counts too (not at 0 or above: the core's search has that one, record())."""
    fails = [h["value"] for h in c["history"] if not h["ok"] and h["value"] < 0]
    if fail_of(c) is not None:
        fails.append(fail_of(c))
    if not fails:
        return value(c), None
    return max(value(c), max(fails) + 1), max(fails)


def done(c):
    return search.done(c["search"])


def own_slack(st):
    """How far below the result every core still passes alone at its free-running clocks, as one offset of at most 0 (the
    final check can raise every core above that). A --margin stays the user's. 0 when a core has no end test."""
    m, worst = margin_of(st), -100
    for c, v in zip(st["cores"], st["result"], strict=True):
        if c.get("end_passed") is None:
            return 0
        worst = max(worst, max(c["end_passed"], shown_bounds(c)[0]) + m - v)
    return min(0, worst)


def margin_of(st):
    """The margin of the tests at the end: --margin as it was when they began (a resume can change it)."""
    return st.get("final_margin", st["params"]["margin"])


BAND_SHARE = 0.10                # lowest_band(): a band with this share of the readings was tested; one only passed has a few %


def search_stamp(st):
    """The start of this search as the names of the engine's logs begin with it."""
    return re.sub(r"(\d{8})(\d{6})", r"\1-\2", re.sub(r"\D", "", st.get("created") or ""))


def end_clock_khz(logdir, st):
    """The clock of one loaded core without a frequency window, from the engine's logs: the lowest of the medians under each
    load of each core's last end test of this search. None when a core's log is gone."""
    since = search_stamp(st)
    try:
        names = sorted(os.listdir(logdir))
    except OSError:
        return None
    out = []
    for k, load in itertools.product(range(len(st["cores"])), loads_of(st, "end")):
        mine = [n for n in names if n.endswith(f"-final-core{k}-{load}.log") and n >= since]
        clocks = runlog.clock_samples(os.path.join(logdir, mine[-1])) if mine else []
        if not clocks:
            return None
        out.append(statistics.median(clocks))
    return round(min(out) * 1e6)


def lowest_band(logdir, st, tops_khz):
    """The lowest of these frequency bands (their upper edges, rising) that the tests of all cores at the end of this search
    ran in, by the highest clock in the engine's logs, one reading a second. None without logs."""
    since = search_stamp(st)
    try:
        names = [n for n in os.listdir(logdir) if n >= since and re.search(r"^[\d-]+final(-(?!core\d)[\w-]+)?\.log$", n)]
    except OSError:
        return None
    clocks = [f for n in names for f in runlog.clock_samples(os.path.join(logdir, n))]
    at = [min(bisect.bisect_left(tops_khz, f * 1e6), len(tops_khz) - 1) for f in clocks]
    return next((b for b in range(len(tops_khz)) if at and at.count(b) >= BAND_SHARE * len(at)), None)


def pick_core(st):
    """The core to test next, or None when every core is finished: one whose boundary is not located yet (a short test is due)
    before one that is due for a long test, and the one with the fewest tests first."""
    open_ = [k for k, c in enumerate(st["cores"]) if not done(c)]
    if not open_:
        return None

    def due(k):
        s = st["cores"][k]["search"]
        return len(search.remaining(s)) == 1, sum(1 for _, level, _ in s["tested"] if level != "blame"), k
    return min(open_, key=due)


def unstable(c):
    """The core failed at or above 0, the BIOS baseline: its range reaches into positive values."""
    return c["search"]["hi"] > 0


def prior_for(st, k):
    """The expected limit of core k: its --known-fail plus KNOWN_FAIL_ABOVE, else the median of the finished cores' limits,
    else flat. A core unstable at stock says nothing about how far the others go: it is left out."""
    c = st["cores"][k]
    if c.get("known") is not None:
        return search.Prior(c["known"] + KNOWN_FAIL_ABOVE, PRIOR_SIGMA)
    finished = [search.result(o["search"]) for j, o in enumerate(st["cores"]) if j != k and done(o)
                and not unstable(o)]
    if not finished:
        return search.FLAT
    return search.Prior(statistics.median(finished), PRIOR_SIGMA)


def next_test(st):
    """(core, value, level) of the next test, or None when every core is finished."""
    k = pick_core(st)
    if k is None:
        return None
    v, level = search.candidate(st["cores"][k]["search"], prior_for(st, k))
    return k, v, level


def record(c, v, level, passed):
    """Records a test of the core at v. A failure at or above 0, the BIOS baseline, extends the range to POSITIVE_TOP, so the
    search goes on with a long test at v + 1. Returns True when that happened now (newly unstable at stock)."""
    new = not passed and v >= 0 and not unstable(c)
    held = value(c) + c.get("backoff", 0)
    if new:
        search.extend(c["search"], POSITIVE_TOP)
    search.record(c["search"], v, level, passed)
    if not passed:
        if c.get("backoff"):
            c["backoff"] = max(0, held - value(c))      # it was counted from the old limit
        c.pop("end_passed", None)       # its result changes: its end test runs again
    return new


def record_blame(c, v=None):
    """Another core's step failed and the evidence names this core: it failed at v, its value in that part of the step
    (default: its last pass). Its search reopens with a long test one above it. As record()."""
    return record(c, value(c) if v is None else v, "blame", False)


def beside_only(c):
    """True when every failure of this core at or above 0 came with all cores loaded and the others at their results, and none
    by a machine check of its own bank (final_failed()). Alone it passed its end test at that value or a lower one, and cores
    at 0 ask for more of the shared voltage than cores at their results: nothing shows it unstable at stock settings."""
    fails = [h for h in c["history"] if not h["ok"] and h["value"] >= 0]
    return bool(fails) and all(h.get("beside") for h in fails)


def beyond(st):
    return [k for k, c in enumerate(st["cores"]) if value(c) > POSITIVE_MAX]


def halt_beyond(st):
    """Returns the text for the log when a core failed even at +POSITIVE_MAX and the search stops, else None."""
    over = beyond(st)
    if not over:
        return None
    k = over[0]
    how, what = ((" with all cores loaded", "") if beside_only(st["cores"][k]) else
                 (": unstable at stock settings", " It is unstable at stock settings."))
    st["phase"] = "aborted"
    st["note"] = f"core {k} failed even at CO +{POSITIVE_MAX}{how}, beyond what a positive value works around"
    return (f"STOPPED: core {k} failed even at CO +{POSITIVE_MAX}.{what} {STOCK} "
            f"The search writes no more than +{POSITIVE_MAX}: check the BIOS and RAM settings (or the hardware), then "
            f"start a new search.")


def stock_text(k, v):
    """The log line of a core that newly failed at or above 0."""
    return (f"core {k} failed at {signed(v)}, at or above the BIOS baseline 0: it is UNSTABLE AT STOCK SETTINGS. {STOCK} "
            f"Its search goes on above it, up to +{POSITIVE_MAX}.")


def beside_text(k, v):
    """The log line of a core that newly failed at or above 0 with all cores loaded, by no machine check of its own bank."""
    return (f"core {k} failed at {signed(v)}, at or above the BIOS baseline 0, beside the other cores at their results. Alone it "
            f"passed, so this does not show it unstable at stock settings: cores at their results ask for less of the "
            f"shared voltage than cores at 0. {WORKAROUND} Its search goes on above it, up to +{POSITIVE_MAX}.")


def other_core(st, k, cpus):
    """The one core other than k these CPUs belong to, or None: when they name core k, no core of this machine, or more than
    one core (then the failure stays with core k)."""
    j = named_core(st, cpus)
    return None if j == k else j


def elsewhere(st, k, r):
    """Why a failure does not count for core k, or None: machine checks from per-core banks name two or more other cores and
    not k. A hang can make every core log one, so there is no one core to blame, and the test is repeated."""
    if r.passed or not r.mce_cpus:
        return None
    cores = sorted({core_of_cpu(st, cpu) for cpu in r.mce_cpus} - {None})
    if len(cores) < 2 or k in cores:
        return None
    return (f"machine checks from per-core banks name cores {', '.join(map(str, cores))}, not core {k}: no one core to "
            f"charge ({r.why})")


def blamed_core(st, k, r):
    """The other core a failure in a test of core k names, or None (then it is charged to core k): the one core whose per-core
    MCA bank logged a machine check (r.mce_cpus), since the hardware logs it in the bank of the core it happened on. The
    engine itself runs on core k only, and any other kernel message may come from any process: they name no other core."""
    return None if r.passed or not r.mce_cpus else other_core(st, k, r.mce_cpus)


def own_evidence(st, k, r):
    """True when a failure is evidence from core k itself: a machine check that names this one core, or the engine's own
    failure: an error or crash its status file puts on a CPU of core k, or a crash or hang that names no CPU. Not any other
    kernel line: a segfault of any process, a shared bank (L3, memory controller), an EDAC line."""
    if r.mce_cpus and named_core(st, r.mce_cpus) == k:
        return True
    if r.from_kernel:
        return False
    return not r.from_status or r.cpu is None or core_of_cpu(st, r.cpu) == k


def not_own_at_stock(st, k, v, r):
    """Why a failure of core k at v >= 0 does not count, or None. There a failure makes the value positive (record()), and
    that takes evidence from the core itself (own_evidence): anything else that names no other core is repeated."""
    if r.passed or v < 0 or blamed_core(st, k, r) is not None or own_evidence(st, k, r):
        return None
    return (f"core {k} is at {signed(v)}, and the failure is no evidence from core {k} itself (only a machine check of its "
            f"own bank or the engine's own failure on it makes a value positive): {r.why}")


def no_evidence_above(values, core, r):
    """Why a failure with all cores loaded at `values` does not count, or None. It would move a value above 0: the core it names
    is at or above 0, or it names none and no core is below 0. And it is a kernel line that is no machine check of a core's
    own bank: a fault of any process, a shared bank (L3, memory controller), an EDAC line. As not_own_at_stock() for a core
    alone: such a line is repeated."""
    if r.passed or not r.from_kernel or r.mce_cpus or (values[core] < 0 if core is not None else min(values) < 0):
        return None
    who = "no core is below 0" if core is None else f"core {core} is at {signed(values[core])}"
    return f"{who}, and a kernel line that is no machine check of a core's own bank moves no value above 0: {r.why}"


def crash_blame(st, k, boot, slow_poll=False):
    """The other core that the boot log after a crash during core k's test names, as blamed_core(). Several cores (a hang can
    make every core log one): the crash stays core k's."""
    return other_core(st, k, kernellog.core_bank_cpus(boot, slow_poll))


def in_effect(t):
    """The CO of every core when a test recorded as t crashed. During the write (not written) each core counts at the lower of
    the value before and the new one: it goes slot by slot, the record does not say how far it got, and the lower value does
    not make a core look worse than it may have been."""
    if t["written"]:
        return list(t["values"])
    return [min(b, v) for b, v in zip(t["before"], t["values"], strict=True)]


def passed_values(st):
    """Every core's last value that passed (never above +POSITIVE_MAX: a core beyond it stops the search)."""
    return [min(value(c), POSITIVE_MAX) for c in st["cores"]]


def idle_value(c):
    """A core's CO while another core runs alone: 0, the BIOS baseline, or the positive value of a core unstable at stock."""
    return min(max(0, value(c)), POSITIVE_MAX)


def lifted(c):
    """Core c's CO while another core is under test: above its last value that passed (with its backoff) by LIFT_DONE steps
    when it passed its long test, else by LIFT; but not above its top (idle_value())."""
    long = [value(c), search.CONFIRM, True] in c["search"]["tested"]
    return min(idle_value(c), value(c) + c.get("backoff", 0) + (LIFT_DONE if long else LIFT))


def target_values(st, k, v):
    """The CO while core k runs alone at v: every other core at lifted(), which keeps a failure core k's own. For a test at or
    above 0, where only evidence that can be no other core's counts: every other core at idle_value()."""
    return [v if j == k else lifted(c) if v < 0 else idle_value(c) for j, c in enumerate(st["cores"])]


def loads_of(st, name=None):
    """The loads of this test of one core, or of all of them."""
    tests = [t for t in plan_of(st)["tests"] if t["type"] in plan.ONE_CORE and name in (None, t["name"])]
    return list(dict.fromkeys(x for t in tests for x in t["loads"]))


def top_clock(r):
    """The highest clock of the CPUs a run watched, in GHz, or None when the engine's status has none (a run that the
    machine did not survive leaves none)."""
    ghz = ((r.status or {}).get("sensors_max") or {}).get("fmax_ghz")
    return ghz if isinstance(ghz, (int, float)) else None


def last_clock(c):
    """For `status --watch`: the highest clock core c ran at in its last test, in GHz. None when that test has none: a
    crash, a test from before this was kept, or a test of all cores, whose clock is that of the fastest core."""
    return c["history"][-1].get("fmax") if c["history"] else None


def ended_by(load, hot):
    """For a core's history: the load that ended a failed test. hot: it ran as a storm on a hot CPU, and such a failure does
    not set the order of the loads (loads.first_to_fail)."""
    return {"load": load, "hot": True} if hot else {"load": load}


def alone_extra(names):
    """True when the default test on the core alone is only the last part of an end test, and none of these loads of the
    search. As one of them it has a load's time and place, and the rules for the extra part do not apply."""
    return ld.ALONE.name not in names


def alone_failed(names, history):
    """True when the default test on the core alone has failed this core, as the extra part of a test with these loads. From
    then on it runs there for as long as a load. In a sixth of the end test (200 s) it took up to 76 s to fail one core at one
    value: a step or two higher, where it fails less often, such a core would pass it by luck."""
    return alone_extra(names) and any(not h["ok"] and h.get("load") == ld.ALONE.name for h in history)


def alone_failed_last(names, history):
    """True when the default test on the core alone ended this core's last failed test, of these loads and that one (as
    loads.last_to_fail, so not counting a storm on a hot CPU). It then runs first: one Ryzen 9 9950X core passed 52 minutes
    of storms seven times, at seven values, before that part failed it within 1 to 76 seconds each time."""
    return alone_extra(names) and ld.last_to_fail([*names, ld.ALONE.name], history) == ld.ALONE.name


def test_parts(st, k, seconds, end=False, name=None):
    """A test of core k as [(load, seconds)]: every load of the test `name` (else of the end test or the short test), the one
    that failed this core last first (not counting its storms on a hot CPU). end: the shares of the end test, with the default
    test on the core alone after the loads, or before them when it failed this core last (alone_failed_last, alone_failed)."""
    names, history = loads_of(st, name or ("end" if end else "short")), st["cores"][k]["history"]
    parts = [(ld.BY_NAME[n], seconds * (END_LOAD_SHARE if end else 1)) for n in ld.first_to_fail(names, history)]
    if not end:
        return parts
    alone = (ld.ALONE, seconds * (END_LOAD_SHARE if alone_failed(names, history) else END_ALONE_SHARE))
    return [alone, *parts] if alone_failed_last(names, history) else [*parts, alone]


def alone_first(st, k, parts):
    """Of the parts of the end test of core k (test_parts): ([the default test on the core alone] when it runs first, the
    other parts). It then runs before the storms on a hot CPU too (run_hot)."""
    n = 1 if alone_failed_last(loads_of(st, "end"), st["cores"][k]["history"]) else 0
    return parts[:n], parts[n:]


def whole_minutes(parts):
    return round(sum(seconds for _, seconds in parts) / 60, 1)


def hot_parts(n):
    return [(load, minutes * 60) for load, minutes in ld.hot_parts(n)]


def hot_minutes(n):
    """How long those storms take with the load on all cores before each."""
    return round(n * (ld.HOT_MINUTES + HEAT_S / 60), 1)


def final_value(c, margin):
    """limit + margin + backoff, never above the core's top (idle_value()): so neither --margin nor a backoff makes a value
    positive, only a failure at or above 0 does (record())."""
    return min(idle_value(c), value(c) + margin + c.get("backoff", 0))


def final_values(st, margin):
    return [final_value(c, margin) for c in st["cores"]]


def held_values(st):
    """Every core's CO between two tests: its last value that passed, with its backoff. The tests at the end have shown that
    the core does not hold less, so the pass alone would be below a value that failed."""
    return final_values(st, 0)


def end_minutes(st):
    """The end test's minutes per core and load."""
    return test_of(st, "end")["minutes"]


def ends_due(st, margin):
    """The cores whose end test is due at their final values now. A core that passed it at a value needs no new test at a
    higher (safer) one."""
    return [k for k, (c, v) in enumerate(zip(st["cores"], final_values(st, margin), strict=True))
            if c.get("end_passed") is None or v < c["end_passed"]]


def end_values(st, k, v):
    """The CO of the end test of core k at v: every other core at its final value, or at 0 when v >= 0 (target_values)."""
    if v >= 0:
        return target_values(st, k, v)
    values = final_values(st, margin_of(st))
    values[k] = v
    return values


def end_failed(st, k, v):
    """Core k failed its end test at v: it moves up by 1 and is tested alone again, as often as it fails. At or above 0 its
    search goes on above v (record()), at the most to +POSITIVE_MAX: only a failure there ends the search (halt_beyond()).
    Returns the text for the log.

    No number of failures stops a search, here or in a test of all cores (final_failed()). A core's limit alone can lie many
    steps above the one its search found: 8 and more on one core of a Ryzen 9 9950X, in the default test, which no test before
    the end test runs on one core. Every failure raises a value, so the tests come to an end by themselves."""
    c = st["cores"][k]
    c.pop("end_passed", None)
    if v >= 0:
        new = record(c, v, "end", False)
        return f"end test: core {k} failed alone at {signed(v)}; " + (stock_text(k, v) if new else "its search goes on above it")
    c["backoff"] = c.get("backoff", 0) + 1
    return f"end test: core {k} failed alone at {v:+d}; core {k} moves up by 1 and is tested alone again"


def long_tests_due(st, values):
    """The tests of all cores that are due at these values, in their order. None is due at values that are nowhere below the
    ones it passed at (as ends_due)."""
    return [t for t in all_core_tests(st) if st.get(f"{t['name']}_passed") is None
            or any(v < p for v, p in zip(values, st[f"{t['name']}_passed"], strict=True))]


def next_at_end(st):
    """(test, core) that comes next when every core's boundary is found: a test of the plan, with the core for an end test, or
    ("one", core) for the tests one by one. A core at or above 0 has its end test before any test of all cores: only beside
    cores at 0 a failure shows it unstable at stock (beside_only())."""
    values = final_values(st, margin_of(st))
    ends, one, due = ends_due(st, margin_of(st)), one_left(st), long_tests_due(st, values)
    at_stock = [k for k in ends if values[k] >= 0]
    for t in plan_of(st)["tests"]:
        if t["type"] == "end" and ends and not one:
            return t, ends[0]
        if (one or t in due) and at_stock:
            return test_of(st, "end"), at_stock[0]
        if one:
            return "one", one[0]
        if t in due or t["type"] == "final":
            return t, None
    raise AssertionError("a plan ends with the final check")


def forget_all_cores(st):
    """The tests of all cores run again."""
    for key in [k for k in st if k.endswith("_passed")] + ["one_by_one"]:
        st.pop(key, None)


def forget_end(st):
    """The search goes on with other settings (conditions.py): the tests at the end run again, since what passed there passed with
    the old ones (after --final-only without the end test of every core). The limits stay: those tests start from them."""
    forget_all_cores(st)
    if st.get("reopened") != []:
        for c in st["cores"]:
            c.pop("end_passed", None)


def change_plan(st, new):
    """The search goes on with another plan (with the same plan.search_loads). The limits found so far stay; a test at the end
    that passed runs again only when its line is another one now."""
    old, st["params"]["plan"] = plan_of(st), new
    changed = [t for t in old["tests"] if plan.test(new, t["name"]) != t]
    for t in changed:
        st.pop(f"{t['name']}_passed", None)
    if any(t["type"] == "end" for t in changed):
        for c in st["cores"]:
            c.pop("end_passed", None)
    if old["freeze"] != new["freeze"] or st.get("one_by_one", {}).get("test") in [t["name"] for t in changed]:
        st.pop("one_by_one", None)
    st["testing"] = None            # left by a service that was killed: the new plan may not have that test


def end_test_minutes(st, k):
    """The whole end test of core k below 0: its hot storms and its parts (longer for a core that the default test failed)."""
    return hot_minutes(test_of(st, "end")["hot_storms"]) + whole_minutes(test_parts(st, k, end_minutes(st) * 60, end=True))


def long_test_minutes(st):
    """The whole long test of a core below 0; 0 when the plan has none."""
    t = test_of(st, "long")
    return t["minutes"] * len(t["loads"]) + hot_minutes(t["hot_storms"]) if t else 0


def minutes_left(st, elapsed=0):
    """About how many minutes of tests are left when nothing more fails at the end. A core that is still searched counts with
    short tests that halve what is left of its range, and its long test if there is one. elapsed: the minutes the running test
    has run."""
    margin, short, final = margin_of(st), test_of(st, "short"), test_of(st, "final")
    step = short["minutes"] * len(short["loads"])
    total = 0
    for k, c in enumerate(st["cores"]):
        tests = []
        if not done(c):
            tests += [step] * math.ceil(math.log2(len(search.remaining(c["search"]))))
            tests.append(long_test_minutes(st))
        if not done(c) or c.get("end_passed") is None or final_value(c, margin) < c["end_passed"]:
            tests.append(end_test_minutes(st, k))
        total += sum(tests)
    one = freeze_of(st)["minutes"]
    total += one * len(one_left(st)) + sum(minutes_of(st, t) for t in long_tests_due(st, final_values(st, margin)))
    total += minutes_of(st, final)
    # the running test counts whole above: what it has done goes, but never more than its length
    t = st.get("testing") or {}
    length = {"step": step, "confirm": long_test_minutes(st), "end": end_test_minutes(st, t.get("core") or 0), "one": one,
              **{x["name"]: minutes_of(st, x) for x in (*all_core_tests(st), final)}}.get(t.get("kind"), 0)
    return max(0, total - min(max(0, elapsed), length))


def least_hours(tests, cores):
    """How long a search with this plan takes on so many cores when nothing fails at the end."""
    params = {"floor": -50, "plan": tests, "margin": 0}
    return minutes_left(new_state(params, [[k] for k in range(cores)], list(range(cores)), "", "")) / 60


def one_left(st):
    """The cores that are still to be tested one by one, or nothing. The record holds for the values it was made at."""
    left = st.get("one_by_one")
    return left["cores"] if left and left["values"] == final_values(st, margin_of(st)) else []


def one_test(st, record=None):
    """The test whose load the tests one by one have: the one that failed."""
    return test_of(st, (record or st["one_by_one"])["test"])


def loaded(t):
    return ld.ALL_CORES[t["type"]].loaded


def one_values(st, k, values):
    """The CO while core k is the one at its result: every other core others_lift steps above its own, at most at its top."""
    return [v if j == k else min(idle_value(c), v + freeze_of(st)["others_lift"])
            for j, (c, v) in enumerate(zip(st["cores"], values, strict=True))]


def long_test_froze(st, values, why, t):
    """The test t of all cores failed and nothing names the core: the cores are tested one by one with its load, the ones
    that failed most beside the others at their results first. A core at its top cannot move up, so it is not tested."""
    def failed(k):
        return sum(h.get("kind") in kinds and not h["ok"] for h in st["cores"][k]["history"])
    kinds = {"final", "one", *(x["name"] for x in all_core_tests(st))}
    cores = sorted((k for k, c in enumerate(st["cores"]) if values[k] < idle_value(c)), key=lambda k: -failed(k))
    if not cores:
        return final_failed(st, None, why=why, t=t)
    st["one_by_one"] = {"values": list(values), "cores": cores, "failed": [], "test": t["name"]}
    f = freeze_of(st)
    return (f"the failure names no core: now one core after the other is at its result for {f['minutes']:g} min {loaded(t)}, the "
            f"others at +{f['others_lift']}: core(s) {', '.join(map(str, cores))}")


def one_done(st, k, ok, why=None):
    """Core k had its turn, and no error names a core. Nothing moves before every core had its turn: a core that is still too
    low with the lift of the others fails in their turns too, so the first turn that fails does not show whose fault it is.
    Then every core that failed in its turn moves up by 1, or every core when none did."""
    rec, c = st["one_by_one"], st["cores"][k]
    c["history"].append({"value": rec["values"][k], "ok": ok, "kind": "one", "why": why})
    rec["cores"].remove(k)
    if not ok:
        rec["failed"].append(k)
    if rec["cores"]:
        return f"core(s) {', '.join(map(str, rec['cores']))} left"
    t = one_test(st)
    st.pop("one_by_one")
    if not rec["failed"]:
        return "one by one: no core failed in its turn; " + final_failed(st, None, t=t)
    for j in rec["failed"]:
        st["cores"][j]["backoff"] = st["cores"][j].get("backoff", 0) + 1
    return (f"one by one: core(s) {', '.join(map(str, sorted(rec['failed'])))} failed in their turn and move up by 1; all cores "
            f"are tested together again")


def one_named(st, core, values, hard=False, why=None):
    """An error in a turn names a core: it moves up to one above the value it failed at (values: the CO in effect), and all
    cores are tested together again. The turns before say nothing any more: this core was too low in them too."""
    rec = st.pop("one_by_one", None)
    c, v = st["cores"][core], values[core]
    if v >= 0:
        return final_failed(st, core, hard, v, why, t=one_test(st, rec) if rec else None)
    c["history"].append({"value": v, "ok": False, "kind": "one", "why": why})
    # at least 1 up: after a crash during the write v can be the value from before it (in_effect), below the core's result
    c["backoff"] = c.get("backoff", 0) + max(1, v + 1 - final_value(c, margin_of(st)))
    return (f"one by one: the error names core {core}, at {v:+d}; it moves up to {signed(final_value(c, margin_of(st)))}, and "
            f"all cores are tested together again")


def final_failed(st, core, hard=False, was=None, why="failed the final all-core check", t=None):
    """The final check or a test of all cores before it failed (t: that test, or None). Every failure moves a core, as often as
    it happens: no number of failures stops a search here either (end_failed()), since every one raises a value.

    A named core moves up by 1. At or above 0 its search goes on above that value (record()), at the most to +POSITIVE_MAX:
    only a failure there ends the search (halt_beyond()). hard: a machine check of its own bank named it, which shows it
    unstable at stock settings there. Any other failure does not (beside_only()). was: the named core's value in effect when
    it failed, when that was not its final value yet (a crash during the write).

    A freeze names no core: then every core moves up by 1, none above 0 by that (final_value()). When no core is below 0 any
    more, the search of every core goes on above its value."""
    test, kind = (plan.title(t), t["name"]) if t else ("final check", "final")
    m = margin_of(st)
    if core is None:
        if any(v < 0 for v in final_values(st, m)):
            for c in st["cores"]:
                c["backoff"] = c.get("backoff", 0) + 1
            return f"{test}: the failure names no core (a freeze); every core moves up by 1"
        for c in st["cores"]:
            v = final_value(c, m)
            c["history"].append({"value": v, "ok": False, "kind": kind, "why": why, "beside": True})
            record(c, v, "final", False)
        return (f"{test}: the failure names no core (a freeze), and no core is below 0 any more; the search of every core goes "
                f"on above its value, up to +{POSITIVE_MAX}. {STOCK}")
    c = st["cores"][core]
    v = final_value(c, m)
    v = v if was is None else min(v, was)
    c["history"].append({"value": v, "ok": False, "kind": kind, "why": why, **({"beside": True} if v >= 0 and not hard else {})})
    if v < 0:
        c["backoff"] = c.get("backoff", 0) + 1
        return f"{test}: the failure was on core {core}; core {core} moves up by 1"
    new = record(c, v, "final", False)
    if hard:
        return (f"{test}: a machine check of core {core}'s own bank at {signed(v)}; "
                + (stock_text(core, v) if new else "its search goes on above it"))
    return (f"{test}: the failure was on core {core}, at {signed(v)}; "
            + (beside_text(core, v) if new else "its search goes on above it"))


def check_options(a):
    """The numbers of a start command, before anything is stopped or written."""
    if (a.margin or 0) < 0:
        raise TuneError("--margin must be 0 or more")


def reopened_state(old, cores, params, created):
    """A new search from a finished one (--cores): the named cores start over in the range of params, the prior from the
    others; the other cores keep their search, history, backoff and end test. What belonged to the end of the old search goes,
    and its crash count. Without a named core (--final-only) every core is done, so only the tests of all cores are left."""
    st = copy.deepcopy(old)
    for key in ("result", "note", "final_tries", "final_margin", "chained", "error"):
        st.pop(key, None)
    forget_all_cores(st)
    for c in st["cores"]:
        for key in [x for x in c if x.endswith("_tries")]:      # of a version that counted failures, as `final_tries` above
            c.pop(key)
    st.update(created=created, phase="search", crashes=0, not_tested=0, ignored=0, testing=None, params=params,
              reopened=list(cores), reopened_from=old.get("created"),
              memory_errors_seen=len(st.get("memory_errors") or []))      # the old search's do not count for this one
    for k in cores:
        st["cores"][k] = {"search": search.new(params["floor"], 0), "history": []}
    return st


def new_state(params, cores, slots, platform, created, known_fail=None):
    """A fresh search. known_fail: per-core values known to fail."""
    floor = params["floor"]
    st = {"created": created, "phase": "search", "platform": platform, "slots": slots, "cpus": cores,
          "crashes": 0, "not_tested": 0, "testing": None, "params": params,
          "cores": [{"search": search.new(floor, 0), "history": []} for _ in slots]}
    if known_fail:
        if len(known_fail) != len(slots) or not all(floor <= v < 0 for v in known_fail):
            raise TuneError(f"--known-fail needs {len(slots)} values between {floor} and -1")
        for c, v in zip(st["cores"], known_fail, strict=True):
            c["search"] = search.new(floor, 0, fail=v)
            c["known"] = v
            c["history"].append({"value": v, "ok": False, "kind": "known", "why": "given as known failure (--known-fail)"})
    return st


# ------------------------------------------------------------------ the service


class CoSeries(RuntimeSeries):
    KIND = KIND
    TITLE = TITLE
    RUNNING = ("search", "final")
    RESUME = RESUME
    clock = None                # the highest clock of the test of one core that runs (run_hot, run_test), in GHz

    def clock_seen(self):
        """For the history of the core that was tested: the highest clock of its test, when the engine reported one."""
        return {} if self.clock is None else {"fmax": round(self.clock, 2)}

    def restore(self, st):
        """Back to the last values that passed, each with its core's backoff (held_values)."""
        self.smu.apply_values(st["slots"], held_values(st), quiet=True)

    def release(self, st):
        """The search ends: CO back to 0 on every core, the BIOS values it started from (the write test checked
        them), read back. A result is used by entering it in the BIOS, never by leaving it applied."""
        try:
            self.smu.apply_values(st["slots"], [0] * len(st["slots"]), quiet=True)
        except Exception as e:
            self.log(f"could not set CO back to 0 ({e}); reboot to get the BIOS values back")
            return
        self.log("CO back to 0 on every core (the BIOS values), read back")

    def before(self, st):
        if chain_pending(st):
            return self.chain(st)        # the search finished but the hand-over did not happen (a crash)
        store = self.ctx.store
        if st.get("chained") and series_running(STAGE, store.load(STAGE)):
            store.set_active(STAGE)      # a reset right after the hand-over, before the stage was named as the one to run
            return True
        return False

    def start_note(self, st):
        return f"; {TITLE}; CO now {fmt(self.smu.co_get_all(st['slots']))}"

    def after(self, st):
        if st["phase"] == "done" and chain_pending(st) and self.chain(st):
            return
        super().after(st)

    def chain(self, st):
        """The Curve Shaper stage takes over in this service, without finish_service. CO back to 0 first: a hand-over that
        fails leaves nothing applied. Not on a result with a core unstable at stock. True when it took over."""
        from .shaper_policy import begin_from, check_base
        self.release(st)
        try:
            check_base(st["result"])
        except TuneError as e:
            st["params"]["chain"] = False
            st["note"] = "the Curve Shaper stage does not run: a core has a value above 0"
            self.save(st)
            self.log(str(e))
            return False
        begin_from(self.ctx, st)
        self.log("the CO search is finished: the Curve Shaper stage starts now. Enter nothing in the BIOS yet: its "
                 "table replaces the values above")
        return True

    def step(self, st):
        text = halt_beyond(st)
        if text:
            self.save(st)
            self.log(text)
            return
        if st["phase"] == "final" and not all(done(c) for c in st["cores"]):
            st["phase"] = "search"      # a failure at the end reopened a core's search (a blame): it goes on first
            self.save(st)
        if st["phase"] == "search":
            self.search_step(st)
            return
        t, k = next_at_end(st)
        values = final_values(st, margin_of(st))
        if t == "one":
            self.one_by_one(st, k, values)
        elif t["type"] == "end":
            self.end_test(st, k)
        elif t["type"] == "final":
            self.final_check(st)
        else:
            self.long_test(st, t, values)

    def blame(self, st, j, was, why, text):
        cj = st["cores"][j]
        new = record_blame(cj, was)
        cj["history"].append({"value": was, "ok": False, "kind": "blame", "why": why})
        self.log(text)
        if new:
            self.log(stock_text(j, was))

    # -------------------------------------------------- crash accounting

    def charge_crash(self, st, t, hint, boot=()):
        slow = t.get("slow_poll", False)
        logged, more = self.logged_core(st, t)
        hint += more
        if t["kind"] in ("step", "confirm", "end"):
            values = in_effect(t)        # the CO in effect when it crashed
            j = crash_blame(st, t["core"], boot, slow)
            what = "the end test of" if t["kind"] == "end" else "the test of"
            known = None if j is None else self.unreached(st, j, values)
            if known:
                self.not_charged(st, f"CRASH during {what} core {t['core']} at {t['value']:+d}{hint}: {known}")
                return
            if j is not None:
                was = values[j]
                self.blame(st, j, was, f"machine crashed (reboot) during {what} core {t['core']} at {t['value']:+d}; "
                                       f"the boot log names core {j}{hint}",
                           f"CRASH during {what} core {t['core']} at {t['value']:+d}, but the boot log names core {j}"
                           f"{more or ' (a machine check from its own bank)'}: core {j} failed at {signed(was)} and is searched "
                           f"again above it; core {t['core']} is tested again")
                self.log_beyond(st)
                return
            if t["value"] >= 0 and not t["written"] and crash_core(st, boot, slow) != (t["core"], True):
                # only the core's own evidence counts at or above 0 (not_own_at_stock), and its value was not in effect yet
                self.not_charged(st, f"CRASH while the values of {what} core {t['core']} at {signed(t['value'])} were being "
                                     f"written{hint}: before its value was in effect, so core {t['core']} is not charged at "
                                     f"{signed(t['value'])}")
                return
            known = self.unreached(st, t["core"], values)
            if known:       # its own evidence, but from a value below the one under test: that one is not charged either
                self.not_charged(st, f"CRASH while the values of {what} core {t['core']} at {signed(t['value'])} were being "
                                     f"written{hint}: {known}")
                return
        if t["kind"] == "end":
            c = st["cores"][t["core"]]
            load = t.get("load") if t.get("written", True) else None       # a reset inside the write: no part had begun
            c["history"].append({"value": t["value"], "ok": False, "kind": "end", "why": "machine crashed (reboot)" + hint,
                                 **ended_by(load, t.get("hot"))})
            self.log(f"CRASH during the end test of core {t['core']} at {t['value']:+d}{hint}")
            self.log(end_failed(st, t["core"], t["value"]))
        elif t["kind"] in ("step", "confirm"):
            c = st["cores"][t["core"]]
            level = t.get("level", search.CONFIRM if t["kind"] == "confirm" else search.PROBE)
            record(c, t["value"], level, False)
            c["history"].append({"value": t["value"], "ok": False, "kind": t["kind"],
                                 "why": "machine crashed (reboot)" + hint, **ended_by(t.get("load"), t.get("hot"))})
            self.log(f"CRASH during core {t['core']} at {t['value']:+d}: counted as a failure{hint}; "
                     f"core {t['core']} keeps {value(c):+d}")
        else:
            test = test_of(st, t["kind"]) if t["kind"] not in ("one", "final") else None
            what = (f"the test of core {t['core']} at its result {loaded(one_test(st, t))}" if t["kind"] == "one" else
                    f"the {plan.title(test)}" if test else "the final all-core check")
            self.log(f"CRASH during {what} with {fmt(t['values'])}"
                     + ("" if t["written"] else " (while they were being written)") + hint)
            core, hard = crash_core(st, boot, slow)
            if core is None:
                core = logged               # not hard evidence: it does not show a core unstable at stock
            now, why = in_effect(t), "machine crashed (reboot)" + hint
            if core is None and t["kind"] == "one" and not t["written"]:
                self.not_charged(st, f"before the values were in effect, so core {t['core']} is not charged")
            elif core is not None and self.unreached(st, core, now):
                self.not_charged(st, self.unreached(st, core, now))
            elif core is None and not t["written"] and min(final_values(st, margin_of(st))) >= 0:
                # every core would go above 0 for values that were not in effect, and one of them may have been lower
                self.not_charged(st, "no core is below 0, and the values were not in effect yet: no core is charged")
            elif t["kind"] == "one":
                self.log(one_done(st, t["core"], False, why) if core is None else one_named(st, core, now, hard, why))
            elif core is None and test and t["written"]:
                self.log(long_test_froze(st, t["values"], why, test))
            else:
                self.log(final_failed(st, core, hard, None if core is None else now[core], why, t=test))
        self.log_beyond(st)

    def unreached(self, st, core, now):
        """For a crash that names a core above 0 which the write had not reached (now: the CO in effect, in_effect()): the text
        that says so, else None. The core failed at or above 0 and below its value, where it is known to fail. Nothing can
        move on that, and no number of failures ends a search, so the crash is charged to no core (not_charged)."""
        if not 0 <= now[core] < value(st["cores"][core]):
            return None
        return (f"core {core} was still at {signed(now[core])}, below its value {signed(value(st['cores'][core]))}, where it is "
                f"known to fail: no core is charged")

    def log_beyond(self, st):
        text = halt_beyond(st)
        if text:
            self.log(text)

    # -------------------------------------------------- one step

    def run_test(self, st, test, values, parts, tag):
        """Runs the parts of a test (test_parts) with these CO values, recorded and written by record_write(). Stops at the
        first part that does not pass: running on only risks a reset, and with it the evidence. test["hot"]: storms on a hot
        CPU (run_hot). Returns (result, why it does not count or None)."""
        watch = SuspendWatch(self.ctx.system)
        self.record_write(st, dict(test, load=parts[0][0].name, values=values, slow_poll=self.slow_poll()), values)
        for load, seconds in parts:
            if st["testing"]["load"] != load.name:
                st["testing"]["load"] = load.name       # a crash is this load's
                self.save(st)
            r = load.run(self.engine, seconds, f"{tag}-{load.name}", st["cpus"][test["core"]])
            self.clock = max((x for x in (self.clock, top_clock(r)) if x is not None), default=None)
            r.hot = bool(test.get("hot"))
            if not r.passed:
                r.why = f"{r.why} (load {load.name})"
                break
        return r, self.invalid(st, values, watch)

    def run_hot(self, st, test, values, hot, parts, tag, first=()):
        """A test that begins on a hot CPU: before each storm of `hot` all cores are loaded (heat), and the storm runs on the
        core right after it; then the other parts. first: parts that run before the storms (alone_first). Returns as
        run_test, of the part that ended it."""
        idle = [idle_value(x) for x in st["cores"]]
        near = heat_values(final_values(st, 0))             # above each core's limit, with what the end tests raised it by
        # A storm on a cooler that is not warm yet is run, and a failure in it counts, but another one follows it (HotStorms).
        # Not when the CPU is no longer heated.
        storms = HotStorms(len(hot), check=st.get("heat_crashes", 0) < HEAT_CRASHES)
        self.clock = None
        if first:
            r, bad = self.run_test(st, test, values, first, tag)
            if bad or not r.passed:
                return r, bad
        whose = f"core {test['core']} at {test['value']:+d} ({'end' if test['kind'] == 'end' else 'long'} test)"
        while storms.more():
            part = hot_parts(len(storms.temps) + 1)[-1]         # the two storms in turn, also past the planned ones
            self.heat(st, near, before=whose, core=test["core"], stock=idle)
            r, bad = self.run_test(st, dict(test, hot=True), values, [part], tag)
            if bad or not r.passed:
                return r, bad
            storms.add(storm_temp(r))
        if storms.text():
            self.log(f"core {test['core']} at {test['value']:+d}: {storms.text()}")
        return self.run_test(st, test, values, parts, tag)

    def record_write(self, st, testing, values):
        """Records the test with the values in effect now (before) and the new ones, saved with fsync, writes the new ones
        slot by slot, and records that the write completed. A crash during the write: in_effect()."""
        testing.update(before=self.smu.co_get_all(st["slots"]), written=False)
        st["testing"] = testing
        self.save(st)
        self.smu.apply_values(st["slots"], values)
        testing["written"] = True
        self.save(st)

    def invalid(self, st, values, watch):
        """A result does not count if the machine slept during the test or the CO values were lost."""
        return watch.problem() or self.co_changed(st, values)

    def search_step(self, st):
        p = st["params"]
        nxt = next_test(st)
        if nxt is None:
            st["phase"] = "final"
            st["final_margin"] = p["margin"]
            self.save(st)
            self.log("search finished: " + " ".join(f"core{i}={value(c):+d}" for i, c in enumerate(st["cores"])))
            return
        k, cand, level = nxt
        c = st["cores"][k]
        kind = "confirm" if level == search.CONFIRM else "step"
        long = test_of(st, "long")
        if kind == "confirm" and cand < 0 and not long:
            search.record(c["search"], cand, search.LOCATED, True)
            self.save(st)
            fail = f" and fail {fail_of(c):+d}" if fail_of(c) is not None else ""
            self.log(f"core {k}: the short tests pass {cand:+d}{fail}; the tests at the end go on from there")
            return
        minutes = test_of(st, "short")["minutes"] if kind == "step" else long["minutes"] if long else LONG_MINUTES
        parts = test_parts(st, k, minutes * 60, end=kind == "confirm" and cand >= 0,
                           name="long" if kind == "confirm" and long else "short")
        if kind == "step":
            parts = [(ld.GENTLE, ld.GENTLE_S), *parts]      # the first load at a value that no test of this core has run at
        lo = fail_of(c)
        hot = hot_parts(long["hot_storms"]) if kind == "confirm" and cand < 0 else []
        if kind == "confirm":
            self.log(f"CONFIRM core {k} (cpus {st['cpus'][k]}) at {cand:+d}  [boundary: pass {cand:+d}, "
                     f"fail {lo if lo is not None else '-'}] long test, "
                     + (f"{whole_minutes(parts):g} min" if cand >= 0 else
                        f"{len(hot)} storms on a hot CPU ({hot_minutes(len(hot)):g} min), then {whole_minutes(parts):g} min of "
                        f"{' and '.join(long['loads'])}; the others above their last pass"))
        else:
            self.log(f"TEST core {k} (cpus {st['cpus'][k]}) at {cand:+d}  [last pass {value(c):+d}, "
                     f"first fail {lo if lo is not None else '-'}] for {whole_minutes(parts):g} min")
        test = {"kind": kind, "level": level, "core": k, "value": cand, "boot": self.ctx.system.boot_id(),
                "t": self.ctx.system.time()}
        values = target_values(st, k, cand)
        r, bad = self.run_hot(st, test, values, hot, parts, f"core{k}")
        if not self.counted(st, r, f"core {k} at {cand:+d}",
                            bad or elsewhere(st, k, r) or not_own_at_stock(st, k, cand, r)):
            return
        j = blamed_core(st, k, r)
        if j is not None:
            self.blame(st, j, values[j], f"{r.why}; named cpu {r.cpu} while core {k} was tested at {cand:+d}",
                       f"FAIL while testing core {k} at {cand:+d}, but the error names cpu {r.cpu} of core {j}: "
                       f"core {j} failed at {signed(values[j])} and is searched again above it; core {k} is tested "
                       f"again. ({r.why})")
            self.save(st)
            self.restore(st)
            return
        record(c, cand, level, r.passed)
        c["history"].append({"value": cand, "ok": r.passed, "kind": kind, "why": r.why, **ended_by(r.segment, r.hot),
                             **self.clock_seen()})
        self.save(st)
        if r.passed:
            self.log(f"PASS core {k} at {cand:+d}" + (" (long test)" if kind == "confirm" else "")
                     + ("  -> core finished" if done(c) else ""))
        else:
            self.log(f"FAIL core {k} at {cand:+d}: {r.why}; core {k} back to {value(c):+d}"
                     + ("  -> core finished" if done(c) else ""))
            self.restore(st)

    # -------------------------------------------------- the end test, the long test of all cores and the final check

    def end_test(self, st, k):
        """Core k alone at its final value, the others at theirs: the loads of the search, then the default test on this core.
        A failure names this core; at or above 0 only evidence from the core itself counts (not_own_at_stock)."""
        m = margin_of(st)
        c = st["cores"][k]
        v = final_values(st, m)[k]
        first, parts = alone_first(st, k, test_parts(st, k, end_minutes(st) * 60, end=True))
        how = ("its positive limit, no margin" if value(c) > 0 else
               f"limit {value(c):+d} + {m}" + (f" + backoff {c['backoff']}" if c.get("backoff") else ""))
        hot = hot_parts(test_of(st, "end")["hot_storms"]) if v < 0 else []
        self.log(f"END TEST core {k} (cpus {st['cpus'][k]}) alone at {signed(v)} ({how}), the other cores at "
                 f"{'their results' if v < 0 else '0'}, "
                 + (f"first the default test on this core, which failed it last ({whole_minutes(first):g} min), then "
                    if first else "")
                 + (f"{len(hot)} storms on a hot CPU ({hot_minutes(len(hot)):g} min), then " if hot else "")
                 + f"{whole_minutes(parts):g} min")
        test = {"kind": "end", "core": k, "value": v, "boot": self.ctx.system.boot_id(), "t": self.ctx.system.time()}
        values = end_values(st, k, v)
        r, bad = self.run_hot(st, test, values, hot, parts, f"final-core{k}", first)
        if not self.counted(st, r, f"end test of core {k} at {v:+d}",
                            bad or elsewhere(st, k, r) or not_own_at_stock(st, k, v, r)):
            return
        if r.passed:
            c["end_passed"] = v
            c["history"].append({"value": v, "ok": True, "kind": "end", "why": None, **self.clock_seen()})
            self.save(st)
            self.log(f"PASS end test core {k} at {v:+d}")
            return
        j = blamed_core(st, k, r)
        if j is not None:
            self.blame(st, j, values[j], f"{r.why}; named cpu {r.cpu} during the end test of core {k} at {v:+d}",
                       f"FAIL during the end test of core {k} at {v:+d}, but the error names cpu {r.cpu} of core "
                       f"{j}: core {j} failed at {signed(values[j])} and is searched again above it ({r.why})")
        else:
            c["history"].append({"value": v, "ok": False, "kind": "end", "why": r.why, **ended_by(r.segment, r.hot),
                                 **self.clock_seen()})
            self.log(f"FAIL end test core {k} at {v:+d}: {r.why}")
            self.log(end_failed(st, k, v))
        self.save(st)
        self.restore(st)

    def named(self, st, r):
        """(core, hard) of a failure with all cores loaded: the core that the evidence names, or None; hard: by a machine
        check of its own bank. Several cores (a hang): none, as a freeze."""
        if r.mce_cpus:
            j = named_core(st, r.mce_cpus)
            return j, j is not None
        return core_of_cpu(st, r.cpu), False

    def all_cores(self, st, test, values, t, minutes, tag):
        """Runs the load of the test t of all cores at these values. Returns (result, why it does not count or None)."""
        self.record_write(st, dict(test, values=values, boot=self.ctx.system.boot_id(), t=self.ctx.system.time(),
                                   slow_poll=self.slow_poll()), values)
        watch = SuspendWatch(self.ctx.system)
        r = ld.all_cores(self.engine, tag, minutes, t)
        return r, self.invalid(st, values, watch)

    def long_test(self, st, t, values):
        minutes, name = minutes_of(st, t), plan.title(t)
        self.log(f"{name.upper()} at {fmt(values)}: {plan.what(t)} ({minutes:g} min)")
        r, bad = self.all_cores(st, {"kind": t["name"]}, values, t, minutes, "final")
        core, hard = (None, False) if r.passed else self.named(st, r)
        if not self.counted(st, r, name, bad or no_evidence_above(values, core, r)):
            return
        if r.passed:
            st[f"{t['name']}_passed"] = values
            self.save(st)
            self.log(f"PASS {name} at {fmt(values)}")
            return
        self.log(f"FAIL {name} at {fmt(values)}: {r.why}")
        self.log(long_test_froze(st, values, r.why, t) if core is None else
                 final_failed(st, core, hard=hard, why=r.why, t=t))
        self.save(st)

    def one_by_one(self, st, k, results):
        """After a freeze in a test of all cores: its load again, core k at its result and the others above theirs."""
        t, f = one_test(st), freeze_of(st)
        values = one_values(st, k, results)
        self.log(f"ONE BY ONE core {k} (cpus {st['cpus'][k]}) at its result {values[k]:+d} {loaded(t)}, the others at "
                 f"+{f['others_lift']}: {fmt(values)}, {f['minutes']:g} min")
        r, bad = self.all_cores(st, {"kind": "one", "core": k, "value": values[k], "test": t["name"]}, values, t, f["minutes"],
                                f"final-core{k}")
        core, hard = (None, False) if r.passed else self.named(st, r)
        if not self.counted(st, r, f"core {k} at {values[k]:+d} {loaded(t)}", bad or no_evidence_above(values, core, r)):
            return
        self.log(f"{'PASS' if r.passed else 'FAIL'} core {k} at {values[k]:+d} {loaded(t)}"
                 + ("" if r.passed else f": {r.why}"))
        self.log(one_done(st, k, r.passed, r.why) if core is None else one_named(st, core, values, hard, r.why))
        self.save(st)

    def final_check(self, st):
        t = test_of(st, "final")
        m = margin_of(st)
        values = final_values(st, m)
        self.record_write(st, {"kind": "final", "values": values, "boot": self.ctx.system.boot_id(),
                               "t": self.ctx.system.time(), "slow_poll": self.slow_poll()},
                          values)
        backoff = any(c.get("backoff") for c in st["cores"])
        self.log(f"FINAL check: all cores {fmt(values)} (limits + {m}"
                 f"{', plus backoff after earlier failures' if backoff else ''}): every kind of work in turn, each from idle, "
                 f"then {t['hours']:g} h of the default test")
        watch = SuspendWatch(self.ctx.system)
        r = ld.sweep(self.engine, "final", t["rounds"])
        if r.passed:
            r = self.engine.cpu(t["hours"] * 3600, "final", stop_on_error=True)
        core, hard = (None, False) if r.passed else self.named(st, r)
        if not self.counted(st, r, "final check", self.invalid(st, values, watch) or no_evidence_above(values, core, r)):
            return
        if r.passed:
            st["phase"] = "done"
            st["result"] = values
            self.save(st)
            self.log("DONE. " + " ".join(result_lines(st))
                     + " Until then the CO is back at the BIOS values: the search sets every core to 0 now.")
            return
        self.log(f"FINAL check failed with {fmt(values)}: {r.why}")
        self.log(final_failed(st, core, hard=hard, why=r.why))
        self.save(st)


def chain_pending(st):
    """A finished search that `curve start` started (or joined) to go on into the Curve Shaper stage, and has not yet."""
    return bool(st.get("phase") == "done" and st["params"].get("chain") and not st.get("chained"))


# ------------------------------------------------------------------ commands


def chosen_plan(a, default):
    """The plan of a start command: the one --plan names, else `default`, with the loads of --loads."""
    tests = plan.load(a.plan) if a.plan else default
    return tests if a.loads is None else plan.with_loads(tests, ld.parse(a.loads))


def new_params(a, before, co_min, tests):
    """The parameters of a new search. before: those of the finished search it goes on from, or nothing."""
    floor = before.get("floor", co_min) if a.floor is None else a.floor
    if not co_min <= floor < 0:
        raise TuneError(f"--floor {floor} must be between this CPU's CO limit {co_min} and -1")
    margin = before.get("margin", 0) if a.margin is None else a.margin
    return {"floor": floor, "co_min": co_min, "plan": tests, "margin": margin, "chain": False, "stage2": None}


def parse_known_fail(text):
    values = options.integers(text) if text else None
    if text and values is None:
        raise TuneError("--known-fail takes one integer per core, e.g. --known-fail=-30,-35,-30,-25,-40,-40")
    return values


def start(ctx, open_smu, engine, a, launch, watchdog_available, probe_kw=None, precheck=None):
    """`co start`, and `curve start` while no CO search is finished. precheck: given by `curve start` when the Curve Shaper stage
    has to be added to the search, or its settings change. precheck(smu) runs before anything is written, checks that the stage
    can run here and returns the options it gets at the hand-over; the stage then follows in the same service. Without it a
    search that hands over already still does."""
    store = ctx.store
    machine = hardware.machine(ctx.system, (probe_kw or {}).get("sysfs"))
    try:
        st = store.load(KIND)
    except TuneError:
        if not a.fresh:
            raise
        st = None
    if a.fresh and series_running(KIND, st) and store.active() == KIND and not store.stopping():
        raise TuneError("a CO search is running; stop it first (sudo gratwanderung-tune stop: CO back to 0), "
                        "then start again with --fresh")
    check_options(a)
    if a.cores is not None or a.final_only:
        reopen(ctx, open_smu, engine, a, launch, watchdog_available, probe_kw, st, machine)
    elif series_running(KIND, st) and not a.fresh:
        resume(ctx, open_smu, a, launch, st, machine, (probe_kw or {}).get("sysfs"), precheck)
    else:
        begin(ctx, open_smu, engine, a, launch, watchdog_available, probe_kw, machine, precheck)


def resume(ctx, open_smu, a, launch, st, machine, sysfs, precheck):
    """`co start` or `curve start` on a search that is under way: the options given change its parameters, and the service starts
    again. precheck: as in start()."""
    log = ctx.log(KIND)
    options.refuse_changes("CO search", f"{RESUME} --fresh", {
        "--floor": a.floor not in (None, st["params"]["floor"]),
        "--known-fail": a.known_fail is not None and parse_known_fail(a.known_fail) != [c.get("known") for c in st["cores"]]})
    tests = chosen_plan(a, plan_of(st))
    new_plan = not plan.same(tests, plan_of(st))
    if plan.search_loads(tests) != plan.search_loads(plan_of(st)):
        loads = "; ".join(f"{x} {','.join(names)}" for x, names in plan.search_loads(plan_of(st)).items())
        raise TuneError(f"the limits found so far hold for the loads they were found with, so a search under way keeps the "
                        f"loads of its short and long tests ({loads}). Resume it without --loads, with a plan that has the same "
                        f"ones, or start over with --fresh. Nothing was changed.")
    if new_plan and (st.get("testing") or {}).get("boot", ctx.system.boot_id()) != ctx.system.boot_id():
        raise TuneError(f"the last crash is not counted yet, and it belongs to a test of the plan so far: resume the search "
                        f"without --plan first (`sudo gratwanderung-tune {RESUME}`). Nothing was changed.")
    if precheck and ctx.systemd.is_active():
        # the check for the Curve Shaper stage loads core 0 under a frequency cap: not beside a test of the search
        raise TuneError("the CO search is running; to add the Curve Shaper stage or to change its settings, stop it first (sudo "
                        "gratwanderung-tune stop), then run this command again. Nothing was changed.")
    smu, other, accept = check_resume(ctx, open_smu, st, a, machine, sysfs, "search", RESUME, log)
    stage2 = precheck(smu) if precheck else None

    def edit(st, log):
        if accept:
            accept(st, log)
        if other:
            forget_end(st)
            log("the tests at the end run again, also those that passed")
        if new_plan:
            change_plan(st, tests)
            log(f"the search goes on with another plan; what passed at the end still counts where its line is the same. "
                f"{settings_text(st)}")
        if a.margin is not None:
            st["params"]["margin"] = st["final_margin"] = a.margin
            log(f"final check margin set to +{a.margin}")
        if stage2:
            st["params"].update(chain=True, stage2=stage2)
            log(f"the Curve Shaper stage follows this search, with the loads {', '.join(stage2['loads'])}")
    resume_runtime(ctx, KIND, st, launch, what="search", edit=edit,
                   changed=bool(new_plan or a.margin is not None or stage2 or accept))


def begin(ctx, open_smu, engine, a, launch, watchdog_available, probe_kw, machine, precheck):
    """A new search: the checks of the machine, the write test, the state, the service. precheck: as in start()."""
    store = ctx.store
    log = ctx.log(KIND)
    tests = chosen_plan(a, plan.built_in(plan.FAMILIES[machine.platform.family]))
    created = time.strftime("%Y-%m-%d %H:%M:%S")       # before the first line: the log of this search begins here
    began = ctx.system.time()                          # its running time too: the checks before the service belong to it
    hardware.refuse_notebook(machine)
    smu = open_smu(log)
    hardware.note_unconfirmed(machine, log)
    if not precheck and smu.platform is GRANITE_RIDGE:
        log("note: on Ryzen 9000, `sudo gratwanderung-tune curve start` adds the Curve Shaper stage on top of this "
            "search's result, now or after it has finished")
    params = new_params(a, {}, smu.co_min, tests)
    known = parse_known_fail(a.known_fail)
    log(RAM_NOTE)
    if precheck:
        params.update(chain=True, stage2=precheck(smu))
    claim_series(store, KIND)      # checks that no other series runs, before anything is written
    cores, slots = probe(smu, log, lambda cpu: engine.load_cpu(cpu, CALIBRATION_LOAD_S), write_test=True,
                         **(probe_kw or {}))
    warn_no_watchdog(log, watchdog_available)
    st = new_state(params, cores, slots, smu.platform.name, created, known)
    timer_new(st, ctx.system.time() - began)
    if known:
        log(f"known failures given: {fmt(known)}; each core is searched above its known failure")
    store.set_stop(False)
    archive_pair(store, log)
    store.save(KIND, st, new=True)
    log(f"new {TITLE}, {settings_text(st)}"
        + (", then the Curve Shaper stage" if params["chain"] else ""))
    launch()


def reopen(ctx, open_smu, engine, a, launch, watchdog_available, probe_kw, st, machine):
    """`--cores`: a new search over a finished (or stopped at a limit) one that re-opens only the named cores; `--final-only`:
    one that re-opens none, so only the tests of all cores together run again. The hardware gate and the checks of the core
    map are those of a new search, and the map must be the one the search ran with. The old state is archived, and with it a
    Curve Shaper stage that rested on it (archive_pair)."""
    store, log = ctx.store, ctx.log(KIND)
    created = time.strftime("%Y-%m-%d %H:%M:%S")       # as in begin()
    began = ctx.system.time()
    final_only = a.final_only
    if final_only and a.cores is not None:
        raise TuneError("--final-only and --cores do not go together: --final-only searches no core again")
    if final_only and a.loads is not None:
        raise TuneError("--loads are the loads that a core is tested with, and --final-only tests no core alone; leave it out")
    opt = "--final-only" if final_only else "--cores"
    if a.fresh:
        raise TuneError(f"{opt} and --fresh do not go together: --fresh starts a whole new search, {opt} goes on from a "
                        f"finished one")
    if a.known_fail:
        raise TuneError("--known-fail gives a value for every core and belongs to a whole new search; leave it out "
                        f"with {opt}")
    if st is None:
        raise TuneError(f"{opt} goes on from a finished search, and there is none: start one with "
                        f"`sudo gratwanderung-tune {RESUME}`")
    if series_running(KIND, st):
        raise TuneError(f"the CO search is not finished (phase {st['phase']}): {opt} goes on from a finished "
                        f"search. Resume it with `sudo gratwanderung-tune {RESUME}`, or start over with --fresh. "
                        f"Nothing was changed.")
    cores = [] if final_only else sorted(options.parse_cores(a.cores, len(st["cores"])))
    if final_only and not all(done(c) for c in st["cores"]):
        raise TuneError("--final-only needs a result for every core, and the search of a core did not end. Nothing was changed.")
    tests = chosen_plan(a, plan_of(st))
    sysfs = (probe_kw or {}).get("sysfs")
    check_same_machine(st, machine, sysfs, "search", RESUME)
    hardware.refuse_notebook(machine)
    smu = open_smu(log)
    now, other = check_conditions(ctx, st, smu, sysfs, a, "search", log)
    hardware.note_unconfirmed(machine, log)
    params = new_params(a, st["params"], smu.co_min, tests)
    log(RAM_NOTE)
    claim_series(store, KIND)      # checks that no other series runs, before anything is written
    map_ = probe(smu, log, lambda cpu: engine.load_cpu(cpu, CALIBRATION_LOAD_S), write_test=True,
                 **(probe_kw or {}))
    if list(map_) != [st["cpus"], st["slots"]]:
        raise TuneError(f"the core map now ({map_[1]}) is not the one the search ran with ({st['slots']}): its results "
                        f"do not belong to these cores. Start over with `sudo gratwanderung-tune {RESUME} --fresh`")
    warn_no_watchdog(log, watchdog_available)
    new = reopened_state(st, cores, params, created)
    timer_new(new, ctx.system.time() - began)      # a search of its own: the old one's time stays with the archived state
    if other:
        conditions.accept(new, now)
        forget_end(new)
    store.set_stop(False)
    archive_pair(store, log)
    store.save(KIND, new, new=True)
    keep = [k for k in range(len(st["cores"])) if k not in cores]
    if final_only:
        log(f"new {TITLE}, only the tests of all cores together: every core keeps its result, "
            f"{fmt(final_values(new, params['margin']))}: "
            + "".join(f"the {plan.title(t)} ({minutes_of(new, t):g} min), " for t in all_core_tests(new))
            + "then the final check")
        launch()
        return
    log(f"new {TITLE} of core(s) {', '.join(map(str, cores))}: they are searched again with "
        f"{', '.join(loads_of(new))}; core(s) {', '.join(map(str, keep)) or '-'} keep their results "
        f"{fmt([value(new['cores'][k]) for k in keep])}. Then the end "
        f"test of these cores and the final check of all")
    launch()


def archive_pair(store, log):
    """Before a new search replaces co.json: co.json and shaper.json are archived together (the Curve Shaper stage
    rests on the CO result), and the stage's state goes, since it no longer matches its base."""
    path = store.archive(KIND)
    if path:
        log(f"the earlier CO search is kept as {path}")
    path = store.discard("shaper")
    if path:
        log(f"the earlier Curve Shaper stage (it rests on the CO search replaced now) is kept as {path}")


def result_lines(st, limits=True):
    """The result of a search: the limits found, the offset the end added, and the values to enter in the BIOS. limits: with
    the line on the limits (`status --watch` leaves it out: its table has what each core passed)."""
    res, m = st["result"], margin_of(st)
    backoff = [c.get("backoff", 0) for c in st["cores"]]
    out = [f"Limits found {fmt(passed_values(st))}, offset +{m}"
           + (f", backed off after failures in the tests at the end {fmt(backoff)}" if any(backoff) else "")
           + "."] if limits else []
    out.append(f"RESULT (enter in the BIOS, Curve Optimizer per core 0..{len(res) - 1}): {fmt(res)}.")
    out += stock_lines(st)
    if m == 0:
        out.append("For daily use, 3 steps of margin are advised: each negative value 3 closer to 0.")
    return out


def outcome_lines(st, limits=True):
    """What a search has come to so far, for both views of `status`: its result, or the warning for unstable cores. limits: as
    result_lines()."""
    chained = st.get("chained")         # the Curve Shaper stage goes on from the result
    if st.get("result") and chained:
        out = [f"Result {fmt(st['result'])}: the base of the Curve Shaper stage, whose table is what goes into the BIOS "
               f"(CO per core and Curve Shaper).", *stock_lines(st)]
    else:
        out = result_lines(st, limits) if st.get("result") else stock_lines(st)
    if st["phase"] in ("done", "aborted") and not chained:
        out.append("The CO in effect is back at the BIOS values: the search set every core to 0 when it ended.")
    return out


def stock_lines(st):
    """The warning for the cores that failed at 0, unstable at stock settings or not shown to be (beside_only()), or nothing."""
    bad = [(k, c) for k, c in enumerate(st["cores"]) if unstable(c)]
    if not bad:
        return []

    def text(k, c):
        what = ("failed at 0, the BIOS baseline, with all cores loaded and the others at their results (alone it passed)"
                if beside_only(c) else "unstable at stock settings (it failed at 0, the BIOS baseline)")
        return f"core {k}: {what}" + (f", needs {signed(min(value(c), POSITIVE_MAX))}" if value(c) > 0 else "")
    why = WORKAROUND if all(beside_only(c) for _, c in bad) else STOCK
    return ["WARNING: " + "; ".join(text(k, c) for k, c in bad) + f". {why} --margin is not added to a positive value."]


def now_on_core(st, k, boot_id):
    """What the testing record says about core k: its test that runs, or that a crash ended; "" for another core."""
    t = st.get("testing")
    if t and t.get("kind") in ("step", "confirm", "end") and t["core"] == k:
        since = time.strftime("%H:%M", time.localtime(t["t"]))
        what = {"confirm": "long test", "end": "end test alone at"}.get(t["kind"], "testing")
        if t.get("boot") != boot_id:
            return f"crashed in {what} {t['value']:+d} (counted at the next service start)"
        return f"{what} {t['value']:+d} since {since}"
    if t and t.get("kind") == "one" and t["core"] == k:
        what = f"at its result {t['value']:+d} {loaded(one_test(st, t))}"
        return (f"{what} since {time.strftime('%H:%M', time.localtime(t['t']))}" if t.get("boot") == boot_id else
                f"crashed {what} (counted at the next service start)")
    if t and t.get("kind") == "heat" and t.get("core") == k and t.get("boot") == boot_id:
        return "all cores are loaded now, then its next storm"
    return ""


def settings_text(st):
    """The plan of a search and its other settings in one line."""
    p, tests = st["params"], plan_of(st)
    return f"plan {tests['name']}: {'; '.join(plan.lines(tests))}; floor {p['floor']}; margin +{p['margin']}"


def stage(st):
    """Where a search is, in words for `status`. The phase "final" has several kinds of test: it says which one runs."""
    if st["phase"] != "final":
        return st["phase"]
    t, _ = next_at_end(st)
    if t == "one":
        return f"one core after the other at its result, {loaded(one_test(st))}"
    return {"end": "end tests", "final": "final check"}.get(t["type"]) or plan.title(t)


def left_line(st, boot_id, now=None):
    """How long the whole search still takes, for `status`, or nothing. final_lines() has the time of the final check itself."""
    if not series_running(KIND, st):
        return []
    t, now = st.get("testing"), time.time() if now is None else now
    runs = bool(t) and t.get("boot") == boot_id
    if runs and t["kind"] == "final":
        return []
    minutes = minutes_left(st, (now - t["t"]) / 60 if runs else 0)
    until = ""
    if runs:
        day, end = (time.strftime("%Y-%m-%d", time.localtime(x)) for x in (now, now + minutes * 60))
        until = ", until about " + time.strftime("%H:%M" if day == end else "%Y-%m-%d %H:%M", time.localtime(now + minutes * 60))
    return [f"about {minutes / 60:.1f} h of tests left{until}, when nothing more fails at the end"
            + ("; then the Curve Shaper stage" if st["params"].get("chain") else "")]


def reopened_line(st):
    """What a search over a finished one does again, or nothing."""
    if "reopened" not in st:
        return []
    which = f"re-search of core(s) {', '.join(map(str, st['reopened']))} (--cores); the other cores keep their results"
    if not st["reopened"]:
        which = "only the tests of all cores together (--final-only); every core keeps its result"
    return [f"{which} of the search started {st.get('reopened_from') or '?'}"]


def final_lines(st, boot_id):
    """The test of all cores together that runs, for `status`: what it is and about when it ends. What a test one by one runs
    on stands at its core's line (now_on_core)."""
    t = st.get("testing")
    if not t or t["kind"] in ("step", "confirm", "end", "heat"):
        return []
    here = t["boot"] == boot_id

    def clock(seconds):
        return time.strftime("%H:%M", time.localtime(seconds))
    if t["kind"] == "one":
        after = ", ".join(str(k) for k in one_left(st) if k != t["core"])
        return [f"All cores together failed and nothing named the core: each one is now at its result for "
                f"{freeze_of(st)['minutes']:g} min, the others at +{freeze_of(st)['others_lift']}. "
                + (f"After core {t['core']}: core(s) {after}." if after else f"Core {t['core']} is the last one.")
                ] if here else []
    test = test_of(st, t["kind"])
    name = "final check" if test["type"] == "final" else plan.title(test)
    if not here:
        return [f"the machine crashed in the {name} with {fmt(t['values'])} (counted at the next service start)"]
    ends = f"it ends about {clock(t['t'] + minutes_of(st, test) * 60)} when nothing fails."
    if test["type"] == "final":
        return [f"final check since {clock(t['t'])}: all cores together at {fmt(t['values'])}.",
                f"Every kind of work in turn (about {ld.sweep_minutes(test['rounds'])} min), then {test['hours']:g} h of the "
                f"default test: {ends}"]
    what = plan.what(test)
    return [f"{name} since {clock(t['t'])}: all cores at their results, {fmt(t['values'])}.",
            f"{what[0].upper()}{what[1:]}: {ends}"]


# How a core's history names a kind of test; a test of all cores has its name in the plan.
HISTORY_KINDS = {None: "short", "step": "short", "confirm": "long", "blame": "named", "known": "given",
                 "one": "one by one"}


def history_kind(h):
    return HISTORY_KINDS.get(h.get("kind"), h.get("kind"))


def history_text(c):
    """The tests of a core in the order they ran, for `status --watch`: each value, with an X when it failed. The short tests
    come without a name; where tests of another kind begin, their name stands before them."""
    out, kind = [], None
    for h in c["history"]:
        now = history_kind(h)
        if now != kind and (kind is not None or now != "short"):
            out.append(" " + now + ":")
        kind = now
        out.append(f"{h['value']:+d}" + ("" if h["ok"] else "X"))
    return " ".join(out)


def watch_sections(st, boot_id, now=None):
    """The search for `status --watch`. Nothing is there twice: why a test failed is in `status` and in the log at the foot."""
    t = st.get("testing")
    head = [f"{stage(st)}   started {st['created'][:16]}{timer_text(st, now)}   crashes {st['crashes']}"]
    if st.get("note"):
        head.append(Row(f"note: {st['note']}", bad=True))
    head += reopened_line(st) + left_line(st, boot_id)
    # what runs on one core stands at the end of its line; the section "test" gets only what belongs to no core
    marks = [now_on_core(st, k, boot_id) for k in range(len(st["cores"]))]
    now = [heating(t, boot_id)] if heating(t, boot_id) and not any(marks) else []
    now += final_lines(st, boot_id)
    width = max(4, *(len(",".join(map(str, cc))) for cc in st["cpus"]))
    table = [f"core  {'cpus':<{width}}  pass  fail  search  tests in their order (X: failed), the highest clock of the last"]
    for k, c in enumerate(st["cores"]):
        top, fail = shown_bounds(c)
        state = ("over 0" if beside_only(c) else "stock!") if unstable(c) else "done" if done(c) else ""
        row = (f"{k:>4}  {','.join(map(str, st['cpus'][k])):<{width}}  "
               f"{f'{top:+d}' if top <= POSITIVE_MAX else 'none':>4}  {'-' if fail is None else fail:>4}  {state:<6}  ")
        mark = f"   <- {marks[k]}" if marks[k] else ""
        clock = "" if last_clock(c) is None else f"  {last_clock(c):.2f} GHz"
        table.append(Row(row + history_text(c) + clock + mark, bad=unstable(c), hang=len(row)))
    out = [Section("", head), Section("test", now), Section("cores", table)]
    result = outcome_lines(st, limits=False)
    if result:
        out.append(Section("result", [Row(x, bad=x.startswith("WARNING")) for x in result]))
    notes = [x.strip() for block in (heat_lines(st), memory_lines(st)) for line in block for x in line.split("\n") if x.strip()]
    if notes:
        out.append(Section("notes", [Row(x, bad=True) for x in notes]))
    tested = conditions.text(st.get("conditions") or {})
    return [*out, Section("settings", [settings_text(st), *([tested] if tested else [])])]


def status_lines(st, boot_id, now=None):
    out = [f"{TITLE}: {stage(st)}   started {st['created']}{timer_text(st, now, 19)}   crashes: {st['crashes']}"
           + (f"   note: {st['note']}" if st.get("note") else ""),
           *reopened_line(st), *left_line(st, boot_id),
           f"settings: {settings_text(st)}",
           *([f"tested with: {conditions.text(st['conditions'])}"] if st.get("conditions") else []),
           ""]
    t = st.get("testing")
    for k, c in enumerate(st["cores"]):
        hist = " ".join(f"{h['value']:+d}{'ok' if h['ok'] else 'X'}"
                        + ("" if history_kind(h) == "short" else f"({history_kind(h)})")
                        for h in c["history"])
        mark = now_on_core(st, k, boot_id)
        mark = f"   <- {mark}" if mark else ""
        top, fail = shown_bounds(c)
        fail = "-" if fail is None else fail
        mark = (("   ABOVE 0 WITH ALL CORES LOADED" if beside_only(c) else "   UNSTABLE AT STOCK") if unstable(c) else "") + mark
        passed = f"{top:+d}" if top <= POSITIVE_MAX else "none"
        out.append(f"core {k} (cpus {st['cpus'][k]}, slot {st['slots'][k]}): pass {passed}  fail {fail:>3}  "
                   f"{'done' if done(c) else '    '}  {hist}{mark}")
    if heating(t, boot_id):
        out.append(heating(t, boot_id))
    if final_lines(st, boot_id):
        out += ["", *final_lines(st, boot_id)]
    if outcome_lines(st):
        out += ["", *outcome_lines(st)]
    fails = [(k, h) for k, c in enumerate(st["cores"]) for h in c["history"] if not h["ok"]]
    if fails:
        out.append("\nfailures:")
        out += [f"  core {k} at {h['value']:+d}: {h['why']}" for k, h in fails]
    return out + heat_lines(st) + memory_lines(st)
