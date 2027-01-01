# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`rank`: an experiment that finds which loads make the cores of this CPU fail, so that the searches can test with them. How it
runs and chooses: docs/SEARCHES.md.

  * The limits are a CO search's (co.json; a paused one will do once every core's boundary is located) or --offset. One core is
    under test at a time, every other core is LIFT steps above its own limit: so a failure is the core's under test, also when
    the machine freezes.
  * A round runs loads_for() once on every core still in the race, all pairs of core and load in one random order: heat, time
    and the day favour no load, and a stopped experiment has a fair result so far. Every other round runs on a hot CPU.
  * `alone` (the default test) only scouts: it holds a bit of everything, so it finds a kind of failure that no other load of the
    table has. The phase that failed the core then joins that core's race as a load of its own.
  * With --band the race runs inside one frequency band of the Curve Shaper, with the bands and the CO result of the Curve Shaper
    stage (shaper.json; a paused one will do); every other core is at its CO result. The stage knows only one value per band for
    all cores, so each core's own limit there is located first (to_locate()). A core that passes at the floor races there.
  * A failed test keeps `where`: the last PHASE line of its engine log before the first error (runlog.read_run_log).
"""

import itertools
import math
import os
import random
import statistics
import time
from dataclasses import dataclass

from . import co, freqwin, hardware, options, plan, runlog, search, shaper_policy
from . import loads as ld
from .runtime import (
    Halt,
    RuntimeSeries,
    SuspendWatch,
    check_conditions,
    check_resume,
    core_of_cpu,
    heat_lines,
    heat_values,
    heating,
    machine_changed,
    memory_lines,
    named_core,
    resume_runtime,
    timer_new,
    timer_text,
    warn_no_watchdog,
)
from .smu import ccd_groups, fmt, linux_cores, probe
from .state import TuneError, claim_series, series_running, write_json_atomic

KIND = "rank"
COMMAND = "rank start"
RESULT_NAME = "load-rank.json"   # in /var/lib/gratwanderung, next to the state; with --band load-rank-<band>.json
RESULT_SCHEMA = 3                # also of the state: one of another version is neither resumed nor shown
FLOOR = -50                      # never below this, on any CPU
LIFT = 5                         # the other cores, above their limits (more than in the CO search: these tests go past a limit)
MAX_STEPS = 5                    # never more aggressive than a core's limit minus this
KEEP = 3                         # this many of the hardest loads at least stay in the race of a core
PROOF = 2                        # a load covers a core once it has failed it this often: one failure may be chance
STAND_IN = 0.5                   # a load may stand for the hardest one of a core down to this share of its failures per minute
EXTRA_ROUNDS = 3                 # a core that failed but is not covered runs at most this many rounds more
LOCATE_LOAD = "storm"            # with --band: each core's limit in the band is located with this load,
LOCATE_MINUTES = 1.0             # this long per test
LOCATE_SIGMA = 5                 # and expected this close to the lowest value the core passed there
WHERE_SHOWN = 12                 # `status` lists this many of the most recent failures with their PHASE line
DEFAULTS = {"minutes": 2.0, "rounds": 3, "past": 1}


def band_problem(windows):
    why = windows.problem()
    return why and (f"--band holds the core under test in a frequency window through amd-pstate, which does not work here: "
                    f"{why}. Nothing was changed.")


# ------------------------------------------------------------------ options


def parse_offset(text, n):
    """--offset: every core's limit (the most negative value known to pass), one value for all or one per core."""
    vals = options.integers(text) or []
    if len(vals) == 1:
        vals *= n
    if len(vals) != n:
        raise TuneError(f"--offset takes the CO limit of every core: one value, or {n} (one per core), e.g. "
                        f"--offset=-25 or --offset=" + ",".join(["-25"] * n))
    if not all(FLOOR < v <= 0 for v in vals):
        raise TuneError(f"--offset values must be between {FLOOR + 1} and 0: the experiment tests past them, and never "
                        f"below {FLOOR}")
    return vals


def check_numbers(a):
    """The options that need no machine: checked before anything is stopped or written."""
    if a.minutes is not None and a.minutes < 1:
        raise TuneError("--minutes must be 1 or more")
    if a.rounds is not None and not 1 <= a.rounds <= 20:
        raise TuneError("--rounds must be between 1 and 20")
    if a.past is not None and not 1 <= a.past <= MAX_STEPS:
        raise TuneError(f"--past must be between 1 and {MAX_STEPS}")


def add_start_options(s):
    """The options of `rank start`."""
    d = DEFAULTS
    s.add_argument("--band", type=str.lower, choices=[n.lower() for n in freqwin.BAND_NAMES],
                   help="race inside this frequency band of the Curve Shaper, each core at its limit there (located first): "
                        "needs the Curve Shaper stage of `curve`, finished or stopped (Ryzen 9000)")
    s.add_argument("--cores", metavar="LIST", help="the cores to test, e.g. 0,2-3 (default: all)")
    s.add_argument("--minutes", type=options.number, default=None,
                   help=f"at most this many minutes per load and core in a round (default {d['minutes']:g})")
    s.add_argument("--rounds", type=int, default=None,
                   help=f"rounds of a core from its first failure on; after each its race narrows to the loads that failed "
                        f"it and the hardest ones (default {d['rounds']})")
    s.add_argument("--past", type=int, default=None, metavar="N",
                   help=f"begin N steps past each core's limit (default {d['past']}); a core that no load fails goes on one "
                        f"step further, at most {MAX_STEPS}, never below {FLOOR}")
    s.add_argument("--loads", metavar="LIST",
                   help="the loads in the race, comma-separated (default: " + ", ".join(ld.RACE) + "; more: "
                        + ", ".join(x.name for x in ld.ARRIVAL_LOADS + ld.PHASE_LOADS) + ")")
    s.add_argument("--offset", metavar="V[,V...]",
                   help="each core's CO limit (the most negative value known to pass), one for all or one per core, "
                        "instead of the CO search's; write --offset=-25,-29,...")
    s.add_argument("--fresh", action="store_true", help="discard an unfinished experiment and start over")


# ------------------------------------------------------------------ policy (pure)


def new_state(params, cores, slots, platform, created, limits, selected, seed, cpu_name=None, others=None,
              band=None, failed=None):
    """A fresh experiment. limits: one per Linux core; selected: the cores to test; others: every core's CO while another one
    is under test. band (freqwin.Band): of a race with --band; limits then are the values each core is known to pass at there,
    failed the highest values known to fail (None: none). Per core: past (its distance to the limit now), counted (its rounds
    that count, end_round()), extra (loads that joined its race)."""
    floor, n = max(FLOOR, params["floor"]), len(limits)
    in_band = {} if band is None else {
        "band": band.to_json(),
        "locate": [search.new(min(floor, v), v, fail=f) for v, f in zip(limits, failed, strict=True)]}
    return {**in_band, "version": RESULT_SCHEMA, "created": created, "phase": "active", "platform": platform,
            "cpu_name": cpu_name, "slots": slots, "cpus": cores, "crashes": 0, "not_tested": 0, "ignored": 0, "testing": None,
            "limits": list(limits), "selected": list(selected),
            "others": [v if v > 0 else min(0, v + LIFT) for v in limits] if others is None else list(others),
            "seed": seed, "params": params, "finished": None, "round": 0, "order": None, "out": [], "tests": [],
            "past": [params["past"]] * n, "counted": [0] * n, "extra": [[] for _ in range(n)]}


def band_of(st):
    return freqwin.Band.from_json(st["band"]) if st.get("band") else None


def floor_of(st):
    return max(FLOOR, st["params"]["floor"])


def test_value(st, k):
    """The CO of core k while it is under test: in a band at least the floor, where a core without a limit races."""
    v = st["limits"][k] - st["past"][k]
    return max(v, floor_of(st)) if st.get("band") else v


def to_locate(st):
    """With --band: the next short test that locates a core's own limit there, as (core, CO value), or None."""
    gone = {k for k, _ in st["out"]}
    for k in st["selected"] if st.get("band") else ():
        s = st["locate"][k]
        if k not in gone and len(search.remaining(s)) > 1:
            return k, search.candidate(s, search.Prior(s["hi"], LOCATE_SIGMA))[0]
    return None


def record_locate(st, k, v, passed):
    """One locating test of core k. Its limit is the lowest value that passed so far."""
    s = st["locate"][k]
    search.record(s, v, search.PROBE, passed)
    st["limits"][k] = s["pass"]
    return len(search.remaining(s)) == 1


def value_problem(st, k, v):
    """Why core k may not be set to v (None when it may): every value lies 1 to MAX_STEPS steps past the core's limit, at
    or above FLOOR, or in a band at the floor. A state that says otherwise (edited, or a bug) stops the experiment."""
    limit, floor = st["limits"][k], floor_of(st)
    top = max(limit - 1, floor) if st.get("band") else limit - 1
    if not FLOOR <= limit <= 0 or not max(floor, limit - MAX_STEPS) <= v <= top:
        return f"core {k}: {v:+d} is not 1 to {MAX_STEPS} step(s) past its limit {limit:+d} at or above {floor}"
    return None


def failures(st, k, load=None):
    return [t for t in st["tests"] if t["core"] == k and t["how"] != "pass" and load in (None, t["load"])]


def covered(st, k):
    """True once a load other than `alone` has failed core k PROOF times."""
    return any(len(failures(st, k, n)) >= PROOF for n in {t["load"] for t in failures(st, k)} - {ld.ALONE.name})


def own_value(st, k):
    """What core k should hold while another one is under test, in words."""
    return f"its CO result {st['others'][k]:+d}" if st.get("band") else f"its limit {st['limits'][k]:+d}"


def last_step(st, k):
    """True when core k cannot go further past its limit: MAX_STEPS, or the floor."""
    further = {**st, "past": [p + 1 for p in st["past"]]}
    return test_value(further, k) == test_value(st, k) or value_problem(further, k, test_value(further, k)) is not None


def finished(st, k):
    """True when the race of core k is over: it is covered and had its rounds; or no load failed it as far past its limit
    as it goes; or it failed, but no load did it twice in EXTRA_ROUNDS rounds more."""
    counted, rounds = st["counted"][k], st["params"]["rounds"]
    if not failures(st, k):
        return last_step(st, k) and counted >= (rounds if st.get("band") else 1)
    return counted >= rounds + (0 if covered(st, k) else EXTRA_ROUNDS)


def testable(st):
    """The cores under test that are still in the race, and whose value now is not below the floor."""
    gone = {k for k, _ in st["out"]}
    return [k for k in st["selected"] if k not in gone and value_problem(st, k, test_value(st, k)) is None
            and not finished(st, k)]


def loads_for(st, k):
    """The loads core k runs in the next round: all until one has failed it at its value now, then the ones that failed it and
    the hardest ones of all cores together, half as many with every round that counted: what fails other cores may have missed
    this one by chance."""
    names = st["params"]["loads"] + st["extra"][k]
    mine = {t["load"] for t in failures(st, k)}
    if not any(t["value"] == test_value(st, k) for t in failures(st, k)):
        return names
    hard = [r["load"] for r in rows(st) if r["fails"]]
    keep = set(names) if len(hard) < KEEP else mine | set(hard[:max(KEEP, math.ceil(len(names) / 2 ** st["counted"][k]))])
    if mine - {ld.ALONE.name}:
        keep.discard(ld.ALONE.name)
    keep |= set(st["extra"][k]) - {t["load"] for t in st["tests"] if t["core"] == k}       # joined, and not run yet
    return [n for n in names if n in keep]


def round_order(st):
    """Every pair of a core and a load of its race, in a random order that a resume draws again the same."""
    pairs = [[k, n] for k in testable(st) for n in loads_for(st, k)]
    random.Random(f"{st['seed']}/{st['round']}").shuffle(pairs)
    return pairs


def next_pair(st):
    """The next (core, load) of the round, or None when it is complete."""
    ran = {(t["core"], t["load"]) for t in st["tests"] if t["round"] == st["round"]}
    gone = {k for k, _ in st["out"]}
    return next(((k, n) for k, n in st["order"] if (k, n) not in ran and k not in gone), None)


def hot_round(st):
    """Whether this round runs on a hot CPU: the second, the fourth ..."""
    return st["round"] % 2 == 1


def record(st, k, load, value, how, seconds, why, tctl=None, where=None):
    """One test. how: pass, fail (the engine's error) or crash (the machine reset). where: see the module's text."""
    t = {"core": k, "load": load, "value": value, "round": st["round"], "hot": hot_round(st), "how": how, "seconds": seconds,
         "why": why}
    if how != "pass":
        t["where"] = where
    if tctl is not None:
        t["tctl"] = tctl
    st["tests"].append(t)
    return t


def end_round(st):
    """The round is complete. Returns (text, over). It counts for a core that failed in it, is covered already, or cannot go
    further; any other core goes one step further past its limit."""
    r, text = st["round"], []
    ran = {k for k, _ in st["order"]} - {k for k, _ in st["out"]}
    for k in sorted(ran):
        bad = [t for t in failures(st, k) if t["round"] == r]
        if bad or covered(st, k) or last_step(st, k):
            st["counted"][k] += 1
        else:
            st["past"][k] += 1
            text.append(f"core {k}: no load failed it, so it goes on at {test_value(st, k):+d}")
        if {t["load"] for t in failures(st, k)} == {ld.ALONE.name}:
            for name in dict.fromkeys(ld.phase_load(t.get("where")) for t in bad):
                if name and name not in st["params"]["loads"] + st["extra"][k]:
                    st["extra"][k].append(name)
                    text.append(f"core {k}: only `{ld.ALONE.name}` failed it, in the phase {name.removeprefix('only-')}: "
                                f"{name} joins its race")
    st["round"], st["order"] = r + 1, None
    fails = sum(t["how"] != "pass" for t in st["tests"] if t["round"] == r)
    left = testable(st)
    text.append(f"cores still in the race: {' '.join(map(str, left))}" if left else "no core is left in the race")
    return f"ROUND {r + 1} END: {fails} failure(s); " + "; ".join(text), not left


def fail_seconds(r):
    """Seconds from the engine's start to its first error, from its status file; None without one."""
    st = r.status or {}
    first = st["first_error"] if isinstance(st.get("first_error"), dict) else {}
    for v in (first.get("at_s"), st.get("elapsed_s")):     # the engine's own crash and a kernel message: its run time
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def crash_seconds(logdir, tag, since):
    """How long the test that crashed the machine had run until its first error or the reset: from the engine's log, which is
    synced to disk; else from its status file, which is not and is often gone after a reset. None without either."""
    run = runlog.crashed_run(logdir, since, tag)
    if run is not None and run["seconds"] is not None:
        return float(run["seconds"])
    suffix = f"-{tag}.status.json"
    try:
        names = [n for n in os.listdir(logdir) if n.endswith(suffix)]
    except OSError:
        return None
    best = None
    for n in names:
        path = os.path.join(logdir, n)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        st = runlog.read_status(path)
        el = (st or {}).get("elapsed_s")
        if mtime >= since - 1 and isinstance(el, (int, float)) and (best is None or mtime > best[0]):
            best = (mtime, float(el))
    return best[1] if best else None


# ------------------------------------------------------------------ the ranking (pure)


def poisson_range(n):
    """The expected counts for which n failures are not unusual: the exact 90 % interval of a Poisson count."""
    def at_most(k, mu):
        term = total = math.exp(-mu)
        for i in range(1, k + 1):
            term *= mu / i
            total += term
        return total

    def solve(f, lo, hi):           # f falls from above 0 to below 0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return lo
    top = 3 * n + 10
    low = 0.0 if n == 0 else solve(lambda mu: at_most(n - 1, mu) - 0.95, 0, top)
    return low, solve(lambda mu: at_most(n, mu) - 0.05, 0, top)


def ran_minutes(st, t):
    """How long a test ran: to its end, or to its failure (one without a known time counts as at once)."""
    m = st["params"]["minutes"]
    return m if t["how"] == "pass" else min(m, (t["seconds"] or 0) / 60)


def race_names(st):
    return list(dict.fromkeys(st["params"]["loads"] + [n for extra in st["extra"] for n in extra]))


def rows(st, core=None):
    """One row per load that ran (on one core, or on all), the most failures per minute first; without a failure the one that
    ran longest last. low and high: the range of rates its count allows (90 %)."""
    out = []
    for i, name in enumerate(race_names(st)):
        tests = [t for t in st["tests"] if t["load"] == name and core in (None, t["core"])]
        if not tests:
            continue
        bad = [t for t in tests if t["how"] != "pass"]
        minutes = max(sum(ran_minutes(st, t) for t in tests), 1 / 60)
        low, high = poisson_range(len(bad))
        secs = [t["seconds"] for t in bad if t["seconds"] is not None]
        out.append({"load": name, "fails": len(bad), "tests": len(tests), "minutes": round(minutes, 2),
                    "rate": round(len(bad) / minutes, 3), "low": round(low / minutes, 3), "high": round(high / minutes, 3),
                    "median_s": statistics.median(secs) if secs else None,
                    "crashes": sum(t["how"] == "crash" for t in bad),
                    "cores_failed": sorted({t["core"] for t in bad}), "order": i})
    out.sort(key=lambda r: (-r["rate"], r["minutes"] if not r["fails"] else 0, r.pop("order")))
    return out


def candidates(st, k):
    """The rows of the loads that can stand for core k, the hardest first: of those that failed it PROOF times (else once) the
    hardest, and any that chance alone may put behind it (their ranges overlap). `alone` only where no other load failed the
    core. A load on all cores stands for none: a search tests one core with its loads."""
    bad = [r for r in rows(st, k) if r["fails"] and r["load"] not in {x.name for x in ld.ARRIVAL_LOADS if x.all_cores}]
    bad = [r for r in bad if r["load"] != ld.ALONE.name] or bad
    proven = [r for r in bad if r["fails"] >= PROOF] or bad
    return [r for r in proven if r["high"] >= proven[0]["low"] and r["rate"] >= STAND_IN * proven[0]["rate"]]


def choose(st):
    """The loads to search with: the smallest set that holds a candidate of every core that failed, and of several such sets
    the one with the most loads the search uses already, then the one that fails the cores fastest. When the loads of the
    search are enough, they are the choice. {"loads": [...], "cores": {core: its load of the set}}"""
    need = {k: {r["load"]: r["rate"] for r in candidates(st, k)} for k in st["selected"]}
    need = {k: rate for k, rate in need.items() if rate}
    if not need:
        return {"loads": [], "cores": {}}
    used = st["params"]["search_loads"]
    pool = [n for n in (race_names(st) if missed_by(st, used) else used) if any(n in rate for rate in need.values())]

    def speed(names):
        return sum(math.log(max(1e-4, *(rate.get(n, 0) for n in names))) for rate in need.values())    # a rate is rounded
    for size in range(1, len(pool) + 1):
        sets = [c for c in itertools.combinations(pool, size) if all(set(c) & set(rate) for rate in need.values())]
        if sets:
            best = max(sets, key=lambda c: (len(set(c) & set(used)), speed(c)))
            return {"loads": list(best), "cores": {k: max((n for n in best if n in rate), key=rate.get)
                                                   for k, rate in need.items()}}
    raise AssertionError("the whole pool holds a candidate of every core")


def missed_by(st, names):
    """The cores that failed here, and that none of these loads can stand for."""
    return [k for k in st["selected"] if candidates(st, k) and not {r["load"] for r in candidates(st, k)} & set(names)]


def judged_by(st, found):
    """The ranking as it stands to the CO search `found` when that one is newer: its loads count then, not those of the search
    that the limits came from. Else the ranking as it is."""
    if not found or st.get("band") or found["created"] <= st["created"]:
        return st
    return {**st, "params": {**st["params"], "search_loads": co.loads_of(found), "search_done": found["phase"] == "done",
                             "newer_search": found["created"]}}


def advice(st):
    """What to do with the result, as lines, with the command that searches with these loads when those of the search are not
    enough."""
    chosen, used = choose(st), st["params"]["search_loads"]
    if not any(failures(st, k) for k in st["selected"]):
        return ["No load failed any core: there is nothing to choose from yet."]
    out = [f"LOADS FOR EVERY CORE THAT FAILED: {', '.join(chosen['loads'])}" if chosen["loads"] else
           "ONLY LOADS ON ALL CORES FAILED A CORE: a search that tests one core at a time does not find this"]
    for k in st["selected"]:
        name = chosen["cores"].get(k)
        if not any(t["core"] == k for t in st["tests"]):
            out.append(f"  core {k}: not tested")
            continue
        if name is None:
            wide = list(dict.fromkeys(t["load"] for t in failures(st, k)))
            out.append(f"  core {k}: NOT COVERED, " + (f"only {', '.join(wide)} failed it, on all cores" if wide else
                                                       f"no load failed it down to {test_value(st, k):+d}"))
            continue
        n, of = len(failures(st, k, name)), sum(t["core"] == k and t["load"] == name for t in st["tests"])
        out.append(f"  core {k}: {name}, {n} of {of} tests failed" + ("" if n >= PROOF else " (once: not certain)"))
    if not chosen["loads"]:
        return out
    missed, unraced = missed_by(st, used), [n for n in used if n not in race_names(st)]
    once = [k for k in chosen["cores"] if not covered(st, k)]
    of = "Curve Shaper stage" if st.get("band") else "CO search"
    if st["params"].get("newer_search"):
        out.append(f"The CO search started {st['params']['newer_search']} is newer than this ranking; what follows is about that "
                   f"one.")
    if not missed:
        return out + [f"The loads of the {of} ({', '.join(used)}) failed every one of these cores: they are enough"
                      + (f", as far as one failure can show it for core(s) {', '.join(map(str, once))}." if once else ".")]
    if unraced:
        out.append(f"{', '.join(unraced)}, which the {of} uses, did not run in this race: the command below keeps it.")
    if st.get("band"):          # the other bands may need what the stage has already
        names, how = used + [n for n in chosen["loads"] if n not in used], "curve start --fresh"
    elif st["params"].get("search_done"):
        names, how = unraced + chosen["loads"], f"co start --cores {','.join(map(str, missed))}"
    else:
        names, how = unraced + chosen["loads"], "co start --fresh"
    return out + [f"The loads of the {of} ({', '.join(used)}) are not enough for core(s) {', '.join(map(str, missed))}: the "
                  f"limit found there may be too deep. To search with the loads above:",
                  f"  sudo gratwanderung-tune {how} --loads {','.join(names)}"]


def result_doc(st):
    """The result file (load-rank.json, RESULT_SCHEMA; documented in docs/SEARCHES.md)."""
    p, chosen = st["params"], choose(st)
    return {"schema": RESULT_SCHEMA, "kind": "gratwanderung-load-rank", "created": st["created"], "band": st.get("band"),
            "located": [s["tested"] for s in st["locate"]] if st.get("band") else None,
            "finished": st.get("finished"), "platform": st["platform"], "cpu": st.get("cpu_name"),
            "limits_from": p["source"], "limits": st["limits"], "others": st["others"], "cores": st["selected"],
            "minutes": p["minutes"], "rounds": st["round"], "past": st["past"],
            "loads": [{"name": n, "what": ld.BY_NAME[n].what, "engine_args": ld.BY_NAME[n].args()} for n in race_names(st)],
            "chosen": {"loads": chosen["loads"],
                       "cores": [{"core": k, "load": n, "covered": covered(st, k)} for k, n in chosen["cores"].items()],
                       "not_covered": [k for k in st["selected"] if k not in chosen["cores"]]},
            "search_loads": p["search_loads"], "ranking": rows(st),
            "by_core": [{"core": k, "cpus": st["cpus"][k], "limit": st["limits"][k], "ranking": rows(st, k)}
                        for k in st["selected"]],
            "tests": st["tests"]}


def where_lines(st, n=WHERE_SHOWN):
    """The most recent failures that know their PHASE line, the newest last: for `status`."""
    tests = [t for t in st["tests"] if t["how"] != "pass" and t.get("where")][-n:]
    return [f"  core {t['core']} {t['load']} at {t['value']:+d}, {t['how']} after {secs_text(t['seconds'])}"
            f"{', hot CPU' if t.get('hot') else ''}: {t['where']}" for t in tests]


def result_path(paths, st=None):
    band = band_of(st or {})
    name = RESULT_NAME if band is None else RESULT_NAME.replace(".json", f"-{band.name.lower()}.json")
    return os.path.join(paths.var, name)


def table_lines(st):
    table = rows(st)
    out = [f"  {'load':<18} {'fail/min':>8}  {'(90 % range)':<13} {'failures':>8} {'minutes':>8} {'median':>7}"]
    for r in table:
        med = "-" if r["median_s"] is None else f"{r['median_s']:.0f} s"
        span, count = f"({r['low']:.2f}-{r['high']:.2f})", f"{r['fails']}/{r['tests']}"
        out.append(f"  {r['load']:<18} {r['rate']:>8.2f}  {span:<13} {count:>8} {r['minutes']:>8.1f} {med:>7}")
    out += ["", "  failed tests / tests on each core", f"  {'load':<18} " + "".join(f"{k:>6}" for k in st["selected"])]
    for r in table:
        cells = []
        for k in st["selected"]:
            n = sum(t["core"] == k and t["load"] == r["load"] for t in st["tests"])
            cells.append(f"{len(failures(st, k, r['load']))}/{n}" if n else "-")
        out.append(f"  {r['load']:<18} " + "".join(f"{x:>6}" for x in cells))
    return out


# ------------------------------------------------------------------ the service


class RankSeries(RuntimeSeries):
    KIND = KIND
    TITLE = "load ranking"
    RUNNING = ("active",)
    RESUME = COMMAND

    def __init__(self, ctx, smu, engine, windows, sysfs=None):
        super().__init__(ctx, smu, engine, sysfs)
        self.windows = windows
        self.windows.log = self.log
        self.checked = False
        self.found = None           # a CO found at the service start that is not ours: the halt leaves it as it is

    def restore(self, st):
        """Every core at 0, read back; then the kernel's frequency limits, if a test in a band left its window."""
        try:
            self.smu.apply_values(st["slots"], [0] * len(st["slots"]), quiet=True)
        finally:
            self.windows.restore()

    def before(self, st):
        self.windows.restore()       # left over from a service that was killed
        return False

    def release(self, st):
        if self.found:
            self.log(f"CO left as found ({fmt(self.found)}): it is not a value of this experiment")
            return
        try:
            self.restore(st)
        except Exception as e:
            self.log(f"could not set CO back to 0 ({e}); reboot to get the BIOS values back")
            return
        self.log("CO back to 0 on every core (the BIOS values), read back")

    def start_note(self, st):
        return f"; load ranking; CO now {fmt(self.smu.co_get_all(st['slots']))}"

    def charge_crash(self, st, t, hint, boot=()):
        # Every other core was above its limit (in a band: idle at its CO result), so a crash is the load's on the core under
        # test; the boot log's machine checks only go into the hint. A crash of a locating test, also during the write, is a
        # failure of its value.
        k, v, locating = t["core"], t["value"], t["kind"] == "locate"
        if not t.get("written") and not locating:
            # no load had run, so none is charged; the core goes out: it may not even idle at this value
            st["out"].append([k, f"the machine crashed when it was set to {v:+d}, before a load ran"])
            self.log(f"CRASH while core {k} was set to {v:+d}{hint}: no load is charged; core {k} is out")
            return
        j, more = self.logged_core(st, t)
        if j is not None and j != k:
            self.not_charged(st, f"CRASH during core {k} {t['load']} at {v:+d}, but the error before it names core "
                                 f"{j}{hint}{more}: not counted",
                             when=f"after an error on a core that was not under test, the last time on core {j}: "
                                  f"{own_value(st, j)} may not hold")
            return
        if locating:
            self.located(st, k, v, False, "machine crashed (reboot)" + hint)
            return
        secs = crash_seconds(self.ctx.paths.logdir, t["tag"], t["t"])
        run = runlog.crashed_run(self.ctx.paths.logdir, t["t"], t["tag"])
        where = run["phase"] if run else None
        record(st, k, t["load"], v, "crash", secs, "machine crashed (reboot)" + hint, where=where)
        self.log(f"CRASH during core {k} {t['load']} at {v:+d} (after {secs_text(secs)}): counted as its failure{hint}"
                 + (f"; it ran: {where}" if where else ""))

    def step(self, st):
        if st.get("version") != RESULT_SCHEMA:
            st["note"] = "another version of this tool began it, with other rules; start over with --fresh"
            raise Halt()
        unknown = [n for n in race_names(st) if n not in ld.BY_NAME]
        if unknown:
            st["note"] = f"this version has no load {', '.join(unknown)}; start over with --fresh"
            raise Halt()
        if not self.checked:
            self.checked = True
            self.check_found(st)
        if st["order"] is None:
            due = to_locate(st)
            if due is not None:
                self.locate(st, *due)
                return
            st["order"] = round_order(st)
            if not st["order"]:
                self.finish(st, "no core is left to test")
                return
            self.save(st)
            where = ", ".join(f"{k} at {test_value(st, k):+d}" for k in testable(st))
            self.log(f"ROUND {st['round'] + 1}{' on a hot CPU' if hot_round(st) else ''}: {len(st['order'])} tests, core(s) "
                     f"{where}, the other cores at {fmt(st['others'])}, at most {st['params']['minutes']:g} min each")
        pair = next_pair(st)
        if pair is None:
            text, over = end_round(st)
            self.log(text)
            if over:
                self.finish(st, "")
            else:
                self.save(st)
            return
        self.run_test(st, *pair)

    def check_found(self, st):
        """Every way out of a service sets 0, and a reboot brings back the BIOS values the start checked (0). What a killed
        test of this boot left is set back to 0. Anything else is another program's or a BIOS change: the experiment halts and
        writes nothing, so every resume checks again."""
        now = self.smu.co_get_all(st["slots"])
        if not any(now):
            return
        t = st.get("testing")
        if t and t.get("boot") == self.ctx.system.boot_id():
            self.log(f"CO {fmt(now)} left by a test of this boot that did not end: back to 0, the test is repeated")
            st["testing"] = None
            self.save(st)
            self.restore(st)
            return
        self.found = now
        st["note"] = (f"the CO in effect at the service start was {fmt(now)}, not 0 on every core: set CO 0 in the BIOS "
                      f"and close other tools that write it")
        raise Halt()

    def locate(self, st, k, v):
        if not floor_of(st) <= v < st["limits"][k]:
            st["note"] = f"core {k}: {v:+d} is not between the floor {floor_of(st)} and its last pass {st['limits'][k]:+d}"
            raise Halt()
        self.log(f"LOCATE core {k} in band {band_of(st).text()}: {v:+d}, {LOCATE_MINUTES:g} min of {LOCATE_LOAD}")
        r = self.run_load(st, k, v, ld.BY_NAME[LOCATE_LOAD], LOCATE_MINUTES, "locate")
        if r is not None:
            self.located(st, k, v, r.passed, r.why)
            self.save(st)
            self.restore(st)

    def located(self, st, k, v, passed, why):
        done = record_locate(st, k, v, passed)
        limit = st["limits"][k]
        self.log(f"{'PASS' if passed else 'FAIL'} core {k} at {v:+d}" + ("" if passed else f": {why}")
                 + ("" if not done else f"; its limit in band {band_of(st).name} is {limit:+d}" if limit > floor_of(st) else
                    f"; it has no limit down to {limit}: it races there"))

    def run_test(self, st, k, name):
        v = test_value(st, k)
        bad = value_problem(st, k, v)
        if bad:
            st["note"] = bad
            raise Halt()
        if hot_round(st):
            self.heat(st, heat_values(st["limits"]), before=f"core {k} at {v:+d} ({name})", core=k)
        n = sum(t["round"] == st["round"] for t in st["tests"]) + 1
        self.log(f"TEST {n} of {len(st['order'])}: core {k} at {v:+d}, {name}")
        r = self.run_load(st, k, v, ld.BY_NAME[name], st["params"]["minutes"], "load")
        if r is None:
            return
        tctl = ((r.status or {}).get("sensors_max") or {}).get("tctl")
        secs = where = None
        if not r.passed:
            secs = fail_seconds(r)
            run = runlog.read_run_log(r.log) if r.log else None
            where = run["phase"] if run else None
        record(st, k, name, v, "pass" if r.passed else "fail", secs, r.why,
               tctl if isinstance(tctl, (int, float)) else None, where)
        self.save(st)
        self.log(f"PASS core {k} {name}" if r.passed else f"FAIL core {k} {name} after {secs_text(secs)}: {r.why}"
                 + (f"; it ran: {where}" if where else ""))
        self.restore(st)

    def run_load(self, st, k, v, load, minutes, kind):
        """One load with core k at v and the others at st["others"], in a band inside its window. kind: `load` (the race) or
        `locate`. Returns the engine's result, or None when it does not count (the test is repeated)."""
        values = list(st["others"])
        values[k] = v
        band = band_of(st)
        tag = "-".join(["rank", *([band.name.lower()] if band else []), f"core{k}",
                        load.name if kind == "load" else kind, f"co{v}"])
        # saved (with fsync) before the write, and again once the value is in effect: a crash before that is no load's failure
        st["testing"] = {"kind": kind, "core": k, "load": load.name, "value": v, "tag": tag, "written": False,
                         "boot": self.ctx.system.boot_id(), "t": self.ctx.system.time()}
        self.save(st)
        self.smu.apply_values(st["slots"], values, quiet=True)
        st["testing"]["written"] = True
        self.save(st)
        watch = SuspendWatch(self.ctx.system)
        window = (st["cpus"][k], band.lo_khz, band.hi_khz) if band else None
        try:
            if window:
                self.windows.set(*window)
            r = load.run(self.engine, minutes * 60, tag, st["cpus"][k])
            bad = (watch.problem() or self.co_changed(st, values)
                   or (window and self.windows.held(*window))
                   or (band and self.out_of_band(band, r))
                   or self.another_core(st, k, values, r))
        finally:
            if window:
                self.windows.restore()
        return r if self.counted(st, r, f"core {k} {load.name} at {v:+d}", bad) else None

    def out_of_band(self, band, r):
        """Why a result does not count in this band, or None: the core ran above the window (freqwin.above_window)."""
        clocks = runlog.clock_samples(r.log)
        over = freqwin.above_window(clocks, band)
        if not over:
            return None
        return (f"the clock was above the window {band.text()} in {len(over)} of {len(clocks)} s (up to {max(over):.2f} "
                f"GHz)")

    def another_core(self, st, k, values, r):
        """Why a failure is not the load's on core k, or None: it names another core, which was above its limit. The test
        is repeated; when that happens runtime.MAX_NOT_TESTED times in a row the limits do not hold, and it halts."""
        if r.passed:
            return None
        if r.mce_cpus:
            j = named_core(st, r.mce_cpus)
        else:
            j = core_of_cpu(st, r.cpu) if r.from_status else None
        if j is None or j == k:
            return None
        return (f"the failure names core {j}, which was at {values[j]:+d} while core {k} was under test: "
                f"{own_value(st, j)} may not hold "
                f"({r.why})")

    def finish(self, st, why):
        """The result file first (an error there leaves the experiment to finish at the next start), then the state."""
        st["finished"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.ctx.system.time()))
        path = result_path(self.ctx.paths, st)
        write_json_atomic(path, result_doc(st))
        st["phase"] = "done"
        self.save(st)
        for line in table_lines(st) + advice(st):
            if line:
                self.log(line)
        self.log(f"DONE{': ' + why if why else ''}. The result is in {path}. The CO goes back to 0 on every core now.")


def secs_text(s):
    return "an unknown time" if s is None else f"{s:.0f} s"


# ------------------------------------------------------------------ commands


def limits_from_search(ctx, machine, sysfs):
    """(limits, the search's state) of a CO search on this machine: a finished one, or a paused one in which
    every core's boundary is located (one step between what passed and what failed)."""
    st = ctx.store.load(co.KIND)
    located = bool(st) and all(co.fail_of(c) is not None and co.value(c) - co.fail_of(c) == 1 for c in st["cores"])
    if not st or not (st.get("phase") == "done" or located):
        raise TuneError("the experiment starts past each core's CO limit: it needs a CO search that has located every "
                        "core's boundary (sudo gratwanderung-tune co start), or the limits with "
                        "--offset=V0,V1,... (each core's most negative value known to pass). Nothing was changed.")
    why = machine_changed(st, machine.platform.name, ccd_groups(sysfs))
    if why:
        raise TuneError(f"the CO search ran on another machine ({why}); its limits do not hold here. Give them with "
                        f"--offset, or run a CO search here. Nothing was changed.")
    return co.final_values(st, 0), st


def known_in_band(stage, b):
    """What the Curve Shaper stage knows of every core in band b, as CO values: (the lowest that passed there, the highest that
    failed or None). Without a test in the band the CO result counts as passed: it was found at the highest clocks. What the stage
    tested below the CPU's CO limit, with the table, no CO alone reaches: it counts as passed at the limit, never as failed."""
    cores = (stage["bandstate"][b] or {}).get("cores") or [{}] * len(stage["base"])
    floor = stage["co_min"]
    out = []
    for base, c in zip(stage["base"], cores, strict=True):
        fail = max((v for h in c.get("history", ()) if not h["ok"] and (v := base + h["value"]) >= floor), default=None)
        top = min((base + c[x] for x in ("short", "long") if c.get(x) is not None), default=base)
        if fail is not None:
            top = max(top, fail + 1)
        out.append((min(0, max(floor, top)), fail))
    return out


def band_from_stage(ctx, machine, sysfs, name):
    """(stage, band) for --band: the state of the Curve Shaper stage on this machine and its band of this name."""
    stage = ctx.store.load(shaper_policy.KIND)
    if not stage:
        raise TuneError("--band needs the Curve Shaper stage (sudo gratwanderung-tune curve start): the bands and the CO "
                        "result are the stage's. It may be stopped or finished. Nothing was changed.")
    why = machine_changed(stage, machine.platform.name, ccd_groups(sysfs))
    if why:
        raise TuneError(f"the Curve Shaper stage ran on another machine ({why}); its values do not hold here. Nothing was "
                        f"changed.")
    if stage.get("ccd"):
        raise TuneError("--band races every core inside one frequency window, and the Curve Shaper stage of this CPU has "
                        "a window for each CCD: that is not built for the race yet. Race without --band. Nothing was changed.")
    return stage, next(b for b in shaper_policy.bands_of(stage) if b.name.lower() == name)


def resume(ctx, open_smu, st, a, launch, machine, sysfs, windows):
    n = len(st["cpus"])
    p = st["params"]
    options.refuse_changes("load ranking", f"{COMMAND} --fresh", {
        "--minutes": a.minutes not in (None, p["minutes"]),
        "--rounds": a.rounds not in (None, p["rounds"]),
        "--past": a.past not in (None, p["past"]),
        "--band": a.band is not None and (band_of(st) is None or band_of(st).name.lower() != a.band),
        "--loads": a.loads is not None and ld.parse(a.loads, all_cores=True) != p["loads"],
        "--cores": a.cores is not None and options.parse_cores(a.cores, n) != st["selected"],
        "--offset": a.offset is not None and (p["source"] != "--offset" or parse_offset(a.offset, n) != st["limits"])})
    why = st.get("band") and band_problem(windows)
    if why:
        raise TuneError(why)
    _, _, accept = check_resume(ctx, open_smu, st, a, machine, sysfs, "load ranking", COMMAND, ctx.log(KIND))
    resume_runtime(ctx, KIND, st, launch, what="load ranking", edit=accept, changed=bool(accept))


@dataclass
class Basis:
    """Where a race takes its limits from. state: the search or stage they are from (None with --offset). In a band others has
    the other cores' CO, and failed what failed there."""
    limits: list
    source: str
    search_loads: list
    search_done: bool = False
    state: dict | None = None
    band: object = None
    others: list | None = None
    failed: list | None = None


def race_basis(ctx, a, machine, sysfs, n):
    """The Basis of a new race: the Curve Shaper stage with --band, else --offset, else the CO search."""
    if a.band is not None:
        if a.offset is not None:
            raise TuneError("--offset gives the limits at the free-running clock; with --band each core's limit in the band "
                            "is located, from what the Curve Shaper stage knows. Nothing was changed.")
        stage, band = band_from_stage(ctx, machine, sysfs, a.band)
        limits, failed = map(list, zip(*known_in_band(stage, band.index), strict=True))
        return Basis(limits, f"the Curve Shaper stage started {stage['created']}", stage["params"]["loads"], state=stage,
                     band=band, others=list(stage["base"]), failed=failed)
    if a.offset is not None:
        tests = plan.built_in(plan.FAMILIES[machine.platform.family])
        return Basis(parse_offset(a.offset, n), "--offset", plan.test(tests, "short")["loads"])
    limits, found = limits_from_search(ctx, machine, sysfs)
    done = found["phase"] == "done"
    return Basis(limits, f"the {co.TITLE} started {found['created']}" + ("" if done else ", not finished"), co.loads_of(found),
                 done, found)


def start(ctx, open_smu, engine, windows, a, launch, watchdog_available, probe_kw=None):
    """`rank start`: resume the unfinished experiment, or check everything and begin a new one. Returns the new
    state (None after a resume)."""
    store, log = ctx.store, ctx.log(KIND)
    created = time.strftime("%Y-%m-%d %H:%M:%S")       # before the first line: the log of this ranking begins here
    sysfs = (probe_kw or {}).get("sysfs")
    machine = hardware.machine(ctx.system, sysfs)
    check_numbers(a)
    try:
        st = store.load(KIND)
    except TuneError:
        if not a.fresh:
            raise
        st = None
    running = series_running(KIND, st)
    if a.fresh and running and store.active() == KIND and not store.stopping():
        raise TuneError("a load ranking is running; stop it first (sudo gratwanderung-tune stop: CO back to 0), then "
                        "start again with --fresh")
    if running and not a.fresh:
        if st.get("version") != RESULT_SCHEMA:
            raise TuneError("the unfinished load ranking was begun by another version of this tool, with other rules; start "
                            "over with --fresh. Nothing was changed.")
        resume(ctx, open_smu, st, a, launch, machine, sysfs, windows)
        return None
    hardware.refuse_notebook(machine)
    names = ld.parse(a.loads, ld.RACE, all_cores=a.band is None)
    why = a.band and band_problem(windows)
    if why:
        raise TuneError(why)
    n = len(linux_cores(sysfs))
    selected = list(range(n)) if a.cores is None else options.parse_cores(a.cores, n)
    basis = race_basis(ctx, a, machine, sysfs, n)
    band, base, limits = basis.band, basis.state, basis.limits
    positive = [k for k in selected if base and not band and limits[k] > 0]
    if positive:            # unstable at stock: there is no "past the limit" to test there
        selected = [k for k in selected if k not in positive]
        log(f"cores {positive} are left out: their search ended at a positive CO (unstable at stock)")
        if not selected:
            raise TuneError("every chosen core ended its search at a positive CO (unstable at stock): nothing to rank. Nothing "
                            "was changed.")
    smu = open_smu(log)
    if base is not None:
        check_conditions(ctx, base, smu, sysfs, a, "Curve Shaper stage" if band else "CO search", log)
    hardware.note_unconfirmed(machine, log)
    claim_series(store, KIND)       # checks that no other series runs, before anything is written
    cores, slots = probe(smu, log, lambda cpu: engine.load_cpu(cpu, co.CALIBRATION_LOAD_S), write_test=True,
                         **(probe_kw or {}))
    if base is not None and (cores, slots) != (base["cpus"], base["slots"]):
        of = "Curve Shaper stage" if band else "CO search"
        raise TuneError(f"the core map now ({cores}, slots {slots}) is not the one of the {of} ({base['cpus']}, slots "
                        f"{base['slots']}): its limits may belong to other cores. Run a new CO search. CO is at 0.")
    warn_no_watchdog(log, watchdog_available, "experiment")
    params = {"minutes": DEFAULTS["minutes"] if a.minutes is None else a.minutes,
              "rounds": DEFAULTS["rounds"] if a.rounds is None else a.rounds,
              "past": DEFAULTS["past"] if a.past is None else a.past,
              "loads": names, "search_loads": basis.search_loads, "search_done": basis.search_done,
              "floor": max(FLOOR, smu.co_min), "source": basis.source}
    st = new_state(params, cores, slots, smu.platform.name, created, limits, selected,
                   os.urandom(4).hex(), getattr(smu.cpu, "name", None), basis.others, band, basis.failed)
    timer_new(st)
    store.set_stop(False)
    path = store.archive(KIND)
    if path:
        log(f"the earlier load ranking is kept as {path}")
    store.save(KIND, st, new=True)
    where = "" if band is None else f" in band {band.text()}"
    known = "limits" if band is None else "values that passed there"
    log(f"new load ranking{where}: {known} from {basis.source}: {fmt(limits)}; cores {selected} one at a time, "
        f"{params['past']} past the limit, the other cores at {fmt(st['others'])}; {len(names)} loads x "
        f"{params['minutes']:g} min per core and round. {estimate(st)}")
    launch()
    return st


def estimate(st):
    """How long the experiment takes when every core fails in its first round, and what a core adds that does not."""
    p = st["params"]
    n, total = len(p["loads"]), 0
    for r in range(p["rounds"]):
        total += max(min(n, KEEP), math.ceil(n / 2 ** r)) * len(testable(st)) * p["minutes"]
    first = ""
    if st.get("band"):
        probes = sum(math.ceil(math.log2(len(search.remaining(st["locate"][k])))) for k in st["selected"])
        first = (f"First each core's own limit in the band is located, with about {probes} tests of {LOCATE_MINUTES:g} min. "
                 if probes else "")
    return (f"{first}Expected: at most about {total / 60:.1f} h of tests when every core fails in its first round, less for "
            f"every early failure; a core that no load fails adds up to {n * p['minutes']:g} min for each step further past "
            f"its limit; and about 2 minutes for each crash. `status` shows the ranking so far at any time.")


def located_text(st, k):
    """What is known of core k's limit in the band, with the tests that located it."""
    s = st["locate"][k]
    left, v = len(search.remaining(s)), s["pass"]
    text = (f"passed {v:+d}, not located yet" if left > 1 else
            f"{v:+d}" if v > floor_of(st) else f"none down to {v}: it races there")
    return text + "".join(f"  {x:+d}{'ok' if ok else 'X'}" for x, _, ok in s["tested"])


def status_lines(st, boot_id, result=None, now=None):
    if st.get("version") != RESULT_SCHEMA:
        return [f"load ranking: {st['phase']}   started {st['created']}, by another version of this tool. Its result, if it "
                f"finished: {result}"]
    p, band = st["params"], band_of(st)
    left = testable(st) if st["phase"] == "active" else []

    def core(k):
        state = "" if k in left or st["phase"] != "active" else ", done" if covered(st, k) else ", done, not covered"
        return f"{k} at {test_value(st, k):+d}{state}"
    title = "load ranking" + (f" in band {band.text()}" if band else "")
    out = [f"{title}: {st['phase']}   started {st['created']}{timer_text(st, now, 19)}   crashes: {st['crashes']}"
           + (f"   note: {st['note']}" if st.get("note") else ""),
           f"settings: {len(p['loads'])} loads, at most {p['minutes']:g} min per load and core in a round, {p['rounds']} rounds "
           f"of a core from its first failure on; limits from {p['source']}",
           f"limits {fmt(st['limits'])}; cores under test, one at a time: {'; '.join(core(k) for k in st['selected'])}; "
           f"the others at {fmt(st['others'])}"]
    if band:
        out.append(f"each core's own limit in the band, located with {LOCATE_LOAD}:")
        out += [f"  core {k}: {located_text(st, k)}" for k in st["selected"]]
    out += [f"core {k} is out: {why}" for k, why in st["out"]]
    if st["phase"] == "active" and st["order"]:
        ran = sum(t["round"] == st["round"] for t in st["tests"])
        out.append(f"round {st['round'] + 1}: {ran} of {len(st['order'])} tests done")
    t = st.get("testing")
    if heating(t, boot_id):
        out.append(heating(t, boot_id))
    elif t:
        out.append(f"now: core {t['core']} {t['load']} at {t['value']:+d} "
                   + (f"since {time.strftime('%H:%M', time.localtime(t['t']))}" if t.get("boot") == boot_id else
                      "(crashed; counted at the next service start)"))
    if st["tests"]:
        out += ["", "failures per minute, the hardest load first (ranges that overlap much: not told apart yet)",
                *table_lines(st), "", *([] if st["phase"] == "done" else ["so far:"]), *advice(st)]
    where = where_lines(st)
    if where:
        out += ["", "where the failures came: the last PHASE line of the engine's log before the error, the newest last",
                *where]
    if st["phase"] == "done" and result:
        out.append(f"\nresult file: {result}")
    if st["phase"] in ("done", "aborted"):
        out.append("The CO in effect is back at the BIOS values: the experiment set every core to 0 when it ended.")
    return out + heat_lines(st) + memory_lines(st)
