# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The Curve Shaper stage of `curve`: one value per frequency band, on top of the CO search's result (co.py). This is the
policy: pure functions on the state, which the tests drive directly. The service is in shaper.py, the commands are in curve.py,
the method is described in docs/SEARCHES.md, its measurements in docs/METHOD.md.

Phases: search -> table (written at runtime, only where that works: st["live"]) -> enter (the user enters the table in the
BIOS) -> verify -> done, or aborted.

The search. The whole CPU is inside one band's frequency window (freqwin.py), and one core is tested. Where the CCDs of a
CPU have different points (points.per_ccd), each CCD has windows of its own that end at its own points (st["ccd"],
window_groups): the table, the order and every rule below stay one for all cores, only the clock a core is held at differs.
In a direct search
(st["live"], livetest.py) the table has the offset under test (test_table) and the core has its result of the CO search,
base[k]. An emulated one shifts the CO from base[k] by the offset: the same as far as one shaper step equals one CO step.

  * A band has one offset G for all cores, so a failure of any core at an offset means that the band needs more. The bands
    follow in the order of SEARCHED, each with one search over the offset (search.py).
  * The other cores are LIFT above the offset under test. All cores share one supply voltage, and one that asks for more of it
    hides a failure of another (co.py); at base the others would ask for far more in a low band. LIFT hides little (25 steps
    of the others hid about 3).
  * Max stays at 0: the CO search ran its storms at unrestricted clocks, so base is that band's limit already.
  * A shaper point acts beyond its own window: its effect fades towards the points next to it (taken as linear here). Where
    High's point lies is not known for most CPUs, so High's whole value counts at every clock up to the CPU's maximum. A
    negative High is therefore also held to what every core passed alone at its free-running clocks (high_floor) and to the
    window Boost, a Med below High to the window Slope (freqwin.boost_band, slope_band).
  * Above Med's point a core that stays busy chooses its clock itself: between the one of all cores and its highest, hot or
    cool. A window's cap takes that choice away, and a core alone runs at the cap. So a test at a value below 0 in High,
    Boost or Slope ends with the join step at clocks that are free from Med's point up (joins, loads.JOIN): the core busy,
    the others on and off together. That step froze a 9600X at Med -17 to -24 with High 0, at 5.25 to 5.32 GHz, above
    Slope's top, where Med still takes a third of its value; every other load had passed (docs/METHOD.md). A direct search
    only: an emulated one cannot leave the clocks free.
  * One gap stays: a core alone, cool, between Slope's top and High's point with a Med below High (Med -17 and High 0, with
    the points of a 9600X: 5 steps at 5.3 GHz, 2 at 5.45). Only the tests of the whole table cover that.
  * To confirm G every core takes the long test there: a short one proves too little, also when it passes some steps lower
    (docs/METHOD.md). Then all cores run together at G; a failure raises G by 1, and only this part repeats, from then on for
    ALLCORE_AGAIN_MINUTES.

The tests of the table, in `table` and again in `verify`: rounds of the parts VERIFY_STAGES. Every core alone comes first, since
it fails fastest: from idle to its highest clock it passes every band, which no test of the search shows. Every band alone is
there because an hour of free-running load hardly visits the low ones. A failure leads to `locate` (raise_for_core) or `diagnose`
(record_diagnosis), which look for the band to raise."""

import time

from . import co, conditions, search
from . import loads as ld
from .freqwin import BOOST, SLOPE, Band, boost_band, slope_band
from .runtime import HEAT_S, all_cpus, timer_new
from .smu import fmt
from .state import TuneError

KIND = "shaper"
ORDER = (4, 3, 2, 1, 0)          # Max, High, Med, Low, Min: for the status and the verification
FIXED = 4                        # Max: 0, not searched
HIGH = 3
MED = 2
SEARCHED = (HIGH, BOOST, MED, SLOPE, 1, 0)      # what is searched, in this order
SHOWN = (FIXED, BOOST, HIGH, SLOPE, MED, 1, 0)  # for the status
BETWEEN = {BOOST: "boost", SLOPE: "slope"}      # the windows that are no shaper point: their name in the state,
SETTLES = {BOOST: HIGH, SLOPE: MED}             # and the band whose value each one settles
TESTS = 8                        # the version of the tests below: what passed under other ones proves less (curve.resume)
JOINS = (HIGH, BOOST, SLOPE)     # the windows above Med's point: a value below 0 there takes the join step too (joins)
BUSY_SLACK = 0.03                # a busy core can run this far below the lowest reading of a run (suspects)
LIFT = 2                         # the other cores in a test of one core: this far above the offset under test
PRIOR_SIGMA = 5
BOTTOM_NEAR = 4                  # a band whose range ends at most this far below its start is searched from its bottom
ALLCORE_MAX_TRIES = 8
ALLCORE_AGAIN_MINUTES = 60.0     # all cores together in a band where that has failed once (allcore_minutes)
MAX_ROUNDS = 6                   # BIOS verification rounds
TABLE_ROUNDS = 20                # rounds with the table written at runtime: nobody has to enter anything between them
VERIFY_TESTS = 2                 # the version of the verification's tests: a table that passed older ones is not verified
VERIFY_STAGES = ("cores", "run", "bands")   # the parts of a round: every core alone, all cores together, every band alone
VERIFY_WHAT = {"cores": "every core alone on a hot CPU", "run": "all cores together",
               "bands": "every band alone inside its window"}
HOT_MINUTES = ld.HOT_MINUTES     # one storm of a core's hot test (loads.HOT), right after HEAT_S of load on all cores
LOCATE_CYCLES = 2                # such storms on a core inside one band's window, to find the band that failed it
# Minutes with the default loads (loads.STAGE_DEFAULT), else longer or shorter (test_parts). minutes: a short test, one for
# each load: past its limit a core fails in the first minute of the load it is weak to. core_minutes: a long one: one step
# below a value that passed 4 minutes of a load a core failed after 3. alone_minutes: a core in `curve verify`. points None:
# those for the CPU's maximum (freqwin.default_points); a stage has the ones it uses (curve.check_stage).
DEFAULTS = {"range": 30, "points": None, "loads": list(ld.STAGE_DEFAULT), "minutes": 4.0,
            "core_minutes": 52.0, "alone_minutes": 18.0, "band_minutes": 10.0, "verify_hours": 1.0}
HOT_CYCLES = 4                   # storms that begin a core's long test (loads.hot_parts), each right after a load on all cores
# The minutes of each load in the long test, LONG_SUM with the default loads; the default test on the core ends it.
LONG_MINUTES = {"switch": 12, "veryshort": 10, "storm": 15, "storm-full": 12}
LONG_OTHER, LONG_ALONE, LONG_SUM = 12, 3, 52


def test_parts(st, level, history=()):
    """A test of one core as [(load, minutes)], the load that failed it last first (history: its tests). level: a short or
    long test in a band, or "alone" in the verification: as a long one, in alone_minutes."""
    p = st["params"]
    names = ld.first_to_fail(p["loads"], history)
    if level == search.PROBE:
        return [(ld.BY_NAME[n], p["minutes"] / len(ld.STAGE_DEFAULT)) for n in names]
    scale = p["alone_minutes" if level == "alone" else "core_minutes"] / LONG_SUM
    return [*((ld.BY_NAME[n], scale * LONG_MINUTES.get(n, LONG_OTHER)) for n in names), (ld.ALONE, scale * LONG_ALONE)]


def test_minutes(st, level):
    """How long the loads of test_parts() take."""
    return sum(m for _, m in test_parts(st, level))


def joins(st, b, d):
    """True when a core's test in band b at offset d ends with the join step: above Med's point, at a value below 0. At 0
    the table takes nothing from Med's point up, and the CO search has run the step with the CO alone. In a direct search
    only: an emulated one has the offset in the CO, at every clock, so without a cap it would test High and Max at it."""
    return bool(st["live"]) and b in JOINS and d < 0


def join_minutes(st, level):
    """How long that step is: as one load of a short test, or as one of the other loads of a long one."""
    p = st["params"]
    return p["minutes"] / len(ld.STAGE_DEFAULT) if level == search.PROBE else p["core_minutes"] / LONG_SUM * LONG_OTHER


def join_band(st, b):
    """The window of the join step in a test of band b: from Med's point to the CPU's maximum. No cap: the busy core runs
    where it does in use, and where High's point lies does not matter. The bottom keeps the cores that switch on and off
    out of the bands below, which have the value under test too."""
    bands = st["bands"]
    return Band(b, band_of(st, b).name, band_of(st, b).point_mhz, bands[MED]["hi_khz"], bands[FIXED]["hi_khz"])


def band_hot(st, level):
    """The hot storms that begin a core's test in a band: a short one in a short test, those of the verification in a long
    one, since a failure costs minutes here and a round in the BIOS there."""
    if level == search.PROBE:
        return ld.hot_parts(1, st["params"]["minutes"] / len(ld.STAGE_DEFAULT))
    return ld.hot_parts(HOT_CYCLES)


def core_test_minutes(st, level, b=None, d=0):
    """How long a core's test in a band is, with its hot storms and the load on all cores before each; in band b at offset
    d: with the join step where it has one."""
    hot = band_hot(st, level)
    join = join_minutes(st, level) if joins(st, b, d) else 0
    return round(sum(m for _, m in hot) + len(hot) * HEAT_S / 60 + test_minutes(st, level) + join, 1)


def alone_minutes(st):
    """How long the verification tests one core alone, with the same."""
    return round(HOT_CYCLES * (HOT_MINUTES + HEAT_S / 60) + test_minutes(st, "alone"), 1)


def locate_minutes():
    """How long one band's window takes while the band that failed a core is looked for."""
    return round(LOCATE_CYCLES * (HOT_MINUTES + HEAT_S / 60), 1)


def verify_cores(st):
    """The cores to test alone in this round, without those that passed at a lower table (next_round). The one that failed in
    the round before goes first, so a table that is still too low fails within minutes."""
    v = st["verify"]
    first, held = v.get("first"), v["held_before"]
    return [k for k in ([first] if first is not None else []) + [k for k in range(len(st["result"]["co"])) if k != first]
            if k not in held]


def bands_of(st):
    return [Band.from_json(b) for b in st["bands"]]


def band_of(st, b):
    return Band.from_json(st[BETWEEN[b]] if b in BETWEEN else st["bands"][b])


def ccd_state(c):
    """One CCD of a stage whose CCDs have different points: its logical CPUs, its points and its five bands (curve.ccd_windows),
    and its own windows Boost and Slope, by the rules of the whole CPU's (freqwin.boost_band, slope_band)."""
    bands = [Band.from_json(b) for b in c["bands"]]
    boost, slope = boost_band(bands), slope_band(bands)
    return {"cpus": list(c["cpus"]), "points": list(c["points"]), "bands": [b.to_json() for b in bands],
            "boost": boost and boost.to_json(), "slope": slope and slope.to_json()}


def window_groups(st, band, cpus, join=False):
    """Where these CPUs are held for a test in this window: [(CPUs, Band)]. One group with the window itself where the stage
    has one set of windows, else a group for each CCD with that CCD's own window of the same band. join: the window is the
    join step's (join_band): from the CCD's Med point to its maximum. [] without a window."""
    if band is None:
        return []
    if not st.get("ccd"):
        return [(list(cpus), band)]
    out = []
    for c in st["ccd"]:
        own = [x for x in cpus if x in c["cpus"]]
        if join:
            b = Band(band.index, band.name, band.point_mhz, c["bands"][MED]["hi_khz"], c["bands"][FIXED]["hi_khz"])
        else:
            b = Band.from_json(c[BETWEEN[band.index]] if band.index in BETWEEN else c["bands"][band.index])
        if own:
            out.append((own, b))
    return out


def clock_band(st, groups, k=None):
    """The window that the clocks of a run are judged by (shaper.problem): of core k's CCD in a test of that core, whose
    clocks the engine reads. In a run on all cores it reads the fastest CPU: the window that ends highest."""
    highest = max((b for _, b in groups), key=lambda b: b.hi_khz)
    return highest if k is None else next((b for cpus, b in groups if st["cpus"][k][0] in cpus), highest)


def top_khz(st, b):
    """The top of band b's window, in a stage with windows for each CCD the highest of them."""
    return max([st["bands"][b]["hi_khz"], *(c["bands"][b]["hi_khz"] for c in st.get("ccd") or [])])


def band_text(st, b, k=None):
    """A band with its window, for the log and the status. With windows for each CCD: the window of core k's CCD, or of
    every CCD."""
    band = band_of(st, b)
    if not st.get("ccd"):
        return band.text()
    own = [(n, w) for n, (cpus, w) in enumerate(window_groups(st, band, [x for c in st["ccd"] for x in c["cpus"]]))
           if k is None or st["cpus"][k][0] in cpus]
    return f"{band.name} (" + ", ".join(f"{w.lo_khz / 1000:.0f}-{w.hi_khz / 1000:.0f} MHz on CCD {n}" for n, w in own) + ")"


def ccd_lines(st):
    """For the status: the points of each CCD, [] where the stage has one set of windows."""
    return [f"CCD {n} (cpus {c['cpus'][0]}-{c['cpus'][-1]}): its windows end at " + ", ".join(map(str, c["points"]))
            + f" MHz and at its maximum, {c['bands'][FIXED]['hi_khz'] / 1000:.0f} MHz" for n, c in enumerate(st.get("ccd") or [])]


def in_co_tests(st, b):
    """True when the CO search tests at the clocks of band b's window: from st["co_tests"] up (co.lowest_band, at most High),
    so in BOOST and SLOPE too. A core that fails there with nothing taken by the table has a CO that is too low. That goes up
    by 1; a value above 0 for all cores would only hide it."""
    return b >= st["co_tests"]


def co_up(values, named):
    """For a failure where the table takes nothing: CO +1, at most to 0, for the cores that the failures named, or for every
    core when they named none. Returns the text for the log, or None when no core can move up."""
    named = [k for k in named if values[k] < 0]
    moved = named or [k for k, v in enumerate(values) if v < 0]
    for k in moved:
        values[k] += 1
    if not moved:
        return None
    return (f"CO +1 for core(s) {', '.join(map(str, moved))}" if named else "no core was named: CO +1 for every core")


def high_floor(st):
    """The lowest High that keeps one loaded core, at its free-running clock, at an offset every core passed there alone:
    High's whole value can act there. 0 without a Boost window: nothing then tests all cores between High and Max."""
    return st["one_core"]["limit"] if st["boost"] else 0


def high_wanted(st):
    """High from its own window and from one core's clocks: what Boost then has to confirm, once High's search is done."""
    held = st["bandstate"][HIGH]["G"]
    return high_floor(st) if held is None else max(held, high_floor(st))


def test_table(st, b, d):
    """The Curve Shaper of a direct search's test of band b, BOOST or SLOPE at value d: the values found so far above the
    band this window settles, d in that one and every one below it, so that the whole window is at d. What d is beyond the
    shaper range goes to the CO (written_co)."""
    of, r = SETTLES.get(b, b), st["params"]["range"]
    return [min(max(d, -r), r) if i <= of else st["cs"][i] for i in range(5)]


def slope_offset(st, med):
    """The lowest offset the table can have at the top of SLOPE with this Med below High: the middle of the two, rounded
    down, as with High's point at the CPU's maximum. With a lower one more of High's value acts there."""
    return (med + st["cs"][HIGH]) // 2


def med_for(st, held):
    """The lowest value of Med that gives at least `held` at the top of SLOPE, by slope_offset()."""
    return 2 * held - st["cs"][HIGH]


def band_range(st, b=None):
    """(lo, hi) of a band's offset. hi: every core at CO 0, the BIOS baseline, which needs no test. Where the CO search tests, 1,
    which is never reached: what fails at 0 raises the CO (record_core). SLOPE: High's value, which held at higher clocks.
    lo: the shaper range. An emulated table ends where the first core reaches the CPU's CO limit: no CO can stand for less. A
    direct search goes on with the very CO and table of the BIOS, whether the CPU follows them there or not. HIGH: high_floor().
    BOOST, SLOPE: the offset the table has at their top, or in a direct search the value High or Med has from its own window."""
    base, r = st["base"], st["params"]["range"]
    lo, hi = -r if st["live"] else max(-r, *(st["co_min"] - v for v in base)), max(-v for v in base)
    if b is not None and in_co_tests(st, b):
        hi = min(hi, 1)
    if b == HIGH:
        lo = max(lo, high_floor(st))
    if b == BOOST:
        lo = max(lo, high_wanted(st))
    if b == SLOPE:
        med = st["bandstate"][MED]["G"]
        return max(lo, med if st["live"] else slope_offset(st, med)), st["cs"][HIGH]
    return lo, hi


def band_value(st, b):
    """The shaper value of a finished band: its G, within the shaper range; None while the window that settles it is not
    finished. High: at least what Boost held, never above 0 (in_co_tests). Med: high enough for Slope; without that window
    not below High, since nothing then tests the clocks between them."""
    r = st["params"]["range"]
    v = high_wanted(st) if b == HIGH else st["bandstate"][b]["G"]
    if b == HIGH and st["boost"] and v < 0:
        held = (st["bandstate"][BOOST] or {}).get("G")
        if held is None:
            return None
        v = max(v, held)
    if b == MED and v < st["cs"][HIGH]:
        held = (st["bandstate"][SLOPE] or {}).get("G") if st["slope"] else st["cs"][HIGH]
        if held is None:
            return None
        v = max(v, held if st["live"] else med_for(st, held))
    return min(max(v, -r), r)


def core_co(st, k, d):
    """Core k's CO at offset d: base + d, at most 0 (a core does not go above the BIOS baseline here)."""
    return min(0, st["base"][k] + d)


def written_co(st, b, d, more):
    """The CO of a test of band b at offset d. more: per core, the steps beside d. Emulated: all of it is in the CO. Direct:
    the CO gets only `more` and what d is above the shaper range, as in solve_tables(). No CO above 0."""
    if not st["live"]:
        return [core_co(st, k, d + m) for k, m in enumerate(more)]
    rest = d - test_table(st, b, d)[SETTLES.get(b, b)]
    return [min(0, v + rest + m) for v, m in zip(st["base"], more, strict=True)]


def offset_values(st, b, d):
    """The CO of band b's all-core test at offset d."""
    return written_co(st, b, d, [0] * len(st["base"]))


def test_values(st, b, k, d):
    """The CO of a test of core k at offset d in band b."""
    return written_co(st, b, d, [0 if j == k else LIFT for j in range(len(st["base"]))])


def new_band(st, b, first=0):
    """first: the core that is tested first, until another one fails."""
    lo, hi = band_range(st, b)
    return {"band": b, "search": search.new(lo, hi), "G": None, "first": first, "allcore_tries": 0, "tctl_max": None,
            "allcore": None, "allcore_history": [], "cores": [new_core() for _ in st["base"]]}


def new_core():
    """One core in a band: the lowest offset it passed each kind of test at."""
    return {"short": None, "long": None, "history": []}


def current_band(st):
    """The band state being searched, or None when every band is done."""
    if st["pos"] >= len(SEARCHED):
        return None
    return st["bandstate"][SEARCHED[st["pos"]]]


def start_value(st):
    """Where a band's search begins, and the centre of its prior: the value that held in the band above it (Max: 0), or the
    bottom of its range when that is near, since a pass there settles it at once. For BOOST and SLOPE always the bottom."""
    b = SEARCHED[st["pos"]]
    lo = band_range(st, b)[0]
    if b in BETWEEN:
        return lo
    held = st["bandstate"][b + 1]["G"]
    return lo if held - lo <= BOTTOM_NEAR else held


def covered(st, bs, k, d, level):
    """True when core k needs no test at offset d: it would be at CO 0, or it has passed there or below. A short test does not
    count for a long one."""
    c = bs["cores"][k]
    passed = [c["long"]] if level == search.CONFIRM else [c["long"], c["short"]]
    return st["base"][k] + d >= 0 or any(x is not None and x <= d for x in passed)


def core_order(bs):
    n = len(bs["cores"])
    return [bs["first"]] + [k for k in range(n) if k != bs["first"]]


def advance(st):
    """The next action of the search, or None when every band is done:
    {"kind": "test", "band", "core", "value", "level"}, {"kind": "allcore", "band", "G"}, or {"kind": "settled", "band", "text"}
    for a band that needs no all-core test: its search reached the top of its range, or all cores passed at that value or below
    before."""
    while True:
        bs = current_band(st)
        if bs is None:
            return None
        cand = search.candidate(bs["search"], search.Prior(start_value(st), PRIOR_SIGMA), first=start_value(st))
        if cand is None:
            bs["G"] = search.result(bs["search"])
            if bs["G"] < band_range(st, bs["band"])[1] and (bs["allcore"] is None or bs["allcore"] > bs["G"]):
                return {"kind": "allcore", "band": bs["band"], "G": bs["G"]}
            return {"kind": "settled", "band": bs["band"], "text": finish_band(st, bs)}
        d, level = cand
        due = [k for k in core_order(bs) if not covered(st, bs, k, d, level)]
        if due:
            return {"kind": "test", "band": bs["band"], "core": due[0], "value": d, "level": level}
        search.record(bs["search"], d, level, True)


def record_core(st, b, k, d, level, passed):
    """One test of core k in band b at offset d. A failure fails the offset for the band. At 0 where the CO search tests it
    raises the core's CO instead, and the same test repeats (what it passed in other bands stays: it ran there at a lower CO).
    Returns the text for the log then."""
    bs = st["bandstate"][b]
    c = bs["cores"][k]
    if passed:
        key = "long" if level == search.CONFIRM else "short"
        c[key] = d if c[key] is None else min(c[key], d)
        return None
    if c["short"] is not None and c["short"] <= d:      # it passed at or below what it now failed at
        c["short"] = None
    bs["first"] = k
    if d >= 0 and in_co_tests(st, b):
        return f"the table takes nothing there, so {co_up(st['base'], [k])}: {fmt(st['base'])}"
    search.record(bs["search"], d, level, False)
    return None


def finish_band(st, bs):
    """The band's value is settled (band_value), or its window Boost or Slope is next. Returns a text for the log."""
    b = bs["band"]
    of = SETTLES.get(b, b)                      # the shaper value this band settles
    value = st["cs"][of] = band_value(st, of)
    text = f"band {band_of(st, b).name} done: "
    if b in SETTLES:
        text += f"it holds {bs['G']:+d}, so {band_of(st, of).name}: shaper {value:+d}"
    elif value is None:
        name, window = band_of(st, b).name, "Boost" if b == HIGH else "Slope"
        text += f"it holds {bs['G']:+d}; {name}'s value follows from the window {window} between {name} and Max"
    else:
        text += f"shaper {value:+d}" + (f" (its window holds {bs['G']:+d})" if value != bs["G"] else "")
    st["pos"] += 1
    after = SEARCHED[st["pos"]] if st["pos"] < len(SEARCHED) else None
    if after in SETTLES and st["cs"][SETTLES[after]] is not None:
        st["pos"] += 1                          # the band is settled without this window
    if st["pos"] < len(SEARCHED):
        nb = SEARCHED[st["pos"]]
        st["bandstate"][nb] = st["bandstate"][nb] or new_band(st, nb, bs["first"])
    else:
        st["result"] = solve_tables(st)
        if st["live"]:
            st["phase"] = "table"
            begin_verify(st)
            text += f"; every band is done: now the table itself is tested, written at runtime: {table_text(st)}"
        else:
            st["phase"] = "enter"
            text += "; every band is done: enter the table in the BIOS (gratwanderung-tune status shows it)"
    return text


def allcore_minutes(st, b):
    """How long all cores run together in band b, in the search and in the tests of the table. Longer once they have failed
    there: the first failures of a 9600X came after 4 minutes, and one step higher after 9.5 (docs/METHOD.md)."""
    m = st["params"]["band_minutes"]
    failed = any(not h["ok"] for h in st["bandstate"][b]["allcore_history"])
    return max(m, ALLCORE_AGAIN_MINUTES) if failed else m


def record_allcore(st, b, passed, core=None):
    """The all-core test of band b at its G. core: the one a failure names. A failure at 0 where the CO search tests raises
    its CO, or every core's when none is named. Returns a text for the log."""
    bs = st["bandstate"][b]
    bs["allcore_history"].append({"value": bs["G"], "ok": passed})
    if passed:
        bs["allcore"] = bs["G"]
        return finish_band(st, bs)
    g = bs["G"]
    name = band_of(st, b).name
    text = f"all-core test of band {name} failed at {g:+d}" + ("" if core is None else f" (on core {core})")
    up = co_up(st["base"], [] if core is None else [core]) if g >= 0 and in_co_tests(st, b) else None
    if up:
        text += f": the table takes nothing there, so {up}: {fmt(st['base'])}"
        if core is not None:
            return text                         # not one of the tries: each core can need its steps, up to CO 0
    else:
        search.record(bs["search"], g, "allcore", False)      # the kernel goes on one above it
        text += f": the band goes on at {g + 1:+d}"
    bs["allcore_tries"] += 1
    if bs["allcore_tries"] >= ALLCORE_MAX_TRIES:
        st["phase"] = "aborted"
        st["note"] = f"the all-core test of band {name} failed {ALLCORE_MAX_TRIES} times"
        text += f". It failed {ALLCORE_MAX_TRIES} times: stopping."
    return text


def solve_tables(st):
    """The BIOS table from each band's G. CO[k]: base[k], raised where a band needs more than the range gives. passed[k][b]:
    the offset core k ran with in band b (G, or less where G would put it above CO 0). CO[k] + CS[b] is never below that."""
    base = st["base"]
    n = len(base)
    passed = [[min(st["bandstate"][b]["G"], -base[k]) for b in range(5)] for k in range(n)]
    cs = [band_value(st, b) for b in range(5)]
    co = [min(0, max(base[k], *(base[k] + passed[k][b] - cs[b] for b in range(5)))) for k in range(n)]
    return {"co": co, "cs": cs, "passed": passed}


def acts_in(st, b):
    """The band to raise after a failure in band b's window; None: the table takes nothing there. In the windows of High and
    Max it can be a lower one down to Med: High's point can lie above High's window (docs/METHOD.md), and up to there a
    negative Med takes some steps."""
    cs = st["result"]["cs"]
    if not in_co_tests(st, b):
        return b if cs[b] < st["params"]["range"] else None
    return next((x for x in range(b, min(b, MED) - 1, -1) if cs[x] < 0), None)


def raise_band(st, b, n, failed=()):
    """Band b up by n steps, above 0 only when it failed inside its own window (failed: the bands that did) and the CO search
    does not test there. Returns the text for the log."""
    cs = st["result"]["cs"]
    top = st["params"]["range"] if b in failed and not in_co_tests(st, b) else 0
    was, cs[b] = cs[b], min(top, cs[b] + n)
    return f"{band_of(st, b).name} {cs[b] - was:+d}"


def values_name(st):
    return "the table written at runtime" if st["phase"] == "table" else "the BIOS values"


def begin_verify(st):
    """held: the cores that passed alone in the phase `table`; held_before: the ones of the rounds before this one."""
    st["verify"].update(stage=VERIFY_STAGES[0], pos=0, failed=[], named=[], passed=[], held=[], held_before=[], clock=None)


def next_round(st, text):
    """The table was raised after a failure. In the BIOS (at most MAX_ROUNDS) the user enters it, and the verification starts
    over. Written at runtime (TABLE_ROUNDS) what passed is not repeated: it did so at lower values."""
    v = st["verify"]
    v["round"] += 1
    if st["phase"] == "table":
        if v["round"] > TABLE_ROUNDS:
            st["phase"] = "aborted"
            st["note"] = f"the table failed its tests {TABLE_ROUNDS} times"
            return text + f". The table failed {TABLE_ROUNDS} times: stopping."
        v.update(stage=next(x for x in VERIFY_STAGES if x not in v["passed"]), pos=0, failed=[], named=[],
                 held_before=list(v["held"]), clock=None)
        return text + f"; the raised table is tested next: {table_text(st)}"
    st.pop("table_rounds", None)                # it passed at runtime with other values
    if v["round"] > MAX_ROUNDS:
        st["phase"] = "aborted"
        st["note"] = f"the BIOS verification failed {MAX_ROUNDS} times"
        return text + f". Verification failed {MAX_ROUNDS} times: stopping."
    begin_verify(st)
    st["phase"] = "enter"
    return text + "; enter the new table in the BIOS, reboot, then: sudo gratwanderung-tune curve verify"


def stage_passed(st, stage):
    """A part of the round passed: on to the first part that has not, or the table is verified. Returns the text for the log."""
    v = st["verify"]
    v["passed"].append(stage)
    if stage == "cores":
        v.pop("located", None)                  # every core passed alone with this table: the band of an earlier round is no lead
    left = [x for x in VERIFY_STAGES if x not in v["passed"]]
    if not left and st["phase"] == "table":
        st["phase"] = "enter"
        st["table_rounds"] = v["round"]
        v["round"] = 1                          # the ones in the BIOS begin
        v.pop("located", None)
        return (f"THE TABLE PASSED, written at runtime (round {st['table_rounds']}): every core alone on a hot CPU, all cores "
                f"together and every band alone. Now it has to pass in the BIOS as well")
    if not left:
        st["phase"] = "done"
        v["tests"] = VERIFY_TESTS
        return ("VERIFIED: the BIOS values passed, every core alone on a hot CPU, all cores together and every band alone. "
                "Done.")
    v.update(stage=left[0], pos=0, failed=[], named=[], clock=None)
    return f"{VERIFY_WHAT[stage]} passed: now {VERIFY_WHAT[left[0]]}, with {values_name(st)}"


def raise_for_core(st, k, b, text):
    """The table after core k failed alone at its free-running clocks. b: the band in whose window it failed again, None: it
    failed in none, so only on its way through them. Every core passed there with its CO alone, in the end test of the CO search,
    so a failure is laid to the shaper first:
      - Min to High: the band that acts there (acts_in) gets +2.
      - Max: a negative High acts up to there and goes back to 0.
      - None: a negative High goes back to 0 first, it acts nearest to the highest clock; else every band below 0 gets +2.
    Where the table takes nothing, the core's own CO goes up by 1; a core at CO 0 that fails there is unstable at stock
    settings, and the bands below 0 are left alone: none of them acts at those clocks. Returns the text for the log."""
    v, tables = st["verify"], st["result"]
    cs, co_ = tables["cs"], tables["co"]
    v["located"] = {"core": k, "band": b}
    below = [x for x in ORDER if cs[x] < 0]
    acting = None if b is None or b == FIXED else acts_in(st, b)
    if acting is not None:
        text += f": {raise_band(st, acting, 2, [b])}"
    elif cs[HIGH] < 0:
        text += f": High from {cs[HIGH]:+d} to 0" + (", since it acts on the clocks up to Max" if b == FIXED else "")
        cs[HIGH] = 0
    elif b is not None and co_[k] < 0:
        co_[k] += 1
        text += f": the table adds nothing at these clocks, so its CO goes up to {co_[k]:+d}"
    elif b is None and below:
        for x in below:
            cs[x] = min(0, cs[x] + 2)
        text += ": every band below 0 is raised: " + ", ".join(f"{band_of(st, x).name} {cs[x]:+d}" for x in below)
    elif co_[k] < 0:
        co_[k] += 1
        text += f": no band is below 0, so its CO goes up to {co_[k]:+d}"
    elif below:
        st["phase"] = "aborted"
        st["note"] = (f"core {k} fails at CO 0 inside the window of {band_of(st, b).name}, where the table takes nothing: it "
                      f"is unstable at stock settings")
        return text + ": it is at CO 0 and the table takes nothing at these clocks: stopping"
    else:
        st["phase"] = "aborted"
        st["note"] = f"core {k} fails alone at CO 0 without a negative Curve Shaper: it is unstable at stock settings"
        return text + ": it is at CO 0 and no band is below 0: stopping"
    return next_round(st, text)


def record_core_alone(st, k, passed, load=None):
    """Core k alone at its free-running clocks (stage `cores`); load: the one that failed it. After a failure the band is
    looked for (`locate`), but in the BIOS not when the same core failed in the round before: what was found then is raised
    again, since a round there costs the user a visit to the BIOS. In the phase `table` it may be another band now. Returns a
    text for the log, or None while cores are left."""
    v, tables = st["verify"], st["result"]
    if passed:
        v["pos"] += 1
        if st["phase"] == "table":
            v["held"].append(k)
        return None if v["pos"] < len(verify_cores(st)) else stage_passed(st, "cores")
    v["first"] = k
    text = f"core {k} failed alone at its free-running clocks"
    last = v.get("located")
    if last and last["core"] == k and st["phase"] != "table":
        return raise_for_core(st, k, last["band"], text + " again")
    if not any(x < 0 for x in tables["cs"]):
        return raise_for_core(st, k, None, text)
    v.update(stage="locate", core=k, load=load, pos=0, failed=[])
    return text + ": it is now tested inside every band's window, from Max down, to find the band that is too low for it"


def record_locate(st, b, passed):
    """Core v["core"] inside band b's window (stage `locate`). The first band it fails in ends the search for it. Returns a
    text for the log, or None while bands are left."""
    v = st["verify"]
    k = v["core"]
    if not passed:
        return raise_for_core(st, k, b, f"core {k} failed again inside the window of {band_of(st, b).name}")
    v["pos"] += 1
    if v["pos"] < len(ORDER):
        return None
    return raise_for_core(st, k, None, f"core {k} passed inside every band's window, so it failed on its way through the bands")


def suspects(st):
    """The bands that are tested alone, from Max down. After a failure of all cores together (`diagnose`) whose core never
    ran below a known clock (record_verify): only those whose value can act there. A band's value acts up to the point of the
    band above it; from Med up that is taken as the CPU's maximum, as in acts_in(). Never none: Max is always one."""
    v = st["verify"]
    khz = v.get("clock")
    if v["stage"] != "diagnose" or khz is None:
        return list(ORDER)
    floor = khz * (1 - BUSY_SLACK)
    return [x for x in ORDER if x >= MED or top_khz(st, x + 1) > floor]


def cleared_text(st):
    """For the log: the bands that suspects() leaves out, and why; "" when it leaves out none."""
    out = [band_of(st, x).name for x in reversed(ORDER) if x not in suspects(st)]
    if not out:
        return ""
    return (f"the core that failed ran no slower than {st['verify']['clock'] / 1e6:.2f} GHz, and {' and '.join(out)} "
            f"take{'s' if len(out) == 1 else ''} nothing there")


def record_verify(st, passed, core=None, clock=None):
    """All cores together (stage `run`), or the load before a core's hot test. After a failure the bands alone, to find the
    one (`diagnose`). core: the one that a failure names. clock: the lowest one it ran at then, in kHz, where that is known
    (runlog.busy_clock_khz); it narrows the bands down (suspects)."""
    if passed:
        return stage_passed(st, "run")
    st["verify"].update(stage="diagnose", pos=0, failed=[], named=[] if core is None else [core], clock=clock)
    cleared = cleared_text(st)
    if cleared:
        return (f"all cores together failed; {cleared}: now {', '.join(band_of(st, x).name for x in suspects(st))} are tested "
                f"alone, each inside its window, with {values_name(st)}")
    return f"all cores together failed: every band is now tested alone inside its window with {values_name(st)}"


def record_diagnosis(st, b, passed, core=None):
    """Band b alone; core: the one that a failure names. After the last band: the bands that failed get +2 (acts_in). When
    none failed, the stage `bands` is passed, or every band below 0 that was tested gets +1 (`diagnose`: all cores together
    failed; suspects() leaves out the bands that cannot have been it). But a negative High goes back to 0 first when Max or
    no band fails: it lowers the voltage at the clocks up to Max, which no band's window covers with the values of the
    search. Where the table takes nothing, the CO goes up (co_up). Returns a text for the log, or None while bands are left."""
    v = st["verify"]
    st["bandstate"][b]["allcore_history"].append({"value": st["result"]["cs"][b], "ok": passed, "phase": st["phase"]})
    if not passed:
        v["failed"].append(b)
        if core is not None and core not in v["named"]:
            v["named"].append(core)
    v["pos"] += 1
    tested = suspects(st)
    if v["pos"] < len(tested):
        return None
    cs = st["result"]["cs"]
    if not v["failed"] and v["stage"] == "bands":
        return stage_passed(st, "bands")
    high_first = cs[HIGH] < 0 and (FIXED in v["failed"] or not v["failed"])
    if v["failed"]:
        text = f"bands that failed alone: {', '.join(band_of(st, x).name for x in v['failed'])}"
        acting, n = {acts_in(st, x) for x in v["failed"] if not (high_first and x in (FIXED, HIGH))}, 2
    else:
        text = "no band failed alone" + (f" ({cleared_text(st)})" if cleared_text(st) else "")
        acting, n = set() if high_first else {x for x in tested if cs[x] < 0} or {None}, 1
    done = [raise_band(st, x, n, v["failed"]) for x in sorted(acting - {None}, reverse=True)]
    if high_first:
        done.append(f"High from {cs[HIGH]:+d} to 0, since it acts on the clocks up to Max")
        cs[HIGH] = 0
    if None in acting:
        up = co_up(st["result"]["co"], v["named"])
        if up is None:
            st["phase"] = "aborted"
            st["note"] = ("all cores together fail at CO 0, at clocks where the Curve Shaper takes nothing: they are unstable at "
                          "stock settings")
            return text + ": every CO is at 0 and the table takes nothing there: stopping"
        done.append(f"the table takes nothing there, so {up}")
    return next_round(st, f"{text}: {'; '.join(done)}")


def check_base(base):
    """The stage needs every value of the CO result at 0 or below: a band's range ends at CO 0, and a core that failed there
    is unstable at stock settings, not ready for fine tuning."""
    pos = [f"core {k} {v:+d}" for k, v in enumerate(base) if v > 0]
    if pos:
        raise TuneError(f"the Curve Shaper stage does not run: the CO search found {', '.join(pos)}, a core that fails "
                        f"at CO 0, the BIOS baseline (unstable at stock settings). The cause is more likely the BIOS or "
                        f"RAM settings (PBO limits, a memory overclock, VSOC) or the hardware than the Curve Optimizer. "
                        f"Fix that first, then start a new CO search")


def above_high(bands, co_st, one_core_khz=None):
    """What limits High above its own window, for the state: the Boost window, and what every core passed alone in the CO
    search, at which clock (one_core_khz: co.end_clock_khz; without one, the top of Boost)."""
    boost = boost_band([Band.from_json(b) for b in bands])
    if boost is None:
        return {"boost": None, "one_core": None}
    khz = one_core_khz if one_core_khz and one_core_khz < bands[FIXED]["hi_khz"] else boost.hi_khz
    return {"boost": boost.to_json(), "one_core": {"limit": co.own_slack(co_st) if co_st else 0, "khz": khz}}


def new_state(co_st, stage2, created, one_core_khz=None, co_tests=None):
    """The stage from a finished CO search and the stage's options (stored in the search at `curve start`, or given now).
    one_core_khz: as above_high(). co_tests: the lowest band that the CO search tests (co.lowest_band); None: High, where the
    slowest of its loads run on a CPU that no power limit holds down."""
    check_base(co_st["result"])
    slope = slope_band([Band.from_json(b) for b in stage2["bands"]])
    params = {name: stage2.get(name, v) for name, v in DEFAULTS.items()}
    st = {"created": created, "phase": "search", "platform": co_st["platform"], "slots": co_st["slots"],
          "cpus": co_st["cpus"], "conditions": dict(co_st.get("conditions") or {}),
          "co_tests": HIGH if co_tests is None else min(co_tests, HIGH),
          "co_result": list(co_st["result"]),       # base: these, raised where the search finds one too low (record_core)
          "base": list(co_st["result"]), "base_from": co_st.get("created"),
          "co_min": co_st["params"]["co_min"],
          "crashes": 0, "not_tested": 0, "testing": None, "params": params, "bands": stage2["bands"],
          **above_high(stage2["bands"], co_st, one_core_khz), "slope": slope and slope.to_json(), "tests": TESTS,
          "live": stage2["live"],
          "pos": 0, "bandstate": [None] * (SLOPE + 1), "cs": [None] * 5, "result": None,
          "verify": {"round": 1}}
    if stage2.get("ccd"):
        # Windows for each CCD. A window between two points is searched only when every CCD has it. Without one, the rule
        # for a CPU without it holds for the one table: High not below 0 (high_floor), Med not below High (band_value).
        st["ccd"] = [ccd_state(c) for c in stage2["ccd"]]
        if sorted(x for c in st["ccd"] for x in c["cpus"]) != all_cpus(st):
            # else a CPU would be in no window, or in two (window_groups)
            raise TuneError("the logical CPUs of the CCDs are not those of the cores that the CO search tested: the cores of "
                            "this CPU have changed since that search (SMT, a core switched off). Start a new CO search: sudo "
                            "gratwanderung-tune co start --fresh")
        if not all(c["boost"] for c in st["ccd"]):
            st["boost"] = st["one_core"] = None
        if not all(c["slope"] for c in st["ccd"]):
            st["slope"] = None
    st["bandstate"][FIXED] = {"band": FIXED, "G": 0, "fixed": True, "tctl_max": None, "allcore_history": [],
                              "cores": []}
    st["cs"][FIXED] = 0
    st["bandstate"][SEARCHED[0]] = new_band(st, SEARCHED[0])
    begin_verify(st)
    return st


def begin_from(ctx, co_st, stage2=None, now=None):
    """Writes the stage's state from a finished CO search, makes it the active series, and marks the search as its base
    (`chained`: its result is no longer the one to enter in the BIOS). now: conditions.read(), when it differs from the
    search's."""
    stage2 = stage2 or co_st["params"].get("stage2")
    if not stage2:
        raise TuneError("the Curve Shaper stage has no options (frequency bands); run: sudo gratwanderung-tune curve "
                        "start")
    st = new_state(co_st, stage2, time.strftime("%Y-%m-%d %H:%M:%S"), co.end_clock_khz(ctx.paths.logdir, co_st),
                   co.lowest_band(ctx.paths.logdir, co_st, [b["hi_khz"] for b in stage2["bands"]]))
    if now is not None:
        conditions.accept(st, now)
    timer_new(st)
    path = ctx.store.archive(KIND)
    if path:
        ctx.log(KIND)(f"the earlier Curve Shaper stage is kept as {path}")
    ctx.store.save(KIND, st, new=True)
    co_st["chained"] = True
    ctx.store.save("co", co_st)
    ctx.store.set_active(KIND)
    lo, hi = band_range(st)
    ctx.log(KIND)(f"the Curve Shaper stage begins from the CO result {fmt(st['base'])}; bands "
                  + ", ".join(band_text(st, b.index) for b in bands_of(st))
                  + f"; Max stays at 0, the others are searched from {lo:+d} to "
                  f"{hi:+d}; from {band_of(st, st['co_tests']).name} up the CO search tests too, so what fails there at 0 raises "
                  f"the CO of the core instead; {high_text(st)}"
                  + ("; every test writes the Curve Shaper itself, and the whole table is tested after the search"
                     if st["live"] else ""))
    return st


def high_text(st):
    if high_floor(st) == 0:
        return "High is not entered below 0: " + (
            "High and Max are too close for a window between them" if not st["boost"] else
            "the CO search did not show that every core holds less than its result alone")
    one = st["one_core"]
    return (f"High is not entered below {high_floor(st):+d}: alone every core held {one['limit']:+d} from its CO result at "
            f"{one['khz'] / 1e6:.2f} GHz")


def table_text(st):
    res = st["result"]
    names = [b.name for b in bands_of(st)]
    return (f"Curve Optimizer per core {fmt(res['co'])}, Curve Shaper "
            + ", ".join(f"{n} {v:+d}" for n, v in zip(names, res["cs"], strict=True)))
