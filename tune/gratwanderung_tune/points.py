# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`curve points`: where the five frequency points of the Curve Shaper lie on this CPU, measured.

The table has one value for each point (Min, Low, Med, High, Max). At a clock between two points both values act, each with
a share that changes with the clock (taken as a straight line; the measurement says how well that fits). No document says
where the points lie, and they differ between CPUs: 3600, 4200, 4800 and 5300 MHz were measured on a 9950X, and on a 9600X
two tables fit a Med point at 4775 and a High point at 5525 MHz (docs/METHOD.md). They can differ between the cores of one
CPU too: this measurement gave High at 5190 MHz on a core of the first CCD of a 9950X and at 5500 MHz on one of the second
(docs/SEARCHES.md). The stage tests each value inside a frequency window that ends at its point (freqwin.py), so it tests a
value best where it knows the point. It has one set of windows for all cores (agreed), or one for each CCD where the CCDs
have different points (per_ccd).

How it measures, where the table can be written at runtime (livetest.py):

  * One core runs light code, and every CPU is held below one clock after another, from the highest down (freqwin.py). At
    each clock the voltage that the core asks for is read (vid.py: the VID, in steps of 5 mV): with the table at 0, with all
    five points raised by STEPS, and with each point raised alone.
  * A point is only ever raised, by STEPS, and by STEPS_MOST at a clock where STEPS move the voltage too little to tell the
    shares apart (a step is worth less voltage at a low clock). That gives the core more voltage, so nothing here can make it
    unstable. The CO stays as it is.
  * The share of a point at a clock is what its STEPS add to the voltage there, out of what the STEPS of all five points add
    one by one. The five points are the places that explain all shares best (fit).

The result is kept in the state folder (Paths.points): the points belong to the CPU. `curve start` measures only when there is
no result for this CPU from this VERSION of the measurement, and `curve points` measures again."""

import math
import statistics
import subprocess
import time

from . import vid
from .freqwin import HELD_TOLERANCE_KHZ, POINT_STEP_MHZ
from .smu import SHAPER_NAMES, SHAPER_TIERS, shaper_rows
from .state import SCHEMA, StateError, TuneError, read_json, write_json_atomic

VERSION = 1                     # of the measurement: a result of another one is measured again
KIND = "points"
STEPS = 10                      # how far a point is raised: as in `curve live-test`, 25 mV at 4.2 GHz
STEPS_MOST = 20                 # and where that moves the voltage by less than ENOUGH_MV
STEP_MHZ = 50                   # one reading every so many MHz
LOWEST_MHZ = 2000               # the sweep ends here at the latest
ALONE, ALONE_IN_A_ROW = 0.9, 4  # and earlier once Min has had this share in so many readings in a row
SETTLE_S, SAMPLE_S, SAMPLE_GAP_S = 0.3, 0.6, 0.05
LOAD_S = 1500                   # the load of one core's sweep: longer than the sweep, which stops it
MINUTES_A_CORE = 8              # about, for the texts: 50 clocks of 8 readings
VID_MV = 5                      # one step of the voltage a core asks for
ENOUGH_MV = 4 * VID_MV          # what all five points together should add at least, for shares of a quarter or finer
MIN_TOTAL_MV = 3 * VID_MV       # a clock where the five points together add less says nothing about their shares
STUCK = 4                       # limits in a row below the core's clock that do not lower it: it does not follow them
MIN_READINGS = 12
MAX_MISFIT = 0.15               # of the shares, root mean square: one step of the VID is 0.2 of 25 mV
MIN_GAP_MHZ = 50                # two points are at least this far apart
AGREE_MHZ = 50                  # cores whose points lie within this of each other have the same points
WITHIN_CCD_MHZ = 100            # per_ccd: no core of a CCD is further than this from the CCD's points (on a 9950X: up to 65)
CCD_TRIES = 3                   # next_cores: the cores of one CCD that are measured until the readings of one are accepted


# ------------------------------------------------------------------ the measurement


class Sweep:
    """The readings of one core. The table and the frequency limits are back as they were when it ends, however it ends."""

    def __init__(self, smu, windows, engine, msrs, family, clock, sleep, steps=STEPS):
        self.smu, self.windows, self.engine, self.msrs = smu, windows, engine, msrs
        self.family, self.clock, self.sleep, self.steps = family, clock, sleep, steps

    def table(self, raised=(), steps=0):
        """The table with these points raised by the steps, in all three temperature columns, and the others at 0."""
        self.smu.shaper_apply(shaper_rows([steps if t in raised else 0 for t in range(SHAPER_TIERS)]))

    def asked(self, cpu):
        """(MHz, mV) the core asks for now: the clock that most samples show, and the voltage of those."""
        self.sleep(SETTLE_S)
        seen, end = [], self.clock() + SAMPLE_S
        while True:
            volts, mhz = vid.decode_pstate(self.msrs.read(cpu, vid.MSR_PSTATE_NOW), self.family)
            if volts is not None and mhz is not None:
                seen.append((round(mhz), round(volts * 1000)))
            if self.clock() >= end:
                break
            self.sleep(SAMPLE_GAP_S)
        if not seen:
            raise TuneError("the voltage that the core asks for cannot be read (see `gratwanderung-tune vid`)")
        mhz = statistics.mode(m for m, _ in seen)
        return mhz, statistics.median(v for m, v in seen if m == mhz)

    def reading(self, cpu):
        """One clock: {"mhz", "mv": the voltage at table 0, "steps": how far the points were raised, "all": what all points
        add, "one": what each adds alone}, in mV. "mhz" alone when the clock or the voltage did not hold still: the table
        was at 0 before and after."""
        self.table()
        mhz, before = self.asked(cpu)
        steps, everything = self.steps, range(SHAPER_TIERS)
        self.table(everything, steps)
        clocks, added = {mhz}, [self.asked(cpu)]
        if added[0][1] - before < ENOUGH_MV and steps < STEPS_MOST:
            steps = STEPS_MOST
            self.table(everything, steps)
            clocks.add(added[0][0])
            added = [self.asked(cpu)]
        for t in everything:
            self.table((t,), steps)
            added.append(self.asked(cpu))
        self.table()
        m, after = self.asked(cpu)
        if clocks | {c for c, _ in added} != {m} or abs(after - before) > VID_MV:
            return {"mhz": m}
        base = (before + after) / 2
        return {"mhz": mhz, "mv": base, "steps": steps, "all": added[0][1] - base, "one": [mv - base for _, mv in added[1:]]}

    def run(self, cores, k):
        """The readings of core k from its highest clock down, to where Min acts alone. cores: the logical CPUs of every core:
        all of them are held below the clock, so that no other core asks for more voltage than the one under load."""
        cpu, every = cores[k][0], [c for core in cores for c in core]
        lo_khz, hi_khz = self.windows.range_khz()
        floor = max(LOWEST_MHZ, lo_khz // 1000 + 2 * STEP_MHZ)
        out, alone, stuck, last = [], 0, 0, None
        load = self.engine.load_cpu(cpu, LOAD_S, tag="points", mix="light")
        try:
            targets = [hi_khz // 1000, *range(hi_khz // 1000 // STEP_MHZ * STEP_MHZ, floor - 1, -STEP_MHZ)]
            for mhz in dict.fromkeys(targets):
                self.windows.set(every, lo_khz, mhz * 1000)
                r = self.reading(cpu)
                if last is not None and r["mhz"] >= last:
                    # No new clock. A limit above what the core reaches gives the same one again (a core of the slower CCD
                    # stays far below the CPU's maximum). A limit below it must lower it.
                    stuck = stuck + 1 if mhz < last else 0
                    if stuck >= STUCK:
                        break
                    continue
                stuck = 0
                if "one" not in r:
                    continue
                last = r["mhz"]
                out.append(r)
                w = shares(r)
                alone = alone + 1 if w and w[0] >= ALONE else 0
                if alone >= ALONE_IN_A_ROW:
                    break
        finally:
            try:
                end_load(load)
            finally:
                try:
                    self.table()
                finally:
                    self.windows.restore()
        return out


def end_load(p):
    p.terminate()
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


# ------------------------------------------------------------------ from readings to points (pure)


def shares(r):
    """The share of each point in what the five add at this clock; None where that is too little to tell."""
    one = [max(0.0, d) for d in r["one"]]
    total = sum(one)
    return [d / total for d in one] if total >= MIN_TOTAL_MV else None


def model(points, mhz):
    """The shares at a clock with the points at these MHz: between two points a straight line from one to the other, below
    the first and above the last that point alone."""
    if mhz <= points[0]:
        return [1.0, 0.0, 0.0, 0.0, 0.0]
    if mhz >= points[-1]:
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    i = max(t for t in range(SHAPER_TIERS - 1) if points[t] <= mhz)
    up = (mhz - points[i]) / (points[i + 1] - points[i])
    return [1 - up if t == i else up if t == i + 1 else 0.0 for t in range(SHAPER_TIERS)]


def misfit(points, samples):
    """How far the shares that were measured (samples: [(MHz, shares)]) are from those of these points: a sum of squares."""
    return sum((a - b) ** 2 for mhz, w in samples for a, b in zip(w, model(points, mhz), strict=True))


def _apart(points):
    return all(b - a >= MIN_GAP_MHZ for a, b in zip(points, points[1:], strict=False))


def fit(samples):
    """(the five points in MHz that explain the shares best, how far the shares are from them still: root mean square).
    Each point begins where its share was largest, then moves in ever smaller steps while that makes the fit better."""
    clocks = [mhz for mhz, _ in samples]
    points = sorted(max(samples, key=lambda s, t=t: s[1][t])[0] for t in range(SHAPER_TIERS))
    for t in range(1, SHAPER_TIERS):
        points[t] = max(points[t], points[t - 1] + MIN_GAP_MHZ)
    low, high = min(clocks) - 1000, max(clocks) + 2000      # a point may lie beyond the clocks that were reached
    best = misfit(points, samples)
    for step in (400, 200, 100, 50, 25, 10, 5):
        moved = True
        while moved:
            moved = False
            for t in range(SHAPER_TIERS):
                for by in (-step, step):
                    q = [p + by if i == t else p for i, p in enumerate(points)]
                    if _apart(q) and low <= q[t] <= high and (m := misfit(q, samples)) < best - 1e-9:
                        points, best, moved = q, m, True
    return points, math.sqrt(best / (SHAPER_TIERS * len(samples)))


def span(points, samples, t):
    """(lowest, highest) place of point t at which the fit is at most a quarter worse, the other points held."""
    limit = misfit(points, samples) * 1.25 + 1e-6

    def far(by):
        at = points[t]
        while True:
            q = [at + by if i == t else p for i, p in enumerate(points)]
            if not _apart(q) or abs(q[t] - points[t]) > 500 or misfit(q, samples) > limit:
                return at
            at = q[t]
    return far(-5), far(5)


def evaluate(readings):
    """What the readings of one core say: {"points": [MHz x 5], "spans": [(lo, hi) x 5], "misfit", "top", "bottom": the
    clocks reached, "volts": (the least, the most) that the steps of all five points added, "problem": why the points are
    not to be used, or None}."""
    samples = [(r["mhz"], w) for r in readings if (w := shares(r)) is not None]
    out = {"points": None, "spans": None, "misfit": None, "top": None, "bottom": None, "volts": None, "problem": None}
    if len(samples) < MIN_READINGS:
        out["problem"] = (f"the table moved the voltage by {MIN_TOTAL_MV} mV or more at only {len(samples)} of the clocks "
                          f"({MIN_READINGS} are needed)")
        return out
    used = [r for r in readings if shares(r) is not None]
    points, rms = fit(samples)
    out.update(points=points, spans=[span(points, samples, t) for t in range(SHAPER_TIERS)], misfit=round(rms, 3),
               top=max(mhz for mhz, _ in samples), bottom=min(mhz for mhz, _ in samples),
               volts=(min(sum(r["one"]) for r in used), max(sum(r["one"]) for r in used)))
    odd = [r for r in used if abs(sum(r["one"]) - r["all"]) > VID_MV]
    if len(odd) * 5 > len(used):
        out["problem"] = (f"at {len(odd)} of {len(used)} clocks the five points raised one by one do not add what all five add "
                          f"together: the table does not act as this measurement takes it to")
    elif rms > MAX_MISFIT:
        out["problem"] = (f"the shares do not fit five points with straight lines between them (misfit {rms:.2f}, at most "
                          f"{MAX_MISFIT:g})")
    return out


def band_points(points, max_khz):
    """The points Min to High as the stage takes them (freqwin.make_bands): rounded to POINT_STEP_MHZ. A High point at or
    above the CPU's maximum is put just below it: no window can end higher, and with less than BOOST_MIN_GAP between them
    High stays at 0 or above, as it must where it acts on the highest clocks. None when the points do not rise then."""
    most = (max_khz - 2 * HELD_TOLERANCE_KHZ) // 1000 // POINT_STEP_MHZ * POINT_STEP_MHZ
    out = [round(p / POINT_STEP_MHZ) * POINT_STEP_MHZ for p in points[:4]]
    out[3] = min(out[3], most)
    return out if _apart(out) else None


def agreed(results, max_khz):
    """(the points Min to High that every measured core has, None) or (None, why there are none). results: {core: evaluate()}.
    Cores agree when no point differs by more than AGREE_MHZ; the stage holds all cores in one window."""
    bad = {k: r["problem"] for k, r in results.items() if r["problem"]}
    if bad:
        k = min(bad)
        return None, f"core {k}: {bad[k]}"
    each = {k: band_points(r["points"], max_khz) for k, r in results.items()}
    if not each or any(p is None for p in each.values()):
        return None, "the points that were measured do not rise from Min to High below the CPU's maximum"
    for t in range(4):
        lo, hi = min(p[t] for p in each.values()), max(p[t] for p in each.values())
        if hi - lo > AGREE_MHZ:
            return None, (f"the cores do not have the same points: {SHAPER_NAMES[t]} lies between {lo} and {hi} MHz, and the "
                          f"stage holds all cores in one window")
    return [round(statistics.median(p[t] for p in each.values()) / POINT_STEP_MHZ) * POINT_STEP_MHZ for t in range(4)], None


def next_cores(results, ccd):
    """For `curve start` on a CPU with more than one CCD: the next core to measure of every CCD whose measured cores were all
    rejected (evaluate: "problem"), at most CCD_TRIES cores of a CCD in all. [] when there is nothing more to measure. ccd:
    the CCD of each core. On a 9950X the readings of 7 of 16 cores were rejected, the first core among them."""
    out = []
    for n in sorted(set(ccd)):
        own = [k for k, c in enumerate(ccd) if c == n]
        done = [k for k in own if k in results]
        if done and len(done) < CCD_TRIES and all(results[k]["problem"] for k in done):
            out += [k for k in own if k not in results][:1]
    return out


def per_ccd(results, ccd, max_khz):
    """The points of a CPU with more than one CCD, when its measured cores do not all have the same (agreed): ([the points
    Min to High of each CCD], None), or (None, why there are none). ccd: the CCD of each core. max_khz: the maximum clock of
    each CCD.

    A CCD has the median of its cores whose readings were accepted. A rejected core says nothing, and a CCD without an
    accepted one leaves the whole CPU without measured points. Min, Low and Med of every accepted core must lie within
    WITHIN_CCD_MHZ of the CCD's: cores of one CCD that differ more would each need a window. High is left out of that: it
    often lies above the clocks a core reaches, is worked out from the readings below it then, and the stage takes it to
    lie anywhere from the point given up to the maximum. CCDs that turn out to have the same points (AGREE_MHZ) get one
    set: ([Min to High], None)."""
    out = []
    for n in sorted(set(ccd)):
        own = {k: r for k, r in results.items() if ccd[k] == n}
        good = {k: band_points(r["points"], max_khz[n]) for k, r in own.items() if not r["problem"]}
        if not good:
            k = min(own, default=None)
            return None, (f"CCD {n}: no core was measured" if k is None else
                          f"CCD {n}: no core whose readings count (core {k}: {own[k]['problem']})")
        if any(p is None for p in good.values()):
            return None, "the points that were measured do not rise from Min to High below the CPU's maximum"
        mid = [statistics.median(p[t] for p in good.values()) for t in range(4)]
        for t in range(3):
            far = [k for k, p in good.items() if abs(p[t] - mid[t]) > WITHIN_CCD_MHZ]
            if far:
                return None, (f"the cores of CCD {n} do not have the same points: {SHAPER_NAMES[t]} lies at "
                              f"{good[far[0]][t]} MHz on core {far[0]} and at {mid[t]:.0f} MHz on the CCD, and the stage holds "
                              f"the cores of a CCD in one window")
        pts = [round(m / POINT_STEP_MHZ) * POINT_STEP_MHZ for m in mid]
        if not _apart(pts):
            return None, "the points that were measured do not rise from Min to High below the CPU's maximum"
        out.append(pts)
    if all(max(p[t] for p in out) - min(p[t] for p in out) <= AGREE_MHZ for t in range(4)):
        return [round(statistics.median(p[t] for p in out) / POINT_STEP_MHZ) * POINT_STEP_MHZ for t in range(4)], None
    return out, None


def per_ccd_text(got):
    """The points of each CCD, for a message."""
    return ", ".join(f"CCD {n} " + " ".join(map(str, p)) for n, p in enumerate(got)) + " MHz"


# ------------------------------------------------------------------ the result, kept


def load(path, cpu):
    """The stored results of this CPU from this VERSION of the measurement: {core (int): evaluate() with "readings"}; {}
    without them. cpu: what names the CPU (cpu_key)."""
    try:
        doc = read_json(path)
    except StateError:
        return {}
    if not isinstance(doc, dict) or doc.get("kind") != KIND or doc.get("version") != VERSION or doc.get("cpu") != cpu:
        return {}
    return {int(k): r for k, r in (doc.get("cores") or {}).items()}


def save(path, cpu, results, now=None):
    """Adds these results to the stored ones of this CPU (a core that was measured again replaces its old result)."""
    cores = {**load(path, cpu), **results}
    write_json_atomic(path, {"schema": SCHEMA, "kind": KIND, "version": VERSION, "cpu": cpu,
                             "measured": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                             "cores": {str(k): cores[k] for k in sorted(cores)}})


def cpu_key(name, platform, slots):
    """What names the CPU a result belongs to: its model, and the SMU slots of its cores, which differ from chip to chip
    where cores are fused off."""
    return {"name": name, "platform": platform, "slots": list(slots)}


# ------------------------------------------------------------------ text


def lines(k, cpus, result):
    """The result of core k for the user."""
    if result["points"] is None:
        return [f"core {k} (cpus {cpus}): no points: {result['problem']}"]
    lo, hi = result["volts"]
    out = [f"core {k} (cpus {cpus}): {len(result['readings'])} clocks from {result['top']} down to {result['bottom']} MHz; "
           f"the steps of all points moved the voltage by {lo:.0f} to {hi:.0f} mV"]
    for t, name in enumerate(SHAPER_NAMES):
        p, (a, b) = result["points"][t], result["spans"][t]
        where = ("" if result["bottom"] < p < result["top"] else
                 "   below the clocks that were measured" if p <= result["bottom"] else
                 "   above the clocks this core reached: worked out from the readings below it")
        out.append(f"  {name:<5}{p:>5} MHz  ({a} to {b}){where}")
    out.append(f"  misfit of the shares {result['misfit']:.2f}" + (f": {result['problem']}" if result["problem"] else ""))
    return out
