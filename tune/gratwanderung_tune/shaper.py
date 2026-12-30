# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The Curve Shaper stage of `curve`: the service that runs the search and the verification. The policy (what to test next,
what a result means) is in shaper_policy.py, the commands are in curve.py."""

from . import plan, runlog, search
from . import engine as eng
from . import loads as ld
from .freqwin import above_window
from .runtime import (
    HEAT_CRASHES,
    HEAT_S,
    HotStorms,
    RuntimeSeries,
    SuspendWatch,
    all_cpus,
    core_of_cpu,
    crash_core,
    heat_values,
    named_core,
    storm_temp,
)
from .shaper_policy import (
    HOT_MINUTES,
    KIND,
    LOCATE_CYCLES,
    ORDER,
    advance,
    allcore_minutes,
    band_hot,
    band_of,
    band_text,
    clock_band,
    core_test_minutes,
    HOT_CYCLES,
    join_band,
    join_minutes,
    joins,
    offset_values,
    record_allcore,
    record_core,
    record_core_alone,
    record_diagnosis,
    record_locate,
    record_verify,
    suspects,
    table_text,
    test_parts,
    test_table,
    test_values,
    values_name,
    verify_cores,
    window_groups,
)
from .smu import SHAPER_TIERS, fmt, shaper_rows, shaper_text

ALLCORE_PHASES = eng.PHASES_DEFAULT + ("join",)
VERIFY_PHASES = eng.PHASES_DEFAULT + ("steady", "join")
HEAT = "heat"                   # in a testing record: all cores are loaded before a core's hot test


class ShaperSeries(RuntimeSeries):
    KIND = KIND
    TITLE = "Curve Shaper search"
    RUNNING = ("search", "table", "verify")
    RESUME = "curve start"

    def __init__(self, ctx, smu, engine, windows, sysfs=None):
        super().__init__(ctx, smu, engine, sysfs)
        self.windows = windows
        self.windows.log = self.log
        self.trial = None               # the table that a test of a direct search has written: one value per tier

    def resume_cmd(self, st):
        return "curve verify" if st.get("phase") == "verify" else "curve start"

    def restore(self, st):
        """CO and Curve Shaper back to 0 (the BIOS values during the stage), then the kernel's frequency limits: in this
        order no cap is lifted under a candidate, and a limit that cannot be restored does not keep one applied. Once `curve
        verify` started, the BIOS holds the values under test, and the SMU is never written again."""
        self.trial = None
        try:
            if not st.get("bios"):
                if st["live"]:
                    self.smu.reset_with_shaper(st["slots"])
                else:
                    self.smu.apply_values(st["slots"], [0] * len(st["slots"]), quiet=True)
        finally:
            self.windows.restore()

    def put_trial(self, st, b, at, values, quiet=False):
        """The values of a search test into effect. at: the table's value in band b (direct search). Called as
        put_table()."""
        if not st["live"]:
            self.smu.apply_values(st["slots"], values, quiet=quiet)
            return
        self.trial = test_table(st, b, at)
        self.smu.apply_with_shaper(st["slots"], values, shaper_rows(self.trial))
        if not quiet:
            self.log(f"applied: CO {fmt(values)}, Curve Shaper {fmt(self.trial)} (Min to Max)")

    def drop_trial(self, st, values):
        """Before the load on all cores that heats the CPU: its CO is meant without a table, so a direct search's goes to
        0."""
        if st["live"]:
            self.trial = None
            self.smu.apply_with_shaper(st["slots"], values, shaper_rows([0] * SHAPER_TIERS))

    def put_table(self, st):
        """The table under test into effect; in the verification the BIOS holds it and nothing is written. Called after the
        test is in the state: values that crash the machine at once are charged to it."""
        if st["phase"] == "table":
            self.smu.apply_with_shaper(st["slots"], st["result"]["co"], shaper_rows(st["result"]["cs"]))

    def table_changed(self, st):
        """Why the Curve Shaper in effect is not the one a test is for, or None. Only where it can be read (st["live"]). In
        the verification it is compared with what was read when that started (curve.curve_verify)."""
        if not st["live"]:
            return None
        want = (st.get("bios_table") if st.get("bios") else
                shaper_rows(st["result"]["cs"] if st["phase"] == "table" else self.trial or [0] * SHAPER_TIERS))
        got = self.smu.shaper_read() if want else None
        if got == want:
            return None
        return (f"the Curve Shaper in effect is {shaper_text(got)} instead of {shaper_text(want)}"
                + (": set every field of it to 0 in the BIOS" if st["phase"] == "search" and not self.trial else ""))

    def before(self, st):
        self.windows.restore()       # left over from a service that was killed
        return False

    def start_note(self, st):
        return (f"; Curve Shaper stage ({st['phase']}); CO now {fmt(self.smu.co_get_all(st['slots']))}"
                + (f", Curve Shaper now {shaper_text(self.smu.shaper_read())}" if st["live"] else ""))

    def after(self, st):
        if st["phase"] == "enter":
            self.log("ENTER IN THE BIOS: " + table_text(st) + ". Then reboot and run: sudo gratwanderung-tune curve verify")
        super().after(st)

    def step(self, st):
        if st["phase"] == "search":
            self.search_step(st)
        elif st["verify"]["stage"] == "run":
            self.verify_run(st)
        elif st["verify"]["stage"] == "cores":
            self.verify_core(st)
        elif st["verify"]["stage"] == "locate":
            self.locate_step(st)
        else:
            self.diagnose_step(st)

    # -------------------------------------------------- crashes

    def charge_crash(self, st, t, hint, boot=()):
        logged, more = self.logged_core(st, t)
        hint += more
        why = "machine crashed (reboot)" + hint
        kind, values = t["kind"], values_name(st)
        core = crash_core(st, boot, t.get("slow_poll", False))[0]       # a per-core machine check names its core
        if core is None:
            core = logged
        if kind == "band":
            up = self.core_result(st, t["band"], t["core"], t["value"], t["level"], False, why, load=t.get("load"),
                                  hot=t.get("hot"))
            self.log(f"CRASH during core {t['core']} at {t['value']:+d} in band {self.band_name(st, t['band'])}: "
                     f"{up or self.means(t['value'])}{hint}")
        elif kind == "allcore":
            self.log(f"CRASH during the all-core test of band {self.band_name(st, t['band'])}{hint}")
            self.log(record_allcore(st, t["band"], False, core))
        elif kind == "verify":
            run = runlog.crashed_run(self.ctx.paths.logdir, t.get("t", 0))
            self.log(f"CRASH during the verification{hint}")
            self.log(record_verify(st, False, core, busy_clock(st, core, run and run["log"])))
        elif kind in ("core", "locate") and t.get("load") == HEAT:
            self.log(f"CRASH while all cores were loaded with {values}, before a test of core {t['core']}{hint}")
            self.log(record_verify(st, False, core))
        elif kind == "core":
            self.log(f"CRASH while core {t['core']} was tested alone with {values}{hint}")
            self.log(record_core_alone(st, t["core"], False, t.get("load")))
        elif kind == "locate":
            self.log(f"CRASH while core {t['core']} was tested inside the window of {self.band_name(st, t['band'])} with "
                     f"{values}{hint}")
            self.log(record_locate(st, t["band"], False))
        else:
            self.log(f"CRASH while band {self.band_name(st, t['band'])} was tested alone with {values}{hint}")
            text = record_diagnosis(st, t["band"], False, core)
            if text:
                self.log(text)

    @staticmethod
    def band_name(st, b):
        return band_of(st, b).name

    @staticmethod
    def means(d):
        return f"the band needs more than {d:+d}"

    @staticmethod
    def core_result(st, b, k, d, level, passed, why, m=None, load=None, hot=False):
        """One test of a core into its history and the search. hot: it failed in a storm on a hot
        CPU (loads.first_to_fail). Returns the text for the log when the failure raised the core's CO."""
        st["bandstate"][b]["cores"][k]["history"].append(
            {"value": d, "ok": passed, "kind": level, "why": why, "load": load,
             **({"hot": True} if hot and not passed else {}), **(m or {})})
        return record_core(st, b, k, d, level, passed)

    # -------------------------------------------------- running a test

    def problem(self, st, values, watch, groups, results, core=None):
        """Why a result does not count, or None: suspend, changed CO or Curve Shaper, window not held, or a clock above
        it. groups: the CPUs with their window (window_groups). core: the one core that was tested, whose clocks the engine
        read."""
        bad = watch.problem() or self.co_changed(st, values) or self.table_changed(st)
        if bad:
            return bad
        for cpus, band in groups:
            bad = self.windows.held(cpus, band.lo_khz, band.hi_khz)
            if bad:
                return bad
        if groups:
            band = clock_band(st, groups, core)
            for r in results:
                clocks = runlog.clock_samples(r.log)
                over = above_window(clocks, band)
                if over:
                    return (f"the clock was above the window {band.text()} in {len(over)} of {len(clocks)} s of the "
                            f"{r.segment} segment (up to {max(over):.2f} GHz)")
        return None

    def run_window(self, st, band, cpus, values, run, core=None, join=False):
        """Window on, run(), problem check, window off. Returns (result, measured, problem). The window is this band's, on
        a CPU with windows for each CCD every CCD's own (window_groups). core: the one core that run() tests. join: the
        window is the join step's."""
        watch = SuspendWatch(self.ctx.system)
        groups = window_groups(st, band, cpus, join)
        try:
            for own, window in groups:
                self.windows.set(own, window.lo_khz, window.hi_khz)
            results = run()
            # the join step runs on all CPUs, so its clock is that of the fastest one, as in any run on all cores
            bad = self.problem(st, values, watch, groups, results, None if join else core)
        finally:
            self.windows.restore()
        r = results[-1]
        return r, measured(results), bad

    def record_test(self, st, kind, **what):
        """Recorded (with fsync) before the values are written: a crash, also one inside the write, is charged to this test."""
        st["testing"] = {"kind": kind, **what, "boot": self.ctx.system.boot_id(), "t": self.ctx.system.time(),
                         "slow_poll": self.slow_poll()}
        self.save(st)

    def run_allcore(self, st, b, values, tag):
        """All cores together inside band b's window: as run_window()."""
        def run():
            r = self.engine.cpu(allcore_minutes(st, b) * 60, tag, phases=ALLCORE_PHASES, stop_on_error=True)
            r.segment = "allcore"
            return [r]
        return self.run_window(st, band_of(st, b), all_cpus(st), values, run)

    def run_parts(self, st, k, parts, where, tag):
        """The parts of a test of core k, until one fails. where: for the reason of a failure; tag: for the engine's logs."""
        out = []
        for load, minutes in parts:
            st["testing"]["load"] = load.name           # a crash is this load's
            self.save(st)
            r = load.run(self.engine, minutes * 60, f"{tag}-core{k}-{load.name}", st["cpus"][k])
            out.append(r)
            if not r.passed:
                r.why = f"{r.why} (load {load.name}, {where})"
                break
        return out

    def search_step(self, st):
        a = advance(st)
        if a["kind"] == "settled":      # a band ended where every core is at CO 0: no all-core test
            self.save(st)
            self.log(a["text"])
        elif a["kind"] == "allcore":
            self.allcore_step(st, a["band"], a["G"])
        else:
            self.core_step(st, a["band"], a["core"], a["value"], a["level"])

    def allcore_step(self, st, b, g):
        """All cores together in band b at the offset that every core has passed."""
        band, bs, values = band_of(st, b), st["bandstate"][b], offset_values(st, b, g)
        self.record_test(st, "allcore", band=b)
        self.put_trial(st, b, g, values)
        self.log(f"ALL CORES band {band_text(st, b)} at offset {g:+d}: CO {fmt(values)} for {allcore_minutes(st, b):g} min")
        r, m, bad = self.run_allcore(st, b, values, f"{band.name.lower()}-allcores")
        if not self.counted(st, r, f"all-core test of band {band.name}", bad):
            return
        note_temp(bs, m)
        if not r.passed:
            self.log(f"FAIL all cores in band {band.name}: {r.why}")
        self.log(record_allcore(st, b, r.passed, failed_core(st, r)))
        self.save(st)
        self.restore(st)

    def core_step(self, st, b, k, d, level):
        """Core k in band b at offset d: the light load (loads.GENTLE), the storms, each right after a load on all cores, then
        the other loads. The storms count by their temperature (runtime.HotStorms)."""
        band, bs = band_of(st, b), st["bandstate"][b]
        history = bs["cores"][k]["history"]
        hot, parts = band_hot(st, level), test_parts(st, level, history)
        free = join_band(st, b) if joins(st, b, d) else None
        values = test_values(st, b, k, d)
        name = "long" if level == search.CONFIRM else "short"
        what = f"core {k} at {d:+d} in band {band.name}"
        free_from = free and clock_band(st, window_groups(st, free, all_cpus(st), join=True), k).lo_khz / 1000
        self.log(f"BAND {band_text(st, b, k)} core {k} offset {d:+d} (CO {values[k]:+d}), {name} test, "
                 f"{core_test_minutes(st, level, b, d):g} min: {len(hot)} storm{'s' if len(hot) != 1 else ''} on a hot CPU, then "
                 f"the other loads" + (f", then {join_minutes(st, level):g} min of the join step (this core busy, the others on "
                                       f"and off together) at free clocks from {free_from:.0f} MHz up" if free else ""))
        seen = {}

        def leg(parts, hot=False, quiet=True, window=band):
            """Some parts of the test. The values are written again: the load on all cores had its own. Returns (result, why it
            does not count or None)."""
            self.record_test(st, "band", band=b, core=k, value=d, level=level, **({"hot": True} if hot else {}))
            self.put_trial(st, b, d, values, quiet=quiet)
            where = f"band {band.name}" + (", hot" if hot else "") + ("" if window is band else ", free clocks")
            r, m, bad = self.run_window(st, window, all_cpus(st), values,      # the whole CPU: the table's values are for it
                                        lambda: self.run_parts(st, k, parts, where, band.name.lower()),
                                        core=k, join=window is not band)
            seen.update({**m, **{x: max(seen[x], m[x]) for x in ("tctl", "fmax") if x in seen and x in m}})
            r.hot = hot
            return r, bad

        def join():
            return leg([(ld.JOIN, join_minutes(st, level))], window=free)

        r, bad = leg([(ld.GENTLE, ld.GENTLE_S / 60)], quiet=False)
        first = free and ld.failed_last(history) == ld.JOIN.name       # what failed the core last comes first: it fails fast
        if first and not bad and r.passed:
            r, bad = join()
        storms = HotStorms(len(hot), check=st.get("heat_crashes", 0) < HEAT_CRASHES)
        while not bad and r.passed and storms.more():
            self.drop_trial(st, heat_values(st["base"]))
            self.heat(st, heat_values(st["base"]), before=f"{what}, {name} test", core=k)
            r, bad = leg([hot[len(storms.temps) % len(hot)]], hot=True)
            if not bad and r.passed:
                storms.add(storm_temp(r))
        if not bad and r.passed:
            r, bad = leg(parts)
        if free and not first and not bad and r.passed:
            r, bad = join()
        if storms.text():
            self.log(f"{what}: {storms.text()}")
        if not self.counted(st, r, what, bad):
            return
        note_temp(bs, seen)
        up = self.core_result(st, b, k, d, level, r.passed, r.why, seen, r.segment, hot=r.hot)
        self.save(st)
        self.log(f"{'PASS' if r.passed else 'FAIL'} {what}" + ("" if r.passed else f": {r.why}; {up or self.means(d)}"))
        self.restore(st)

    # -------------------------------------------------- the table itself: written at runtime, then in the BIOS (no SMU write)

    def verify_run(self, st):
        p, cores, tests = st["params"], len(st["result"]["co"]), plan.built_in("zen5")
        self.record_test(st, "verify")
        self.put_table(st)
        self.log(f"VERIFY round {st['verify']['round']}: {values_name(st)} {table_text(st)}, all cores: every kind of work in "
                 f"turn, each from idle, then "
                 + ", then ".join(f"the {plan.title(t)} ({plan.what(t)})" for t in plan.all_core_tests(tests))
                 + f", then {p['verify_hours']:g} h of all phases")

        def run():
            r = ld.sweep(self.engine, "verify", plan.test(tests, "final")["rounds"])
            for t in plan.all_core_tests(tests):
                if r.passed:
                    r = ld.all_cores(self.engine, "verify", plan.minutes(t, cores), t)
            return [r if not r.passed else self.engine.cpu(p["verify_hours"] * 3600, "verify", phases=VERIFY_PHASES,
                                                           stop_on_error=True)]
        r, m, bad = self.run_window(st, None, None, st["result"]["co"], run)
        if not self.counted(st, r, "verification", bad):
            return
        if not r.passed:
            self.log(f"FAIL verification: {r.why}")
        core = failed_core(st, r)
        self.log(record_verify(st, r.passed, core, busy_clock(st, core, r.log)))
        self.save(st)

    def hot_test(self, st, k, parts, band, tag):
        """Core k on a hot CPU with the table in effect: before each part all cores are loaded for HEAT_S at their
        free-running clocks, a test of the table too; then the part runs on the core at once, inside the band's window when
        one is given. Nothing is written between them (docs/METHOD.md). Returns (the result that ended it, why it does not
        count or None, whether all cores were loaded then)."""
        values = st["result"]["co"]
        cpus = all_cpus(st) if band else None
        where = f"inside the window of {band.name}" if band else "free-running clocks"
        self.heat_lifted = self.heat_baseline = None    # nothing is written here: the load on all cores is at the table's values

        def heat():
            r = self.load_all_cores()
            if not r.passed:
                r.why = f"{r.why} (all cores loaded before a test of core {k})"
            return [r]
        storms = HotStorms(len(parts))              # they count by the temperature they ran at (runtime.HotStorms)
        while storms.more():
            part = parts[len(storms.temps) % len(parts)]
            st["testing"]["load"] = HEAT            # a crash now is not this core's
            self.save(st)
            r, _, bad = self.run_window(st, None, None, values, heat)
            if bad or not r.passed:
                return r, bad, True
            r, _, bad = self.run_window(st, band, cpus, values,
                                        lambda part=part: self.run_parts(st, k, [part], f"{where}, hot", tag), core=k)
            if bad or not r.passed:
                return r, bad, False
            storms.add(storm_temp(r))
        if storms.text():
            self.log(f"core {k}, {where}: {storms.text()}")
        return r, bad, False

    def verify_core(self, st):
        """One core alone without a frequency window: from idle to its highest clock and back, through every band."""
        v = st["verify"]
        k = verify_cores(st)[v["pos"]]
        hot, parts = ld.hot_parts(HOT_CYCLES), test_parts(st, "alone")
        self.record_test(st, "core", core=k)
        self.put_table(st)
        self.log(f"CORE ALONE {k} with {values_name(st)} at its free-running clocks: {len(hot)} storms of {HOT_MINUTES:g} min, "
                 f"each after {HEAT_S} s of load on all cores, then {sum(m for _, m in parts):g} min of the other loads")
        r, bad, allcores = self.hot_test(st, k, hot, None, "verify")
        if not bad and r.passed:
            r, _, bad = self.run_window(st, None, None, st["result"]["co"],
                                        lambda: self.run_parts(st, k, parts, "free-running clocks", "verify"))
        self.end_hot_test(st, r, bad, allcores, f"core {k} alone",
                          lambda: record_core_alone(st, k, r.passed, None if r.passed else r.segment))

    def end_hot_test(self, st, r, bad, allcores, name, record):
        """Counts the result of hot_test(). record(): the policy's part when the core itself was tested; a text for the log."""
        if not self.counted(st, r, name, bad):
            return
        if allcores:
            self.log(f"FAIL all cores: {r.why}")
            self.log(record_verify(st, False, failed_core(st, r)))
        else:
            self.log(f"{'PASS' if r.passed else 'FAIL'} {name}" + ("" if r.passed else f": {r.why}"))
            text = record()
            if text:
                self.log(text)
        self.save(st)

    def locate_step(self, st):
        """The core that failed alone, inside one band's window (the whole CPU, as in the search): the load that failed it,
        or the first hot storm, on a hot CPU as before."""
        v = st["verify"]
        k, b = v["core"], ORDER[v["pos"]]
        band = band_of(st, b)
        load = ld.named(v.get("load")) or ld.HOT[0]
        self.record_test(st, "locate", core=k, band=b)
        self.put_table(st)
        self.log(f"CORE {k} IN BAND {band_text(st, b, k)} with {values_name(st)}: {LOCATE_CYCLES} times {HOT_MINUTES:g} min of "
                 f"{load.name}, each after {HEAT_S} s of load on all cores")
        r, bad, allcores = self.hot_test(st, k, [(load, HOT_MINUTES)] * LOCATE_CYCLES, band, f"locate-{band.name.lower()}")
        self.end_hot_test(st, r, bad, allcores, f"core {k} in band {band.name}", lambda: record_locate(st, b, r.passed))

    def diagnose_step(self, st):
        v = st["verify"]
        b = suspects(st)[v["pos"]]
        band = band_of(st, b)
        self.record_test(st, "diagnose", band=b)
        self.put_table(st)
        self.log(f"BAND ALONE {band_text(st, b)} with {values_name(st)}, all cores, {allcore_minutes(st, b):g} min"
                 + ("" if v["stage"] == "bands" else " (all cores together failed)"))
        r, _, bad = self.run_allcore(st, b, st["result"]["co"], f"verify-{band.name.lower()}")
        if not self.counted(st, r, f"band {band.name} alone", bad):
            return
        self.log(f"{'PASS' if r.passed else 'FAIL'} band {band.name} alone" + ("" if r.passed else f": {r.why}"))
        text = record_diagnosis(st, b, r.passed, failed_core(st, r))
        if text:
            self.log(text)
        self.save(st)


def failed_core(st, r):
    """The core that the failure of a test on all cores names, or None: a machine check of its own bank, else the engine."""
    if r.passed:
        return None
    return named_core(st, r.mce_cpus) if r.mce_cpus else core_of_cpu(st, r.cpu)


def busy_clock(st, core, log):
    """The lowest clock of the core that failed, in kHz, where the engine's log tells it (runlog.busy_clock_khz); else None."""
    return None if core is None else runlog.busy_clock_khz(log, st["cpus"][core])


def measured(results):
    """The highest Tctl and clock and the last units/s the engine reported, for the log and `status`."""
    out = {}
    for r in results:
        st = r.status or {}
        smax = st.get("sensors_max") or {}
        for key, name in (("tctl", "tctl"), ("fmax_ghz", "fmax")):
            if isinstance(smax.get(key), (int, float)):
                out[name] = max(out.get(name, 0), smax[key])
        ups = (st.get("cpu") or {}).get("units_per_s")
        if ups:
            out["units_per_s"] = ups
    return out


def note_temp(bs, m):
    if "tctl" in m:
        bs["tctl_max"] = max(bs["tctl_max"] or 0, m["tctl"])
