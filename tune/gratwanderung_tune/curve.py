# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The `curve` commands: `curve start` (the Curve Shaper stage on top of the CO search's result), `curve verify`,
`curve probe`, and the stage's status. The CO search is co.py; the stage's service is shaper.py."""

import argparse
import time

from . import co, conditions, freqwin, hardware, options, plan, search
from . import loads as ld
from .freqwin import BOOST, Band
from .runtime import (
    check_conditions,
    check_resume,
    check_same_machine,
    heat_lines,
    heating,
    memory_lines,
    resume_runtime,
    timer_text,
    warn_no_watchdog,
)
from .shaper import HEAT
from .shaper_policy import (
    ALLCORE_AGAIN_MINUTES,
    BETWEEN,
    DEFAULTS,
    FIXED,
    KIND,
    ORDER,
    SETTLES,
    SHOWN,
    TESTS,
    VERIFY_TESTS,
    allcore_minutes,
    alone_minutes,
    band_of,
    band_range,
    begin_from,
    begin_verify,
    ccd_lines,
    check_base,
    core_test_minutes,
    high_text,
    join_minutes,
    locate_minutes,
    suspects,
    table_text,
    values_name,
    verify_cores,
)
from .smu import GRANITE_RIDGE, SHAPER_MAX, ccd_groups, fmt, shaper_rows, shaper_text
from .state import TuneError, claim_series, co_written, series_running
from .watch import Row, Section

HEAT_NOTE = ("The search finds values for the temperature it runs at. Warm the room and reduce the cooling as far "
             "as is safe for the hardware, and keep it that way until the search ends. The tool does not change "
             "fans.")
BIOS_NOTE = ("In the BIOS the Curve Optimizer and every field of the Curve Shaper must be 0 until the stage says that its "
             "table is ready for it.")


# What `curve start` can set for the stage: the option of each parameter.
OPTIONS = {"range": "--range", "points": "--points", "band_minutes": "--band-minutes", "core_minutes": "--band-core-minutes",
           "loads": "--loads"}


def stage_settings(a, kept):
    """These parameters as the start command gives them, else as in `kept`."""
    given = {"range": a.range, "points": a.points, "band_minutes": a.band_minutes, "core_minutes": a.band_core_minutes,
             "loads": None if a.loads is None else ld.parse(a.loads)}
    return {name: kept[name] if v is None else v for name, v in given.items()}


def check_stage(wanted, smu, windows, engine, out, sysfs=None, sleep=time.sleep, live_check=None, points_check=None):
    """Checks that the stage can run on this machine with these stage_settings(), and returns its options: amd-pstate, bands that
    fit the CPU, and windows that hold under load (the probe, about 30 s). live_check(smu): whether the table can be written and
    read back at runtime here (cli.App.table_check, about 40 s). points_check(smu): where it can, and --points gives none, the
    points of this CPU as measured (cli.App.stage_points: once per CPU, some minutes), or None."""
    why = windows.problem()
    if why:
        raise TuneError(f"the Curve Shaper stage cannot run here: {why}. The CO search (sudo gratwanderung-tune co "
                        f"start) can, and its result can be used alone")
    bands = windows.bands(wanted["points"])
    if not 1 <= wanted["range"] <= 50 or wanted["band_minutes"] < 1 or wanted["core_minutes"] < 1:
        raise TuneError("check --range (1..50), --band-minutes and --band-core-minutes (1 or more)")
    out("checking that the frequency windows hold under load (about 30 s):")
    if not windows_hold(windows, bands, engine, out, sysfs, sleep):
        raise TuneError("the frequency windows did not hold on core 0 (see above), so the stage cannot test a "
                        "band of the Curve Shaper here. The CO search (co start) can run, and its result can be used alone; "
                        "report the lines above")
    live = live_check is not None and wanted["range"] <= SHAPER_MAX and live_check(smu)
    measured = points_check(smu) if live and wanted["points"] is None and points_check is not None else None
    ccd = None
    if measured and isinstance(measured[0], list):          # four for each CCD (points.per_ccd)
        ccd = ccd_windows(windows, measured, engine, out, sysfs, sleep)
        if ccd:
            bands = windows.bands([min(c["points"][t] for c in ccd) for t in range(4)])
    elif measured:
        bands = windows.bands(measured)
    # the points as they are used: without --points the measured ones, else those for this CPU's maximum (freqwin.default_points)
    return {**wanted, "points": [b.point_mhz for b in bands[:4]], "live": live, "bands": [b.to_json() for b in bands],
            **({"ccd": ccd} if ccd else {})}


def ccd_windows(windows, measured, engine, out, sysfs, sleep):
    """The stage's windows on a CPU whose CCDs have different points (measured: four for each CCD): for each CCD its logical
    CPUs, its points and its five bands, from its own maximum clock. None when they cannot be used: the stage then has one
    set of windows with the assumed points, as before there were windows for each CCD, and says so.

    The bands that stand for the whole CPU (the names, the status, what the policy reads) take the lowest of each point.
    The mechanism was probed on the first core. Every further CCD's own windows are probed on its first core, since
    nothing else has held its CPUs in a window yet. A window above what those cores reach counts there (freqwin.probe)."""
    groups = ccd_groups(sysfs)
    try:
        each = []
        for pts, g in zip(measured, groups, strict=True):
            bands = freqwin.make_bands(pts, *windows.range_khz(g[0][0]))
            each.append({"cpus": sorted(c for cpus in g for c in cpus), "points": list(pts),
                         "bands": [b.to_json() for b in bands]})
        for n, g in enumerate(groups[1:], 1):
            out(f"checking that the frequency windows of CCD {n} hold under load (cpus {g[0]}, about 30 s):")
            if not freqwin.probe(windows, [Band.from_json(b) for b in each[n]["bands"]], g[0],
                                 lambda cpu, s: engine.load_cpu(cpu, s, tag="window-probe"), out, sleep, reach=True):
                raise TuneError(f"the frequency windows of CCD {n} did not hold (see above)")
    except (TuneError, ValueError) as e:
        out(f"  no windows for each CCD ({e}): the search keeps one set of windows, with the assumed points")
        return None
    return each


def windows_hold(windows, bands, engine, out, sysfs, sleep):
    """The frequency windows under load, on core 0 (freqwin.probe)."""
    return freqwin.probe(windows, bands, ccd_groups(sysfs)[0][0], lambda cpu, s: engine.load_cpu(cpu, s, tag="window-probe"), out,
                         sleep)


def resume(ctx, open_smu, st, a, launch, machine, sysfs):
    """`curve start` on a stage that is under way."""
    if st["phase"] != "verify" and st.get("tests") != TESTS:
        raise TuneError("this stage was begun by a version with other tests of a core, and what passed under those proves "
                        "less: start it over with --fresh (the CO search's result stays). Nothing was changed.")
    p = st["params"]
    options.refuse_changes("Curve Shaper stage", "curve start --fresh",
                           {OPTIONS[name]: v != p[name] for name, v in stage_settings(a, p).items()})
    _, _, accept = check_resume(ctx, open_smu, st, a, machine, sysfs, "Curve Shaper stage", "curve start", ctx.log(KIND))
    resume_runtime(ctx, KIND, st, launch, what="Curve Shaper stage", edit=accept, changed=bool(accept))


def curve_start(ctx, open_smu, engine, windows, a, launch, watchdog_available, out, probe_kw=None, live_check=None,
                points_check=None):
    """`curve start`: resumes a stage that is under way; else begins one from a finished CO search; else the CO search runs
    first (started or resumed here) and hands over. --fresh starts the stage over and never discards a CO search (`co start
    --fresh` does). live_check: as check_stage()."""
    co.check_options(a)
    store, log = ctx.store, ctx.log(KIND)
    sysfs = (probe_kw or {}).get("sysfs")
    sleep = (probe_kw or {}).get("sleep", time.sleep)
    m = hardware.machine(ctx.system, sysfs)
    hardware.refuse_notebook(m)
    if m.platform is not GRANITE_RIDGE:
        raise TuneError(f"the Curve Shaper exists on Ryzen 9000 only; this CPU is {m.platform.name}. The CO search is "
                        f"the whole method here: sudo gratwanderung-tune co start")

    def load(kind):
        try:
            return store.load(kind)
        except TuneError:
            if not a.fresh:
                raise
            return None
    co_st, st = load(co.KIND), load(KIND)
    if a.fresh and series_running(KIND, st) and store.active() == KIND and not store.stopping():
        raise TuneError("the Curve Shaper stage is running; stop it first (sudo gratwanderung-tune stop), then start "
                        "again with --fresh")
    co_done = bool(co_st) and co_st["phase"] == "done"
    for_co = [option for option, v in (("--plan", a.plan), ("--floor", a.floor), ("--margin", a.margin),
                                       ("--known-fail", a.known_fail)) if v is not None]
    if for_co and co_done:
        raise TuneError(f"{', '.join(for_co)}: for the CO search only, and that one is finished. Leave it out, or start the "
                        f"search over with `sudo gratwanderung-tune co start --fresh`. Nothing was changed.")

    def check(wanted):
        return lambda smu: check_stage(wanted, smu, windows, engine, out, sysfs, sleep, live_check, points_check)

    out(HEAT_NOTE)
    out(BIOS_NOTE)
    if series_running(KIND, st) and not a.fresh:
        resume(ctx, open_smu, st, a, launch, m, sysfs)
        return
    if st and not a.fresh:
        raise TuneError(f"the Curve Shaper stage has a result already (phase {st['phase']}); see gratwanderung-tune "
                        f"status. --fresh starts the stage over (the CO search's result stays)")
    if co_done:
        check_base(co_st["result"])
        check_same_machine(co_st, m, sysfs, "CO search", "co start")
        smu = open_smu(log)
        now, other = check_conditions(ctx, co_st, smu, sysfs, a, "CO search", log)
        stage2 = check(stage_settings(a, DEFAULTS))(smu)
        claim_series(store, KIND)
        store.set_stop(False)
        begin_from(ctx, co_st, stage2, now=now if other else None)
        hardware.note_unconfirmed(m, log)
        warn_no_watchdog(log, watchdog_available)
        launch()
        return
    # The CO search hands over to the stage. Its own options apply; --fresh and --loads are the stage's, not its.
    out("No finished CO search: it runs first, and the Curve Shaper stage follows it in the same run.")
    co_a = argparse.Namespace(**{**vars(a), "fresh": False, "cores": None, "final_only": False, "loads": None})
    waiting = co_st["params"]["stage2"] if series_running(co.KIND, co_st) else None       # the stage that follows it already
    wanted = stage_settings(a, waiting or DEFAULTS)
    as_before = waiting and wanted == {name: waiting[name] for name in wanted}
    if waiting and waiting.get("ccd") and a.points is None:
        # Its points are the lowest of each CCD's, which stand for the whole CPU: taken as given, they would make one set
        # of windows that fits no CCD. Without points the check judges the kept readings again, for each CCD.
        wanted["points"] = None
    co.start(ctx, open_smu, engine, co_a, launch, watchdog_available, probe_kw,
             precheck=None if as_before else check(wanted))


def curve_verify(ctx, open_smu, a, launch, sysfs=None):
    """`curve verify`: after the table was entered in the BIOS and the machine rebooted. A verified table is tested again."""
    store = ctx.store
    log = ctx.log(KIND)
    if a.final_hours is not None and a.final_hours < 0.1:
        raise TuneError("--final-hours must be 0.1 or more")
    st = store.load(KIND)
    if st and st["phase"] == "table":
        raise TuneError("the table is not ready for the BIOS: it is still tested and raised while it is written at runtime "
                        "(gratwanderung-tune status; `sudo gratwanderung-tune curve start` resumes that after a stop)")
    if not st or not st.get("result") or st["phase"] not in ("enter", "verify", "done"):
        raise TuneError("nothing to verify: `curve verify` follows a finished Curve Shaper stage (gratwanderung-tune "
                        "status)")
    if st["phase"] == "verify" and store.active() == KIND and not store.stopping():
        raise TuneError("the verification is running (gratwanderung-tune status)")
    smu = open_smu(log)
    now, _ = check_conditions(ctx, st, smu, sysfs, a, "Curve Shaper stage", log)
    got = smu.co_get_all(st["slots"])                 # read-only
    want = st["result"]["co"]
    if got != want:
        raise TuneError(f"the CO in effect {fmt(got)} is not the result {fmt(want)}. Enter the table in the BIOS "
                        f"({table_text(st)}), reboot, then run this again")
    if co_written(ctx.paths, ctx.system.boot_id()):
        raise TuneError("a CO value was written at runtime since this boot (a search, `co set` or `rank`). After that "
                        "a test does not show what the BIOS values do alone, with a Curve Shaper table least of all. "
                        f"Enter the table in the BIOS ({table_text(st)}), reboot, then run this again")
    bios_table = check_table(st, smu, a.table_entered, log) if st["live"] else None
    claim_series(store, KIND)
    store.set_stop(False)
    with ctx.lock:
        st = store.load(KIND)
        if a.final_hours is not None:
            st["params"]["verify_hours"] = a.final_hours
        if st["phase"] == "done":     # a verified table is tested again: this verification has its own rounds
            st["verify"]["round"] = 1
            st["verify"].pop("located", None)
        if st["phase"] != "verify":
            begin_verify(st)          # from its first part; an interrupted verification goes on where it was
        st["phase"] = "verify"
        conditions.accept(st, now)
        st.pop("note", None)
        st["bios"] = True             # from here on the BIOS holds the values under test: no SMU write
        st["bios_table"] = bios_table
        st["testing"] = None
        st["not_tested"] = st["ignored"] = 0
        st["memory_errors_seen"] = len(st.get("memory_errors") or [])      # the count begins again (runtime.memory_suspect)
        store.save(KIND, st)
    log(f"verification of the BIOS values starts: {table_text(st)}; every core alone for {alone_minutes(st):g} min, on a "
        f"hot CPU first, then about {all_cores_minutes(st):g} min with all cores, then every "
        f"band alone")
    launch()


def check_table(st, smu, entered, log):
    """The Curve Shaper in effect, which has to be the result: no test would find a field that was forgotten in the BIOS.
    That the SMU shows a table from the BIOS as it shows one written at runtime is likely, not proven: `entered`
    (--table-entered) goes on with another one."""
    want, got = shaper_rows(st["result"]["cs"]), smu.shaper_read()
    if got != want:
        text = f"the Curve Shaper in effect is {shaper_text(got)}, the result is {shaper_text(want)}"
        if not entered:
            raise TuneError(f"{text}. Enter the table in the BIOS, the same value in all three temperature columns of a band, "
                            f"reboot, then run this again. If the BIOS does show these values, the SMU does not report them "
                            f"on this machine: add --table-entered")
        log(f"{text}; --table-entered: the BIOS shows the result, so the verification goes on")
    return got


def curve_probe(windows, engine, points, out, sysfs=None, sleep=time.sleep):
    why = windows.problem()
    if why:
        raise TuneError(f"frequency windows are not available here: {why}")
    bands = windows.bands(points)
    out(f"frequency windows on core 0 (cpus {ccd_groups(sysfs)[0][0]}) under load, {freqwin.PROBE_LOAD_S} s per band:")
    ok = windows_hold(windows, bands, engine, out, sysfs, sleep)
    out("every window held: the Curve Shaper stage can run here" if ok else
        "NOT every window held: the stage cannot test the bands of the Curve Shaper on this machine")
    return ok


def all_cores_minutes(st):
    tests, cores = plan.built_in("zen5"), len(st["result"]["co"])
    return (ld.sweep_minutes(plan.test(tests, "final")["rounds"]) + st["params"]["verify_hours"] * 60
            + sum(plan.minutes(t, cores) for t in plan.all_core_tests(tests)))


def verify_lines(st, boot_id, now=None):
    """The progress of `curve verify` for the status: its parts in their order, and about how long the rest takes. After a
    failure only the search for the band is left of the round (stage `locate` or `diagnose`)."""
    v, t = st["verify"], st.get("testing")
    stage, pos = v["stage"], v["pos"]
    here = "next" if not t else "testing" if t.get("boot") == boot_id else "crashed"
    order, held = verify_cores(st), v["held_before"]
    bands = [band_of(st, b).name for b in ORDER]
    failed = [band_of(st, b).name for b in v["failed"]]
    passed = v["passed"]

    def row(names, reached):
        """reached: None before this part; else the position in it, or the number of names when it is over."""
        marks = ["-" if reached is None or i > reached else here if i == reached else "FAILED" if x in failed else "ok"
                 for i, x in enumerate(names)]
        return "   ".join(f"{x} {mark}" for x, mark in zip(names, marks, strict=True))

    def left_of(part, minutes):
        return 0 if part in passed else sum(minutes[pos if stage == part else 0:])

    alone = suspects(st)            # in `diagnose` only the bands that can have failed
    hour, core, band = all_cores_minutes(st), alone_minutes(st), [allcore_minutes(st, b) for b in alone]
    if stage == "locate":
        left, step = (len(bands) - pos) * locate_minutes(), locate_minutes()
    elif stage == "diagnose":
        left, step = sum(band[pos:]), band[pos]
    else:
        left = left_of("cores", [core] * len(order)) + left_of("run", [hour]) + left_of("bands", band)
        step = {"cores": core, "run": hour}.get(stage, band[pos] if stage == "bands" else 0)
    if here == "testing":
        left -= min(step, max(0, (time.time() if now is None else now) - t["t"]) / 60)
    h, m = divmod(max(1, round(left)), 60)
    why = {"locate": f" to find the band that failed core {v.get('core')}", "diagnose": " to find the band that failed"}
    title = "TEST OF THE TABLE, written at runtime" if st["phase"] == "table" else "VERIFICATION"
    out = [f"{title}, round {v['round']}: about {f'{h} h {m:02d} min' if h else f'{m} min'} left"
           + why.get(stage, "" if failed else " if nothing fails")]

    def label(text):
        return f"   {text + ':':<31} "
    cores_row, hour_row = label(f"every core alone, {core:g} min each"), label(f"all cores together, {hour:g} min")
    each = f"{band[0]:g} min each" if len(set(band)) == 1 else f"{min(band):g} to {max(band):g} min"
    which = "every band" if len(alone) == len(ORDER) else f"{band_of(st, alone[-1]).name} to Max"
    bands_row = label(f"{which} alone, {each}")
    if stage == "locate":
        return out + [cores_row + f"core {v.get('core')} FAILED",
                      label(f"that core in every band, {locate_minutes():g} min each") + row(bands, pos)]
    if stage == "diagnose":
        return out + [hour_row + "FAILED", bands_row + row([band_of(st, b).name for b in alone], pos)]
    names = [str(k) for k in order]
    at = len(names) if "cores" in passed else pos if stage == "cores" else None
    return out + [cores_row + "   ".join([f"{k} ok" for k in sorted(held)] + ([row(names, at)] if names else [])),
                  hour_row + ("ok" if "run" in passed else here if stage == "run" else "-"),
                  bands_row + row(bands, len(bands) if "bands" in passed else pos if stage == "bands" else None)]


def testing_line(st, boot_id):
    t = st["testing"]
    if heating(t, boot_id):
        return heating(t, boot_id)

    def core_in_band():
        level = "long" if t["level"] == search.CONFIRM else "short"
        return f"core {t['core']} at {t['value']:+d} in band {band_of(st, t['band']).name} ({level} test)"

    def core_alone():
        if t.get("load") == HEAT:
            return f"all cores with {values_name(st)} (the load before a test of core {t['core']})"
        where = f"inside the window of {band_of(st, t['band']).name}" if t["kind"] == "locate" else "alone"
        return f"core {t['core']} {where} with {values_name(st)}" + (f" ({t['load']})" if t.get("load") else "")
    what = {"band": core_in_band,
            "allcore": lambda: f"all cores in band {band_of(st, t['band']).name} ({allcore_minutes(st, t['band']):g} min)",
            "verify": lambda: f"all cores with {values_name(st)}" if st["phase"] == "table" else "the verification",
            "core": core_alone,
            "locate": core_alone,
            "diagnose": lambda: f"band {band_of(st, t['band']).name} alone with {values_name(st)}"}[t["kind"]]()
    if t.get("boot") != boot_id:
        return f"crashed during {what} (counted at the next service start)"
    return f"testing {what} since {time.strftime('%H:%M', time.localtime(t['t']))}"


def verified(st):
    """True for a table that passed the verification as it is now, not an earlier, milder one."""
    return st["phase"] == "done" and st["verify"].get("tests") == VERIFY_TESTS


def passed_at_runtime(st):
    """For the status of a table that waits for the BIOS: what it passed before."""
    if not st.get("table_rounds"):
        return []
    return [f"This table passed every test when it was written at runtime (round {st['table_rounds']})."]


AGAIN = "passed an older, milder verification: run `sudo gratwanderung-tune curve verify` again"


def band_table(st):
    """The bands as columns and the cores as rows: the shaper values, how far each band is, and each core's last test in the
    band. At most 76 columns wide."""
    shown = [b for b in SHOWN if b not in BETWEEN or st.get(BETWEEN[b])]
    values = (st.get("result") or {}).get("cs") or st["cs"]
    states = [st["bandstate"][b] for b in shown]

    def row(name, cells):
        return f"{name:<10}" + "".join(f"{x:>9}" for x in cells)

    def each(text):
        """text(band state) of the bands searched so far, "-" for the others."""
        return [text(bs) if bs and "search" in bs else "-" for bs in states]

    def number(v):
        return "-" if v is None else f"{v:+d}"

    def passed(bs):
        s = bs["search"]
        return number(bs["G"] if bs["G"] is not None else None if s["pass"] == s["hi"] else s["pass"])

    def last(k):
        def text(bs):
            h = bs["cores"][k]["history"]
            if not h:
                return "-"
            level = "L" if h[-1]["kind"] == search.CONFIRM else "S"
            return f"{h[-1]['value']:+d} {'' if h[-1]['ok'] else 'X'}{level}"
        return text

    def together(bs):
        h = bs["allcore_history"]
        return "-" if not h else f"{h[-1]['value']:+d}{'' if h[-1]['ok'] else ' X'}"
    def tops(c):
        return [f"{Band.from_json(c[BETWEEN[b]] if b in BETWEEN else c['bands'][b]).hi_khz / 1000:.0f}" for b in shown]
    return [row("", [band_of(st, b).name for b in shown]),
            *([row(f"CCD {n} MHz", tops(c)) for n, c in enumerate(st["ccd"])] if st.get("ccd") else
              [row("up to MHz", [f"{band_of(st, b).hi_khz / 1000:.0f}" for b in shown])]),
            row("shaper", ["" if b in BETWEEN else number(values[b]) for b in shown]),
            row("passed", each(passed)),
            row("failed", each(lambda bs: number(bs["search"]["fail"]))),
            row("Tctl max", each(lambda bs: "-" if bs["tctl_max"] is None else f"{bs['tctl_max']:.0f} °C")),
            *[row(f"core {k}", each(last(k))) for k in range(len(st["base"]))],
            row("all cores", each(together)),
            "the last test of each core, and of all together: S short, L long, X failed"]


def raised_from(st):
    """For the lines with the CO: what the CO search had found, when this stage found a core's CO too low."""
    return "" if st["co_result"] == st["base"] else f", raised here from {fmt(st['co_result'])}"


def watch_sections(st, boot_id, now=None):
    head = [f"{st['phase']}   started {st['created'][:16]}{timer_text(st, now)}   crashes {st['crashes']}"]
    if st.get("note"):
        head.append(Row(f"note: {st['note']}", bad=True))
    if not st.get("result") or st["result"]["co"] != st["base"]:        # else the result below has these values
        head.append(f"CO result (base): {fmt(st['base'])}{raised_from(st)}")
    out = [Section("", head), Section("test", [testing_line(st, boot_id)] if st.get("testing") else [])]
    if st["phase"] in ("table", "verify"):
        out.append(Section("verification" if st["phase"] == "verify" else "test of the table",
                           verify_lines(st, boot_id, now)))
    if st.get("result"):
        what = {"table": "Not for the BIOS yet, being tested", "enter": "ENTER IN THE BIOS",
                "verify": "In the BIOS, being verified",
                "done": "Verified in the BIOS" if verified(st) else "Not verified"}
        rows = [f"{what.get(st['phase'], 'Result, not verified')}: {table_text(st)}"]
        if st["phase"] == "enter":
            rows += [*passed_at_runtime(st), "Then reboot and run: sudo gratwanderung-tune curve verify"]
        elif st["phase"] == "done" and not verified(st):
            rows.append("It " + AGAIN)
        out.append(Section("result", rows))
    return [*out, Section("bands", [Row(x, cut=True) for x in band_table(st)])]


def results(history, key, names):
    """Tests as "-26X -25ok(long)": names tells what follows a result, by the test's value for this key."""
    return " ".join(f"{h['value']:+d}{'ok' if h['ok'] else 'X'}{names.get(h.get(key), '')}" for h in history)


def allcore_row(bs):
    """The tests of all cores together in a band, also those of the table, as the last row of the band."""
    h = bs["allcore_history"]
    return [f"   all cores: {results(h, 'phase', {'table': '(table)', 'verify': '(BIOS)'})}"] if h else []


def window_text(st, b):
    """A band with its window for `status`; with windows for each CCD only its name: ccd_lines() has them."""
    return f"{band_of(st, b).name} (a window per CCD)" if st.get("ccd") else band_of(st, b).text()


def band_lines(st):
    """Every band with its value and the tests of its cores, for `status`."""
    out = []
    for b in SHOWN:
        bs = st["bandstate"][b]
        if b in BETWEEN and not bs:
            if st[BETWEEN[b]] and st["cs"][SETTLES[b]] is None:
                out.append(f"{window_text(st, b):<24} not yet: only needed if "
                           + ("High would be negative" if b == BOOST else "Med would be below High"))
            continue
        head = f"{window_text(st, b):<24}"
        if b == FIXED:
            out += [f"{head} shaper +0   not searched: the CO result was found at these clocks", *allcore_row(bs)]
            continue
        if bs is None:
            out.append(f"{head} not yet")
            continue
        if b not in BETWEEN and st["cs"][b] is not None:
            value = f"shaper {st['cs'][b]:+d}"
            if st["cs"][b] != bs["G"]:
                value += f" (its window holds {bs['G']:+d})"
        elif bs["G"] is not None:
            value = f"holds {bs['G']:+d}"
        else:
            s = bs["search"]
            value = f"passed {s['pass']:+d}, failed {'-' if s['fail'] is None else format(s['fail'], '+d')}"
        temp = "" if bs["tctl_max"] is None else f"   max Tctl {bs['tctl_max']:.0f} °C"
        out.append(f"{head} {value}{temp}")
        out += [f"   core {k}: {results(c['history'], 'kind', {search.CONFIRM: '(long)'})}"
                for k, c in enumerate(bs["cores"]) if c["history"]]
        out += allcore_row(bs)
    return out


def result_lines(st):
    """The table with what it is worth now, for `status`."""
    res = st["result"]
    what = {"table": "NOT for the BIOS yet: it is still tested, and raised if it fails",
            "verify": "in the BIOS, being verified", "enter": "enter in the BIOS",
            "done": "verified in the BIOS" if verified(st) else AGAIN}.get(st["phase"], "NOT for the BIOS: it did not pass")
    out = [f"RESULT, round {st['verify']['round']} ({what}):",
           f"  Curve Optimizer, per core 0..{len(res['co']) - 1}: {fmt(res['co'])}",
           "  Curve Shaper (the same value in all three temperature columns of a band):"]
    for b in ORDER[::-1]:
        bs = st["bandstate"][b]
        temp = "" if not bs or bs["tctl_max"] is None else f"   (tested up to Tctl {bs['tctl_max']:.0f} °C)"
        out.append(f"    {band_of(st, b).name:<5} {res['cs'][b]:+d}{temp}")
    if st["phase"] == "enter":
        out += [*passed_at_runtime(st), "Then reboot and run: sudo gratwanderung-tune curve verify"]
    return out


def status_lines(st, boot_id, now=None):
    p = st["params"]
    lo, hi = band_range(st)
    out = [f"Curve Shaper stage: {st['phase']}   started {st['created']}{timer_text(st, now, 19)}   crashes: {st['crashes']}"
           + (f"   note: {st['note']}" if st.get("note") else ""),
           f"settings: offsets {lo:+d} to {hi:+d} (shaper range +-{p['range']}), verification {p['verify_hours']:g} h",
           f"tests in a band, with the loads {', '.join(p['loads'])}: per core {core_test_minutes(st, search.PROBE):g} min short "
           f"to find its value, {core_test_minutes(st, search.CONFIRM):g} min long to prove it, each begun on a hot CPU, then "
           f"all cores {p['band_minutes']:g} min (at least {ALLCORE_AGAIN_MINUTES:g} once they have failed in the band)",
           *(["the search writes the Curve Shaper itself for every test, on top of the CO result",
              f"above Med's point a value below 0 also takes the join step (the core busy, the others on and off together), "
              f"at free clocks: {join_minutes(st, search.PROBE):g} min short, {join_minutes(st, search.CONFIRM):g} min long"]
             if st["live"] else []),
           *ccd_lines(st),
           f"CO result (base): {fmt(st['base'])}   of the CO search started {st['base_from']}{raised_from(st)}", ""]
    if st["phase"] in ("table", "verify"):
        out += [*verify_lines(st, boot_id, now), "", "the search before it (finished):"]
    out += band_lines(st)
    if st["phase"] == "search":
        out += ["", high_text(st)]
    if st.get("testing"):
        out += ["", testing_line(st, boot_id)]
    if st.get("result"):
        out += ["", *result_lines(st)]
    return out + heat_lines(st) + memory_lines(st)
