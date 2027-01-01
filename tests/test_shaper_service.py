# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The Curve Shaper stage's service (shaper.py) and the whole `curve` command against a fake machine: frequency
windows in a fake cpufreq tree, per-band CO limits, crashes as new boot IDs, and the hand-over from the CO search."""

import contextlib
import io
import json
import os
import re
import signal
import tempfile
import unittest

import fakes
from fakes import MachineReset
from gratwanderung_tune import cli, co, curve, freqwin, loads, runtime, search, shaper, shaper_policy, watch
from gratwanderung_tune import engine as eng
from gratwanderung_tune.context import Stopped
from gratwanderung_tune.state import TuneError
from gratwanderung_tune.smu import GRANITE_RIDGE

BASE = [-25, -29, -18, -25, -35, -38]
MIN_KHZ, MAX_KHZ = 615_790, 5_678_948
DEFAULT_WINDOW = (MIN_KHZ, MAX_KHZ)
SLOPE, BOOST, MAX, HIGH, MED, LOW, MIN = 6, 5, 4, 3, 2, 1, 0


def panel_lines(st, boot, *more):
    """The rows of the stage in `status --watch` as plain lines, without the names of the sections."""
    return [watch.as_row(r).text for sec in curve.watch_sections(st, boot, *more) for r in sec.rows]


def band_limits(base, offsets, spread=None):
    """limits[b][k]: the lowest CO core k holds in band b (b = 0 Min .. 4 Max, 5 the window Boost: default as Max, 6 the
    window Slope: default every offset)."""
    spread = spread or {}
    offsets = [*offsets, *(0, -99)[len(offsets) - 5:]]
    return [[min(0, max(-50, base[k] + offsets[b] + spread.get((k, b), 0))) for k in range(len(base))]
            for b in range(7)]


# Beside BASE: Min needs +3, Low takes -6 (core 3 only -3), Med -4, High -2 (core 5 nothing); Max is BASE.
LIMITS = band_limits(BASE, [3, -6, -4, -2, 0], {(3, LOW): 3, (5, HIGH): 2})
SHAPER = [3, -3, -4, 0, 0]                  # what the stage must find from BASE


def fail_named_none():
    return eng.Result(eng.Outcome.FAIL, "gratwanderung: froze", None)


class Machine:
    """The fake machine of the CO search and the stage: SMU, engine, cpufreq and topology trees, the App with the
    service."""

    def __init__(self, limits=LIMITS, crash_depth=100, msrs=None):
        root = tempfile.mkdtemp(prefix="gw-shaper-")
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.sysfs = fakes.fake_sysfs_cpus(root)
        fakes.fake_sysfs_cpufreq(root)
        self.windows = freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.sysfs)
        self.bands = freqwin.make_bands(freqwin.DEFAULT_POINTS_MHZ, MIN_KHZ, MAX_KHZ)
        self.bands += [freqwin.boost_band(self.bands), freqwin.slope_band(self.bands)]
        self.engine = fakes.FakeEngine(self.t, list(BASE), band_limits=[list(x) for x in limits], cpufreq=self.sysfs,
                                       bands=self.bands, crash_depth=crash_depth)
        self.lines = []
        self.launched = []
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=self.engine,
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None,
                           windows=self.windows, probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None},
                           msrs=msrs(self.t) if msrs else fakes.NoMsrs())
        self.app.launch = lambda: self.launched.append(1)
        self.crashes = 0
        real_run = self.ctx.system.run

        def run(cmd, timeout=60):                 # modprobe loads the driver, as on the machine
            if cmd == ["modprobe", "ryzen_smu"]:
                self.t.loaded = True
            return real_run(cmd, timeout)
        self.ctx.system.run = run

    def stage_opts(self):
        return {"range": 30, "points": list(freqwin.DEFAULT_POINTS_MHZ), "band_minutes": 10, "core_minutes": 52,
                "minutes": 4, "bands": [b.to_json() for b in self.bands[:5]], "verify_hours": 1.0,
                "loads": list(loads.STAGE_DEFAULT), "live": False}

    def co_done(self, chain=False, base=BASE, slack=None):
        """A finished CO search with this result. slack: every core passed its end test alone at base + slack."""
        p = fakes.co_params(chain=chain, stage2=self.stage_opts() if chain else None)
        st = co.new_state(p, fakes.CORES_9600X, fakes.SLOTS_9600X, GRANITE_RIDGE.name, "now")
        st.update(phase="done", result=list(base))
        if slack is not None:
            for c, v in zip(st["cores"], base, strict=True):
                c["search"].update({"pass": v + slack, "fail": v + slack - 1})
                c["end_passed"] = v + slack
        self.ctx.store.save("co", st)
        return st

    def begin_stage(self, **kw):
        shaper_policy.begin_from(self.ctx, self.co_done(**kw), self.stage_opts())

    def reboot(self):
        self.crashes += 1
        self.t.reset()
        self.t.loaded = False                       # nothing loads ryzen_smu at boot
        self.ctx.system.new_boot()
        fakes.reboot_cpufreq(self.sysfs, self.ctx.paths.cpufreq_saved)

    def service(self, max_boots=300):
        """The service as systemd runs it, rebooting after every machine crash, until it returns."""
        with fakes.kept_signals():
            for _ in range(max_boots):
                try:
                    self.app.cmd_service(None)
                except MachineReset:
                    self.reboot()
                    continue
                return
        raise AssertionError("the service did not end")

    def shaper(self):
        return self.ctx.store.load("shaper")

    def values(self):
        return [self.t.values.get(s, 0) for s in fakes.SLOTS_9600X]

    def smu_writes(self):
        """How many values were written so far, of the CO and of the Curve Shaper."""
        return sum(msg in (0x35, 0xA6) for _, msg, _ in self.t.calls)

    def log(self, n=4000, kind="shaper"):
        """The last n lines of a log; enough for the whole search of the stage."""
        return "\n".join(self.ctx.log(kind).tail(n))

    def curve(self, *argv):
        a = cli.build_parser().parse_args(["curve", *argv])
        return self.app.cmd_curve(a)


def check_safe(case, st, limits=LIMITS):
    res = st["result"]
    for k in range(6):
        for b in range(5):
            case.assertGreaterEqual(res["co"][k] + res["cs"][b], limits[b][k], (k, b, res))


class Stage(unittest.TestCase):
    def setUp(self):
        self.m = Machine()

    def test_crash_inside_the_co_write_is_charged_to_the_test(self):
        m = self.m
        m.begin_stage()
        armed = []

        def crash(slot, v):
            if (slot, v) == (0, BASE[0]) and not armed:                   # core 0 at its value of the first test
                armed.append((slot, v))
                return True
            return False
        m.t.crash_on_write = crash
        m.service()
        st = m.shaper()
        self.assertEqual((m.crashes, st["crashes"]), (1, 1))
        first = st["bandstate"][HIGH]["cores"][0]["history"][0]
        self.assertEqual((first["value"], first["ok"]), (0, False))
        self.assertIn("machine crashed", first["why"])
        self.assertEqual(st["result"]["cs"], SHAPER)
        self.assertNotIn("heat_stock", st)

    def test_a_crash_while_all_cores_are_loaded_charges_no_core(self):
        """The write of the values for the load on all cores (8 above the CO result) resets the machine: no offset is charged,
        and from then on that load runs at CO 0."""
        m = self.m
        m.begin_stage()
        armed = []

        def crash(slot, v):
            if v != 0 and not armed and m.shaper()["testing"]["kind"] == "heat":     # the first write for the load on all cores
                armed.append((slot, v))
                return True
            return False
        m.t.crash_on_write = crash
        m.service()
        st = m.shaper()
        self.assertEqual(armed, [(0, BASE[0] + 8)])
        self.assertEqual((m.crashes, st["crashes"], st["heat_stock"], st.get("heat_crashes", 0)), (1, 1, True, 0))
        first = st["bandstate"][HIGH]["cores"][0]["history"][0]
        self.assertEqual((first["value"], first["ok"]), (0, True))
        self.assertEqual(st["result"]["cs"], SHAPER)
        log = m.log()
        self.assertIn("CRASH while all cores were loaded at CO [-17 -21 -10 -17 -27 -30] for core 0 at +0 in band High", log)
        self.assertEqual({tuple(r["values"]) for r in m.engine.aside if r["tag"] == "heat"}, {(0,) * 6})    # all after it

    def test_the_stage_has_a_running_time_of_its_own(self):
        """It counts from the first service start of the stage to its end, as for every series (runtime.timer_start)."""
        m = self.m
        m.begin_stage()
        st = m.shaper()
        self.assertEqual((st["run_s"], st["run_from"]), (0.0, None))
        self.assertIn("   started ", curve.status_lines(st, m.ctx.system.boot, m.ctx.system.time())[0])
        self.assertIn("   ran 0:00:00   crashes: 0", curve.status_lines(st, m.ctx.system.boot, m.ctx.system.time())[0])
        t0 = m.ctx.system.time()
        m.engine.outcomes = [lambda: setattr(m.ctx.system, "clock", m.ctx.system.clock + 100)]
        m.service()
        st = m.shaper()
        ran = m.ctx.system.time() - t0
        self.assertGreaterEqual(ran, 100)
        self.assertEqual((st["phase"], st["run_s"], st["run_from"], "run_partial" in st), ("enter", ran, None, False))
        now = m.ctx.system.time() + 999
        self.assertIn(f"   ran {runtime.hms(ran)}   crashes: 0", curve.status_lines(st, m.ctx.system.boot, now)[0])
        self.assertIn(f"   ran {runtime.hms(ran)}   crashes 0", panel_lines(st, m.ctx.system.boot, now)[0])

    def test_search_to_enter(self):
        m = self.m
        m.begin_stage()
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "enter")
        check_safe(self, st)
        self.assertEqual(st["result"]["co"], BASE)
        self.assertEqual(st["result"]["cs"], SHAPER)
        self.assertEqual(m.values(), [0] * 6)                              # CO back to the BIOS values
        self.assertEqual(fakes.read_window(m.sysfs, 0), DEFAULT_WINDOW)     # the windows are restored
        self.assertFalse(os.path.exists(m.ctx.paths.cpufreq_saved))
        self.assertIn("remove", m.ctx.systemd.calls)
        self.assertEqual(m.t.unlocked_calls, 0)
        log = m.log(3)
        self.assertIn("ENTER IN THE BIOS", log)
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot))
        self.assertIn("Curve Shaper (the same value in all three temperature columns", text)
        self.assertIn("curve verify", text)
        self.assertIn("not searched: the CO result was found at these clocks", text)
        self.assertFalse(any(r["tag"].startswith("max-") for r in m.engine.runs))      # no test in the Max band
        # the join step needs free clocks, and this search has the offset in the CO at every clock: none
        self.assertFalse(st["live"])
        self.assertEqual([r["tag"] for r in [*m.engine.runs, *m.engine.aside] if r["tag"].endswith("-join")], [])
        self.assertNotIn("join step", m.log() + text)

    def core_5_decides_high(self):
        """A search in which core 5 fails High at 0 and decides it: its CO goes up by 1, and every test after that runs with the
        new one. Returns the machine, that result, and the windows of all CPUs in every run but the load on all cores."""
        m = Machine(limits=band_limits(BASE, [3, -6, -4, -3, 0], {(3, LOW): 3, (5, HIGH): 4}))
        m.begin_stage()
        real, windows = m.engine.cpu, []

        def cpu(seconds, tag, **kw):
            if tag != "heat":
                windows.append({fakes.read_window(m.sysfs, c) for c in range(12)})
            return real(seconds, tag, **kw)
        m.engine.cpu = cpu
        m.service()
        return m, [*BASE[:5], BASE[5] + 1], windows

    def test_the_tests_of_a_band(self):
        """A core's test: a storm right after all cores were loaded 8 above the CO result, then AVX-512 switched on and off
        and the storms of the CO search, with the whole CPU inside the band's window, the other cores 2 above the offset
        under test. The long test has four such storms and adds the core alone; the core that failed takes it first. Then all
        cores inside the window at the band's value."""
        m, raised, windows = self.core_5_decides_high()
        self.assertEqual({len(w) for w in windows}, {1})                    # every CPU in the same window in every test
        self.assertNotIn({DEFAULT_WINDOW}, windows)
        high, runs = (m.bands[HIGH].lo_khz, m.bands[HIGH].hi_khz), m.engine.runs
        tags = [r["tag"] for r in runs]

        def shown(runs, *keys):
            return [tuple(r[key] for key in keys) for r in runs]
        with self.subTest("the short test of core 0, at the value of Max"):
            what = ("tag", "phases", "mix", "fixed_storm", "seconds")
            self.assertEqual(shown(runs[:5], *what),
                             [("high-core0-storm-full-gemm", ("storm",), "gemm", "3,0", 60),
                              ("high-core0-switch", ("square", "single"), "heavy", None, 60),
                              ("high-core0-veryshort", ("stormstart",), None, "4,1,short", 60),
                              ("high-core0-storm", ("stormstart",), "heavy", None, 60),
                              ("high-core0-storm-full", ("storm",), "heavy", "3,0", 60)])
            for r in runs[:5]:
                self.assertEqual((r["cpus"], r["mem"], r["window"]), ([0, 6], 1, high))
                self.assertEqual(r["values"], [BASE[0], *(v + 2 for v in BASE[1:])])
        with self.subTest("the long test of core 5: 4 storms, then 52 minutes"):
            i = tags.index("high-core5-alone")
            parts = [*[("storm-full-gemm", 120), ("storm-full", 120)] * 2,
                     ("switch", 720), ("veryshort", 600), ("storm", 900), ("storm-full", 720), ("alone", 180)]
            self.assertEqual(shown(runs[i - 8:i + 1], "tag", "seconds"), [(f"high-core5-{x}", s) for x, s in parts])
            self.assertEqual(shown(runs[i:i + 1], "phases", "mix", "fixed_storm"), [(None, None, None)])
            for r in runs[i - 4:i + 1]:
                self.assertEqual((r["cpus"], r["values"]), ([5, 11], [*(v + 2 for v in BASE[:5]), raised[5]]))
        with self.subTest("then the long test of core 0, at the same value"):
            r = runs[tags.index("high-core0-switch", i)]
            self.assertEqual((r["seconds"], r["values"]), (720, [BASE[0], *(v + 2 for v in raised[1:])]))
        with self.subTest("all cores"):
            r = runs[tags.index("high-allcores")]
            self.assertEqual((r["phases"], r["cpus"], r["seconds"], r["window"], r["values"]),
                             (shaper.ALLCORE_PHASES, None, 600, high, raised))
        st = m.shaper()
        self.assertEqual((st["result"]["co"], st["result"]["cs"][HIGH]), (raised, 0))
        kinds = [[h["kind"] for h in c["history"] if h["kind"] != "probe"] for c in st["bandstate"][HIGH]["cores"]]
        self.assertEqual(kinds, [["confirm"]] * 6)

    def test_what_runs_before_a_test_of_a_band(self):
        """Light code at the new value, inside the window; and before every hot storm the load on all cores, without a window."""
        m, raised, _ = self.core_5_decides_high()
        heats = [r for r in m.engine.aside if r["tag"] == "heat"]
        self.assertEqual({(tuple(r["values"]), r["window"]) for r in heats},
                         {(tuple(v + 8 for v in base), DEFAULT_WINDOW) for base in (BASE, raised)})
        self.assertEqual({(r["seconds"], r["settle_s"]) for r in heats}, {(20, 1)})
        self.assertEqual(len(heats), sum(r["tag"].endswith("-storm-full-gemm") for r in m.engine.runs)
                         + sum(r["tag"].endswith("-alone") for r in m.engine.runs) * 2)
        gentle = [r for r in m.engine.aside if r["tag"].endswith("-gentle")]     # at every value that a core is tested at
        self.assertEqual({(r["seconds"], r["phases"], r["mix"]) for r in gentle}, {(2, ("steady",), "light")})
        self.assertEqual(*({(*r["tag"].split("-")[:2], tuple(r["values"]), r["window"]) for r in runs}
                           for runs in (gentle, [r for r in m.engine.runs if r["cpus"]])))
        self.assertEqual([r["tag"] for r in m.engine.aside[:2]], ["high-core0-gentle", "heat"])

    def test_a_negative_high_is_tested_between_high_and_max(self):
        """High would hold -6 in its window and every core passed 2 below its CO result alone: High could be -2. The window
        Boost is tested there, core by core and with all cores; it holds -1 only, so High is entered as -1. Max stays at 0,
        and no window goes above the top of Boost."""
        m = Machine(limits=band_limits(BASE, [0, -3, -4, -6, 0, -1]))
        m.begin_stage(slack=-2)
        m.service()
        st, boost = m.shaper(), m.bands[BOOST]
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("enter", [0, -3, -4, -1, 0], BASE))
        runs = [r for r in m.engine.runs if r["tag"].startswith("boost-")]
        self.assertEqual({r["window"] for r in runs}, {(boost.lo_khz, boost.hi_khz)})
        self.assertEqual([min(r["values"][k] - BASE[k] for r in runs) for k in (0, 1)], [-2, -1])     # core 0 failed at -2
        self.assertEqual([r["values"] for r in runs if r["cpus"] is None], [[v - 1 for v in BASE]])
        log = m.log()
        self.assertIn("band High done: it holds -2; High's value follows from the window Boost between High and Max", log)
        self.assertIn("band Boost done: it holds -1, so High: shaper -1", log)
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot))
        self.assertRegex(text, r"Boost \(5300-5452 MHz\) +holds -1")
        self.assertRegex(text, r"High \(4800-5300 MHz\) +shaper -1 \(its window holds -2\)")
        self.assertNotIn("    Boost", text)                                 # no field of the BIOS table

    def test_a_med_below_high_is_tested_between_the_two(self):
        """Med holds -8 in its window and High 0. The window Slope is tested at the middle, -4, core by core and with all
        cores; it holds -3 only, so Med is entered as -6. High stays."""
        m = Machine(limits=band_limits(BASE, [0, -3, -8, 0, 0, 0, -3]))
        m.begin_stage()
        m.service()
        st, slope = m.shaper(), m.bands[SLOPE]
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("enter", [0, -3, -6, 0, 0], BASE))
        runs = [r for r in m.engine.runs if r["tag"].startswith("slope-")]
        self.assertEqual({r["window"] for r in runs}, {(slope.lo_khz, slope.hi_khz)})
        self.assertEqual(runs[0]["values"][0], BASE[0] - 4)
        self.assertEqual([r["values"] for r in runs if r["cpus"] is None], [[v - 3 for v in BASE]])
        log = m.log()
        self.assertIn("band Med done: it holds -8; Med's value follows from the window Slope between Med and Max", log)
        self.assertIn("band Slope done: it holds -3, so Med: shaper -6", log)
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot))
        self.assertRegex(text, r"Slope \(4800-5239 MHz\) +holds -3")
        self.assertRegex(text, r"Med \(4200-4800 MHz\) +shaper -6 \(its window holds -8\)")
        self.assertNotIn("    Slope", text)                                 # no field of the BIOS table

    def test_a_failed_long_test_raises_the_band(self):
        """A freeze of core 2 in the last part of its long test in Med fails the value for the band, which goes on one step higher
        with this core."""
        m = Machine(limits=band_limits(BASE, [0, -3, -4, 0, 0, 0], {(2, MED): 2}))
        m.begin_stage()
        crashes = []

        def crash():
            crashes.append(m.engine.runs[-1]["values"][2])
            raise MachineReset
        m.engine.by_tag["med-core2-alone"] = [crash]
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], len(crashes)), ("enter", 1))
        core = st["bandstate"][MED]["cores"][2]
        long = [(h["value"], h["ok"]) for h in core["history"] if h["kind"] == "confirm"]
        failed = crashes[0] - BASE[2]
        self.assertEqual(long, [(failed, False), (failed + 1, True)])
        self.assertIn(f"CRASH during core 2 at {failed:+d} in band Med: the band needs more than {failed:+d}", m.log())
        self.assertRegex("\n".join(curve.status_lines(st, m.ctx.system.boot)),
                         rf"core 2: .*{failed}X\(long\) {failed + 1}ok\(long\)")

    def test_a_stage_of_another_version_is_not_resumed(self):
        """What passed under other tests of a core proves less: an unfinished stage starts over."""
        m = self.m
        m.begin_stage()
        st = m.shaper()
        st["tests"] -= 1
        m.ctx.store.save("shaper", st)
        with self.assertRaisesRegex(TuneError, "begun by a version with other tests.*--fresh"):
            m.curve("start")
        self.assertEqual((m.shaper(), m.launched, m.engine.runs), (st, [], []))

    def test_loads_given_while_the_co_search_before_the_stage_runs(self):
        """The stage has not begun: its loads change, the search keeps its own, and both say so."""
        m = Machine()
        st = m.co_done(chain=True)
        st.update(phase="search", result=None)
        st["cores"][0] = {"search": search.new(-50, 0), "history": []}
        m.ctx.store.save("co", st)
        m.ctx.store.set_active("co")
        m.ctx.store.set_stop(True)
        self.assertEqual(m.curve("start", "--loads", "storm,burst"), 0)
        p = m.ctx.store.load("co")["params"]
        self.assertEqual((p["stage2"]["loads"], p.get("loads")), (["storm", "burst"], None))
        self.assertIn("the Curve Shaper stage follows this search, with the loads storm, burst",
                      m.log(9, "co"))

    def test_the_status_while_the_cpu_is_heated(self):
        m = Machine()
        m.begin_stage()
        st = m.shaper()
        # the heat names the test it is for
        m.service()
        log = m.log()
        self.assertRegex(log, r"HEAT for core \d at [+-]\d+ in band \w+, (short|long) test: all cores "
                              r"loaded at CO \[-17 -21 -10 -17 -27 -30\] for 20 s, so that it runs on a hot CPU")
        st["testing"] = {"kind": "heat", "boot": m.ctx.system.boot_id(), "t": 0, "core": 1, "values": [0] * 6, "lifted": False,
                         "before": "core 1 at -3 in band Med, long test"}
        for lines in (curve.status_lines, panel_lines):
            self.assertIn("now: all cores loaded at CO 0 for core 1 at -3 in band Med, long test, so that it runs on a hot CPU",
                          "\n".join(lines(st, m.ctx.system.boot)))
        st["testing"].update(values=[v + 8 for v in BASE], lifted=True)
        for lines in (curve.status_lines, panel_lines):
            self.assertIn("now: all cores loaded at CO [-17 -21 -10 -17 -27 -30] for core 1 at -3 in band Med, long test, so "
                          "that it runs on a hot CPU", "\n".join(lines(st, m.ctx.system.boot)))
            self.assertIn("the machine crashed while all cores were loaded at CO [-17 -21 -10 -17 -27 -30] for core 1",
                          "\n".join(lines(st, "a later boot")))

    def test_other_loads(self):
        """`curve start --loads`: every load has its own time in a test, the one that failed a core goes first on it, and an
        unfinished stage keeps its loads."""
        m = Machine(limits=band_limits(BASE, [0, -3, -4, 0, 0, 0]))
        m.co_done()
        self.assertEqual(m.curve("start", "--loads", "switch,veryshort,storm,storm-gemm"), 0)
        st = m.shaper()
        self.assertEqual(st["params"]["loads"], ["switch", "veryshort", "storm", "storm-gemm"])
        with self.assertRaisesRegex(TuneError, "keeps the settings it started with: leave out --loads"):
            m.curve("start", "--loads", "switch")
        parts = shaper_policy.test_parts(st, "confirm")
        self.assertEqual([(load.name, minutes) for load, minutes in parts],
                         [("switch", 12), ("veryshort", 10), ("storm", 15), ("storm-gemm", 12), ("alone", 3)])
        self.assertEqual((shaper_policy.test_minutes(st, "probe"), shaper_policy.test_minutes(st, "confirm")), (4, 52))
        failed = [{"value": -9, "ok": False, "kind": "probe", "why": "x", "load": "storm-gemm"}]
        self.assertEqual([load.name for load, _ in shaper_policy.test_parts(st, "probe", failed)],
                         ["storm-gemm", "switch", "veryshort", "storm"])
        self.assertEqual((shaper_policy.core_test_minutes(st, "probe"), shaper_policy.core_test_minutes(st, "confirm")),
                         (5.3, 61.3))                                       # with the storms on a hot CPU and the heating
        self.assertIn("with the loads switch, veryshort, storm, storm-gemm: per core 5.3 min short",
                      "\n".join(curve.status_lines(st, m.ctx.system.boot)))

    def test_a_failure_in_a_hot_storm_does_not_set_the_order_of_the_loads(self):
        """A long test of a core in a band begins with storms on a hot CPU, every second one by the name of the load
        `storm-full`. An error or a reset there leaves the loads of the core's next test in their order: what fails on a hot
        CPU says nothing about the cool load of that name (loads.first_to_fail)."""
        names = list(loads.STAGE_DEFAULT)
        for crash in (False, True):
            m = Machine()
            shaper_policy.begin_from(m.ctx, m.co_done(), dict(m.stage_opts(), loads=names))
            at = []

            def once(m=m, at=at, crash=crash):
                """The first `storm-full` of core 0 that runs right after the heating fails."""
                if at or not m.engine.runs[-1]["after_heat"]:
                    return None
                at.append(len(m.engine.runs) - 1)
                if crash:
                    raise MachineReset()
                return eng.Result(eng.Outcome.FAIL, "gratwanderung: child_crash: signal 11", 0, from_status=True)
            for band in ("min", "low", "med", "high", "max"):
                m.engine.by_tag[f"{band}-core0-storm-full"] = [once] * 500
            m.service()
            self.assertEqual((len(at), m.crashes), (1, int(crash)))
            st = m.shaper()
            self.assertEqual(st["phase"], "enter")                               # the stage ran to its end
            history = [h for bs in st["bandstate"] if bs and bs["cores"] for h in bs["cores"][0]["history"]]
            self.assertTrue(all(not h["ok"] and h["load"] in ("storm-full-gemm", "storm-full") for h in history if h.get("hot")))
            marked = [h for h in history if h.get("hot") and h["load"] == "storm-full"]
            self.assertEqual(len(marked), 1, crash)                               # the failure made here
            band = m.engine.runs[at[0]]["tag"].split("-")[0]
            cool = [r["tag"] for r in m.engine.runs[at[0] + 1:] if r["tag"].startswith(f"{band}-core0-") and not r["after_heat"]]
            self.assertEqual(cool[0], f"{band}-core0-{names[0]}", crash)          # not `storm-full` first
            self.assertEqual(shaper_policy.test_parts(st, "probe", marked)[0][0].name, names[0])
            marked[0].pop("hot")                                                   # the same failure in a cool storm
            self.assertEqual(shaper_policy.test_parts(st, "probe", marked)[0][0].name, "storm-full")

    def test_the_load_that_failed_a_core_last(self):
        """It decides whether the join step of a test comes first (shaper.core_step). A storm on a hot CPU does not count, and a
        load that is none of the stage's own does: the join step is one."""
        def test(load, ok=False, **more):
            return {"value": -9, "ok": ok, "kind": "probe", "why": "x", "load": load, **more}
        self.assertIsNone(loads.failed_last([]))
        self.assertIsNone(loads.failed_last([test("join", ok=True), test("storm-full", hot=True)]))
        self.assertEqual(loads.failed_last([test("storm"), test("join")]), "join")
        self.assertEqual(loads.failed_last([test("join"), test("storm", ok=True), test("storm-full", hot=True)]), "join")
        self.assertEqual(loads.failed_last([test("join"), test("storm")]), "storm")
        self.assertEqual((loads.named("join"), loads.JOIN.all_cores, loads.JOIN.anchor), (loads.JOIN, True, True))
        self.assertNotIn("join", loads.BY_NAME)                  # no load for --loads or `rank`: it loads every core

    def test_crashes_in_every_kind_of_test(self):
        m = Machine(crash_depth=1)
        m.begin_stage()
        m.engine.by_tag["high-allcores"] = [MachineReset()]                  # a freeze of the all-core test
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "enter")
        self.assertGreater(m.crashes, 1)
        self.assertEqual(st["crashes"], m.crashes)
        check_safe(self, st)
        self.assertEqual(m.ctx.system.runs.count(["modprobe", "ryzen_smu"]), m.crashes)   # once per boot
        why = [h["why"] for b in (HIGH, MED, LOW, MIN) for c in st["bandstate"][b]["cores"] for h in c["history"]
               if not h["ok"]]
        self.assertTrue(any("machine crashed" in (w or "") for w in why))
        # the freeze in the all-core test of High named no core: every CO went up by 1, and the lower bands need 1 less for it
        self.assertEqual((st["result"]["co"], st["result"]["cs"]),
                         ([v + 1 for v in BASE], [v - 1 for v in SHAPER[:HIGH]] + [0, 0]))
        self.assertEqual(sum(r["tag"] == "high-allcores" for r in m.engine.runs), 2)      # only that part ran again

    def test_all_cores_run_an_hour_together_once_they_failed_in_the_band(self):
        """A freeze of all cores in Med: the next such test there takes 60 minutes instead of 10, in the other bands nothing
        changes. The status shows every one of them."""
        m = Machine()
        m.begin_stage()
        m.engine.by_tag["med-allcores"] = [MachineReset(), fail_named_none()]
        m.service()
        st, value = m.shaper(), SHAPER[MED]
        self.assertEqual((st["phase"], st["result"]["cs"][MED]), ("enter", value + 2))
        seconds = {b: [r["seconds"] for r in m.engine.runs if r["tag"] == f"{b}-allcores"] for b in ("high", "med", "low", "min")}
        self.assertEqual(seconds, {"high": [600], "med": [600, 3600, 3600], "low": [600], "min": [600]})
        self.assertRegex(m.log(), rf"ALL CORES band Med \(4200-4800 MHz\) at offset {value + 1}: CO .* for 60 min")
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot))
        self.assertIn(f"   all cores: {value}X {value + 1}X {value + 2}ok", text)
        self.assertIn("then all cores 10 min (at least 60 once they have failed in the band)", text)

    def test_a_core_that_fails_at_its_co_result_in_high(self):
        """An error, then a freeze of core 1 in the window of High, at its CO result: the CO search tests at those clocks, so its
        CO goes up by 2 and High stays at 0. The log and the status say so."""
        m = Machine()
        m.begin_stage()
        m.engine.by_tag["high-core1-storm"] = [fail_named_none(), MachineReset()]
        m.service()
        st = m.shaper()
        want = [v + 2 * (k == 1) for k, v in enumerate(BASE)]
        self.assertEqual((st["phase"], m.crashes, st["result"]["co"], st["result"]["cs"][HIGH]), ("enter", 1, want, 0))
        log = m.log()
        self.assertIn("; the table takes nothing there, so CO +1 for core(s) 1: [-25 -28 -18 -25 -35 -38]", log)
        self.assertIn("CRASH during core 1 at +0 in band High: the table takes nothing there, so CO +1 for core(s) 1: [-25 -27 ",
                      log)
        self.assertIn("raised here from [-25 -29 -18 -25 -35 -38]", "\n".join(curve.status_lines(st, m.ctx.system.boot)))
        check_safe(self, st)

    def test_a_crash_of_the_all_core_test_raises_the_core_it_names(self):
        """The all-core test of band High crashes; the boot log has a corrected machine check of core 2's bank. With the short
        poll it names core 2, whose CO goes up by 1; while the kernel polls the banks slowly it may be older than the test and
        names none: then every CO goes up."""
        for slow, named in ((True, False), (False, True)):
            m = Machine()
            m.engine.slow_poll = lambda slow=slow: slow
            m.begin_stage()

            def crash(m=m):
                m.ctx.system.next_boot_log = "\n".join(fakes.mce_lines(2, prefix="Dec 11 kernel: "))
                raise MachineReset()
            m.engine.by_tag["high-allcores"] = [crash]
            m.service()
            self.assertEqual(m.crashes, 1)
            log = m.log()
            self.assertIn("all-core test of band High failed at +0", log)
            self.assertEqual("all-core test of band High failed at +0 (on core 2)" in log, named, slow)
            self.assertEqual(m.shaper()["result"]["cs"][HIGH], 0)
            self.assertEqual(m.shaper()["result"]["co"], [v + (k == 2 or not named) for k, v in enumerate(BASE)])

    def test_an_error_sets_co_back_to_0_even_when_the_windows_cannot_be_restored(self):
        m = Machine()
        m.begin_stage()
        m.engine.by_tag["high-core0-storm"] = [eng.EngineError("gratwanderung exited with 4 (tool problem)")]
        real, calls = m.windows.restore, []

        def restore():
            calls.append(1)
            if len(calls) > 1:                   # the first is the service start's
                raise OSError(30, "Read-only file system")
            return real()
        m.windows.restore = restore
        with self.assertRaises(OSError):
            m.service()
        self.assertNotEqual(m.engine.aside[0]["co"], {})                   # a candidate was applied
        self.assertEqual(m.values(), [0] * 6)

    def test_window_not_held_is_repeated(self):
        m = self.m
        m.begin_stage()

        def someone_changes_it():
            with open(os.path.join(m.sysfs, "cpu6", "cpufreq", "scaling_max_freq"), "w") as f:
                f.write(str(MAX_KHZ - 100_000))
            return None
        m.engine.by_tag["high-core0-storm"] = [someone_changes_it]
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "enter")
        log = m.log()
        self.assertIn("IGNORED", log)
        self.assertIn("window of cpu6 changed", log)
        tests = st["bandstate"][HIGH]["cores"][0]["history"]
        self.assertEqual([(h["kind"], h["ok"]) for h in tests], [("probe", True), ("confirm", True)])
        self.assertEqual(sum(1 for r in m.engine.runs if r["tag"] == "high-core0-storm"), 2 + 1)

    def run_with_clocks(self, *clocks):
        """A passed run whose log has a heartbeat per second with these clocks, as the engine writes them."""
        fd, path = tempfile.mkstemp(suffix=".log")
        with os.fdopen(fd, "w") as f:
            for i, ghz in enumerate(clocks):
                f.write(f"19:55:{i % 60:02d}.405 +00:{i // 60:02d}:{i % 60:02d} HB act= 1/2 units/s=4581 wakeups/s=0 procs=9 "
                        f"procs/s=22 err=0 mem_err=0 | Tctl=63.1 power=34W fmax={ghz:.2f}GHz favg={ghz:.2f}GHz | storm\n")
        self.addCleanup(os.unlink, path)
        return eng.Result(eng.Outcome.PASS, log=path)

    def test_a_kernel_line_right_after_a_load_on_all_cores_at_co_0_fails_the_band_test(self):
        """As in the CO search (runtime.heat_doubt): that load ran where the CPU is stable, so the line is the storm's."""
        m = self.m
        m.begin_stage()
        st = m.shaper()
        st["heat_stock"] = True
        m.ctx.store.save("shaper", st)
        line = eng.kernel_result(fakes.mce_lines(0), None, None)
        line.doubt = True
        m.engine.by_tag["high-core0-storm-full-gemm"] = [line]
        m.service()
        log = m.log(4000)
        self.assertNotIn("IGNORED", log)
        self.assertRegex(log, r"FAIL core 0 at \+0 in band High: kernel: [^\n]*\(within 4 s of the load on all cores, which ran "
                              r"at CO \[0 0 0 0 0 0\]: the line counts for this test\)")

    def test_clock_above_the_window_is_repeated_then_halts(self):
        """The core ran above its band's window (High ends at 5.3 GHz) for much of the test: it tested another band."""
        m = self.m
        m.begin_stage()
        hot = self.run_with_clocks(*[5.28] * 54, *[5.60] * 6)                # 6 of 60 seconds: 10 %
        m.engine.by_tag["high-core0-storm"] = [hot] * 4
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "search")
        self.assertIn("did not count", st["note"])
        self.assertIn("in 6 of 60 s of the storm segment (up to 5.60 GHz)", st["note"])
        self.assertIn("remove", m.ctx.systemd.calls)

    def test_single_wrong_clock_readings_do_not_count(self):
        """From the field (2026-12-15): one reading of 5.54 GHz under a cap of 4.2 in a test of 10 minutes, 4 times in a
        row, halted the stage. A core that idles for most of a second gives such a reading."""
        m = self.m
        m.begin_stage()
        m.engine.by_tag["high-core0-storm"] = [self.run_with_clocks(*[5.28] * 59, 6.10)]
        m.engine.by_tag["high-core1-storm"] = [self.run_with_clocks(5.28, 6.0, *[5.28] * 30, 6.1, *[5.28] * 27)]
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"]), ("enter", SHAPER))
        self.assertNotIn("IGNORED", m.log())

    def test_temperature_is_recorded(self):
        m = self.m
        m.engine.tctl = 91.5
        m.begin_stage()
        m.service()
        st = m.shaper()
        self.assertEqual([st["bandstate"][b]["tctl_max"] for b in shaper_policy.ORDER], [None, 91.5, 91.5, 91.5, 91.5])
        self.assertIn("tested up to Tctl 92 °C", "\n".join(curve.status_lines(st, m.ctx.system.boot)))

    def test_a_test_keeps_its_highest_temperature(self):
        """The parts of a test of one core run one after the other, and its hottest one can be any of them: the first is a storm
        on a hot CPU, then come the other loads."""
        for temps in ([93.5, 70.0, 81.0], [70.0, 93.5, 81.0]):
            m, readings = Machine(), iter(temps)

            def reading(run, m=m, readings=readings):
                m.engine.tctl = next(readings, 80.0) if run["tag"].startswith("high-core0") else 80.0
            m.engine.temp = reading                             # asked in every run that passes, before its status is made
            m.begin_stage()
            m.service()
            first = m.shaper()["bandstate"][HIGH]["cores"][0]["history"][0]
            self.assertEqual(first["tctl"], 93.5, temps)

    def test_a_result_that_does_not_count_is_repeated(self):
        """The machine slept during the test, or a CO got lost."""
        m = self.m

        def sleep():
            m.ctx.system.suspended += 60

        def lose_a_co():
            m.t.values[fakes.SLOTS_9600X[2]] = 0
        m.begin_stage()
        m.engine.by_tag.update({"high-core0-switch": [sleep], "high-core1-switch": [lose_a_co]})
        m.service()
        self.assertEqual((m.shaper()["phase"], m.shaper()["result"]["cs"]), ("enter", SHAPER))
        self.assertRegex(m.log(), r"IGNORED core 0 at \+0 in band High: the machine was suspended for 60 s")
        self.assertRegex(m.log(), r"IGNORED core 1 at \+0 in band High: .*CO")
        self.assertEqual(m.log().count("IGNORED"), 2)

    def test_a_storm_on_a_cold_cooler_does_not_count(self):
        """As in the CO search: a long test has 4 storms near the hottest one, each right after a load on all cores."""
        m = self.m
        cold = iter([90.0, 81.0, 86.0])                         # of core 0: the one storm of its short test, then the long test
        m.engine.temp = lambda run: (next(cold, 90.0) if run["after_heat"] and run["tag"].startswith("high-core0")
                                     else 90.0)
        m.begin_stage()
        m.service()
        log = m.log()
        self.assertRegex(log, r"core 0 at \S+ in band High: hot storms at 81.0 86.0 90.0 90.0 90.0 90.0 °C: 4 of 6 within "
                              r"2 °C of the hottest \(2 more than planned: the cooler was not warm yet\)")
        self.assertEqual((m.shaper()["phase"], m.shaper()["result"]["cs"]), ("enter", SHAPER))

    def enter_in_bios(self, st):
        m = self.m
        m.t.bios = {s: v for s, v in zip(fakes.SLOTS_9600X, st["result"]["co"], strict=True)}
        m.engine.shaper = list(st["result"]["cs"])
        m.reboot()

    def searched(self):
        m = self.m
        m.begin_stage()
        m.service()
        return m.shaper()

    def test_enter_verify_done(self):
        """The verification: every core alone at its free-running clocks (storms on a hot CPU, then the loads of the stage),
        then all cores together, then every band alone inside its window, all with the BIOS values and without an SMU
        write."""
        m = self.m
        st = self.searched()
        with self.assertRaisesRegex(TuneError, "is not the result"):
            m.curve("verify")                                    # the BIOS still has CO 0
        self.enter_in_bios(st)
        m.engine.runs.clear()
        m.engine.aside.clear()
        self.assertEqual(m.curve("verify"), 0)
        self.assertEqual(m.shaper()["phase"], "verify")
        writes = m.smu_writes()
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "done")
        self.assertEqual(st["verify"]["tests"], shaper_policy.VERIFY_TESTS)
        self.assertEqual(m.smu_writes(), writes)    # no SMU write in the verification
        cores, run, alone = m.engine.runs[:54], m.engine.runs[54], m.engine.runs[55:]
        hot = ["storm-full-gemm", "storm-full"] * 2
        self.assertEqual([r["tag"] for r in cores],
                         [f"verify-core{k}-{part}" for k in range(6) for part in (*hot, *loads.STAGE_DEFAULT, "alone")])
        self.assertEqual({r["window"] for r in cores}, {DEFAULT_WINDOW})                # from idle to the highest clock
        self.assertEqual([r["cpus"] for r in cores[::9]], fakes.CORES_9600X)
        self.assertEqual([round(r["seconds"]) for r in cores[:9]], [120] * 4 + [249, 208, 312, 249, 62])   # 8 + 18 minutes
        self.assertEqual((cores[0]["phases"], cores[0]["mix"], cores[0]["fixed_storm"]), (("storm",), "gemm", "3,0"))
        self.assertTrue(all(r["values"] == st["result"]["co"] for r in cores))
        heat = [r for r in m.engine.aside if r["tag"] == "heat"]                        # all cores, before every hot storm
        self.assertEqual(len(heat), 24)
        self.assertTrue(all((r["seconds"], r["cpus"], r["window"], r["values"]) == (20, None, DEFAULT_WINDOW, st["result"]["co"])
                            for r in heat))                                            # at the BIOS values: nothing is written
        self.assertEqual({r["settle_s"] for r in heat}, {1})
        self.assertEqual((run["tag"], run["phases"], run["seconds"]), ("verify", shaper.VERIFY_PHASES, 3600))
        self.assertEqual(run["window"], DEFAULT_WINDOW)
        sweep = [r["tag"] for r in m.engine.aside if r["tag"] != "heat"]
        parts = [f"verify-{part[0]}" for part in loads.SWEEP] * 3                        # before the hour
        self.assertEqual([r["seconds"] for r in m.engine.aside if r["tag"] == "verify-jump"], [3600])      # 10 min per core
        self.assertEqual([(r["seconds"], r["mix"]) for r in m.engine.aside if r["tag"] == "verify-join"],
                         [(1800, "fft"), (1800, None)])
        together = ["verify-together"] * loads.together_runs(75, 10)
        self.assertEqual(sweep, parts + ["verify-join"] * 2 + ["verify-jump"] + together)
        self.assertEqual([r["tag"] for r in alone], ["verify-max", "verify-high", "verify-med", "verify-low", "verify-min"])
        self.assertEqual([r["window"] for r in alone], [(m.bands[b].lo_khz, m.bands[b].hi_khz) for b in shaper_policy.ORDER])
        self.assertTrue(all(r["seconds"] == 600 and r["cpus"] is None for r in alone))
        self.assertIn("VERIFIED", m.log(5))

    def test_a_band_that_failed_alone_is_tested_for_an_hour(self):
        """In the first verification Med fails alone. In the next one all cores run together there for 60 minutes; the status
        says how long the bands take, and shows the results of the BIOS values beside those of the search."""
        m = self.m
        self.enter_in_bios(self.searched())
        m.curve("verify")
        m.engine.by_tag["verify-med"] = [fail_named_none()]
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"][MED]), ("enter", SHAPER[MED] + 2))
        self.enter_in_bios(st)
        m.engine.runs.clear()
        m.curve("verify")
        self.assertIn("every band alone, 10 to 60 min: Max -", "\n".join(curve.status_lines(m.shaper(), m.ctx.system.boot)))
        self.assertIn("about 8 h 54 min left", "\n".join(curve.status_lines(m.shaper(), m.ctx.system.boot)))
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "done")
        self.assertEqual({r["tag"]: r["seconds"] for r in m.engine.runs if r["tag"][7:] in ("max", "high", "med", "low", "min")},
                         {"verify-max": 600, "verify-high": 600, "verify-med": 3600, "verify-low": 600, "verify-min": 600})
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot))
        self.assertIn(f"   all cores: {SHAPER[MED]}ok {SHAPER[MED]}X(BIOS) {SHAPER[MED] + 2}ok(BIOS)", text)
        self.assertRegex(text, r"Max \(5300-5679 MHz\) .*\n   all cores: \+0ok\(BIOS\) \+0ok\(BIOS\)")

    def test_no_verification_after_a_co_write_in_the_same_boot(self):
        """With a table in the BIOS, values written at runtime passed where the same values entered there failed: a test after
        a write says nothing about the BIOS values. So `co set` with the result's values is no way around the BIOS."""
        m = self.m
        st = self.searched()
        self.enter_in_bios(st)
        m.app.open_smu(lambda msg: None).apply_values(st["slots"], st["result"]["co"])
        with self.assertRaisesRegex(TuneError, "written at runtime since this boot"):
            m.curve("verify")
        self.assertEqual(m.shaper()["phase"], "enter")
        m.reboot()
        self.assertEqual(m.curve("verify"), 0)

    def test_a_verified_table_can_be_verified_again(self):
        """Also one that passed an earlier, milder verification: the status says so."""
        m = self.m
        st = self.searched()
        self.enter_in_bios(st)
        m.curve("verify")
        m.service()
        st = m.shaper()
        boot = m.ctx.system.boot
        self.assertIn("RESULT, round 1 (verified in the BIOS):", curve.status_lines(st, boot))
        del st["verify"]["tests"]                               # as after an update with other tests
        self.assertIn("run `sudo gratwanderung-tune curve verify` again", "\n".join(curve.status_lines(st, boot)))
        self.assertIn("Not verified: " + shaper_policy.table_text(st), panel_lines(st, boot))
        m.ctx.store.save("shaper", st)
        m.reboot()
        m.engine.runs.clear()
        self.assertEqual(m.curve("verify"), 0)
        self.assertEqual((m.shaper()["phase"], m.shaper()["verify"]["stage"]), ("verify", "cores"))
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["tests"], len(m.engine.runs)), ("done", shaper_policy.VERIFY_TESTS, 60))

    def test_a_second_verification_has_its_own_rounds(self):
        """The rounds of a verification that passed do not count against a later one of the same table (after a BIOS update,
        say). Else the sixth failure of both together ends the stage, and only --fresh is left."""
        m = self.m
        self.searched()
        for n in range(1, shaper_policy.MAX_ROUNDS):            # every round but the last fails
            self.enter_in_bios(m.shaper())
            m.engine.by_tag["verify"] = [fail_named_none()]
            m.curve("verify")
            m.service()
            self.assertEqual((m.shaper()["phase"], m.shaper()["verify"]["round"]), ("enter", n + 1))
        self.enter_in_bios(m.shaper())
        m.curve("verify")
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["round"]), ("done", shaper_policy.MAX_ROUNDS))
        st["verify"]["located"] = {"core": 4, "band": MED}      # a lead of the first verification
        m.ctx.store.save("shaper", st)
        m.reboot()
        m.engine.by_tag["verify"] = [fail_named_none()]
        m.curve("verify")
        self.assertEqual((m.shaper()["verify"]["round"], m.shaper()["verify"].get("located")), (1, None))
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["round"], st.get("note")), ("enter", 2, None))

    def test_a_stage_put_back_from_the_archive_of_an_earlier_version(self):
        """It lacks fields that came later: it is shown, verified, and a crash in the verification is counted."""
        m = self.m
        st = self.searched()
        self.enter_in_bios(st)
        self.assertFalse(st["live"])
        for field in ("live", "co_result", "co_tests"):
            del st[field]
        del st["params"]["loads"], st["slope"], st["bandstate"][shaper_policy.SLOPE:]
        for bs in filter(None, st["bandstate"]):
            del bs["allcore_history"]
        with open(m.ctx.paths.state("shaper"), "w") as f:
            json.dump(st, f)
        self.assertIn("RESULT, round 1 (enter in the BIOS)", m.app.status_text(0))
        curve.watch_sections(m.shaper(), m.ctx.system.boot)
        m.engine.by_tag["verify-low"] = [MachineReset()]
        self.assertEqual(m.curve("verify"), 0)
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["round"], st["co_result"]), ("enter", 2, BASE))
        self.assertEqual(st["result"]["cs"][LOW], SHAPER[LOW] + 2)

    def test_a_band_that_fails_alone_after_a_passed_hour(self):
        """An hour of free-running load hardly visits the low bands: the band alone finds it. +2, and enter again."""
        m = self.m
        st = self.searched()
        self.enter_in_bios(st)
        m.engine.by_tag["verify-low"] = [fail_named_none()]
        m.curve("verify")
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["round"]), ("enter", 2))
        self.assertEqual(st["result"]["cs"], [SHAPER[MIN], SHAPER[LOW] + 2, *SHAPER[MED:]])
        self.enter_in_bios(st)
        m.curve("verify")
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")

    def test_failed_verification_diagnoses_the_bands(self):
        m = self.m
        st = self.searched()
        self.enter_in_bios(st)
        # the Low band needs 2 more than it showed in the search (it is warmer now)
        m.engine.band_limits[LOW] = [v + 2 for v in m.engine.band_limits[LOW]]
        m.engine.runs.clear()
        m.curve("verify")
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "enter")
        self.assertEqual(st["result"]["cs"], [SHAPER[MIN], SHAPER[LOW] + 2, *SHAPER[MED:]])
        self.assertEqual(st["verify"]["round"], 2)
        tags = [r["tag"] for r in m.engine.runs if r["tag"].startswith("verify-")]
        self.assertEqual(tags, ["verify-max", "verify-high", "verify-med", "verify-low", "verify-min"])   # no core alone
        self.enter_in_bios(st)
        m.curve("verify")
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")

    def test_a_core_alone_that_fails_or_crashes_changes_the_table(self):
        """Core 2 freezes alone. It then passes inside every band's window, so it failed on its way through the bands: a
        negative High goes to 0, and the table is entered again. Then core 3 fails alone with no negative High left: the
        bands below 0 go up. No SMU write in either."""
        m = Machine(limits=band_limits(BASE, [0, -3, -4, -6, 0, -10]))
        self.m = m
        m.begin_stage(slack=-2)
        m.service()
        self.assertEqual(m.shaper()["result"]["cs"], [0, -3, -4, -2, 0])
        self.enter_in_bios(m.shaper())
        m.engine.band_limits = band_limits(BASE, [-20] * 5)                 # the fake judges a core by every band: all hold
        for k, part, outcome, want in ((2, "storm", MachineReset(), [0, -3, -4, 0, 0]),
                                       (3, "switch", fail_named_none(), [0, -1, -2, 0, 0])):
            m.engine.by_tag[f"verify-core{k}-{part}"] = [outcome]
            m.engine.runs.clear()
            m.curve("verify")
            writes = m.smu_writes()
            m.service()
            self.assertEqual(m.smu_writes(), writes)
            st = m.shaper()
            self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("enter", want, BASE))
            self.assertEqual(st["verify"]["first"], k)
            located = [r for r in m.engine.runs if r["tag"].startswith("locate-")]         # the load that failed, twice a band
            self.assertEqual([r["tag"] for r in located],
                             [f"locate-{name}-core{k}-{part}" for name in ("max", "high", "med", "low", "min") for _ in "12"])
            self.assertEqual([r["window"] for r in located[::2]],
                             [(m.bands[b].lo_khz, m.bands[b].hi_khz) for b in shaper_policy.ORDER])
            self.assertTrue(all(r["seconds"] == 120 and r["cpus"] == fakes.CORES_9600X[k] for r in located))
            self.assertEqual(m.engine.runs[-1], located[-1])                                # the round ends there
            self.enter_in_bios(st)
        log = m.log()
        self.assertIn("CRASH while core 2 was tested alone with the BIOS values", log)
        self.assertIn("core 2 passed inside every band's window, so it failed on its way through the bands: High from -2 to 0",
                      log)
        self.assertIn("(load switch, free-running clocks)", log)
        m.engine.runs.clear()
        m.curve("verify")
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")
        self.assertEqual(m.engine.runs[0]["cpus"], fakes.CORES_9600X[3])                    # the core that failed last, first

    def hot_failure(self, cs, band=None, outcome=None):
        """The stage's result set to this table and entered; core 4 fails its first hot storm, and again inside the window
        of `band`. Returns the state after the service ended."""
        m = self.m
        st = self.searched()
        st["result"]["cs"] = list(cs)
        m.ctx.store.save("shaper", st)
        self.enter_in_bios(st)
        m.engine.band_limits = band_limits(BASE, [-20] * 5)                 # all hold: what fails is forced
        m.engine.by_tag["verify-core4-storm-full-gemm"] = [outcome or fail_named_none()]
        if band:
            m.engine.by_tag[f"locate-{band}-core4-storm-full-gemm"] = [fail_named_none()]
        m.engine.runs.clear()
        m.curve("verify")
        m.service()
        return m.shaper()

    def test_a_kernel_line_right_after_the_load_on_all_cores_of_a_verification_does_not_count(self):
        """That load ran at the table's values and not at a baseline, so the line may be its own: the test is repeated
        (runtime.heat_doubt). The load before a storm of a search runs at CO 0 after the first such line, and then it counts."""
        line = eng.kernel_result(fakes.mce_lines(4), None, None)
        line.doubt = True
        st = self.hot_failure([-6, -6, -6, -2, 0], outcome=line)
        log = self.m.log(400)
        ignored = "IGNORED core 4 alone: a hardware error line of the kernel came within 4 s of the load on all cores"
        self.assertEqual((log.count(ignored), log.count("PASS core 4 alone"), log.count("counts for this test")), (1, 1, 0))
        self.assertEqual(st["result"]["cs"], [-6, -6, -6, -2, 0])

    def test_a_hot_storm_finds_what_the_cool_loads_pass_and_the_band_is_looked_for(self):
        """Core 4 fails its first storm after the load on all cores, and again inside the window of Med: Med +2, nothing else.
        In the next round core 4 goes first; it fails again, and Med goes up again without a second search."""
        m = self.m
        st = self.hot_failure([-6, -6, -6, -2, 0], "med")
        self.assertEqual((st["phase"], st["verify"]["round"], st["result"]["cs"], st["result"]["co"]),
                         ("enter", 2, [-6, -6, -4, -2, 0], shaper_policy.solve_tables(st)["co"]))
        tags = [r["tag"] for r in m.engine.runs]
        self.assertEqual(tags[:36], [f"verify-core{k}-{part}" for k in range(4)
                                     for part in ("storm-full-gemm", "storm-full") * 2 + (*loads.STAGE_DEFAULT, "alone")])
        self.assertEqual(tags[36:], ["verify-core4-storm-full-gemm", *["locate-max-core4-storm-full-gemm"] * 2,
                                     *["locate-high-core4-storm-full-gemm"] * 2, "locate-med-core4-storm-full-gemm"])
        self.assertEqual(st["verify"]["located"], {"core": 4, "band": MED})
        log = m.log(60)
        self.assertIn("(load storm-full-gemm, free-running clocks, hot)", log)
        self.assertIn("core 4 failed again inside the window of Med: Med +2", log)
        self.enter_in_bios(st)
        m.engine.by_tag["verify-core4-storm-full-gemm"] = [fail_named_none()]
        m.engine.runs.clear()
        m.curve("verify")
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["round"], st["result"]["cs"]), ("enter", 3, [-6, -6, -2, -2, 0]))
        self.assertEqual([r["tag"] for r in m.engine.runs], ["verify-core4-storm-full-gemm"])
        self.assertIn("core 4 failed alone at its free-running clocks again: Med +2", m.log(5))

    def test_the_band_of_an_earlier_round_is_forgotten_once_every_core_passed(self):
        """Core 4 failed in round 1 and Med went up. In round 2 every core passes alone, with that Med. When core 4 fails in a
        later round, the band is looked for again: Med is not raised "again" without a test."""
        m = self.m
        st = self.hot_failure([-6, -6, -6, -2, 0], "med")
        self.assertEqual(st["verify"]["located"], {"core": 4, "band": MED})
        self.enter_in_bios(st)
        m.engine.by_tag["verify"] = [fail_named_none()]         # every core passes alone, then all cores fail together
        m.curve("verify")
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["verify"]["round"]), ("enter", 3))
        self.assertNotIn("located", st["verify"])
        self.enter_in_bios(st)
        m.engine.by_tag["verify-core4-storm-full-gemm"] = [fail_named_none()]
        m.engine.runs.clear()
        m.curve("verify")
        m.service()
        tags = [r["tag"] for r in m.engine.runs]
        self.assertIn("locate-max-core4-storm-full-gemm", tags)
        self.assertNotIn("again: Med +2", m.log(8))

    def test_a_core_that_fails_at_the_highest_clocks(self):
        """Inside the window of Max: a negative High acts up to there and goes to 0. With High at 0 the table adds nothing at
        those clocks: the core's own CO goes up by 1. A freeze counts as a failure."""
        st = self.hot_failure([-6, -6, -6, -2, 0], "max", MachineReset())
        self.assertEqual((st["phase"], st["result"]["cs"]), ("enter", [-6, -6, -6, 0, 0]))
        self.assertIn("High from -2 to 0, since it acts on the clocks up to Max", self.m.log(5))
        self.setUp()
        st = self.hot_failure([-6, -6, -6, 0, 0], "max")
        co = shaper_policy.solve_tables(st)["co"]
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]),
                         ("enter", [-6, -6, -6, 0, 0], [*co[:4], co[4] + 1, co[5]]))
        self.assertIn("the table adds nothing at these clocks, so its CO goes up to", self.m.log(5))

    def test_a_crash_while_the_band_is_looked_for(self):
        """Core 2 failed alone. A freeze inside the window of Low names Low; one while all cores are loaded before that says
        nothing about core 2: every band is then tested with all cores."""
        def heat_crashes_next(m):
            def run():
                m.engine.by_tag["heat"] = [MachineReset()]
                return fail_named_none()
            return run
        for where in ("locate-low-core2-storm", "heat"):
            with self.subTest(where=where):
                self.setUp()
                m = self.m
                self.enter_in_bios(self.searched())
                m.engine.by_tag["verify-core2-storm"] = [fail_named_none() if where != "heat" else heat_crashes_next(m)]
                if where != "heat":
                    m.engine.by_tag[where] = [MachineReset()]
                m.engine.runs.clear()
                m.curve("verify")
                m.service()
                st = m.shaper()
                located = [r["tag"] for r in m.engine.runs if r["tag"].startswith("locate")]
                if where == "heat":
                    self.assertEqual((st["verify"].get("located"), located), (None, []))
                    self.assertIn("CRASH while all cores were loaded with the BIOS values, before a test of core 2", m.log())
                    self.assertIn("all cores together failed: every band is now tested alone", m.log())
                else:
                    self.assertEqual((st["phase"], st["result"]["cs"]), ("enter", [3, -1, -4, 0, 0]))
                    self.assertEqual((st["verify"]["located"], located[-1]), ({"core": 2, "band": LOW}, where))

    def test_all_cores_fail_while_they_are_loaded_before_a_core(self):
        """The load before a hot storm runs with the table in effect: what fails there failed with all cores, and every band
        alone shows which one. A crash during it is not charged to the core either."""
        for outcome in (fail_named_none(), MachineReset()):
            self.setUp()
            m = self.m
            st = self.searched()
            self.enter_in_bios(st)
            m.engine.by_tag["heat"] = [None, outcome]            # before core 0's second storm
            m.engine.by_tag["verify-low"] = [fail_named_none()]
            m.engine.runs.clear()
            m.curve("verify")
            m.service()
            st = m.shaper()
            self.assertEqual((st["phase"], st["result"]["cs"]), ("enter", [SHAPER[MIN], SHAPER[LOW] + 2, *SHAPER[MED:]]))
            self.assertEqual([r["tag"] for r in m.engine.runs], ["verify-core0-storm-full-gemm", "verify-max", "verify-high",
                                                                "verify-med", "verify-low", "verify-min"])
            self.assertNotIn("first", st["verify"])
            log = m.log(60)
            self.assertIn("all cores together failed: every band is now tested alone", log)
            self.assertIn("all cores loaded before a test of core 0" if isinstance(outcome, eng.Result) else
                          "CRASH while all cores were loaded with the BIOS values, before a test of core 0", log)

    def test_the_status_names_the_core_under_test(self):
        m = self.m
        st = self.searched()
        st.update(phase="verify", testing={"kind": "core", "core": 3, "boot": m.ctx.system.boot, "t": 0, "slow_poll": False})
        self.assertIn("testing core 3 alone with the BIOS values since", "\n".join(curve.status_lines(st, m.ctx.system.boot)))

    def test_the_panel_has_the_bands_as_columns(self):
        """`status --watch`: short enough for a window, the running test at the top, each core's last test in each band, and the
        result. `status` keeps the whole history."""
        m = self.m
        st = self.searched()
        boot = m.ctx.system.boot
        rows = {x[:10].strip(): x[10:].split() for x in curve.band_table(st)}
        self.assertEqual(rows["shaper"], [f"{v:+d}" for v in reversed(SHAPER)])
        self.assertEqual(rows["passed"], ["-", "-", "+0", "-2", "-4", "-3", "+3"])           # Slope: between High and Med
        marks = {"probe": "S", "confirm": "L"}
        for k in range(6):
            line = curve.band_table(st)[6 + k]
            for i, b in enumerate((HIGH, SLOPE, MED, LOW, MIN), start=2):                 # behind Max and Boost
                h = st["bandstate"][b]["cores"][k]["history"][-1]
                self.assertEqual(line[10 + 9 * i:19 + 9 * i].strip(),
                                 f"{h['value']:+d} {'' if h['ok'] else 'X'}{marks[h['kind']]}", (k, b))
        panel = panel_lines(st, boot)
        self.assertIn("ENTER IN THE BIOS: " + shaper_policy.table_text(st), panel)
        for phase, testing, line in (
                ("verify", {"kind": "core", "core": 3}, "testing core 3 alone with the BIOS values since"),
                ("search", {"kind": "band", "band": MED, "core": 1, "value": -4, "level": "probe"},
                 "testing core 1 at -4 in band Med (short test) since"),
                ("search", {"kind": "allcore", "band": MED}, "testing all cores in band Med (10 min) since"),
                ("search", {"kind": "band", "band": MED, "core": 1, "value": -4, "level": "confirm"},
                 "testing core 1 at -4 in band Med (long test) since")):
            st.update(phase=phase, testing={**testing, "boot": boot, "t": 0})
            panel = panel_lines(st, boot)
            self.assertTrue(any(x.startswith(line) for x in panel), panel)
            self.assertLess(len(panel), 28)
            self.assertLess(max(map(len, curve.band_table(st))), 80)
            self.assertIn(line, "\n".join(curve.status_lines(st, boot)))

    def test_the_panel_at_every_point_of_a_search(self):
        """Also before a band is reached, with Boost and with failures."""
        m = Machine(limits=band_limits(BASE, [0, -3, -4, -6, 0, -1]))
        m.begin_stage(slack=-2)
        save, seen = m.ctx.store.save, []

        def watched(kind, st, **kw):
            save(kind, st, **kw)
            if kind == "shaper":
                seen.append("\n".join(panel_lines(st, m.ctx.system.boot)))
        m.ctx.store.save = watched
        m.service()
        failed = [re.search(r"^core 0 .*(?<!\w)X", x, re.M) for x in seen]         # not the X of the line that explains it
        self.assertTrue(any(failed) and not all(failed))
        self.assertTrue(all("Boost" in x for x in seen))

    def test_the_status_shows_how_far_the_verification_is(self):
        """One row for each part of `curve verify`, with the time left; the tables of the search are marked as old."""
        st = self.searched()
        boot = self.m.ctx.system.boot
        self.assertNotIn("VERIFICATION", "\n".join(curve.status_lines(st, boot)))

        def rows(stage, pos, failed=(), kind=None, at=0, crashed=False, passed=(), **more):
            st.update(phase="verify", testing=kind and {"kind": kind, "core": pos, "band": shaper_policy.ORDER[min(pos, 4)],
                                                        "boot": "before" if crashed else boot, "t": at})
            st["verify"].update(stage=stage, pos=pos, failed=list(failed), passed=list(passed), **more)
            text = curve.status_lines(st, boot, now=600)
            self.assertIn("the search before it (finished):", text)
            self.assertIn("RESULT, round 1 (in the BIOS, being verified):", text)
            start = next(i for i, x in enumerate(text) if x.startswith("VERIFICATION"))
            return [" ".join(x.split()) for x in text[start:text.index("", start)]]

        core, hour, band = "every core alone, 27.3 min each: ", "all cores together, 270 min: ", "every band alone, 10 min each: "
        none = band + "Max - High - Med - Low - Min -"
        self.assertEqual(rows("cores", 2, kind="core", at=300),                               # 5 of 369 min are over
                         ["VERIFICATION, round 1: about 7 h 04 min left if nothing fails",
                          core + "0 ok 1 ok 2 testing 3 - 4 - 5 -", hour + "-", none])
        self.assertEqual(rows("cores", 2)[1], core + "0 ok 1 ok 2 next 3 - 4 - 5 -")           # stopped, or between two tests
        self.assertEqual(rows("cores", 2, kind="core", crashed=True)[1], core + "0 ok 1 ok 2 crashed 3 - 4 - 5 -")
        self.assertEqual(rows("cores", 1, first=4)[1], core + "4 ok 0 next 1 - 2 - 3 - 5 -")   # the one that failed, first
        st["verify"].pop("first")
        self.assertEqual(rows("run", 0, kind="verify", passed=["cores"]),
                         ["VERIFICATION, round 1: about 5 h 10 min left if nothing fails",
                          core + "0 ok 1 ok 2 ok 3 ok 4 ok 5 ok", hour + "testing", none])
        self.assertEqual(rows("bands", 4, failed=[HIGH], kind="diagnose", at=-9000, passed=["cores", "run"]),   # a long test
                         ["VERIFICATION, round 1: about 1 min left", core + "0 ok 1 ok 2 ok 3 ok 4 ok 5 ok", hour + "ok",
                          band + "Max ok High FAILED Med ok Low ok Min testing"])
        self.assertEqual(rows("diagnose", 1, failed=[4], kind="diagnose", at=600),
                         ["VERIFICATION, round 1: about 40 min left to find the band that failed", hour + "FAILED",
                          band + "Max FAILED High testing Med - Low - Min -"])
        self.assertEqual(rows("locate", 2, kind="locate", at=600, core=4),
                         ["VERIFICATION, round 1: about 14 min left to find the band that failed core 4",
                          core + "core 4 FAILED",
                          "that core in every band, 4.7 min each: Max ok High ok Med testing Low - Min -"])
        self.assertIn("testing core 2 inside the window of Med with the BIOS values since",
                      "\n".join(curve.status_lines(st, boot)))
        st["testing"]["load"] = shaper.HEAT
        self.assertIn("testing all cores with the BIOS values (the load before a test of core 2) since",
                      "\n".join(curve.status_lines(st, boot)))
        st.update(phase="done", testing=None)
        st["verify"]["tests"] = shaper_policy.VERIFY_TESTS
        text = curve.status_lines(st, boot)
        self.assertIn("RESULT, round 1 (verified in the BIOS):", text)
        self.assertNotIn("VERIFICATION", "\n".join(text))

    def test_crash_during_verification(self):
        m = self.m
        self.enter_in_bios(self.searched())
        m.curve("verify")
        m.engine.by_tag["verify"] = [MachineReset()]
        m.engine.by_tag["verify-med"] = [MachineReset()]
        m.service()
        st = m.shaper()
        self.assertEqual(st["phase"], "enter")
        self.assertEqual(st["result"]["cs"], [SHAPER[MIN], SHAPER[LOW], SHAPER[MED] + 2, SHAPER[HIGH], 0])   # Med alone
        self.assertEqual(st["crashes"], 2)

    def test_a_failure_with_all_cores_ends_that_part(self):
        """Each of its tests counts: what comes after the one that failed does not run and cannot hide it."""
        m = self.m
        self.enter_in_bios(self.searched())
        m.engine.aside.clear()
        m.engine.by_tag["verify-join"] = [None, fail_named_none()]
        m.curve("verify")
        m.service()
        self.assertEqual((m.shaper()["phase"], m.shaper()["verify"]["round"]), ("enter", 2))
        tags = [r["tag"] for r in m.engine.aside]
        self.assertEqual((tags.count("verify-join"), tags.count("verify-jump"), tags.count("verify-together")), (2, 0, 0))

    def test_verification_rounds_end_without_an_smu_write(self):
        m = self.m
        self.searched()
        for _ in range(shaper_policy.MAX_ROUNDS):
            self.enter_in_bios(m.shaper())
            m.engine.by_tag["verify"] = [fail_named_none()]
            m.curve("verify")
            writes = m.smu_writes()
            m.service()
            self.assertEqual(m.smu_writes(), writes)
        st = m.shaper()
        self.assertEqual(st["phase"], "aborted")
        self.assertIn("6 times", st["note"])

    def test_stop_during_verification_writes_nothing(self):
        m = self.m
        self.enter_in_bios(self.searched())
        m.curve("verify")
        before = m.values()
        m.app.stop_series()
        self.assertEqual(m.values(), before)
        self.assertEqual(m.shaper()["phase"], "verify")

    def test_a_stopped_verification_goes_on_where_it_was(self):
        m = self.m
        self.enter_in_bios(self.searched())
        self.assertEqual(m.curve("verify", "--final-hours", "0.5"), 0)
        with self.assertRaisesRegex(TuneError, "the verification is running"):
            m.curve("verify")
        with self.assertRaisesRegex(TuneError, "--final-hours must be 0.1 or more"):
            m.curve("verify", "--final-hours", "0.05")
        m.engine.by_tag["verify-core3-switch"] = [Stopped("stop requested")]
        m.service()
        m.app.stop_series()
        m.engine.runs.clear()
        self.assertEqual(m.curve("verify"), 0)
        m.service()
        self.assertEqual(m.shaper()["phase"], "done")
        self.assertTrue(m.engine.runs[0]["tag"].startswith("verify-core3-"), m.engine.runs[0]["tag"])
        self.assertEqual(next(r["seconds"] for r in m.engine.runs if r["phases"] == shaper.VERIFY_PHASES), 1800)


def co_result(limits=LIMITS):
    """What the CO search of the fake machine ends with: a core without a window is judged by every band, so its
    limit is the highest of its band limits."""
    return [max(limits[b][k] for b in range(5)) for k in range(6)]


class Curve(unittest.TestCase):
    """`curve start`: the stage from a finished CO search, or the search first and the stage after it through the one
    service; and what it refuses."""

    def start(self, m, *argv):
        return m.curve("start", *argv)

    def test_an_unfinished_stage_keeps_its_settings(self):
        """Refused by name before anything is measured or stopped; the values it has already are no change."""
        m = Machine()
        m.co_done()
        self.start(m)
        before, runs = m.shaper(), len(m.engine.runs)
        for argv in (("--range", "20"), ("--points", "3500,4100,4700,5200"), ("--band-minutes", "20"),
                     ("--band-core-minutes", "15"), ("--loads", "storm")):
            with self.assertRaisesRegex(TuneError, f"unfinished Curve Shaper stage keeps .* leave out {argv[0]} to resume it.*"
                                                   "curve start --fresh"):
                self.start(m, *argv)
        for option, value in (("--floor", "-30"), ("--margin", "2"), ("--known-fail", "-30,-30,-30,-30,-30,-30")):
            with self.assertRaisesRegex(TuneError, f"{option}: for the CO search only, and that one is finished"):
                self.start(m, f"{option}={value}")
        self.assertEqual((m.shaper(), len(m.engine.runs), m.launched), (before, runs, [1]))
        p = before["params"]
        self.start(m, "--range", str(p["range"]), "--band-minutes", str(p["band_minutes"]))
        self.assertEqual((m.shaper()["params"], m.launched), (p, [1, 1]))

    def test_the_settings_of_a_stage_that_waits_for_the_co_search(self):
        """They can change until the stage begins: its bands are checked again."""
        m = Machine()
        self.start(m, "--range", "20")
        self.start(m, "--points", "3500,4100,4700,5200")
        p = m.ctx.store.load("co")["params"]
        self.assertEqual((p["stage2"]["range"], p["stage2"]["points"]), (20, [3500, 4100, 4700, 5200]))
        self.assertEqual([b["hi_khz"] for b in p["stage2"]["bands"][:4]], [3_500_000, 4_100_000, 4_700_000, 5_200_000])

    def test_the_stage_starts_from_a_finished_co_search(self):
        m = Machine()
        m.co_done()
        self.start(m)
        self.assertEqual((m.launched, m.ctx.store.active()), ([1], "shaper"))
        self.assertIn(curve.HEAT_NOTE, m.lines)
        self.assertIn(curve.BIOS_NOTE, m.lines)
        self.assertTrue(any("held" in line for line in m.lines))           # the window probe ran
        co_st, sh = m.ctx.store.load("co"), m.shaper()
        self.assertEqual((co_st["phase"], co_st["result"], co_st["chained"]), ("done", BASE, True))
        self.assertEqual((sh["phase"], sh["base"], sh["params"]["core_minutes"]), ("search", BASE, 52.0))
        self.assertEqual([r["tag"] for r in m.engine.runs if r["tag"].startswith("core")], [])   # no CO search ran
        m.service()
        self.assertEqual((m.shaper()["phase"], m.shaper()["result"]["cs"]), ("enter", SHAPER))
        text = m.app.status_text(0)
        self.assertIn("== co (CO search)", text)
        self.assertIn("== curve (Curve Shaper stage)", text)
        self.assertIn("the base of the Curve Shaper stage", text)
        self.assertNotIn("RESULT (enter in the BIOS, Curve Optimizer per core", text)     # only the stage's table
        with self.assertRaisesRegex(TuneError, "--plan: for the CO search only, and that one is finished"):
            self.start(m, "--plan", "zen5")
        with self.assertRaisesRegex(TuneError, "has a result already.*--fresh"):
            self.start(m)

    def test_without_a_co_search_it_runs_first_and_the_stage_follows(self):
        m = Machine()
        self.start(m, "--band-core-minutes", "12")
        self.assertEqual(m.launched, [1])
        st = m.ctx.store.load("co")
        self.assertEqual((st["phase"], st["params"]["chain"], st["params"]["stage2"]["core_minutes"]), ("search", True, 12))
        self.assertEqual(len(st["params"]["stage2"]["bands"]), 5)
        self.assertTrue(any("No finished CO search" in line for line in m.lines))
        self.assertTrue(any("held" in line for line in m.lines))           # the window probe ran, before anything
        self.assertIn("sudo gratwanderung ram", m.log(100, "co"))
        m.service()
        co_st, sh = m.ctx.store.load("co"), m.shaper()
        base = co_result()
        self.assertEqual((co_st["phase"], co_st["result"], co_st["chained"]), ("done", base, True))
        self.assertEqual((sh["phase"], sh["base"]), ("enter", base))
        self.assertEqual(sh["result"]["co"], base)
        want = [max(LIMITS[b][k] - base[k] for k in range(6)) for b in range(5)]
        want[HIGH] = max(0, want[HIGH])                                     # no core passed below its result alone
        want[MAX] = 0
        self.assertEqual(sh["result"]["cs"], want)
        check_safe(self, sh)
        self.assertEqual(m.ctx.systemd.calls.count("remove"), 1)            # only at the very end
        self.assertIn("the Curve Shaper stage starts now", m.log(5, "co"))

    def test_crash_in_the_last_co_test_and_the_first_test_of_the_stage(self):
        m = Machine()
        self.start(m)
        m.engine.by_tag["final"] = [MachineReset()]
        m.engine.by_tag["high-core0-storm"] = [MachineReset()]
        m.service()
        self.assertEqual(m.crashes, 2)
        self.assertEqual(m.ctx.store.load("co")["crashes"], 1)
        self.assertEqual(m.shaper()["crashes"], 1)
        self.assertEqual(m.shaper()["phase"], "enter")
        self.assertEqual(m.ctx.store.load("co")["result"], [v + 1 for v in co_result()])   # the freeze: every core +1

    def test_the_search_and_the_stage_each_have_their_running_time(self):
        """The search's stops in the save that ends it, before the hand-over. The stage counts from its own first test, in the
        same service: together they ran from the start command to the end."""
        m = Machine()
        t0 = m.ctx.system.time()
        self.start(m)
        m.engine.by_tag["final"] = [lambda: setattr(m.ctx.system, "clock", m.ctx.system.clock + 700)]
        m.engine.by_tag["high-core0-storm"] = [lambda: setattr(m.ctx.system, "clock", m.ctx.system.clock + 50)]
        m.service()
        search, stage = m.ctx.store.load("co"), m.shaper()
        self.assertEqual((search["phase"], search["run_from"], stage["phase"], stage["run_from"]), ("done", None, "enter", None))
        self.assertGreaterEqual(search["run_s"], 700)
        self.assertGreaterEqual(stage["run_s"], 50)
        self.assertLess(stage["run_s"], 700)                                # not the search's time
        self.assertAlmostEqual(search["run_s"] + stage["run_s"], m.ctx.system.time() - t0)

    def test_crash_between_the_search_and_the_stage(self):
        """The CO search was saved as done, but the machine went down before the stage was written: the next service
        start hands over."""
        m = Machine()
        m.co_done(chain=True)
        m.ctx.store.set_active("co")
        m.service()
        self.assertEqual(m.shaper()["phase"], "enter")
        self.assertTrue(m.ctx.store.load("co")["chained"])

    def test_crash_right_after_the_hand_over(self):
        """The stage was written and the CO search marked as handed over, but the machine went down before the stage was named
        as the series to run: the next service start runs the stage, and does not take the finished search for the end."""
        m = Machine()
        m.begin_stage(chain=True)
        self.assertTrue(m.ctx.store.load("co")["chained"])
        m.ctx.store.set_active("co")                # as before the last write of the hand-over
        m.service()
        self.assertEqual((m.ctx.store.active(), m.shaper()["phase"]), ("shaper", "enter"))

    def test_a_pending_hand_over_arms_recovery_for_the_stage(self):
        """The service starts on a co.json that is done with the hand-over still pending: the watchdog and the
        panic settings must be armed before the stage runs its first test, and removed at the end."""
        m = Machine()
        events = []

        class Recovery:
            def __enter__(self):
                events.append("arm")

            def __exit__(self, *exc):
                events.append("disarm")
        m.app.recovery = lambda log: Recovery()
        m.co_done(chain=True)
        m.ctx.store.set_active("co")
        seen = []
        m.engine.outcomes = [lambda: seen.append(list(events))]
        m.service()
        self.assertEqual(m.shaper()["phase"], "enter")
        self.assertEqual(seen, [["arm"]])
        self.assertEqual(events, ["arm", "disarm"])

    def test_another_machine_halts_the_stage_and_its_resume(self):
        m = Machine()
        m.begin_stage()
        st = m.shaper()
        st["cpus"] = [st["cpus"][1], st["cpus"][0]] + st["cpus"][2:]     # Linux numbers the cores differently
        m.ctx.store.save("shaper", st)
        m.t.values = {0: -7}
        m.service()
        st = m.shaper()
        self.assertIn("not the machine the series started on", st["note"])
        self.assertEqual((st["phase"], m.engine.runs), ("search", []))
        self.assertEqual(m.t.values.get(0), -7)                             # untouched: no SMU write at all
        with self.assertRaisesRegex(TuneError, "started on another machine.*curve start --fresh"):
            self.start(m)
        self.assertEqual(m.launched, [])

    def test_the_stage_is_not_added_while_the_co_search_runs(self):
        """`curve start` over a running CO search: the check for the stage loads core 0 under a frequency cap, so it
        does not run beside a test of the search. Refused; after a stop it goes ahead, and the search keeps its state."""
        m = Machine()
        m.app.cmd_co(cli.build_parser().parse_args(["co", "start"]))
        created = m.ctx.store.load("co")["created"]
        m.ctx.systemd.active = True                       # the service runs a test now
        m.lines.clear()
        with self.assertRaisesRegex(TuneError, "stop it first"):
            self.start(m)
        self.assertFalse(any("frequency windows hold" in line for line in m.lines))
        self.assertFalse(m.ctx.store.load("co")["params"]["chain"])
        self.assertNotIn("stop", m.ctx.systemd.calls)
        m.app.stop_series()
        self.start(m, "--fresh")                          # --fresh is the stage's: the search is not discarded
        self.assertTrue(any("frequency windows hold" in line for line in m.lines))
        st = m.ctx.store.load("co")
        self.assertEqual((st["params"]["chain"], st["created"], st["phase"]), (True, created, "search"))
        self.assertIn("the Curve Shaper stage follows this search", m.log(5, "co"))
        m.ctx.store.set_stop(True)
        m.app.cmd_co(cli.build_parser().parse_args(["co", "start"]))        # `co start` leaves the hand-over
        self.assertTrue(m.ctx.store.load("co")["params"]["chain"])

    def test_fresh_starts_the_stage_over_and_keeps_the_co_result(self):
        m = Machine()
        m.co_done()
        self.start(m)
        m.service()
        files = {k: fakes.read_bytes(m.ctx.paths.state(k)) for k in ("co", "shaper")}
        self.start(m, "--fresh")
        arch = self.archived(m)
        self.assertEqual([n.split("-")[0] + n[-11:] for n in arch], ["shaper-enter.json"])
        self.assertEqual(list(arch.values()), [files["shaper"]])
        self.assertEqual(m.shaper()["phase"], "search")
        self.assertEqual(fakes.read_bytes(m.ctx.paths.state("co")), files["co"])

    def test_co_start_over_a_curve_search_archives_both(self):
        """co.json and shaper.json belong together: a new CO search archives both, and the old stage goes."""
        m = Machine()
        m.begin_stage()
        files = {k: fakes.read_bytes(m.ctx.paths.state(k)) for k in ("co", "shaper")}
        m.ctx.store.set_stop(True)                                          # the stage is stopped
        m.app.cmd_co(cli.build_parser().parse_args(["co", "start"]))
        self.assertEqual(sorted(self.archived(m).values()), sorted(files.values()))
        self.assertIsNone(m.shaper())
        self.assertIn("earlier series: 2", m.app.status_text(0))

    @staticmethod
    def archived(m):
        d = m.ctx.paths.archive
        out = {}
        for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            with open(os.path.join(d, n), "rb") as f:
                out[n] = f.read()
        return out

    def test_the_stage_does_not_run_on_a_core_unstable_at_stock(self):
        """A positive value in the CO result: CO 0 fails for that core, so the safe end of a band's range does not
        hold. `curve start` refuses before it loads anything, and the hand-over after the search stops."""
        m = Machine()
        m.co_done(base=BASE[:2] + [2] + BASE[3:])
        with self.assertRaisesRegex(TuneError, "core 2 \\+2.*fails at CO 0, the BIOS baseline.*PBO"):
            self.start(m)
        self.assertIsNone(m.shaper())
        self.assertFalse(any("held" in line for line in m.lines))          # the window probe did not run
        st = m.co_done(chain=True, base=BASE[:2] + [2] + BASE[3:])
        m.ctx.store.set_active("co")
        series = m.app.series("co")
        self.assertFalse(series.before(st))                                  # the pending hand-over is refused
        st = m.ctx.store.load("co")
        self.assertEqual((st["params"]["chain"], st.get("chained")), (False, None))
        self.assertIn("the Curve Shaper stage does not run", st["note"])
        self.assertIsNone(m.shaper())
        self.assertEqual(m.values(), [0] * 6)

    def test_refused_without_frequency_windows(self):
        m = Machine()
        with open(os.path.join(m.sysfs, "cpu0", "cpufreq", "scaling_driver"), "w") as f:
            f.write("acpi-cpufreq\n")
        with self.assertRaisesRegex(TuneError, "cannot run here.*co start"):
            self.start(m)
        self.assertIsNone(m.ctx.store.load("co"))                           # nothing was written
        self.assertEqual(m.launched, [])
        self.assertEqual(m.values(), [0] * 6)

    def test_refused_when_the_windows_do_not_hold(self):
        m = Machine()
        m.engine.cpufreq = None                     # the load does not follow the limits
        with self.assertRaisesRegex(TuneError, "did not hold"):
            self.start(m)
        self.assertIsNone(m.ctx.store.load("co"))
        self.assertEqual(fakes.read_window(m.sysfs, 0), DEFAULT_WINDOW)
        m.co_done()
        with self.assertRaisesRegex(TuneError, "did not hold"):
            self.start(m)
        self.assertIsNone(m.shaper())

    def test_refused_on_ryzen_7000(self):
        m = Machine()
        m.ctx.system.cpuinfo_text = fakes.CPUINFO_9600X.replace("cpu family\t: 26", "cpu family\t: 25").replace(
            "model\t\t: 68", "model\t\t: 97").replace("9600X", "7600X")
        m.t.code = 20
        with self.assertRaisesRegex(TuneError, "the whole method here.*co start"):
            self.start(m)
        self.assertIsNone(m.ctx.store.load("co"))

    def test_bad_options(self):
        m = Machine()
        m.co_done()
        for argv in (["--range", "0"], ["--band-minutes", "0.5"], ["--band-core-minutes", "0"]):
            with self.assertRaises(TuneError, msg=argv):
                self.start(m, *argv)
        self.assertIsNone(m.shaper())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.build_parser().parse_args(["curve", "start", "--stage", "2"])

    def test_co_start_names_curve_start_on_ryzen_9000(self):
        m = Machine()
        a = cli.build_parser().parse_args(["co", "start"])
        m.app.cmd_co(a)
        st = m.ctx.store.load("co")
        self.assertEqual((st["params"]["chain"], st["params"]["plan"]["name"]), (False, "zen5"))
        self.assertTrue(any("curve start" in line for line in m.ctx.log("co").tail(50)))

    def test_with_co_takes_the_co_result_also_under_a_stage(self):
        m = Machine()
        m.begin_stage()
        m.t.loaded = True
        self.assertEqual(cli.CoHook(m.app).apply_result(), BASE)

    def test_curve_probe(self):
        m = Machine()
        a = cli.build_parser().parse_args(["curve", "probe"])
        self.assertEqual(m.app.cmd_curve(a), 0)
        self.assertTrue(any("every window held" in line for line in m.lines))
        m.engine.cpufreq = None
        self.assertEqual(m.app.cmd_curve(a), 1)

    def test_sigterm_during_curve_probe_restores_the_windows(self):
        m = Machine()
        load = m.engine.load_cpu
        caught = []

        def load_then_term(cpu, seconds, tag="calibration"):
            p = load(cpu, seconds, tag)
            os.kill(os.getpid(), signal.SIGTERM)
            return p
        m.engine.load_cpu = load_then_term
        guard = signal.signal(signal.SIGTERM, lambda *x: caught.append(1))
        try:
            with self.assertRaises(KeyboardInterrupt):
                m.app.run(cli.build_parser().parse_args(["curve", "probe"]))
        finally:
            signal.signal(signal.SIGTERM, guard)
        self.assertEqual(caught, [])
        self.assertEqual(fakes.read_window(m.sysfs, 0), DEFAULT_WINDOW)

    def test_what_does_not_fit_the_stage_is_refused(self):
        m = Machine()
        with self.assertRaisesRegex(TuneError, "nothing to verify: `curve verify` follows a finished Curve Shaper stage"):
            m.curve("verify")
        m.co_done()
        self.start(m)
        before = m.shaper()
        with self.assertRaisesRegex(TuneError, "the Curve Shaper stage is running; stop it first"):
            self.start(m, "--fresh")
        with self.assertRaisesRegex(TuneError, "nothing to verify"):
            m.curve("verify")
        self.assertEqual((m.shaper(), m.launched), (before, [1]))

    def test_resume_a_stopped_stage(self):
        m = Machine()
        m.begin_stage()
        m.ctx.store.set_stop(True)
        self.start(m)
        self.assertFalse(m.ctx.store.stopping())
        self.assertEqual(m.launched, [1])
        self.assertEqual(m.ctx.store.load("co")["phase"], "done")          # the CO search untouched


if __name__ == "__main__":
    unittest.main()
