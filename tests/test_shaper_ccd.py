# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The Curve Shaper stage on a CPU whose CCDs have their points in different places: the points of each CCD
(points.per_ccd), and windows for each CCD in the stage (shaper_policy.window_groups, shaper.ShaperSeries.run_window)."""

import contextlib
import os
import re
import tempfile
import unittest

import fakes
from gratwanderung_tune import cli, co, curve, freqwin, hardware, points, rank, shaper_policy, watch
from gratwanderung_tune import engine as eng
from gratwanderung_tune.smu import GRANITE_RIDGE, shaper_rows
from gratwanderung_tune.state import TuneError
from test_shaper_service import Machine, band_limits, fail_named_none

CORES = fakes.smt_cores(16)
SLOTS = list(range(16))
CCD = [k // 8 for k in range(16)]
MIN_KHZ, MAX_KHZ = 615_790, 5_998_000
# Where the two CCDs of the fake CPU have their points (Min to Max), and the clock their cores reach: as measured on one
# Ryzen 9 9950X (docs/SEARCHES.md).
TRUTH = ([3925, 4200, 4825, 5175, 5800], [3600, 4200, 4800, 5500, 5900])
REACH = (5650, 5400)
POINTS = [[3925, 4200, 4825, 5175], [3600, 4200, 4800, 5500]]
BASE = [-25, -25, -30, -12, -25, -12, -30, -25, -34, -36, -38, -35, -40, -33, -36, -37]


class Machine2(Machine):
    """The fake machine with 16 cores in two CCDs."""

    def __init__(self, limits=None, crash_depth=100, truth=TRUTH, reach=REACH):
        root = tempfile.mkdtemp(prefix="gw-ccd-")
        self.ctx = fakes.make_ctx()
        self.ctx.system.cpuinfo_text = fakes.cpuinfo("AMD Ryzen 9 9950X 16-Core Processor")
        self.t = fakes.FakeTransport(lock=self.ctx.lock, slots=SLOTS)
        self.sysfs = fakes.fake_sysfs_cpus(root, cores=CORES, l3=lambda k: k // 8)
        fakes.fake_sysfs_cpufreq(root, cpus=32, max_khz=MAX_KHZ)
        self.windows = freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.sysfs)
        self.bands = freqwin.make_bands(freqwin.DEFAULT_POINTS_MHZ, MIN_KHZ, MAX_KHZ)
        self.bands += [freqwin.boost_band(self.bands), freqwin.slope_band(self.bands)]
        self.engine = fakes.FakeEngine(self.t, list(BASE), cpus=CORES, slots=SLOTS,
                                       band_limits=[list(x) for x in limits or band_limits(BASE, [0] * 5)],
                                       cpufreq=self.sysfs, bands=self.bands, crash_depth=crash_depth)
        self.lines = []
        self.launched = []
        msrs = fakes.ShapedMsrs(self.t, self.sysfs, truth[0], reach[0])
        msrs.of_cpu = {c: (truth[1], reach[1]) for k in range(8, 16) for c in CORES[k]}
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=self.engine,
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None,
                           windows=self.windows, probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None}, msrs=msrs)
        self.app.launch = lambda: self.launched.append(1)
        self.crashes = 0
        real_run = self.ctx.system.run

        def run(cmd, timeout=60):                 # modprobe loads the driver, as on the machine
            if cmd == ["modprobe", "ryzen_smu"]:
                self.t.loaded = True
            return real_run(cmd, timeout)
        self.ctx.system.run = run

    def co_done(self, chain=False, base=BASE, slack=None):
        """As Machine.co_done(), for the 16 cores. slack: every core passed its end test alone at base + slack."""
        st = co.new_state(fakes.co_params(), CORES, SLOTS, GRANITE_RIDGE.name, "now")
        st.update(phase="done", result=list(base))
        if slack is not None:
            for c, v in zip(st["cores"], base, strict=True):
                c["search"].update({"pass": v + slack, "fail": v + slack - 1})
                c["end_passed"] = v + slack
        self.ctx.store.save("co", st)
        return st

    def values(self):
        return [self.t.values.get(s, 0) for s in SLOTS]

    def reboot(self):
        self.crashes += 1
        self.t.reset()
        self.t.loaded = False
        self.ctx.system.new_boot()
        fakes.reboot_cpufreq(self.sysfs, self.ctx.paths.cpufreq_saved, max_khz=MAX_KHZ)


    def follow(self):
        """The fake CPU has its points where the stage found them: every core is judged in the windows of its CCD, with the
        table as it is at their tops. Returns the stage."""
        st = self.shaper()

        def seven(bands, boost, slope):
            return [*map(freqwin.Band.from_json, bands), *(x and freqwin.Band.from_json(x) for x in (boost, slope))]
        self.engine.bands = seven(st["bands"], st["boost"], st["slope"])
        self.engine.points_khz = [b.hi_khz for b in self.engine.bands[:5]]
        self.engine.core_bands = [seven(c["bands"], c["boost"], c["slope"]) for cpus in CORES for c in st["ccd"]
                                  if cpus[0] in c["cpus"]]
        return st

    def watch_windows(self):
        """Records at every run of the engine its tag and the limits of a CPU of each CCD and of a second thread."""
        seen, real = [], self.engine.cpu

        def cpu(seconds, tag, **kw):
            seen.append((tag, *(fakes.read_window(self.sysfs, c) for c in (0, 8, 24))))
            return real(seconds, tag, **kw)
        self.engine.cpu = cpu
        return seen


def result(pts, problem=None):
    """What points.evaluate() gives for a core, as far as the judging reads it."""
    return {"points": list(pts), "problem": problem}


def window(st, n, b):
    """(lowest, highest) clock of CCD n's window of band b in kHz; b: 0 to 4, "boost" or "slope"."""
    w = st["ccd"][n][b] if isinstance(b, str) else st["ccd"][n]["bands"][b]
    return w["lo_khz"], w["hi_khz"]


class PointsPerCcd(unittest.TestCase):
    """points.per_ccd and points.next_cores, on results written by hand."""

    # The points and the verdicts of the 16 cores of one Ryzen 9 9950X (2026-12-29, `curve points --cores all`).
    R9950X = {0: ([3915, 4195, 4785, 5220, 5770], True), 1: ([3930, 4195, 4800, 5205, 5790], False),
              2: ([3915, 4195, 4825, 5175, 5860], False), 3: ([3970, 4245, 4750, 5210, 5800], True),
              4: ([3970, 4240, 4760, 5240, 5775], True), 5: ([3950, 4190, 4805, 5180, 5785], True),
              6: ([3885, 4165, 4840, 5175, 5840], False), 7: ([3875, 4170, 4830, 5180, 5800], True),
              8: ([3635, 4165, 4795, 5535, 5775], False), 9: ([3600, 4200, 4805, 5515, 5790], True),
              10: ([3640, 4135, 4840, 5370, 5430], False), 11: ([3610, 4200, 4805, 5500, 6225], True),
              12: ([3610, 4205, 4805, 5505, 5740], False), 13: ([3600, 4205, 4790, 5520, 5790], False),
              14: ([3600, 4155, 4870, 5255, 5305], False), 15: ([3575, 4190, 4810, 5515, 5665], False)}
    TOPS = [MAX_KHZ, MAX_KHZ]

    def measured(self, *cores):
        return {k: result(self.R9950X[k][0], "the points do not add up" if self.R9950X[k][1] else None)
                for k in (cores or self.R9950X)}

    def test_the_cores_of_a_9950x(self):
        """One set for all cores does not come about: the first core's readings were rejected, and the CCDs differ. Each CCD
        has the median of its accepted cores. On two cores of the second CCD the measurement put High at the core's own
        highest clock, far from the others: High does not have to agree."""
        all16 = self.measured()
        self.assertEqual(points.agreed(all16, MAX_KHZ), (None, "core 0: the points do not add up"))
        self.assertEqual(points.per_ccd(all16, CCD, self.TOPS), (POINTS, None))
        self.assertEqual(points.per_ccd_text(POINTS), "CCD 0 3925 4200 4825 5175, CCD 1 3600 4200 4800 5500 MHz")
        # what `curve start` measures there by itself: cores 0 and 8, then core 1 for the rejected core 0
        self.assertEqual(points.per_ccd(self.measured(0, 8, 1), CCD, self.TOPS)[0],
                         [[3925, 4200, 4800, 5200], [3625, 4175, 4800, 5525]])

    def test_a_rejected_core_says_nothing_and_a_ccd_without_another_leaves_no_points(self):
        got, why = points.per_ccd(self.measured(0, 8), CCD, self.TOPS)
        self.assertEqual((got, why), (None, "CCD 0: no core whose readings count (core 0: the points do not add up)"))
        self.assertEqual(points.per_ccd(self.measured(1), CCD, self.TOPS), (None, "CCD 1: no core was measured"))

    def test_the_next_core_of_a_ccd_whose_cores_were_all_rejected(self):
        self.assertEqual(points.CCD_TRIES, 3)
        for cores, more in (((0, 8), [1]),              # core 0 rejected, core 8 accepted
                            ((0, 8, 1), []),            # core 1 accepted
                            ((0, 9), [1, 8]),           # a rejected core of each: the next one of each that has no result
                            ((0, 3, 8), [1]),           # two rejected on the first CCD: its third and last
                            ((0, 3, 4, 8), []),         # three rejected: no fourth
                            ((1, 8), []), ((), [])):    # nothing measured yet: the caller measures the first of each CCD
            self.assertEqual(points.next_cores(self.measured(*cores) if cores else {}, CCD), more, cores)
        seven = self.measured(1, 2, 3, 4, 5, 6, 7)       # the last core of a CCD is rejected too: nothing is left to measure
        self.assertEqual(points.next_cores({0: result([1] * 5, "bad"), **{k: result([1] * 5, "bad") for k in seven}}, CCD), [])

    def test_cores_of_one_ccd_that_differ_would_each_need_a_window(self):
        """Min, Low and Med within 100 MHz of the CCD's (on the 9950X they are within 65). High is left out."""
        self.assertEqual(points.WITHIN_CCD_MHZ, 100)
        base = {0: result([3900, 4200, 4800, 5200, 5800]), 1: result([3900, 4200, 4800, 5200, 5800]),
                8: result([3600, 4200, 4800, 5500, 5900])}
        for t, name in enumerate(("Min", "Low", "Med")):
            off = [3900, 4200, 4800, 5200, 5800]
            off[t] += 125
            got, why = points.per_ccd({**base, 2: result(off)}, CCD, self.TOPS)
            self.assertIsNone(got)
            self.assertEqual(why, f"the cores of CCD 0 do not have the same points: {name} lies at {off[t]} MHz on core 2 and at "
                                  f"{off[t] - 125} MHz on the CCD, and the stage holds the cores of a CCD in one window")
            off[t] -= 25                                # 100 MHz away: still the same
            self.assertEqual(points.per_ccd({**base, 2: result(off)}, CCD, self.TOPS)[1], None)
        high = result([3900, 4200, 4800, 5000, 5800])   # High 200 MHz lower on one core
        self.assertEqual(points.per_ccd({**base, 2: high}, CCD, self.TOPS)[0][0], [3900, 4200, 4800, 5200])

    def test_ccds_with_the_same_points_get_one_set(self):
        """A rejected core kept them from agreeing as they are (points.agreed), not their points."""
        same = {0: result([3600, 4200, 4800, 5300, 5700], "bad"), 1: result([3600, 4200, 4800, 5300, 5700]),
                8: result([3625, 4180, 4810, 5340, 5700])}
        self.assertEqual(points.per_ccd(same, CCD, self.TOPS), ([3600, 4200, 4800, 5325], None))
        other = {**same, 8: result([3625, 4180, 4810, 5375, 5700])}                 # High 75 MHz apart: two sets
        self.assertEqual(points.per_ccd(other, CCD, self.TOPS), ([[3600, 4200, 4800, 5300], [3625, 4175, 4800, 5375]], None))

    def test_points_that_do_not_fit_below_the_maximum_of_their_ccd(self):
        """A High point at or above the CCD's own maximum is put just below it, as for the whole CPU (points.band_points)."""
        two = {0: result([3900, 4200, 4800, 5200, 5800]), 8: result([3600, 4200, 4800, 5500, 5900])}
        self.assertEqual(points.per_ccd(two, CCD, [MAX_KHZ, 5_450_000])[0], [[3900, 4200, 4800, 5200], [3600, 4200, 4800, 5400]])
        self.assertEqual(points.per_ccd(two, CCD, [MAX_KHZ, 4_850_000]),
                         (None, "the points that were measured do not rise from Min to High below the CPU's maximum"))


class Probe(unittest.TestCase):
    """freqwin.probe on the cores of a second CCD, which reach less than the first's."""

    def probe(self, khz, **kw):
        m = Machine2()
        m.engine.reach_khz = {8: khz}
        bands = freqwin.make_bands(POINTS[1], MIN_KHZ, MAX_KHZ)
        lines = []
        ok = freqwin.probe(m.windows, bands, CORES[8], lambda cpu, s: m.engine.load_cpu(cpu, s, tag="window-probe"),
                           lines.append, lambda s: None, **kw)
        self.assertEqual(fakes.read_window(m.sysfs, 8), (MIN_KHZ, MAX_KHZ))
        return ok, lines

    def test_a_window_above_what_the_core_reaches(self):
        """The core runs at 5250 MHz in High's window (4800 to 5500) and in Max's (5500 to 5998): its own maximum. That is
        no window that fails to hold, where it is allowed for (the further CCDs of `curve start`)."""
        ok, lines = self.probe(5_250_000, reach=True)
        self.assertTrue(ok)
        self.assertRegex(lines[3], r"High wanted  4800-5500  MHz  observed 5250-5250 MHz \(median 5250\)  held")
        self.assertRegex(lines[4], r"Max  wanted  5500-5998  MHz  observed 5250-5250 MHz \(median 5250\)  above what this core "
                                   r"reaches: it runs at its own maximum there")
        ok, lines = self.probe(5_250_000)               # as `curve probe` and the first core of `curve start` are judged
        self.assertFalse(ok)
        self.assertIn("NOT HELD", lines[4])

    def test_a_clock_below_what_the_core_reached_before_is_not_its_maximum(self):
        """In Max's window the core runs at 4000 MHz, and in High's it ran at 5250 MHz: something else holds it down."""
        m = Machine2()
        m.engine.reach_khz = {8: 5_250_000}
        lines, loads = [], []

        def load(cpu, s):
            loads.append(cpu)
            if len(loads) == 5:                         # the fifth window: Max
                m.engine.reach_khz = {8: 4_000_000}
            return m.engine.load_cpu(cpu, s, tag="window-probe")
        ok = freqwin.probe(m.windows, freqwin.make_bands(POINTS[1], MIN_KHZ, MAX_KHZ), CORES[8], load, lines.append,
                           lambda s: None, reach=True)
        self.assertFalse(ok)
        self.assertEqual([("NOT HELD" in x, "held" in x) for x in lines], [(False, True)] * 4 + [(True, False)])

    def test_a_core_that_is_held_down_below_a_lower_window(self):
        """At 4000 MHz in Med's window (4200 to 4800): only the windows of High and Max can lie above what a core reaches."""
        ok, lines = self.probe(4_000_000, reach=True)
        self.assertFalse(ok)
        self.assertEqual(["NOT HELD" in x for x in lines], [False, False, True, False, False])

    def test_a_core_that_does_not_follow_its_limits_is_not_taken_for_one_that_reaches_less(self):
        m = Machine2()
        m.engine.unheld = {8}
        lines = []
        ok = freqwin.probe(m.windows, freqwin.make_bands(POINTS[1], MIN_KHZ, MAX_KHZ), CORES[8],
                           lambda cpu, s: m.engine.load_cpu(cpu, s, tag="window-probe"), lines.append, lambda s: None, reach=True)
        self.assertFalse(ok)
        self.assertEqual(sum("NOT HELD" in x for x in lines), 4)            # every window but Max's, which ends at the maximum


class Start(unittest.TestCase):
    """`curve start` on the fake CPU with two CCDs."""

    def sweeps(self, m):
        return [cpu for cpu, _, tag, _ in m.engine.loads if tag == "points"]

    def start(self, m=None):
        m = m or Machine2()
        m.co_done()
        self.assertEqual(m.curve("start"), 0)
        return m, m.shaper(), "\n".join(m.lines)

    def test_each_ccd_gets_its_own_windows(self):
        m, st, text = self.start()
        self.assertEqual(self.sweeps(m), [0, 8])                            # the first core of each CCD
        self.assertEqual([c["cpus"] for c in st["ccd"]], [[*range(8), *range(16, 24)], [*range(8, 16), *range(24, 32)]])
        for got, want in zip((c["points"] for c in st["ccd"]), POINTS, strict=True):
            self.assertTrue(all(abs(g - w) <= 50 for g, w in zip(got[:3], want, strict=False)), (got, want))
        self.assertEqual([c["points"][3] for c in st["ccd"]], [5175, 5400])     # the cores of the second CCD reach 5400 MHz
        for n, c in enumerate(st["ccd"]):
            self.assertEqual([window(st, n, b) for b in range(5)],
                             list(zip([MIN_KHZ, *(p * 1000 for p in c["points"])], [*(p * 1000 for p in c["points"]), MAX_KHZ],
                                      strict=True)))
        # the bands that stand for the whole CPU: the lowest of each point
        low = [min(c["points"][t] for c in st["ccd"]) for t in range(4)]
        self.assertEqual((st["params"]["points"], [b["point_mhz"] for b in st["bands"][:4]]), (low, low))
        each = points.per_ccd_text([c["points"] for c in st["ccd"]])
        self.assertIn(f"the CCDs of this CPU have different points Min to High, measured: {each}. Each CCD gets its own "
                      f"frequency windows", text)
        self.assertIn("checking that the frequency windows of CCD 1 hold under load (cpus [8, 24], about 30 s):", text)
        self.assertRegex(m.log(3), r"bands Min \(616-39\d\d MHz on CCD 0, 616-36\d\d MHz on CCD 1\), Low ")
        self.assertEqual((fakes.read_window(m.sysfs, 0), fakes.read_window(m.sysfs, 8)), ((MIN_KHZ, MAX_KHZ),) * 2)

    def test_a_window_between_two_points_only_where_every_ccd_has_it(self):
        """Slope ends halfway from Med to the maximum, which is above High's point on the first CCD: no CCD gets it, and
        Med then stays at or above High, the rule of a CPU without that window. Boost is there on both."""
        _, st, _ = self.start()
        self.assertEqual(([bool(c["slope"]) for c in st["ccd"]], st["slope"]), ([False, False], None))
        self.assertEqual([bool(c["boost"]) for c in st["ccd"]], [True, True])
        self.assertEqual((window(st, 0, "boost")[0], window(st, 1, "boost")[0], bool(st["boost"])), (5_175_000, 5_400_000, True))
        st["bandstate"][shaper_policy.MED] = {"G": -9}
        st["cs"][shaper_policy.HIGH] = -2
        self.assertEqual(shaper_policy.band_value(st, shaper_policy.MED), -2)
        # every core passed its end test alone 4 steps below its result: with a Boost window High may go that low
        both = [{k: c[k] for k in ("cpus", "points", "bands")} for c in st["ccd"]]
        stage = shaper_policy.new_state(m_co(slack=-4), {"bands": st["bands"], "live": True, "ccd": both}, "now")
        self.assertEqual((stage["boost"], shaper_policy.high_floor(stage)), (st["boost"], -4))
        near = [dict(c) for c in both]                  # a CCD whose High point lies too near its maximum for that window
        near[1]["bands"] = [b.to_json() for b in freqwin.make_bands([3600, 4200, 4800, 5900], MIN_KHZ, MAX_KHZ)]
        stage = shaper_policy.new_state(m_co(slack=-4), {"bands": st["bands"], "live": True, "ccd": near}, "now")
        self.assertEqual((stage["boost"], stage["one_core"], shaper_policy.high_floor(stage)), (None, None, 0))

    def test_a_slope_window_that_only_one_ccd_has(self):
        """With a maximum of 5700 MHz the window Slope ends at 5250 MHz from a Med point at 4800 MHz, below High's point at
        5300 MHz. A CCD with Med at 5000 MHz would need it up to 5350 MHz, above its High point: no Slope for the stage."""
        def ccd(cpus, pts):
            return {"cpus": cpus, "points": pts, "bands": [b.to_json() for b in freqwin.make_bands(pts, MIN_KHZ, 5_700_000)]}
        first, second = [*range(8), *range(16, 24)], [*range(8, 16), *range(24, 32)]
        both = [ccd(first, [3600, 4200, 4800, 5300]), ccd(second, [3600, 4200, 5000, 5300])]
        lowest = [b.to_json() for b in freqwin.make_bands([3600, 4200, 4800, 5300], MIN_KHZ, 5_700_000)]
        stage = shaper_policy.new_state(m_co(), {"bands": lowest, "live": True, "ccd": both}, "now")
        self.assertEqual(([bool(c["slope"]) for c in stage["ccd"]], stage["slope"]), ([True, False], None))
        twice = [both[0], dict(both[0], cpus=second)]
        same = shaper_policy.new_state(m_co(), {"bands": lowest, "live": True, "ccd": twice}, "now")
        self.assertEqual((same["slope"]["lo_khz"], same["slope"]["hi_khz"]), (4_800_000, 5_250_000))
        one = shaper_policy.new_state(m_co(), {"bands": lowest, "live": True}, "now")       # one set of windows: as ever
        self.assertEqual((one["slope"], "ccd" in one), (same["slope"], False))

    def test_the_settings_of_a_stage_that_waits_for_the_co_search(self):
        """Without a finished CO search the stage's options wait in the search. Another option keeps the windows of each
        CCD: the kept readings are judged again, nothing is measured twice. Points given by hand are one set for all."""
        m = Machine2()
        self.assertEqual(m.curve("start"), 0)
        waiting = m.ctx.store.load("co")["params"]["stage2"]
        self.assertEqual((len(waiting["ccd"]), self.sweeps(m)), (2, [0, 8]))
        self.assertEqual(m.curve("start", "--band-minutes", "20"), 0)
        again = m.ctx.store.load("co")["params"]["stage2"]
        self.assertEqual((again["band_minutes"], again["ccd"], again["points"], again["bands"], self.sweeps(m)),
                         (20, waiting["ccd"], waiting["points"], waiting["bands"], [0, 8]))
        runs = len(m.engine.loads)
        self.assertEqual(m.curve("start", "--band-minutes", "20"), 0)           # nothing new: nothing is checked again
        self.assertEqual((m.ctx.store.load("co")["params"]["stage2"], len(m.engine.loads)), (again, runs))
        self.assertEqual(m.curve("start", "--points", "3500,4100,4700,5200"), 0)
        by_hand = m.ctx.store.load("co")["params"]["stage2"]
        self.assertEqual(("ccd" in by_hand, by_hand["points"]), (False, [3500, 4100, 4700, 5200]))

    def test_a_race_inside_a_band_is_refused(self):
        """`rank start --band` holds every core in one window of the stage, and there is one for each CCD here."""
        m, st, _ = self.start()
        with self.assertRaisesRegex(TuneError, "--band races every core inside one frequency window, and the Curve Shaper stage "
                                               "of this CPU has a window for each CCD"):
            rank.band_from_stage(m.ctx, hardware.machine(m.ctx.system, m.sysfs), m.sysfs, "med")
        six = Machine()
        six.begin_stage()
        machine = hardware.machine(six.ctx.system, six.sysfs)
        self.assertEqual(rank.band_from_stage(six.ctx, machine, six.sysfs, "med")[1].name, "Med")

    def test_ccds_whose_cpus_are_not_the_cores_of_the_co_search(self):
        """Every CPU of the stage is in the window of exactly one CCD. A CCD list that leaves one out, or has one twice,
        is no stage."""
        _, st, _ = self.start()
        good = [{k: c[k] for k in ("cpus", "points", "bands")} for c in st["ccd"]]
        for change in (lambda c: c[1]["cpus"].remove(31), lambda c: c[1]["cpus"].append(0), lambda c: c.pop()):
            ccd = [dict(c, cpus=list(c["cpus"])) for c in good]
            change(ccd)
            with self.assertRaisesRegex(TuneError, "the logical CPUs of the CCDs are not those of the cores that the CO search "
                                                   "tested"):
                shaper_policy.new_state(m_co(), {"bands": st["bands"], "live": True, "ccd": ccd}, "now")
        self.assertEqual(len(shaper_policy.new_state(m_co(), {"bands": st["bands"], "live": True, "ccd": good}, "now")["ccd"]), 2)

    def test_each_ccd_has_its_own_maximum(self):
        """Where the kernel gives the cores of a CCD a lower maximum, its Max window ends there, and a High point that was
        measured at or above it is put just below it."""
        m = Machine2()
        for c in (x for cpus in CORES[8:] for x in cpus):
            for name in ("cpuinfo_max_freq", "scaling_max_freq"):
                with open(os.path.join(m.sysfs, f"cpu{c}", "cpufreq", name), "w") as f:
                    f.write("5425000\n")
        m, st, _ = self.start(m)
        self.assertEqual([window(st, n, 4)[1] for n in (0, 1)], [MAX_KHZ, 5_425_000])
        self.assertEqual([c["points"][3] for c in st["ccd"]], [5175, 5375])     # measured at 5400: 50 MHz below the maximum

    def test_the_bands_that_can_act_at_a_clock(self):
        """After a failure of all cores whose core ran no slower than a known clock, a band is tested alone when its value
        can act there on any CCD: up to the highest top of the window above it."""
        _, st, _ = self.start()
        self.assertEqual([window(st, n, 2)[1] for n in (0, 1)], [4_825_000, 4_850_000])
        st["verify"].update(stage="diagnose", clock=4_990_000)                  # 3 % below it: 4840 MHz
        self.assertIn(1, shaper_policy.suspects(st))                            # Low acts up to 4850 MHz on the second CCD
        st["verify"]["clock"] = 5_010_000
        self.assertNotIn(1, shaper_policy.suspects(st))

    def test_a_rejected_first_core_and_the_next_one_of_its_ccd(self):
        m = Machine2()
        m.app.msrs.twice = {0}
        m, st, text = self.start(m)
        self.assertEqual(self.sweeps(m), [0, 8, 1])
        self.assertIn("the readings of a core did not count, so another core of its CCD is measured (core(s) 1):", text)
        self.assertEqual(len(st["ccd"]), 2)

    def test_three_rejected_cores_of_a_ccd_and_the_assumed_points(self):
        m = Machine2()
        m.app.msrs.twice = {0, 1, 2, 3}
        m, st, text = self.start(m)
        self.assertEqual(self.sweeps(m), [0, 8, 1, 2])
        self.assertNotIn("ccd", st)
        self.assertEqual(st["params"]["points"], list(freqwin.DEFAULT_POINTS_MHZ))
        self.assertRegex(text, r"no measured points \(CCD 0: no core whose readings count \(core 0: at \d+ of \d+ clocks the "
                               r"five points raised one by one do not add what all five add together")

    def test_windows_of_a_second_ccd_that_do_not_hold(self):
        """Its cores do not follow their limits: one set of windows with the assumed points, as before there were windows
        for each CCD."""
        m = Machine2()
        m.engine.unheld = set(CORES[8])
        m, st, text = self.start(m)
        self.assertNotIn("ccd", st)
        self.assertEqual(st["params"]["points"], list(freqwin.DEFAULT_POINTS_MHZ))
        self.assertIn("no windows for each CCD (the frequency windows of CCD 1 did not hold (see above)): the search keeps one "
                      "set of windows, with the assumed points", text)

    def test_cores_of_a_second_ccd_that_reach_less_than_their_windows(self):
        m = Machine2()
        m.engine.reach_khz = dict.fromkeys(CORES[8], 5_150_000)
        m, st, text = self.start(m)
        self.assertEqual(len(st["ccd"]), 2)
        self.assertIn("above what this core reaches: it runs at its own maximum there", text)

    def test_one_ccd_or_ccds_that_agree_have_no_such_windows(self):
        m = Machine2(truth=(TRUTH[1], TRUTH[1]), reach=(REACH[1], REACH[1]))
        m, st, text = self.start(m)
        self.assertNotIn("ccd", st)
        self.assertEqual(self.sweeps(m), [0, 8])
        self.assertIn("the points Min to High, measured on this CPU: ", text)
        six = Machine()                                                     # the 9600X of the other tests
        six.begin_stage()
        self.assertNotIn("ccd", six.shaper())


class Stage(unittest.TestCase):
    """The stage's service on the fake CPU with two CCDs: a whole search and the test of its table."""

    LOW = 1
    # Beside BASE: Min takes -8, Low -10 (core 12 only -6), Med -6, High and the window Boost -3, Max nothing.
    LIMITS = band_limits(BASE, [-8, -10, -6, -3, 0, -3], {(12, 1): 4})

    def stage(self, slack=-4, **kw):
        """A new stage from `curve start` whose fake CPU has its points where the stage measured them."""
        m = Machine2(limits=self.LIMITS, **kw)
        m.co_done(slack=slack)
        self.assertEqual(m.curve("start"), 0)
        return m, m.follow()

    def test_every_test_holds_each_ccd_in_its_own_window(self):
        """The search, band by band, and then the test of the table. One table and one order for all cores; a core of the
        second CCD is tested at its CCD's points, and a core of the first at the first's. The load on all cores before a
        storm and the tests of the table at free clocks have no window."""
        m, st = self.stage()
        seen = m.watch_windows()
        m.service()
        free, top = (MIN_KHZ, MAX_KHZ), MAX_KHZ
        index = {"min": 0, "low": 1, "med": 2, "high": 3, "max": 4, "boost": "boost"}
        counts = dict.fromkeys(("band", "join", "free", "alone"), 0)
        for tag, w0, w8, w24 in seen:
            name, second = (tag.split("-") + [""])[:2]
            self.assertEqual(w8, w24, tag)                                  # both threads of a core
            if tag.endswith("-join") and name in index:                    # from the CCD's Med point up, no cap
                want = [(window(st, n, 2)[1], top) for n in (0, 1)]
                counts["join"] += 1
            elif name in index:
                want = [window(st, n, index[name]) for n in (0, 1)]
                counts["band"] += 1
            elif name == "verify" and second in index:                      # a band alone, in the test of the table
                want = [window(st, n, index[second]) for n in (0, 1)]
                counts["alone"] += 1
            else:
                want = [free, free]
                counts["free"] += 1
            self.assertEqual([w0, w8], want, tag)
            if want != [free, free]:
                self.assertNotEqual(w0, w8, tag)                            # in this fake no window is the same on both
        self.assertEqual(counts["alone"], 5)
        self.assertGreater(min(counts["band"], counts["join"], counts["free"]), 40, counts)
        self.assertLessEqual({"min", "low", "med", "high", "boost", "heat", "verify"}, {tag.split("-")[0] for tag, *_ in seen})
        for c in (0, 7, 8, 15, 16, 31):                                     # nothing stays
            self.assertEqual(fakes.read_window(m.sysfs, c), free)
        self.assertNotIn("IGNORED", m.log(6000))

    def test_the_table_it_finds(self):
        """High from its window and the window Boost of both CCDs. Med's window holds -6, but no window tests between Med
        and High here (no Slope), so Med is not entered below High. Low from the one core of the second CCD that needs
        more."""
        m, st = self.stage()
        m.service()
        st = m.shaper()
        self.assertEqual((st["phase"], st["result"]["cs"], st["result"]["co"]), ("enter", [-8, -6, -3, -3, 0], BASE))
        self.assertEqual([st["bandstate"][b]["G"] for b in (0, 1, 2, 3, freqwin.BOOST)], [-8, -6, -6, -3, -3])
        for k in range(16):
            for b in range(5):
                self.assertGreaterEqual(st["result"]["co"][k] + st["result"]["cs"][b], self.LIMITS[b][k], (k, b))
        log = m.log(6000)
        self.assertIn("ALL CORES band Boost (5175-5504 MHz on CCD 0, 5400-5639 MHz on CCD 1) at offset -3", log)
        self.assertRegex(log, r"BAND Low \(3600-4175 MHz on CCD 1\) core 12 offset -\d+ ")
        self.assertRegex(log, r"BAND High \(4825-5175 MHz on CCD 0\) core 0 offset -\d \(CO -25\), short test, [\d.]+ min: "
                              r"1 storm on a hot CPU, then the other loads, then 1 min of the join step \(this core busy, the "
                              r"others on and off together\) at free clocks from 4825 MHz up")
        self.assertRegex(log, r"BAND High \(4850-5400 MHz on CCD 1\) core 8 [^\n]* at free clocks from 4850 MHz up")

    def run_with_clocks(self, *clocks):
        """A passed run whose log has a heartbeat per second with these clocks, as the engine writes them."""
        fd, path = tempfile.mkstemp(suffix=".log")
        with os.fdopen(fd, "w") as f:
            for i, ghz in enumerate(clocks):
                f.write(f"19:55:{i % 60:02d}.405 +00:{i // 60:02d}:{i % 60:02d} HB act= 1/2 units/s=4581 wakeups/s=0 procs=9 "
                        f"procs/s=22 err=0 mem_err=0 | Tctl=63.1 power=34W fmax={ghz:.2f}GHz favg={ghz:.2f}GHz | storm\n")
        self.addCleanup(os.unlink, path)
        return eng.Result(eng.Outcome.PASS, log=path)

    def test_the_clock_of_a_core_is_judged_by_the_window_of_its_ccd(self):
        """5.38 GHz is above High's window of the first CCD (to 5175 MHz) and inside the second's (to 5400 MHz)."""
        fast = self.run_with_clocks(*[5.38] * 60)
        m, st = self.stage()
        m.engine.by_tag["high-core8-storm"] = [fast]                        # a core of the second CCD: it counts
        m.service()
        self.assertEqual((m.engine.by_tag["high-core8-storm"], m.shaper()["phase"]), ([], "enter"))
        self.assertNotIn("IGNORED", m.log(6000))
        m, st = self.stage()
        m.engine.by_tag["high-core0-storm"] = [fast] * 4                    # a core of the first: it tested another band
        m.service()
        self.assertEqual(m.engine.by_tag["high-core0-storm"], [])
        self.assertIn("did not count: the clock was above the window High (4825-5175 MHz) in 60 of 60 s", m.shaper()["note"])
        self.assertEqual(m.log(6000).count("IGNORED core 0 at"), 3)

    def test_the_join_step_is_judged_as_a_run_on_all_cores(self):
        """It runs on every CPU, so the engine reads the fastest one. Where the second CCD has a lower maximum, its join
        window ends lower too, and the clock of a core of the first CCD is no clock above it."""
        m = Machine2(limits=self.LIMITS)
        for c in (x for cpus in CORES[8:] for x in cpus):
            for name in ("cpuinfo_max_freq", "scaling_max_freq"):
                with open(os.path.join(m.sysfs, f"cpu{c}", "cpufreq", name), "w") as f:
                    f.write("5700000\n")
        m.co_done(slack=-4)
        self.assertEqual(m.curve("start"), 0)
        st = m.follow()
        self.assertEqual([window(st, n, 4)[1] for n in (0, 1)], [MAX_KHZ, 5_700_000])
        m.engine.by_tag["high-core8-join"] = [self.run_with_clocks(*[5.90] * 60)]
        m.service()
        self.assertEqual(m.engine.by_tag["high-core8-join"], [])
        self.assertNotIn("IGNORED", m.log(6000))
        m, st = self.stage()                                                # and above every window it does not count
        m.engine.by_tag["high-core8-join"] = [self.run_with_clocks(*[6.30] * 60)]
        m.service()
        self.assertRegex(m.log(6000),
                         r"IGNORED core 8 at -\d in band High: the clock was above the window High \(4825-5998 MHz\)")

    def test_all_cores_together_are_judged_by_the_window_that_ends_highest(self):
        """The engine reads the fastest CPU of a run on all cores, and that may be one of the CCD with the higher window."""
        m, st = self.stage()
        m.engine.by_tag["high-allcores"] = [self.run_with_clocks(*[5.60] * 60), self.run_with_clocks(*[5.38] * 60)]
        m.service()
        log = m.log(6000)
        self.assertEqual(log.count("IGNORED all-core test of band High: the clock was above the window High (4850-5400 MHz)"), 1)
        self.assertEqual(log.count("IGNORED"), 1)

    def test_a_window_that_one_ccd_lost(self):
        """Something sets the limits of the second CCD's CPUs during a test: the result does not count."""
        m, st = self.stage()

        def someone_changes_it():
            for c in CORES[9]:
                with open(os.path.join(m.sysfs, f"cpu{c}", "cpufreq", "scaling_max_freq"), "w") as f:
                    f.write("5998000")
        m.engine.by_tag["high-core0-storm"] = [someone_changes_it]
        m.service()
        self.assertRegex(m.log(6000), r"IGNORED core 0 at [-+]\d+ in band High: the frequency window of cpu9 changed: "
                                      r"4850-5998 MHz instead of 4850-5400 MHz")

    def test_the_status_names_the_windows_of_each_ccd(self):
        m, st = self.stage()
        text = "\n".join(curve.status_lines(st, m.ctx.system.boot_id()))
        self.assertIn("CCD 0 (cpus 0-23): its windows end at 3950, 4175, 4825, 5175 MHz and at its maximum, 5998 MHz", text)
        self.assertIn("CCD 1 (cpus 8-31): its windows end at 3600, 4175, 4850, 5400 MHz and at its maximum, 5998 MHz", text)
        self.assertIn("High (a window per CCD)", text)
        self.assertNotIn("4825-5175", text)
        rows = [watch.as_row(r).text for sec in curve.watch_sections(st, m.ctx.system.boot_id()) for r in sec.rows]
        self.assertTrue(any(re.fullmatch(r"CCD 0 MHz +5998 +5504 +5175 +4825 +4175 +3950", r) for r in rows), rows)
        self.assertTrue(any(re.fullmatch(r"CCD 1 MHz +5998 +5639 +5400 +4850 +4175 +3600", r) for r in rows), rows)
        self.assertFalse(any(r.startswith("up to MHz") for r in rows))

    def test_a_band_alone_in_a_verification(self):
        """`curve verify`, with the table in the BIOS: every band alone holds each CCD in its own window, and the search
        for the band that failed a core holds that core in its CCD's."""
        m, st = self.stage()
        m.service()
        st = m.shaper()
        m.t.bios = dict(zip(SLOTS, st["result"]["co"], strict=True))
        m.t.bios_shaper = shaper_rows(st["result"]["cs"])
        m.reboot()
        m.engine.by_tag["verify-core9-storm-full-gemm"] = [fail_named_none()]    # the first hot storm of a core of the second CCD
        seen = m.watch_windows()
        self.assertEqual(m.curve("verify"), 0)
        m.service()
        located = [(tag, w0, w8) for tag, w0, w8, _ in seen if tag.startswith("locate-")]
        self.assertTrue(located)
        for tag, w0, w8 in located:
            b = {"min": 0, "low": 1, "med": 2, "high": 3, "max": 4}[tag.split("-")[1]]
            self.assertEqual((w0, w8), (window(st, 0, b), window(st, 1, b)), tag)
        self.assertRegex(m.log(200), r"CORE 9 IN BAND Max \(5400-5998 MHz on CCD 1\) with the BIOS values")


def m_co(slack=None):
    """A finished CO search of the 16 cores. slack: every core passed its end test alone at its result + slack."""
    st = co.new_state(fakes.co_params(), CORES, SLOTS, GRANITE_RIDGE.name, "now")
    st.update(phase="done", result=list(BASE))
    for c, v in zip(st["cores"], BASE, strict=True):
        if slack is not None:
            c["search"].update({"pass": v + slack, "fail": v + slack - 1})
            c["end_passed"] = v + slack
    return st


if __name__ == "__main__":
    unittest.main()
