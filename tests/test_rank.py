# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""rank.py: the load ranking against a fake machine whose loads differ in hardness. No root, no hardware."""

import argparse
import contextlib
import io
import json
import math
import os
import random
import subprocess
import tempfile
import unittest
from unittest import mock

import fakes
from fakes import MachineReset
from gratwanderung_tune import cli, co, freqwin, options, plan, rank, runlog, runtime, search, shaper_policy
from gratwanderung_tune import engine as eng
from gratwanderung_tune import loads as ld
from gratwanderung_tune.context import Stopped
from gratwanderung_tune.smu import GRANITE_RIDGE, Smu
from real_engine import ENGINE, needs_engine

FIELD = [-25, -29, -18, -25, -35, -38]
LIFTED = [v + 5 for v in FIELD]
NAMES = list(ld.RACE)
SOME = ["storm", "storm-gemm", "steady-gemm", "burst"]
KEY = {(x.phases, x.mix, x.storm, x.all_cores): x.name for x in ld.BY_NAME.values()}
MIN_KHZ, MAX_KHZ = 615_790, 5_678_948
BANDS = freqwin.make_bands(freqwin.DEFAULT_POINTS_MHZ, MIN_KHZ, MAX_KHZ)


def key_of(run):
    return KEY[(tuple(run["phases"] or ()), run["mix"], run["fixed_storm"], run["cpus"] is None)]


class LoadEngine(fakes.FakeEngine):
    """The fake machine, with a hardness per load: on core k, load X fails at every value at or below
    limits[k] - depth[X] (depth 1: one step past the limit; a list gives one depth per core; default: never). rates[X]
    instead: failures per minute at any value past the limit, at random times. A failing load in `crashing` resets the
    machine; its status file says it ran crash_s seconds. seconds[X]: the time to the failure in the engine's status."""

    def __init__(self, t, limits, depth=None, seconds=None, crashing=(), logdir=None, crash_s=None, clock=None,
                 rates=None, seed=1, **kw):
        kw.setdefault("crash_depth", 100)
        super().__init__(t, limits, **kw)
        self.depth = depth or {}
        self.secs = dict(seconds or {})
        self.crashing = set(crashing)
        self.logdir, self.crash_s, self.clock = logdir, crash_s, clock
        self.load, self.rates, self.rng = None, rates, random.Random(seed)

    def margin(self, k, v, single, phases):
        d = self.depth.get(self.load, 99)
        d = d[k] if isinstance(d, (list, tuple)) else d
        return v - (self.limits[k] - d + 1)

    def cpu(self, seconds, tag, **kw):
        if tag == "heat":
            self.load = None
            return super().cpu(seconds, tag, **kw)
        self.load = KEY[(tuple(kw.get("phases") or ()), kw.get("mix"), kw.get("fixed_storm"), kw.get("cpus") is None)]
        if self.rates is not None:
            rate = self.rates.get(self.load, 0)
            rate = rate[self.core_of(kw["cpus"][0])] if isinstance(rate, (list, tuple)) else rate
            t = self.rng.expovariate(rate / 60) if rate else math.inf
            self.depth[self.load], self.secs[self.load] = (1, t) if t < seconds else (99, None)
        r = super().cpu(seconds, tag, **kw)
        if r.passed:
            return r
        if self.load in self.crashing:
            if self.crash_s is not None:            # what reached the disk before the reset
                path = os.path.join(self.logdir, f"20270115-080000-{tag}.status.json")
                os.makedirs(self.logdir, exist_ok=True)
                with open(path, "w") as f:
                    json.dump({"schema": runlog.STATUS_SCHEMA, "state": "running", "elapsed_s": self.crash_s}, f)
                os.utime(path, (self.clock(), self.clock()))
            raise MachineReset()
        r.status = dict(r.status or {}, first_error={"at_s": self.secs.get(self.load, 30.0), "kind": "compute"},
                        elapsed_s=self.secs.get(self.load, 30.0))
        return r


class Harness:
    def __init__(self, limits=FIELD, **engine_kw):
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        root = tempfile.mkdtemp(prefix="gw-rank-")
        self.sysfs = fakes.fake_sysfs_cpus(root)
        fakes.fake_sysfs_cpufreq(root)                     # the same cpu folder: topology and cpufreq
        self.windows = freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.sysfs)
        engine_kw.setdefault("logdir", self.ctx.paths.logdir)
        engine_kw.setdefault("clock", self.ctx.system.time)
        engine_kw.setdefault("cpufreq", self.sysfs)
        self.engine = LoadEngine(self.t, limits, **engine_kw)
        self.crashes = 0
        self.launched = []

    def smu(self, log=None):
        return Smu.open(self.t, self.ctx.system.cpuinfo(), self.ctx.lock, log)

    def new(self, limits=None, cores=None, **params):
        limits = self.engine.limits if limits is None else limits
        p = {"minutes": 2.0, "rounds": 3, "past": 1, "loads": SOME, "floor": -50, "source": "--offset",
             "search_loads": ["storm"], "search_done": False}
        p.update(params)
        st = rank.new_state(p, fakes.CORES_9600X, fakes.SLOTS_9600X, GRANITE_RIDGE.name, "now", limits,
                            list(range(6)) if cores is None else cores, "seed")
        self.ctx.store.save("rank", st)
        self.ctx.store.set_active("rank")
        return st

    def series(self):
        return rank.RankSeries(self.ctx, self.smu(), self.engine, self.windows, self.sysfs)

    def run(self, max_boots=300):
        """The service, with a reboot after every machine crash, until it returns."""
        for _ in range(max_boots):
            try:
                self.series().service()
            except MachineReset:
                self.crashes += 1
                self.t.reset()
                self.ctx.system.new_boot()
                continue
            return self.ctx.store.load("rank")
        raise AssertionError("the experiment did not end")

    def values(self):
        return [self.t.values.get(s, 0) for s in fakes.SLOTS_9600X]

    def log(self, n=4000):
        return "\n".join(self.ctx.log("rank").tail(n))

    def start(self, **kw):
        d = {"band": None, "cores": None, "minutes": None, "loads": None, "rounds": None, "past": None, "offset": None,
             "fresh": False, "same_cpu": False}
        d.update(kw)
        return rank.start(self.ctx, self.smu, self.engine, self.windows, argparse.Namespace(**d),
                          lambda: self.launched.append(1), lambda: True,
                          probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})

    def windows_back(self):
        """Every CPU at the kernel's own limits, nothing saved."""
        return ([fakes.read_window(self.sysfs, c) for c in range(12)] == [(MIN_KHZ, MAX_KHZ)] * 12
                and not os.path.exists(self.ctx.paths.cpufreq_saved))


def tests_of(st, rnd=None, load=None):
    return [t for t in st["tests"] if rnd in (None, t["round"]) and load in (None, t["load"])]


def finished_co_search(ctx, limits):
    st = co.new_state(fakes.co_params(), fakes.CORES_9600X, fakes.SLOTS_9600X, GRANITE_RIDGE.name, "2026-12-08 10:00:00")
    for c, limit in zip(st["cores"], limits, strict=True):
        s = search.new(-50, 0)
        while not search.done(s):
            v, level = search.candidate(s)
            search.record(s, v, level, v >= limit)
        c["search"] = s
    st.update(phase="done", result=list(limits))
    ctx.store.save("co", st)
    return st


class Loads(unittest.TestCase):
    def test_the_table(self):
        """Every load is a valid engine command line, and no two are the same."""
        self.assertEqual(len(KEY), len(ld.LOADS) + len(ld.PHASE_LOADS) + len(ld.ARRIVAL_LOADS))
        self.assertEqual([(x.name, x.args(), x.all_cores) for x in ld.ARRIVAL_LOADS],
                         [("transition", ["--phases", "transition"], False), ("transition-all", ["--phases", "transition"], True),
                          ("jump-all", ["--phases", "jump"], True)])
        self.assertFalse({x.name for x in ld.ARRIVAL_LOADS} & set(ld.RACE))              # only when --loads names them
        self.assertEqual(ld.BY_NAME["storm"].args(), ["--phases", "stormstart", "--mix", "heavy"])
        self.assertEqual(ld.BY_NAME["veryshort"].args(), ["--phases", "stormstart", "--storm", "4,1,short"])
        self.assertEqual(ld.BY_NAME["switch"].args(), ["--phases", "square,single", "--mix", "heavy"])
        self.assertEqual((ld.ALONE.args(), ld.BY_NAME["only-corestorm"].args()), ([], ["--phases", "corestorm"]))
        for load in ld.BY_NAME.values():
            load.args()
        used = {*plan.test(plan.built_in("zen5"), "end")["loads"], *ld.STAGE_DEFAULT}
        self.assertEqual(used - set(ld.RACE), set())                                                  # they are raced too

    @needs_engine
    def test_the_engine_knows_every_load(self):
        """An option that does not exist comes after those of the load: the engine must complain about that one and no other."""
        for load in ld.BY_NAME.values():
            r = subprocess.run([ENGINE, "cpu", *load.args(), "--duration", "1s", "--nonsense"], check=False, text=True,
                               capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("--nonsense", r.stderr, load.name)
        for name, phases, mix, storm, seconds in ld.SWEEP:
            args = eng.cpu_args(phases=phases, mix=mix, mem=0, fixed_storm=storm)
            r = subprocess.run([ENGINE, *args, "--duration", f"{seconds}s", "--nonsense"], check=False, text=True,
                               capture_output=True)
            self.assertIn("--nonsense", r.stderr, name)

    def test_selection(self):
        self.assertEqual(ld.parse(None, ld.RACE), NAMES)
        self.assertEqual(ld.parse("steady-gemm, storm,storm"), ["steady-gemm", "storm"])
        for bad in ("steady-foo,storm", "", " , "):
            with self.assertRaisesRegex(rank.TuneError, "unknown load.*the loads are: storm"):
                ld.parse(bad)
        self.assertEqual(ld.parse("transition,storm"), ["transition", "storm"])
        self.assertEqual(ld.parse("transition-all,jump-all", all_cores=True), ["transition-all", "jump-all"])
        with self.assertRaisesRegex(rank.TuneError, r"jump-all run\(s\) on all cores: only `rank` without --band can use it"):
            ld.parse("storm,jump-all")
        self.assertEqual(options.parse_cores("3,0-1,1", 6), [3, 0, 1])
        for bad in ("6", "2-1", "x", "1,,2"):
            with self.assertRaises(rank.TuneError, msg=bad):
                options.parse_cores(bad, 6)
        self.assertEqual(rank.parse_offset("-20", 6), [-20] * 6)
        self.assertEqual(rank.parse_offset(",".join(map(str, FIELD)), 6), FIELD)
        for bad in ("-50", "1", "-20,-20", "x"):
            with self.assertRaises(rank.TuneError, msg=bad):
                rank.parse_offset(bad, 6)

    def test_the_phase_of_a_log_line(self):
        for where, name in (("storm on core 0 (cpus 2,8): 4 very short processes", "only-corestorm"),
                            ("storm (5 very short processes at a time) mix=fft", "only-storm"),
                            ("single cpu=3 +smt-sibling steady mix=heavy", "only-single"), ("idle", None), ("", None),
                            (None, None)):
            self.assertEqual(ld.phase_load(where), name)


class Rounds(unittest.TestCase):
    def test_a_round_runs_every_load_once_on_every_core_isolated(self):
        h = Harness()
        h.new(loads=NAMES, past=5)
        st = h.run()
        self.assertEqual((st["phase"], st["round"]), ("done", 1))            # 5 past, and no failure: no core goes further
        pairs = [(t["core"], t["load"]) for t in st["tests"]]
        self.assertEqual(sorted(pairs), sorted((k, n) for k in range(6) for n in NAMES))
        self.assertNotEqual([k for k, _ in pairs], sorted(k for k, _ in pairs))              # cores and loads mixed
        for (k, n), r in zip(pairs, h.engine.runs, strict=True):
            self.assertEqual((key_of(r), r["cpus"]), (n, fakes.CORES_9600X[k]))
            self.assertEqual(r["values"], [FIELD[j] - 5 if j == k else LIFTED[j] for j in range(6)])
            self.assertEqual((r["mem"], r["seconds"], r["stop_on_error"]), (1, 120.0, True))
        self.assertEqual(h.values(), [0] * 6)
        self.assertEqual(h.t.unlocked_calls, 0)

    def test_the_order_is_the_same_after_a_resume_and_new_in_each_round(self):
        h = Harness()
        st = h.new(loads=NAMES)
        first = rank.round_order(st)
        self.assertEqual(first, rank.round_order(st))
        st["round"] = 1
        self.assertNotEqual(first, rank.round_order(st))

    def test_the_race_of_a_core_narrows_to_what_failed_it_and_the_hardest(self):
        """Core 5 fails in `light` only, the softest load of all: it stays in the race of core 5, and in no other."""
        secs = {"storm": 6, "storm-gemm": 20, "burst": 40, "steady-gemm": 90}
        depth = {n: [1] * 5 + [99] for n in secs} | {"light": [99] * 5 + [1]}
        h = Harness(depth=depth, seconds=secs | {"light": 119})
        h.new(loads=[*secs, "light", "switch", "veryshort", "steady-int"])
        st = h.run()

        def ran(rnd, *cores):
            return {t["load"] for t in tests_of(st, rnd) if t["core"] in cores}
        self.assertEqual(ran(0, 0), set(st["params"]["loads"]))
        self.assertEqual((ran(1, *range(5)), ran(2, *range(5))), (set(secs), set(secs)))        # they failed these cores
        self.assertEqual((ran(1, 5), ran(2, 5)), ({*secs, "light"}, {"storm", "storm-gemm", "burst", "light"}))
        self.assertEqual((st["round"], st["counted"], st["past"]), (3, [3] * 6, [1] * 6))
        self.assertEqual(rank.choose(st), {"loads": ["storm", "light"],
                                           "cores": {**dict.fromkeys(range(5), "storm"), 5: "light"}})

    def test_few_failures_drop_no_load(self):
        """With failures of only 2 loads the others may just have been lucky: all go on."""
        h = Harness(depth={"storm": 1, "steady-gemm": 1})
        h.new(rounds=2)
        st = h.run()
        self.assertEqual(len(tests_of(st, 1)), 24)

    def test_a_core_that_no_load_fails_goes_further_alone(self):
        h = Harness(depth={"storm": [1, 1, 1, 3, 1, 99]})
        h.new(rounds=2)
        st = h.run()
        self.assertEqual((st["phase"], st["past"], st["counted"]), ("done", [1, 1, 1, 3, 1, 5], [2, 2, 2, 2, 2, 1]))
        self.assertEqual({t["value"] for t in st["tests"] if t["core"] == 0}, {-26})
        self.assertEqual({t["value"] for t in st["tests"] if t["core"] == 3}, {-26, -27, -28})
        self.assertEqual({t["value"] for t in st["tests"] if t["core"] == 5}, {-39, -40, -41, -42, -43})
        self.assertIn("core 3: no load failed it, so it goes on at -27", h.log())
        text = "\n".join(rank.status_lines(st, "b"))
        self.assertIn("  core 5: NOT COVERED, no load failed it down to -43", text)

    def test_loads_on_all_cores(self):
        """`jump-all` and `transition-all` run on every CPU, with one core past its limit. A failure of that core counts, but the
        load is none for a search, which tests one core at a time."""
        h = Harness(depth={"transition-all": 1, "jump-all": [99, 99, 99, 99, 99, 1]})
        h.new(cores=[2, 5], loads=["transition-all", "jump-all", "transition"], rounds=2, minutes=10.0)
        st = h.run()
        runs = [r for r in h.engine.runs if key_of(r) in ("transition-all", "jump-all")]
        self.assertTrue(runs)
        for r in runs:
            under = [k for k in range(6) if r["values"][k] < FIELD[k]]
            self.assertEqual((r["cpus"], r["mem"], r["seconds"], len(under)), (None, 1, 600.0, 1))
            self.assertIn(under[0], (2, 5))
            self.assertEqual(r["values"], [FIELD[j] - 1 if j == under[0] else LIFTED[j] for j in range(6)])
        self.assertTrue(all(r["cpus"] in fakes.CORES_9600X for r in h.engine.runs if r not in runs))
        self.assertEqual((st["phase"], rank.covered(st, 2), rank.covered(st, 5)), ("done", True, True))
        self.assertEqual(rank.choose(st), {"loads": [], "cores": {}})
        text = rank.advice(st)
        self.assertTrue(text[0].startswith("ONLY LOADS ON ALL CORES FAILED A CORE: a search that tests one core"), text[0])
        self.assertIn("  core 2: NOT COVERED, only transition-all failed it, on all cores", text)
        self.assertRegex(text[-1], r"  core 5: NOT COVERED, only (transition|jump)-all, (transition|jump)-all failed it")
        # a load of one core that fails them as well is the one for the search
        h = Harness(depth={"transition-all": 1, "transition": 1})
        h.new(cores=[2, 5], loads=["transition-all", "transition"], rounds=2)
        st = h.run()
        self.assertEqual(rank.choose(st), {"loads": ["transition"], "cores": {2: "transition", 5: "transition"}})
        self.assertIn("co start --fresh --loads storm,transition", rank.advice(st)[-1])

    def test_one_failure_is_repeated_before_it_counts(self):
        """A core covered by chance is none: the load must fail it twice, in at most 3 rounds more."""
        h = Harness()
        h.new(cores=[0], rounds=1, loads=["storm", "switch"], past=5)
        fail = eng.Result(eng.Outcome.FAIL, "gratwanderung: x", 0, from_status=True)
        h.engine.by_tag["rank-core0-switch-co-30"] = [fail]
        st = h.run()
        self.assertEqual((st["round"], st["counted"][0], rank.covered(st, 0)), (4, 4, False))
        self.assertIn("  core 0: switch, 1 of 4 tests failed (once: not certain)", rank.advice(st))
        h = Harness()
        h.new(cores=[0], rounds=1, loads=["storm", "switch"], past=5)
        h.engine.by_tag["rank-core0-switch-co-30"] = [fail, None, fail]
        st = h.run()
        self.assertEqual((st["round"], rank.covered(st, 0)), (3, True))

    def test_the_phase_that_failed_in_alone_joins_the_race(self):
        """`alone` finds a kind of failure that no load of the table has: its phase is raced as a load of its own, on that
        core only, and is chosen instead of `alone`."""
        h = Harness(depth={"alone": [1, 99, 99, 99, 99, 99], "only-stagger": [1, 99, 99, 99, 99, 99],
                           "storm": [99, 1, 1, 1, 1, 1]}, seconds={"alone": 30, "only-stagger": 60})
        h.new(loads=["storm", "switch", "burst", "light", "alone"])
        real = h.engine.cpu

        def with_a_log(seconds, tag, **kw):
            r = real(seconds, tag, **kw)
            if not r.passed:
                os.makedirs(h.ctx.paths.logdir, exist_ok=True)
                r.log = os.path.join(h.ctx.paths.logdir, f"20270101-000000-{tag}.log")
                with open(r.log, "w") as f:
                    f.write("14:09:25.000 +00:00:06 PHASE stagger (each core toggles at random, 1ms..2s) mix=heavy\n"
                            "14:09:25.700 +00:00:06 !!! COMPUTE ERROR #1 cpu=0 kernel=fma\n")
            return r
        h.engine.cpu = with_a_log
        st = h.run()
        self.assertEqual(st["extra"], [["only-stagger"], [], [], [], [], []])
        self.assertEqual({t["core"] for t in tests_of(st, load="only-stagger")}, {0})
        self.assertIn("core 0: only `alone` failed it, in the phase stagger: only-stagger joins its race", h.log())
        self.assertEqual(rank.choose(st)["cores"][0], "only-stagger")
        self.assertEqual({t["core"] for t in tests_of(st, 1, "alone")}, {0})                  # the others have a load
        self.assertEqual(tests_of(st, 2, "alone"), [])                                        # and core 0 has one by now

    def test_it_finds_the_loads_of_every_core(self):
        """Random failures with rates like those of the 9600X: cores 0 and 3 fail when AVX-512 work is switched, cores 1 and 2
        in storms, core 5 in one load that fails no other core, core 4 never. The loads chosen fail every core that can
        fail, and mostly near the rate of its hardest load."""
        rates = {"switch": [3, 0, 0, 2, 0, 0], "burst": [1, 0, 0, 1, 0, 0], "storm": [0.1, 1.5, 1, 0, 0, 0],
                 "veryshort": [0.3, 3, 4, 0.3, 0, 0], "steady-fftdram": [0, 0, 0, 0, 0, 0.6]}
        missed, shares, sizes = [], [], []
        for seed in range(20):
            h = Harness(rates=rates, seed=seed)
            h.new(loads=NAMES)
            chosen = rank.choose(h.run())
            missed += {0, 1, 2, 3, 5} - set(chosen["cores"])
            for k, n in chosen["cores"].items():
                shares.append(rates[n][k] / max(r[k] for r in rates.values()))
            sizes.append(len(chosen["loads"]))
        self.assertLessEqual(len(missed), 1)            # core 5 passes a test of 2 minutes 3 times in 10
        self.assertGreater(min(shares), 0)
        self.assertGreater(sum(x >= 1 / 3 for x in shares) / len(shares), 0.9)
        self.assertLessEqual(max(sizes), 4)

    def test_every_other_round_runs_on_a_hot_cpu(self):
        """All cores are loaded before every test of the second, the fourth ... round, each core 8 above its limit; a crash
        there charges no load, and from then on they are loaded at CO 0."""
        h = Harness(depth={"storm": 1})
        h.new(cores=[0], loads=["storm", "switch"])
        st = h.run()
        self.assertEqual({(t["round"], t["hot"]) for t in st["tests"]}, {(0, False), (1, True), (2, False)})
        near = runtime.heat_values(st["limits"])
        self.assertEqual(max(near), max(v + 8 for v in st["limits"]))
        self.assertEqual([(r["tag"], r["cpus"], r["phases"], r["values"], r["seconds"], r["settle_s"]) for r in h.engine.aside],
                         [("heat", None, ("full",), near, 20, 1)] * 2)                      # one before each test of round 2
        self.assertIn("ROUND 2 on a hot CPU", h.log())
        h = Harness(depth={"storm": 1})
        h.new(cores=[0], loads=["storm", "switch"])
        h.engine.by_tag["heat"] = [MachineReset(), MachineReset()]
        st = h.run()
        self.assertEqual((h.crashes, st["crashes"], st["heat_stock"], st["heat_crashes"]), (2, 2, True, 1))
        self.assertEqual({(t["round"], t["hot"]) for t in st["tests"]}, {(0, False), (1, True), (2, False)})
        self.assertEqual([r["values"] for r in h.engine.aside], [near, [0] * 6, [0] * 6, [0] * 6])     # two crashes, two tests
        self.assertIn(f"CRASH while all cores were loaded at CO {runtime.fmt(near)} for core 0 at", h.log())
        self.assertIn("CRASH while the CPU was heated at CO 0", h.log())

    def test_selected_cores(self):
        h = Harness()
        h.new(cores=[4, 1], rounds=1)
        st = h.run()
        self.assertEqual({t["core"] for t in st["tests"]}, {1, 4})


class Choice(unittest.TestCase):
    """choose() and advice(): which loads to search with."""

    @staticmethod
    def state(fails, of=3, minutes=2.0, **params):
        """fails: {load: {core: (failures, seconds to each)}}; every load ran `of` times on every core."""
        st = Harness().new(loads=list(fails), **params)
        for load, cores in fails.items():
            for k in range(6):
                n, secs = cores.get(k, (0, None))
                for i in range(of):
                    rank.record(st, k, load, FIELD[k] - 1, "fail" if i < n else "pass", secs if i < n else None, None)
        return st

    def test_the_stored_race_of_the_author_at_free_clocks(self):
        """2026-12-15, 2 steps past the limits: core 3 failed under 256 MiB storms only, core 5 under nothing. The search's
        own load does not stand for core 3, so it alone is searched again with both."""
        st = self.state({"storm-fma-mem256": {0: (3, 20), 1: (3, 30), 2: (1, 40), 3: (1, 60)},
                         "storm": {0: (3, 5), 1: (3, 7), 2: (3, 8), 4: (2, 50)}}, search_done=True)
        self.assertEqual(rank.choose(st)["loads"], ["storm-fma-mem256", "storm"])
        self.assertEqual(rank.missed_by(st, ["storm"]), [3])
        text = "\n".join(rank.advice(st))
        self.assertIn("  core 3: storm-fma-mem256, 1 of 3 tests failed (once: not certain)", text)
        self.assertIn("  core 5: NOT COVERED", text)
        self.assertIn("  sudo gratwanderung-tune co start --cores 3 --loads storm-fma-mem256,storm", text)
        st["params"]["search_done"] = False                             # a paused search: it starts over
        self.assertIn("  sudo gratwanderung-tune co start --fresh --loads storm-fma-mem256,storm", rank.advice(st))

    def test_the_loads_of_the_search_are_enough(self):
        """No other loads are named when the ones of the search fail every core that failed."""
        st = self.state({"storm": {k: (3, 10) for k in range(5)}, "switch": {k: (3, 8) for k in range(5)}})
        self.assertEqual(rank.choose(st)["loads"], ["storm"])
        self.assertIn("The loads of the CO search (storm) failed every one of these cores: they are enough.", rank.advice(st))
        self.assertNotIn("sudo", "\n".join(rank.advice(st)))

    def test_a_newer_search_is_the_one_that_is_judged(self):
        """From the field (2026-12-28): `status` still told the user to search again, for a search that later ones with more loads
        had replaced."""
        st = self.state({"storm": {0: (3, 10)}, "storm-full": {k: (3, 9) for k in range(3)}}, search_done=True)
        st["created"] = "2026-12-15 20:00:00"
        self.assertIn("  sudo gratwanderung-tune co start --cores 1,2 --loads storm-full", rank.advice(st))

        def search(created, loads, phase="done"):
            return {**fakes.co_state(loads), "created": created, "phase": phase}
        before, after = "2000-01-01 00:00:00", "2099-01-01 00:00:00"
        for found in (None, search(before, ["storm", "storm-full"])):
            self.assertIs(rank.judged_by(st, found), st)
        text = rank.advice(rank.judged_by(st, search(after, ["storm", "storm-full"])))
        self.assertIn(f"The CO search started {after} is newer than this ranking; what follows is about that one.", text)
        self.assertIn("The loads of the CO search (storm, storm-full) failed every one of these cores: they are enough.", text)
        self.assertNotIn("sudo", "\n".join(text))
        text = rank.advice(rank.judged_by(st, search(after, ["storm"], "search")))          # one that lacks the load as well
        self.assertIn("  sudo gratwanderung-tune co start --fresh --loads storm-full", text)

    def test_one_failure_is_not_called_enough_without_a_word(self):
        st = self.state({"storm": {0: (3, 10), 1: (1, 10)}})
        self.assertIn("The loads of the CO search (storm) failed every one of these cores: they are enough, as far as one "
                      "failure can show it for core(s) 1.", rank.advice(st))

    def test_a_load_of_the_search_that_did_not_run_is_kept(self):
        """`rank start --loads switch,burst`: the race says nothing about `storm`, so the command does not drop it."""
        st = self.state({"switch": {0: (3, 10), 1: (3, 10)}, "burst": {}}, search_done=True)
        text = "\n".join(rank.advice(st))
        self.assertIn("storm, which the CO search uses, did not run in this race: the command below keeps it.", text)
        self.assertIn("  sudo gratwanderung-tune co start --cores 0,1 --loads storm,switch", text)

    def test_a_failure_in_a_very_long_race(self):
        """Its rate rounds to 0: the choice is made all the same."""
        st = self.state({"storm": {0: (1, 5)}}, of=2)
        st["tests"] += [dict(st["tests"][1], how="pass")] * 2000
        self.assertEqual(rank.choose(st)["loads"], ["storm"])

    def test_a_clearly_slower_load_does_not_stand_for_a_core(self):
        """It failed the core twice, but a fifth as often per minute as another one: beyond chance, so it is not enough."""
        st = self.state({"storm": {0: (2, 100), 1: (9, 5)}, "switch": {0: (9, 3)}}, of=9)
        self.assertEqual([r["load"] for r in rank.candidates(st, 0)], ["switch"])
        self.assertEqual((rank.choose(st)["loads"], rank.missed_by(st, ["storm"])), (["storm", "switch"], [0]))

    def test_the_smallest_set_wins_and_then_the_faster_one(self):
        st = self.state({"burst": {0: (3, 10), 1: (3, 10)}, "switch": {0: (3, 9)}, "veryshort": {1: (3, 9)},
                         "light": {0: (3, 30), 1: (3, 30)}})
        self.assertEqual(rank.choose(st), {"loads": ["burst"], "cores": {0: "burst", 1: "burst"}})

    def test_alone_only_where_nothing_else_failed(self):
        st = self.state({"storm": {0: (1, 50)}, "alone": {0: (3, 5), 1: (3, 5)}})
        self.assertEqual(rank.choose(st)["cores"], {0: "storm", 1: "alone"})

    def test_a_band_adds_to_the_loads_of_the_stage(self):
        st = self.state({"switch": {0: (3, 10)}, "burst": {1: (3, 10)}}, search_loads=["switch", "veryshort", "storm"])
        st["band"] = BANDS[2].to_json()
        st["locate"] = [search.new(v, v) for v in FIELD]
        self.assertIn("  sudo gratwanderung-tune curve start --fresh --loads switch,veryshort,storm,burst", rank.advice(st))

    def test_nothing_failed(self):
        st = self.state({"storm": {}})
        self.assertEqual((rank.choose(st), len(rank.advice(st))), ({"loads": [], "cores": {}}, 1))


class Bounds(unittest.TestCase):
    def test_no_value_past_the_bounds_is_ever_written(self):
        limits = [-20, -48, -50, -1, -30, -45]
        h = Harness([-20, -48, -50, -1, -30, -45])
        h.new(limits=limits)
        st = h.run()
        self.assertEqual([t for t in st["tests"] if t["core"] == 2], [])                  # at the floor: never tested
        for t, r in zip(st["tests"], h.engine.runs, strict=True):
            k = t["core"]
            self.assertTrue(max(-50, limits[k] - 5) <= r["values"][k] <= limits[k] - 1)
            self.assertEqual([v for j, v in enumerate(r["values"]) if j != k],
                             [min(0, v + 5) for j, v in enumerate(limits) if j != k])
        written = [c[2] & 0xFFFF for c in h.t.calls if c[0] == "mp1_smu_cmd"]
        self.assertTrue(all(w == 0 or 0x10000 - w <= 50 for w in written))
        self.assertEqual(h.values(), [0] * 6)

    def test_bad_numbers_are_refused(self):
        h = Harness()
        for kw in ({"past": 6}, {"past": 0}, {"minutes": 0.5}, {"rounds": 0}, {"loads": "nope"},
                   {"cores": "9"}):
            with self.assertRaises(rank.TuneError, msg=kw):
                h.start(offset="-20", **kw)
        self.assertEqual((h.ctx.store.load("rank"), h.ctx.store.active(), h.t.calls), (None, None, []))

    def test_a_value_outside_the_bounds_is_never_tested(self):
        """A state that asks for one (edited, or a bug): nothing is written but 0."""
        for tamper in ({"past": [9] * 6}, {"past": [0] * 6}, {"limits": [-60] * 6}):
            h = Harness()
            st = h.new()
            st.update(tamper)
            st["order"] = [[0, "storm"]]
            h.ctx.store.save("rank", st)
            h.run()
            st = h.ctx.store.load("rank")
            self.assertIn("step(s) past its limit", st["note"])
            self.assertEqual((st["phase"], h.engine.runs), ("active", []))
            self.assertFalse(any(c[0] == "mp1_smu_cmd" and c[2] & 0xFFFF for c in h.t.calls))
            self.assertIn("sudo gratwanderung-tune rank start", h.log(2))


class Crashes(unittest.TestCase):
    def test_a_crash_is_charged_to_the_load_that_ran(self):
        """The machine resets during one load: at the next boot that load has a failure (its time from the status file
        that reached the disk); the round goes on with the next test of the same order."""
        h = Harness(depth={"storm": 1}, crashing={"storm"}, crash_s=42.0)
        h.new(cores=[0, 3], rounds=2)
        st = h.run()
        self.assertEqual((h.crashes, st["crashes"], len(st["tests"])), (4, 4, 16))
        bad = [t for t in st["tests"] if t["how"] != "pass"]
        self.assertEqual([(t["load"], t["how"], t["seconds"]) for t in bad], [("storm", "crash", 42.0)] * 4)
        self.assertIn("machine crashed (reboot)", bad[0]["why"])
        self.assertEqual(rank.rows(st)[0]["crashes"], 4)
        self.assertEqual(h.values(), [0] * 6)

    def test_a_crash_without_a_time_counts_as_at_once(self):
        h = Harness(depth={"storm": 1}, crashing={"storm"})
        h.new(cores=[0], rounds=1)
        st = h.run()
        self.assertIsNone(tests_of(st, load="storm")[0]["seconds"])
        self.assertEqual(rank.rows(st)[0]["rate"], 120.0)              # at least a second counts: no division by 0

    def test_a_status_file_of_an_earlier_test_is_not_used(self):
        logdir = tempfile.mkdtemp()
        path = os.path.join(logdir, "20270101-000000-rank-core0-burst-co-26.status.json")
        with open(path, "w") as f:
            json.dump({"schema": runlog.STATUS_SCHEMA, "elapsed_s": 99}, f)
        os.utime(path, (1000, 1000))
        self.assertIsNone(rank.crash_seconds(logdir, "rank-core0-burst-co-26", 2000))
        self.assertEqual(rank.crash_seconds(logdir, "rank-core0-burst-co-26", 1000.5), 99.0)
        self.assertIsNone(rank.crash_seconds(logdir, "rank-core1-burst-co-26", 0))

    def test_the_time_comes_from_the_synced_log_when_the_status_file_is_gone(self):
        """From the field: 11 of 21 resets took the status file; the engine's log lines are synced to disk."""
        logdir = tempfile.mkdtemp()
        path = os.path.join(logdir, "20270101-000000-rank-core0-burst-co-26.log")
        lines = ["14:09:25.0 +00:00:10 HB act= 1/2", "14:10:13.9 +00:01:00 HB act= 1/2", "14:10:14.9 +00:"]
        for error, want in ((None, 60.0), ("14:09:25.7 +00:00:11 !!! CHILD COMPUTE ERROR #1 pid=48247 cpu=6", 11.0)):
            with open(path, "w") as f:
                f.write("\n".join(lines[:1] + ([error] if error else []) + lines[1:]))
            os.utime(path, (1000, 1000))
            self.assertEqual(rank.crash_seconds(logdir, "rank-core0-burst-co-26", 1000.5), want)
        self.assertIsNone(rank.crash_seconds(logdir, "rank-core0-burst-co-26", 2000))

    def test_an_error_on_another_core_before_the_crash_is_not_counted(self):
        """The engine's log names core 1 (cpu 7), then the machine froze."""
        h = Harness()
        st = h.new(loads=["switch"])
        t = h.ctx.system.time()
        tag = "rank-core0-switch-co-26"
        st.update(order=[[0, "switch"]], testing={"kind": "load", "core": 0, "load": "switch", "value": -26,
                                                         "tag": tag, "written": True, "boot": "an-earlier-boot", "t": t})
        os.makedirs(h.ctx.paths.logdir, exist_ok=True)
        path = os.path.join(h.ctx.paths.logdir, f"20270101-000000-{tag}.log")
        with open(path, "w") as f:
            f.write("14:09:25.700 +00:00:11 !!! CHILD CRASHED #1 pid=4 signal=11 cpu=7\n")
        os.utime(path, (t + 1, t + 1))
        self.assertTrue(h.series().account_crash(st))
        self.assertEqual((st["tests"], st["crashes"]), ([], 1))
        self.assertIn("names core 1", h.log(3))

    def test_a_crash_during_the_co_write_charges_no_load(self):
        """The machine resets as the value is written, before any load ran: no load is charged, the crash is counted,
        and the core is out."""
        h = Harness()
        h.new(cores=[0, 1], rounds=1, past=5)
        h.t.crash_on_write = lambda slot, v: slot == 0 and v == -30
        st = h.run()
        self.assertEqual((st["crashes"], [k for k, _ in st["out"]]), (1, [0]))
        self.assertEqual({t["core"] for t in st["tests"]}, {1})
        self.assertIn("core 0 is out: the machine crashed", "\n".join(rank.status_lines(st, "b")))

    def test_crashes_that_no_core_can_be_charged_with_halt_it(self):
        """Core 0 is under test, and every crash comes after an error of core 1: repeated 3 times, then the limits do not
        hold. Its start command resumes it."""
        h = Harness(depth=dict.fromkeys(SOME, 1))
        h.new(cores=[0], rounds=1)
        h.engine.by_tag = {f"rank-core0-{n}-co-26": [MachineReset()] * 9 for n in SOME}
        with mock.patch.object(rank.RankSeries, "logged_core", return_value=(1, "")):
            st = h.run(max_boots=9)
        self.assertEqual((st["phase"], st["crashes"], st["tests"], h.values()), ("active", 4, [], [0] * 6))
        self.assertRegex(st["note"], r"crashed 4 times in a row after an error on a core that was not under test, the last "
                                     r"time on core 1: its limit -\d+ may not hold")
        self.assertIn("rank start", h.log(1))
        h.engine.by_tag.clear()
        h.start()
        st = h.run()
        self.assertEqual(st["phase"], "done")
        self.assertNotIn("note", st)

    def test_a_race_with_only_crashes_comes_to_its_end(self):
        h = Harness(depth=dict.fromkeys(SOME, 1), crashing=set(SOME))
        h.new(cores=[0], rounds=1)
        st = h.run()
        self.assertEqual((st["phase"], sum(t["how"] == "crash" for t in st["tests"])), ("done", 8))     # 4 loads, twice


class WaysOut(unittest.TestCase):
    def test_the_end_sets_co_to_0_and_writes_the_result(self):
        h = Harness(depth={"storm-gemm": 1, "storm": [1, 1, 2, 2, 2, 2]}, seconds={"storm-gemm": 20, "storm": 100})
        h.new(rounds=1)
        st = h.run()
        self.assertEqual((st["phase"], h.values()), ("done", [0] * 6))
        self.assertIn("CO back to 0 on every core", h.log(3))
        self.assertIn("DONE. The result is in", h.log(3))
        self.assertIn("remove", h.ctx.systemd.calls)
        with open(rank.result_path(h.ctx.paths)) as f:
            doc = json.load(f)
        self.assertEqual([r["load"] for r in doc["ranking"][:2]], ["storm-gemm", "storm"])
        text = "\n".join(rank.status_lines(st, h.ctx.system.boot, rank.result_path(h.ctx.paths)))
        for want in ("result file:", "back at the BIOS values", "storm-gemm             3.00"):
            self.assertIn(want, text)

    def first(self, *outcomes, cores=(0,), loads=("steady-gemm",)):
        """The first test of an experiment with these outcomes."""
        h = Harness()
        h.new(cores=list(cores), loads=list(loads), rounds=1, past=5)
        h.engine.by_tag[f"rank-core{cores[0]}-{loads[0]}-co{FIELD[cores[0]] - 5}"] = list(outcomes)
        return h

    def test_an_error_sets_co_back_to_0(self):
        h = self.first(eng.EngineError("gratwanderung exited with 4 (tool problem)"))
        with self.assertRaises(eng.EngineError):
            h.series().service()
        self.assertIsNone(h.ctx.store.load("rank")["testing"])
        self.assertEqual(h.values(), [0] * 6)

    def test_a_stop_during_a_test_is_no_failure(self):
        h = self.first(Stopped("stop requested"))
        st = h.run()
        self.assertEqual((st["phase"], st["testing"], st["tests"], h.values()), ("active", None, [], [0] * 6))
        self.assertEqual([t["how"] for t in h.run()["tests"]], ["pass"])

    def test_not_tested_and_lost_values_repeat_the_test(self):
        def lose_values():
            h.t.reset()
            return eng.Result(eng.Outcome.PASS)

        def sleep():
            h.ctx.system.suspended += 60
            return eng.Result(eng.Outcome.PASS)
        h = self.first(eng.Result(eng.Outcome.NOT_TESTED, "killed by SIGKILL"), lose_values, sleep)
        st = h.run()
        self.assertEqual((len(h.engine.runs), [t["how"] for t in st["tests"]]), (4, ["pass"]))
        self.assertEqual(h.log().count("IGNORED"), 2)
        self.assertIn("the machine was suspended for 60 s", h.log())

    def test_a_failure_of_another_core_does_not_count(self):
        """The engine's error on cpu 7, or a machine check of core 1's own bank, while core 0 is under test: the test is
        repeated; again and again: the limits do not hold, and the experiment halts."""
        for bad in (eng.Result(eng.Outcome.FAIL, "gratwanderung: x", 7, from_status=True),
                    eng.kernel_result(fakes.mce_lines(7), None, None)):
            h = self.first(bad, loads=["switch"])
            self.assertEqual([t["how"] for t in h.run()["tests"]], ["pass"])
            self.assertIn("names core 1, which was at -24 while core 0 was under test", h.log())
            h = self.first(*[bad] * 9, loads=["switch"])
            st = h.run()
            self.assertIn("its limit -29 may not hold", st["note"])
            self.assertEqual((st["tests"], h.values()), ([], [0] * 6))
        own = eng.Result(eng.Outcome.FAIL, "gratwanderung: x", 6, from_status=True, mce_cpus=(6,))
        self.assertEqual([t["how"] for t in self.first(own).run()["tests"]][:1], ["fail"])

    def test_another_machine_halts_without_a_write(self):
        h = Harness()
        st = h.new()
        st["testing"] = {"kind": "load", "core": 0, "load": "storm", "value": -26, "tag": "x", "written": True,
                         "boot": "an-earlier-boot", "t": 0}
        h.ctx.store.save("rank", st)
        h.sysfs = fakes.fake_sysfs_cpus(tempfile.mkdtemp(), cores=fakes.smt_cores(8))
        h.t.values = {0: -7}
        h.series().service()
        st = h.ctx.store.load("rank")
        self.assertIn("not the machine the series started on", st["note"])
        self.assertEqual((st["crashes"], st["tests"], h.engine.runs), (0, [], []))
        self.assertEqual(h.t.values, {0: -7})

    def test_a_co_not_at_0_when_the_service_starts_halts(self):
        """After a reboot the BIOS values are in effect, and the start checked that they are 0: a CO set since (a BIOS
        change, another tool) halts before any test, and nothing is written, so every resume checks again."""
        h = Harness()
        h.new(cores=[0], rounds=1)
        h.t.bios = {4: 5}                       # backed off in the BIOS: 0 would be more aggressive
        h.t.reset()
        for _ in range(2):
            st = h.run()
            self.assertIn("was [0 0 +5 0 0 0], not 0 on every core", st["note"])
            self.assertEqual((h.engine.runs, h.values()), ([], [0, 0, 5, 0, 0, 0]))
            self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in h.t.calls))
            self.assertIn("CO left as found", h.log(3))
            h.start()                            # a resume: halts again
        h.t.bios = {}
        h.t.reset()
        self.assertEqual(h.run()["phase"], "done")

    def test_a_value_left_by_a_test_of_this_boot_goes_back_to_0(self):
        """The service was killed during a test (no way out ran): its value is set back to 0, and the test repeats."""
        h = Harness()
        st = h.new(cores=[0], rounds=1, past=5)
        st["testing"] = {"kind": "load", "core": 0, "load": "storm", "value": -26, "tag": "x", "written": True,
                         "boot": h.ctx.system.boot, "t": 0}
        h.ctx.store.save("rank", st)
        h.t.values = {0: -26}
        st = h.run()
        self.assertEqual((st["phase"], st["crashes"], st.get("note"), len(st["tests"])), ("done", 0, None, 4))
        self.assertIn("left by a test of this boot", h.log())

    def test_an_unknown_load_in_the_state_halts(self):
        h = Harness()
        h.new(loads=["storm", "steady-removed"])
        self.assertIn("no load steady-removed", h.run()["note"])
        self.assertEqual(h.engine.runs, [])


class Ranking(unittest.TestCase):
    def state(self, tests):
        st = Harness().new(loads=SOME)
        for core, load, how, secs in tests:
            rank.record(st, core, load, FIELD[core] - 1, how, secs, None)
        return st

    def test_rows(self):
        st = self.state([(0, "storm", "fail", 30.0), (1, "storm", "crash", 90.0), (2, "storm", "pass", None),
                         (0, "storm-gemm", "fail", 60.0), (1, "storm-gemm", "pass", None),
                         (0, "steady-gemm", "pass", None), (0, "burst", "pass", None), (1, "burst", "pass", None)])
        rows = rank.rows(st)
        self.assertEqual([(r["load"], r["fails"], r["tests"], r["minutes"], r["rate"]) for r in rows],
                         [("storm", 2, 3, 4.0, 0.5), ("storm-gemm", 1, 2, 3.0, 0.333),
                          ("steady-gemm", 0, 1, 2.0, 0.0), ("burst", 0, 2, 4.0, 0.0)])
        self.assertEqual((rows[0]["median_s"], rows[0]["crashes"], rows[0]["cores_failed"]), (60.0, 1, [0, 1]))
        self.assertEqual([r["load"] for r in rank.rows(st, core=1)], ["storm", "storm-gemm", "burst"])
        text = "\n".join(rank.table_lines(st))
        self.assertRegex(text, r"storm +0\.50  \(0\.09-1\.57\) +2/3 +4\.0 +60 s\n")
        self.assertRegex(text, r"(?s)failed tests / tests on each core\n +load +0     1     2 .*\n"
                               r"  storm +1/1   1/1   0/1     -     -     -\n")

    def test_the_range(self):
        """The exact 90 % interval of a Poisson count (tables: 0: 0-3.00, 1: 0.051-4.74, 5: 1.97-10.51)."""
        for n, low, high in ((0, 0, 2.996), (1, 0.0513, 4.744), (5, 1.970, 10.513), (40, 30.20, 52.07)):
            a, b = rank.poisson_range(n)
            self.assertAlmostEqual(a, low, delta=0.01)
            self.assertAlmostEqual(b, high, delta=0.01)

    def test_result_file_schema(self):
        h = Harness(depth={"storm": [1, 1, 1, 1, 1, 99]}, seconds={"storm": 10})
        h.new(cores=[0, 5], rounds=2)
        h.run()
        with open(rank.result_path(h.ctx.paths)) as f:
            doc = json.load(f)
        self.assertEqual((doc["band"], doc["located"]), (None, None))
        self.assertEqual(set(doc), {"schema", "kind", "band", "located", "created", "finished", "platform", "cpu",
                                    "limits_from", "limits", "others", "cores", "minutes", "rounds", "past", "loads",
                                    "chosen", "search_loads", "ranking", "by_core", "tests"})
        self.assertEqual((doc["schema"], doc["kind"], doc["minutes"], doc["rounds"], doc["past"]),
                         (3, "gratwanderung-load-rank", 2.0, 5, [1, 1, 1, 1, 1, 5]))
        self.assertEqual(doc["loads"][1], {"name": "storm-gemm", "what": ld.BY_NAME["storm-gemm"].what,
                                           "engine_args": ["--phases", "stormstart", "--mix", "heavy", "--storm", "2,0,gemm"]})
        self.assertEqual(doc["chosen"], {"loads": ["storm"], "cores": [{"core": 0, "load": "storm", "covered": True}],
                                         "not_covered": [5]})
        self.assertEqual(doc["ranking"][0], {"load": "storm", "fails": 2, "tests": 7, "minutes": 10.33, "rate": 0.194,
                                             "low": 0.034, "high": 0.609, "median_s": 10.0, "crashes": 0,
                                             "cores_failed": [0]})
        self.assertEqual([(c["core"], c["limit"], c["ranking"][0]["load"], c["ranking"][0]["rate"]) for c in doc["by_core"]],
                         [(0, -25, "storm", 6.0), (5, -38, "storm", 0.0)])


class Start(unittest.TestCase):
    def test_needs_a_co_search_or_offset(self):
        h = Harness()
        with self.assertRaisesRegex(rank.TuneError, "needs a CO search that has located"):
            h.start()
        st = finished_co_search(h.ctx, FIELD)
        st["phase"] = "search"
        st["cores"][3]["search"] = search.new(-50, 0)
        h.ctx.store.save("co", st)
        with self.assertRaisesRegex(rank.TuneError, "needs a CO search that has located"):
            h.start()
        self.assertEqual((h.ctx.store.load("rank"), h.t.calls, h.launched), (None, [], []))

    def test_a_ranking_has_a_running_time(self):
        h = Harness()
        finished_co_search(h.ctx, FIELD)
        h.start()
        st = h.ctx.store.load("rank")
        self.assertEqual((st["run_s"], st["run_from"]), (0.0, None))
        t0 = h.ctx.system.time()
        h.engine.outcomes = [lambda: setattr(h.ctx.system, "clock", h.ctx.system.clock + 100)]
        st = h.run()
        ran = h.ctx.system.time() - t0
        self.assertGreaterEqual(ran, 100)
        self.assertEqual((st["run_s"], st["run_from"]), (ran, None))
        line = rank.status_lines(st, h.ctx.system.boot, None, h.ctx.system.time() + 999)[0]
        self.assertIn(f"   ran {runtime.hms(ran)}   crashes: 0", line)

    def test_limits_from_a_paused_co_search(self):
        """The field case of 2026-12-13: every boundary located, some long tests still due, the search paused. The search
        stays as it is, and resumes after the experiment."""
        h = Harness()
        st = finished_co_search(h.ctx, FIELD)
        s = search.new(-50, 0)
        search.record(s, -18, search.PROBE, True)
        search.record(s, -19, search.CONFIRM, False)
        st["cores"][2]["search"] = s
        st["cores"][0]["backoff"] = 1
        st["phase"] = "search"
        st.pop("result")
        h.ctx.store.save("co", st)
        h.ctx.store.set_active("co")
        with self.assertRaisesRegex(rank.TuneError, "a co series is active"):
            h.start()
        h.ctx.store.set_stop(True)
        h.start()
        rk = h.ctx.store.load("rank")
        self.assertEqual(rk["limits"], [-24, *FIELD[1:]])
        self.assertIn("not finished", rk["params"]["source"])
        self.assertFalse(rk["params"]["search_done"])
        self.assertEqual((h.ctx.store.active(), h.ctx.store.load("co")["phase"]), ("rank", "search"))

    def test_limits_from_the_co_search(self):
        h = Harness(depth={"storm": 1})
        finished_co_search(h.ctx, FIELD)
        h.start(cores="2,0")
        st = h.ctx.store.load("rank")
        self.assertEqual((st["limits"], st["selected"], st["others"], st["params"]["loads"]), (FIELD, [2, 0], LIFTED, NAMES))
        self.assertEqual((st["params"]["search_loads"], st["params"]["search_done"]), (["storm"], True))
        self.assertEqual(st["params"]["source"], "the CO search started 2026-12-08 10:00:00")
        self.assertEqual((st["params"]["minutes"], st["params"]["rounds"], st["params"]["past"]), (2.0, 3, 1))
        self.assertEqual((st["cpu_name"], h.launched, h.ctx.store.active()), ("AMD Ryzen 5 9600X 6-Core Processor", [1],
                                                                               "rank"))
        self.assertEqual(h.values(), [0] * 6)
        self.assertIn("write test passed", h.log(60))
        self.assertIn("at most about 1.4 h of tests when every core", h.log(60))     # 2 cores x 2 min x (12 + 6 + 3)
        self.assertEqual(h.run()["phase"], "done")

    def test_a_core_that_ended_positive_is_left_out(self):
        h = Harness()
        finished_co_search(h.ctx, FIELD)
        real = rank.limits_from_search

        def with_a_positive_core(*args):
            limits, *rest = real(*args)
            return [limits[0], 3] + list(limits[2:]), *rest
        with mock.patch.object(rank, "limits_from_search", with_a_positive_core):
            h.start(cores="1,2")
            st = h.ctx.store.load("rank")
            self.assertEqual((st["selected"], st["others"][:2]), ([2], [-20, 3]))             # it keeps what it needs
            self.assertIn("cores [1] are left out", h.log(60))
            h2 = Harness()
            finished_co_search(h2.ctx, FIELD)
            with self.assertRaisesRegex(rank.TuneError, "positive CO"):
                h2.start(cores="1")
            self.assertEqual((h2.ctx.store.load("rank"), h2.t.calls, h2.launched), (None, [], []))

    def test_offset(self):
        h = Harness()
        finished_co_search(h.ctx, FIELD)
        h.start(offset="-10", loads="steady-gemm,storm", past=2, rounds=1, minutes=4)
        st = h.ctx.store.load("rank")
        self.assertEqual((st["limits"], st["past"], st["others"]), ([-10] * 6, [2] * 6, [-5] * 6))
        self.assertEqual((st["params"]["source"], st["params"]["rounds"], st["params"]["minutes"]), ("--offset", 1, 4.0))

    def test_a_co_search_of_another_machine_or_core_map_is_refused(self):
        h = Harness()
        st = finished_co_search(h.ctx, FIELD)
        st["cpus"] = fakes.smt_cores(8)[:6]
        h.ctx.store.save("co", st)
        with self.assertRaisesRegex(rank.TuneError, "ran on another machine"):
            h.start()
        st["cpus"], st["slots"] = fakes.CORES_9600X, [0, 1, 2, 3, 4, 5]
        h.ctx.store.save("co", st)
        with self.assertRaisesRegex(rank.TuneError, "the CO search was started on another CPU"):
            h.start()
        self.assertEqual((h.ctx.store.load("rank"), h.launched, h.values()), (None, [], [0] * 6))

    def test_another_core_map_than_that_of_the_search_is_refused(self):
        """The fuses fit the stored map, but the measurement now gives another order: the limits may belong to other cores."""
        h = Harness()
        finished_co_search(h.ctx, FIELD)
        swapped = [*fakes.SLOTS_9600X[1::-1], *fakes.SLOTS_9600X[2:]]
        why = r"the core map now .*slots \[1, 0, 4, 5, 6, 7\]\) is not the one of the CO search"
        with mock.patch.object(rank, "probe", return_value=(fakes.CORES_9600X, swapped)), \
                self.assertRaisesRegex(rank.TuneError, why):
            h.start()
        self.assertEqual((h.ctx.store.load("rank"), h.launched, h.values()), (None, [], [0] * 6))

    def test_refused_on_a_notebook(self):
        h = Harness()
        h.ctx.system.chassis = 10
        with self.assertRaisesRegex(rank.TuneError, "notebook"):
            h.start(offset="-20")
        self.assertEqual((h.ctx.store.load("rank"), h.t.calls, h.launched), (None, [], []))

    def test_resume_keeps_the_settings(self):
        h = Harness()
        h.new()
        h.ctx.store.set_stop(True)
        with self.assertRaisesRegex(rank.TuneError, "leave out --minutes, --loads to"):
            h.start(minutes=5, loads="storm")
        self.assertEqual(h.launched, [])
        h.start(minutes=2, rounds=3, offset=",".join(map(str, FIELD)))      # the same settings: a resume
        self.assertEqual(h.launched, [1])
        self.assertFalse(h.ctx.store.stopping())

    def test_a_state_of_another_version(self):
        """It is shown in one line and not resumed; --fresh archives it."""
        h = Harness()
        st = h.new()
        for key in ("version", "extra"):
            del st[key]
        st["past"] = 1
        h.ctx.store.save("rank", st)
        h.ctx.store.set_stop(True)
        self.assertIn("by another version of this tool", "\n".join(rank.status_lines(st, "b", "x.json")))
        with self.assertRaisesRegex(rank.TuneError, "begun by another version.*--fresh"):
            h.start()
        h.ctx.store.set_stop(False)
        self.assertIn("another version of this tool began it", h.run()["note"])       # the service after an update
        self.assertEqual((h.engine.runs, h.values()), ([], [0] * 6))
        h.ctx.store.set_stop(True)
        h.start(fresh=True, offset="-20")
        self.assertEqual((h.ctx.store.load("rank")["version"], h.launched), (rank.RESULT_SCHEMA, [1]))

    def test_resume_on_another_machine_is_refused(self):
        h = Harness()
        st = h.new()
        st["cpus"] = fakes.smt_cores(8)[:6]
        h.ctx.store.save("rank", st)
        with self.assertRaisesRegex(rank.TuneError, "started on another machine.*rank start --fresh"):
            h.start()

    def test_fresh_and_a_new_start_archive_the_old_state(self):
        h = Harness()
        h.new()
        with self.assertRaisesRegex(rank.TuneError, "stop it first"):
            h.start(fresh=True, offset="-20")
        h.ctx.store.set_stop(True)
        h.start(fresh=True, offset="-20", loads="storm")
        self.assertEqual(h.run()["phase"], "done")
        h.start(offset="-21")                         # over a finished experiment: a new one
        names = sorted(os.listdir(h.ctx.paths.archive))
        self.assertEqual(len(names), 2)
        self.assertRegex(names[0], r"^rank-.*-active\.json$")
        self.assertRegex(names[1], r"^rank-.*-done(-2)?\.json$")
        self.assertEqual(h.ctx.store.load("rank")["limits"][0], -21)


BASE = [-19, -22, -17, -26, -34, -32]              # the stage of 2026-12-15 on the 9600X: its CO result and what it
HIGH_LIMITS = [-31, -34, -28, -38, -40, -41]       # knew; the limits themselves are made up
MED_LIMITS = [-38, -50, -45, -50, -50, -49]
HIGH_WINDOW, MED_WINDOW = (4_800_000, 5_300_000), (4_200_000, 4_800_000)


def stage_state(ctx, phase="search"):
    """The Curve Shaper stage as it stood on 2026-12-15: High and Med done, Low in its short tests, Min open."""
    p = {"range": 30, "points": list(freqwin.DEFAULT_POINTS_MHZ), "band_minutes": 10, "core_minutes": 10, "minutes": 1,
         "bands": [b.to_json() for b in BANDS], "verify_hours": 1.0, "live": False}
    co_st = finished_co_search(ctx, BASE)
    st = shaper_policy.new_state(co_st, p, "2026-12-15 15:28:05")

    def core(short, long, *failed):
        return {"short": short, "long": long,
                "history": [{"value": v, "ok": False, "kind": "probe", "why": "x"} for v in failed]}
    cores = {3: [core(-10, -6)] * 4 + [core(None, -6, -10, -8, -7), core(-7, -6)],
             2: [core(-16, -16)] * 4 + [core(None, -15, -16), core(-16, -15)], 1: [core(-16, None)] * 6}
    for b, cs in cores.items():
        st["bandstate"][b] = {"band": b, "G": None, "allcore_history": [], "cores": json.loads(json.dumps(cs))}
    st.update(phase=phase, pos=2)
    ctx.store.save("shaper", st)
    return st


class Bands(unittest.TestCase):
    """A race inside one frequency band: each core's own limit there is located first, then the loads race past it."""

    def harness(self, limits, **kw):
        h = Harness(limits, **kw)
        stage_state(h.ctx)
        return h

    def test_what_the_stage_knows(self):
        st = stage_state(fakes.make_ctx())
        self.assertEqual(rank.known_in_band(st, 3), [(-29, None), (-32, None), (-27, None), (-36, None), (-40, -41),
                                                     (-39, None)])
        self.assertEqual(rank.known_in_band(st, 2)[4:], [(-49, -50), (-48, None)])
        for b in (0, 4):                        # Min: not begun; Max: not searched. The CO result is known to pass
            self.assertEqual(rank.known_in_band(st, b), [(v, None) for v in BASE])
        st["bandstate"][3]["cores"][0] = {"short": None, "long": None, "history": [{"value": 2, "ok": False}]}
        self.assertEqual(rank.known_in_band(st, 3)[0], (-16, -17))          # failed at the CO result: one above it

    def test_what_a_direct_search_found_below_the_co_limit(self):
        """The stage goes below -50 with the table, a race with the CO alone does not: such a core races at the limit."""
        st = stage_state(fakes.make_ctx())
        base = st["base"][4]
        st["bandstate"][2]["cores"][4] = {"short": -58 - base, "long": None, "history": [{"value": -59 - base, "ok": False}]}
        st["bandstate"][2]["cores"][5] = {"short": None, "long": -52 - st["base"][5], "history": []}
        self.assertEqual(rank.known_in_band(st, 2)[4:], [(-50, None), (-50, None)])
        st["bandstate"][2]["cores"][4]["history"].append({"value": -50 - base, "ok": False})
        st["bandstate"][2]["cores"][4]["short"] = None
        self.assertEqual(rank.known_in_band(st, 2)[4], (st["base"][4], -50))

    def test_the_limits_are_located_and_the_loads_race_past_them(self):
        """High: every locating test runs the stage's storms for a minute in the band's window beside the others at their
        CO result; core 4, whose limit the stage found, needs none. Then each load 1 step past each core's own limit."""
        h = self.harness(HIGH_LIMITS, depth={"storm": 1, "switch": 2})
        h.start(band="high", rounds=1)
        st = h.ctx.store.load("rank")
        self.assertEqual((st["limits"], st["others"], st["params"]["loads"]), ([-29, -32, -27, -36, -40, -39], BASE, NAMES))
        self.assertEqual(st["params"]["search_loads"], list(ld.STAGE_DEFAULT))
        self.assertIn("new load ranking in band High (4800-5300 MHz): values that passed there from the Curve Shaper stage "
                      "started 2026-12-15 15:28:05: [-29 -32 -27 -36 -40 -39]", h.log(60))
        self.assertRegex(h.log(60), r"located, with about 2\d tests of 1 min\. Expected: at most about 2\.4 h")
        text = "\n".join(rank.status_lines(st, "b"))
        for want in ("load ranking in band High (4800-5300 MHz): active", "  core 0: passed -29, not located yet\n",
                     "  core 4: -40\n"):
            self.assertIn(want, text)
        st = h.run()
        self.assertEqual((st["phase"], st["limits"], h.values(), st["past"]), ("done", HIGH_LIMITS, [0] * 6, [1] * 6))
        probes = [r for r in h.engine.runs if "-locate-" in r["tag"]]
        self.assertEqual(len(probes), sum(len(s["tested"]) for s in st["locate"]))
        self.assertEqual({r["tag"].split("-")[2] for r in probes}, {"core0", "core1", "core2", "core3", "core5"})
        self.assertEqual({key_of(r) for r in probes}, {"storm"})
        self.assertEqual(h.engine.runs[:len(probes)], probes)                        # all of them before the race
        for r in h.engine.runs:
            k = fakes.CORES_9600X.index(r["cpus"])
            self.assertEqual((r["window"], r["seconds"]), (HIGH_WINDOW, 60.0 if r in probes else 120.0))
            self.assertEqual([v for j, v in enumerate(r["values"]) if j != k], [v for j, v in enumerate(BASE) if j != k])
            self.assertGreaterEqual(r["values"][k], -50)
        self.assertEqual({(t["core"], t["value"]) for t in st["tests"]}, {(k, v - 1) for k, v in enumerate(HIGH_LIMITS)})
        self.assertEqual([r["fails"] for r in rank.rows(st)], [12] + [0] * (len(NAMES) - 1))
        self.assertEqual(rank.rows(st)[0]["load"], "storm")
        self.assertTrue(h.windows_back())
        self.assertTrue(rank.result_path(h.ctx.paths, st).endswith("load-rank-high.json"))
        with open(rank.result_path(h.ctx.paths, st)) as f:
            doc = json.load(f)
        self.assertEqual((doc["band"]["name"], doc["limits"], doc["located"][4]), ("High", HIGH_LIMITS, []))
        self.assertFalse(os.path.exists(rank.result_path(h.ctx.paths)))              # the free-running race keeps its file
        self.assertRegex("\n".join(rank.status_lines(st, "b")), r"  core 0: -31(  -\d\d(ok|X))+\n")

    def test_a_core_that_no_storm_fails_races_at_the_floor(self):
        """Med on the 9600X: core 4 at CO -50 passed every storm and froze in `switch`. Cores without a limit down to the
        floor stay in the race there: another load may fail them, and that is what the race asks."""
        h = self.harness(MED_LIMITS, depth={"storm": 1, "switch": [1, 0, 1, 1, 0, 1]})
        h.start(band="med", rounds=2)
        st = h.run()
        self.assertEqual((st["limits"], st["phase"]), ([-38, -50, -45, -50, -49, -49], "done"))
        self.assertEqual({(t["core"], t["value"]) for t in st["tests"]},
                         {(0, -39), (1, -50), (2, -46), (3, -50), (4, -50), (5, -50)})
        self.assertEqual({r["window"] for r in h.engine.runs}, {MED_WINDOW})
        chosen = rank.choose(st)
        self.assertEqual((chosen["loads"], sorted(chosen["cores"])), (["switch"], [0, 1, 2, 4, 5]))
        self.assertIn("  core 3: NOT COVERED, no load failed it down to -50", rank.advice(st))
        self.assertEqual(len(tests_of(st, 1)) - len([t for t in tests_of(st, 1) if t["core"] != 3]), len(NAMES))
        self.assertIn("it has no limit down to -50: it races there", h.log())
        self.assertIn("  core 1: none down to -50: it races there", "\n".join(rank.status_lines(st, "b")))

    def test_at_the_floor_a_round_without_a_failure_counts(self):
        h = self.harness([-50, -50, -50, -50, -50, -48])
        h.start(band="med", rounds=2)
        st = h.ctx.store.load("rank")
        st["locate"][5] = search.new(-50, -48, fail=-49)
        h.ctx.store.save("rank", st)
        st = h.run()
        # core 5 at -49, then one further at -50 as the others; there 2 rounds count for each core
        self.assertEqual([{t["value"] for t in tests_of(st, r) if t["core"] == 5} for r in range(3)], [{-49}, {-50}, {-50}])
        self.assertEqual((st["round"], st["counted"], st["past"], st["phase"]), (3, [2] * 6, [1] * 5 + [2], "done"))

    def test_the_bounds(self):
        """No test leaves the floor or goes more than 5 steps past a limit, whatever the state says."""
        h = self.harness(HIGH_LIMITS)
        h.start(band="high", rounds=1)
        st = h.run()
        self.assertEqual((st["past"][4], st["phase"]), (5, "done"))         # only storms fail, and none did
        self.assertEqual(st["limits"], [-50, -50, -50, -50, -40, -50])
        self.assertGreaterEqual(min(min(r["values"]) for r in h.engine.runs), -50)
        for change in ({"past": [6] * 6}, {"past": [0] * 6}, {"limits": [-60] * 6}):
            h = self.harness(HIGH_LIMITS)
            h.start(band="high")
            st = h.ctx.store.load("rank")
            st.update(change, order=[[4, "switch"]])
            h.ctx.store.save("rank", st)
            st = h.run()
            self.assertIn("step(s) past its limit", st["note"])
            self.assertEqual(h.engine.runs, [])
        h = self.harness(HIGH_LIMITS)
        h.start(band="high")
        st = h.ctx.store.load("rank")
        st["locate"][0] = search.new(-70, -60)
        h.ctx.store.save("rank", st)
        self.assertIn("is not between the floor -50", h.run()["note"])
        self.assertEqual(h.engine.runs, [])

    def test_crashes(self):
        """A reset during a locating test, also inside its CO write, is a failure of the value; in the race it is the
        load's. After each the limits of cpufreq are the kernel's again."""
        h = self.harness(HIGH_LIMITS, depth={"storm": 1}, crashing={"storm"})
        h.start(band="high", rounds=1)
        st = h.run()
        self.assertEqual((st["phase"], st["limits"]), ("done", HIGH_LIMITS))
        failed = sum(not ok for s in st["locate"] for _, _, ok in s["tested"])
        self.assertEqual(h.crashes, failed + 12)
        self.assertEqual([t["how"] for t in st["tests"] if t["load"] == "storm"], ["crash"] * 12)
        self.assertRegex(h.log(), r"FAIL core 0 at -\d\d: machine crashed \(reboot\)")
        self.assertTrue(h.windows_back())
        h = self.harness(HIGH_LIMITS, depth={"storm": 1})
        h.t.crash_on_write = lambda slot, v: slot == 0 and v < -31
        h.start(band="high", rounds=1, cores="0")
        st = h.run()
        self.assertEqual((st["limits"][0], st["tests"], st["phase"]), (-31, [], "done"))
        self.assertIn("the machine crashed when it was set to -32", st["out"][0][1])     # the race's own write: out
        self.assertGreater(h.crashes, 0)

    def test_results_that_do_not_count_are_repeated(self):
        """A window another program changed, and a core above its window for more than a few seconds."""
        h = self.harness(HIGH_LIMITS)
        h.start(band="high", cores="4", loads="switch", rounds=1, past=5)
        log = os.path.join(tempfile.mkdtemp(), "x.log")
        with open(log, "w") as f:
            f.writelines(f"00:00:0{i} HB act= 1/2 fmax={g}GHz |\n" for i, g in enumerate([5.29, 5.61, 5.61, 5.61]))

        def rewrite():
            with open(os.path.join(h.sysfs, "cpu4", "cpufreq", "scaling_max_freq"), "w") as f:
                f.write(f"{MAX_KHZ}\n")
            return eng.Result(eng.Outcome.PASS)
        h.engine.by_tag["rank-high-core4-switch-co-45"] = [rewrite, eng.Result(eng.Outcome.PASS, log=log)]
        st = h.run()
        self.assertEqual((len(h.engine.runs), [t["how"] for t in st["tests"]]), (3, ["pass"]))
        self.assertIn("IGNORED core 4 switch at -45: the frequency window of cpu4 changed", h.log())
        self.assertIn("the clock was above the window High (4800-5300 MHz) in 3 of 4 s (up to 5.61 GHz)", h.log())

    def test_a_failure_that_names_another_core(self):
        bad = eng.Result(eng.Outcome.FAIL, "gratwanderung: x", 7, from_status=True)
        h = self.harness(HIGH_LIMITS)
        h.start(band="high", cores="4", loads="switch", rounds=1, past=5)
        h.engine.by_tag["rank-high-core4-switch-co-45"] = [bad] * 9
        self.assertIn("which was at -22 while core 4 was under test: its CO result -22 may not hold", h.run()["note"])

    def test_beside_the_stage(self):
        """The stage may be stopped, or wait for the BIOS entry; it stays as it is and goes on afterwards."""
        for phase, stop in (("search", True), ("enter", False)):
            h = Harness(HIGH_LIMITS)
            before = stage_state(h.ctx, phase)
            h.ctx.store.set_active("shaper")
            if stop:
                with self.assertRaisesRegex(rank.TuneError, "a shaper series is active"):
                    h.start(band="high")
                h.ctx.store.set_stop(True)
            h.start(band="high", rounds=1, cores="4")
            self.assertEqual(h.run()["phase"], "done")
            self.assertEqual({k: v for k, v in h.ctx.store.load("shaper").items() if k in before}, before)

    def test_refused(self):
        h = Harness(HIGH_LIMITS)
        with self.assertRaisesRegex(rank.TuneError, "--band needs the Curve Shaper stage"):
            h.start(band="high")
        st = stage_state(h.ctx)
        with self.assertRaisesRegex(rank.TuneError, "--offset gives the limits at the free-running clock"):
            h.start(band="high", offset="-20")
        with open(os.path.join(h.sysfs, "cpu0", "cpufreq", "scaling_driver"), "w") as f:
            f.write("acpi-cpufreq\n")
        with self.assertRaisesRegex(rank.TuneError, "--band holds the core under test.*acpi-cpufreq.*Nothing was changed"):
            h.start(band="high")
        st["cpus"] = fakes.smt_cores(8)[:6]
        h.ctx.store.save("shaper", st)
        h2 = Harness(HIGH_LIMITS)
        h2.ctx.store.save("shaper", st)
        with self.assertRaisesRegex(rank.TuneError, "stage ran on another machine"):
            h2.start(band="high")
        for x in (h, h2):
            self.assertEqual((x.ctx.store.load("rank"), x.t.calls, x.launched), (None, [], []))

    def test_resume_and_loads(self):
        h = self.harness(HIGH_LIMITS)
        h.start(band="high")
        h.ctx.store.set_stop(True)
        with self.assertRaisesRegex(rank.TuneError, "leave out --band to"):
            h.start(band="med")
        h.start(band="high", loads=",".join(NAMES))
        h.start()
        self.assertEqual(len(h.launched), 3)
        h.new()                                                             # a race without a band has none to resume
        with self.assertRaisesRegex(rank.TuneError, "leave out --band to"):
            h.start(band="high")


class Where(unittest.TestCase):
    """A failed test keeps the last PHASE line of its engine log: the parameters that were running."""
    PHASE = "square period=186.1ms duty=50% mix=heavy"

    def log_file(self, h, tag, error):
        os.makedirs(h.ctx.paths.logdir, exist_ok=True)
        path = os.path.join(h.ctx.paths.logdir, f"20270101-000000-{tag}.log")
        with open(path, "w") as f:
            f.write("\n".join(["14:09:20.000 +00:00:01 PHASE single cpu=0 toggling period=2ms mix=heavy",
                               f"14:09:25.000 +00:00:06 PHASE {self.PHASE}", error,
                               "14:09:26.000 +00:00:07 PHASE square period=1.5ms duty=85% mix=heavy"]))
        return path

    def test_a_failure(self):
        h = Harness()
        h.new(cores=[0], loads=["switch", "steady-gemm"], rounds=1, past=5)
        tag = f"rank-core0-switch-co{FIELD[0] - 5}"

        def fail():
            path = self.log_file(h, tag, "14:09:25.700 +00:00:06 !!! COMPUTE ERROR #1 cpu=6 kernel=fma")
            return eng.Result(eng.Outcome.FAIL, "gratwanderung: compute: COMPUTE ERROR", 6, None, path,
                              from_status=True)
        h.engine.by_tag[tag] = [fail]
        st = h.run()
        tests = {t["load"]: t for t in tests_of(st, 0)}
        self.assertEqual((tests["switch"]["how"], tests["switch"]["where"]), ("fail", self.PHASE))
        self.assertNotIn("where", tests["steady-gemm"])                             # a pass has none
        self.assertIn(f"it ran: {self.PHASE}", h.log())
        with open(rank.result_path(h.ctx.paths)) as f:
            self.assertEqual(json.load(f)["tests"], st["tests"])
        text = "\n".join(rank.status_lines(st, h.ctx.system.boot))
        self.assertIn("where the failures came", text)
        self.assertIn(f"  core 0 switch at {FIELD[0] - 5:+d}, fail after 30 s: {self.PHASE}", text)    # the fake's time
        h.engine.by_tag[tag] = [eng.Result(eng.Outcome.FAIL, "kernel: x", None)]   # no log: no where
        st = h.new(cores=[0], loads=["switch"], rounds=1, past=5)
        st = h.run()
        self.assertEqual(st["tests"][0]["where"], None)
        self.assertNotIn("where the failures came", "\n".join(rank.status_lines(st, h.ctx.system.boot)))

    def test_a_crash(self):
        """The machine froze: the synced log names what ran; an error line may carry more fields after cpu=N."""
        h = Harness()
        st = h.new(loads=["switch"])
        t = h.ctx.system.time()
        tag = f"rank-core0-switch-co{FIELD[0] - 1}"
        st.update(order=[[0, "switch"]], testing={"kind": "load", "core": 0, "load": "switch", "value": FIELD[0] - 1,
                                                 "tag": tag, "written": True, "boot": "an-earlier-boot", "t": t})
        path = self.log_file(h, tag, "14:09:25.700 +00:00:06 !!! CHILD CRASHED #1 pid=4 signal=11 cpu=6 "
                                     "in=memory-check age=37ms addr=0x7f3a12 ip=+0x1a2b3")
        os.utime(path, (t + 1, t + 1))
        self.assertTrue(h.series().account_crash(st))
        self.assertEqual([(x["how"], x["seconds"], x["where"]) for x in st["tests"]], [("crash", 6.0, self.PHASE)])
        self.assertIn(f"it ran: {self.PHASE}", h.log(3))

    def test_the_status_shows_the_12_most_recent(self):
        st = Harness().new(loads=SOME)
        rank.record(st, 1, "storm", -30, "pass", None, None)
        for i in range(15):
            rank.record(st, i % 6, "storm", FIELD[i % 6] - 1, "fail" if i % 2 else "crash", float(i), "x",
                        where=f"square {i}")
        rank.record(st, 2, "storm-gemm", -19, "fail", 3.0, "x")                 # without where: not listed
        out = rank.status_lines(st, "b")
        i = out.index(next(x for x in out if x.startswith("where the failures came")))
        self.assertEqual(out[i + 1:], [f"  core {k % 6} storm at {FIELD[k % 6] - 1:+d}, {'fail' if k % 2 else 'crash'} "
                                       f"after {k} s: square {k}" for k in range(3, 15)])


class Cli(unittest.TestCase):
    def setUp(self):
        self.h = Harness(FIELD, depth={"storm": 1})
        self.lines = []
        self.app = cli.App(self.h.ctx, self.h.t, out=self.lines.append, engine=self.h.engine,
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None,
                           windows=self.h.windows, probe_kw={"sysfs": self.h.sysfs, "sleep": lambda s: None})
        self.app.launch = lambda: None                          # the real one needs the built engine

    def main(self, *argv):
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()) as err, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(list(argv), app=self.app)
        return e.exception.code, err.getvalue() + out.getvalue()

    def test_arguments(self):
        a = cli.build_parser().parse_args(["rank", "start", "--cores", "0,2", "--minutes", "2", "--loads", "storm,burst",
                                           "--rounds", "2", "--past", "3", "--offset=-20,-21,-22,-23,-24,-25"])
        self.assertEqual((a.cmd, a.action, a.cores, a.minutes, a.loads, a.rounds, a.past, a.offset, a.fresh),
                         ("rank", "start", "0,2", 2.0, "storm,burst", 2, 3, "-20,-21,-22,-23,-24,-25", False))
        self.assertEqual(cli.build_parser().parse_args(["rank", "start", "--offset", "-20"]).offset, "-20")
        code, out = self.main("rank", "start", "--help")
        self.assertEqual(code, 0)
        self.assertIn("--loads", out)
        self.assertIn("storm-gemm", out)
        self.assertEqual(self.main("rank", "--help")[0], 0)
        self.h.ctx.system.root = False
        self.assertIn("needs root", self.main("rank", "start")[1])

    def test_status_stop_and_service(self):
        self.h.new(cores=[0], rounds=1)
        self.h.t.values = {0: -26}
        self.assertEqual(self.main("stop")[0], 0)
        self.assertEqual(self.h.values(), [0] * 6)
        self.assertTrue(self.h.ctx.store.stopping())
        self.assertIn("rank start` resumes", self.h.log(1))
        self.h.ctx.store.set_stop(False)
        during = []

        def look():
            st = self.h.ctx.store.load("rank")
            during.extend("\n".join(rank.status_lines(st, boot)) for boot in (self.h.ctx.system.boot, "the next boot"))
        self.h.engine.outcomes = [None, look]
        with fakes.kept_signals():
            self.assertEqual(self.main("service")[0], 0)
        self.assertIn(f"round 1: 1 of {len(SOME)} tests done", during[0])
        self.assertRegex(during[0], r"(?m)^now: core 0 \S+ at -\d+ since \d\d:\d\d$")
        self.assertRegex(during[1], r"(?m)^now: core 0 \S+ at -\d+ \(crashed; counted at the next service start\)$")
        self.assertEqual(self.h.ctx.store.load("rank")["phase"], "done")
        self.lines.clear()
        self.main("status")
        text = self.lines[0]
        self.assertIn("== rank (load ranking)  [active]", text)
        self.assertRegex(text, r"storm +2\.00 ")
        self.assertIn(rank.RESULT_NAME, text)

    def test_stop_restores_a_test_in_a_band(self):
        """`stop` while a test in a band runs (the service killed before its finally): the limits are back."""
        self.h.new(cores=[0], rounds=1)
        self.h.windows.set(fakes.CORES_9600X[0], *MED_WINDOW)
        self.h.t.values = {0: -26}
        self.assertEqual(self.main("stop")[0], 0)
        self.assertTrue(self.h.windows_back())
        self.assertEqual(self.h.values(), [0] * 6)

    def test_the_service_and_start_use_the_apps_windows(self):
        with open(os.path.join(self.h.sysfs, "cpu0", "cpufreq", "scaling_driver"), "w") as f:
            f.write("acpi-cpufreq\n")
        code, out = self.main("rank", "start", "--band", "med")
        self.assertEqual(code, 1)
        self.assertIn("acpi-cpufreq", out)
        self.assertIs(self.app.series(rank.KIND).windows, self.h.windows)

    def test_loads_on_all_cores_on_the_command_line(self):
        """Not inside a band, whose window holds one core. A stopped race goes on with the command that began it."""
        code, out = self.main("rank", "start", "--band", "med", "--loads", "storm,transition-all")
        self.assertEqual(code, 1)
        self.assertIn("transition-all run(s) on all cores: only `rank` without --band can use it", out)
        self.h.new(cores=[2], loads=["transition-all", "jump-all"])
        for loads, code, text in (("jump-all", 1, "leave out --loads to"), ("transition-all,jump-all", 0, "")):
            got, out = self.main("rank", "start", "--loads", loads)
            self.assertEqual(got, code, out)
            self.assertIn(text, out)

    def test_co_set_is_refused_while_the_experiment_runs(self):
        self.h.new()
        code, err = self.main("co", "set", "-1,-2,-3,-4,-5,-6")
        self.assertEqual(code, 1)
        self.assertIn("a rank series is running", err)


if __name__ == "__main__":
    unittest.main()
