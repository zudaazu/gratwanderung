# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The loads: the one table that the CO search (co.py), the Curve Shaper stage (shaper.py) and the load race (rank.py) share,
and the tests of all cores together. The CO search tests a core with the loads of its plan (plan.py), the stage with
STAGE_DEFAULT, or both with what `--loads` names. No single load fails every core (docs/METHOD.md): on a Ryzen 5 9600X one
that had passed 45 minutes of `storm` crashed within 2 minutes of `storm-full` at the same value."""

from dataclasses import dataclass

from . import engine as eng
from .state import TuneError

MEM_GIB = 1                     # memory under test while one core is tested


@dataclass(frozen=True)
class Load:
    """One load: an engine command line, run on the CPUs of the core under test."""
    name: str
    what: str
    phases: tuple                # () = the engine's default phases
    mix: str | None = None       # None: the phase draws its mixes itself
    storm: str | None = None     # fixed storm parameters (the engine's --storm, engine.storm_problem)
    all_cores: bool = False      # runs on every CPU, also while one core is under test: for `rank`, and JOIN
    anchor: bool = False         # with all_cores: the core under test stays busy (the engine's --anchor)

    def args(self):
        """The engine's options for this load, without --cpus, --anchor, --mem and --duration."""
        return eng.cpu_args(phases=self.phases, mix=self.mix, fixed_storm=self.storm)[1:]

    def run(self, engine, seconds, tag, cpus):
        """One test of this load on these CPUs (on all of them with all_cores), until its first error."""
        r = engine.cpu(seconds, tag, cpus=None if self.all_cores else cpus, phases=self.phases or None, mix=self.mix, mem=MEM_GIB,
                       fixed_storm=self.storm, stop_on_error=True, anchor=cpus if self.anchor else None)
        r.segment = self.name
        return r


# The first load at a value that no test of the core has run at. A value far too low fails here with an error in light code
# or not at all, where the first storm at it can freeze the PC. No proof of anything: the test follows.
GENTLE = Load("gentle", "light code, one thread after the other", ("steady",), "light")
GENTLE_S = 2

ALONE = Load("alone", "the default CPU test on this core: every phase and mix in turn", ())
# The core under test as the busy core of the join phase, with the FFT: the step that froze a Ryzen 5 9600X in the tests of
# the whole table, within 6 seconds each time, at values that every other load of the stage had passed (docs/METHOD.md). The
# other cores work in it, so it is no load of `rank` or of --loads: the Curve Shaper stage adds it where it counts
# (shaper_policy.joins).
JOIN = Load("join", "this core busy with the FFT while all other cores switch on and off together", ("join",), "fft",
            all_cores=True, anchor=True)
LOADS = (
    Load("storm", "storms from idle: one thread on fma, beside it processes that take fresh memory, one at a time",
         ("stormstart",), "heavy"),
    Load("storm-full", "one storm without a pause: 3 processes at a time on the core's threads, each takes fresh memory, then "
         "runs a heavy kernel", ("storm",), "heavy", "3,0"),
    Load("storm-fma-mem256", "storms from idle: 2 processes at a time, each takes 256 MiB of fresh memory, then runs fma",
         ("stormstart",), "heavy", "2,0,fma,mb=256"),
    Load("storm-gemm", "storms from idle: 2 processes at a time, each takes fresh memory, then runs gemm", ("stormstart",),
         "heavy", "2,0,gemm"),
    Load("veryshort", "storms from idle: 4 very short processes (1 to 8 ms) at a time beside a busy thread", ("stormstart",),
         None, "4,1,short"),
    Load("switch", "AVX-512 work switched on and off, on both threads together or on each", ("square", "single"), "heavy"),
    Load("burst", "AVX-512 work in bursts: busy 20 us to 5 ms, asleep 20 us to 50 ms", ("burst",), "heavy"),
    Load("light", "light code at the highest clock, steady or on and off", ("single",), "light"),
    Load("steady-gemm", "steady full load: the AVX-512 matrix product", ("steady",), "gemm"),
    Load("steady-int", "steady full load: AVX-512 integer and carry chains, as y-cruncher's integer tests", ("steady",), "int"),
    Load("steady-fftdram", "steady full load: an SSE2 FFT on data from DRAM, as Prime95 with large FFTs", ("steady",),
         "fftdram"),
    ALONE,
)
# One phase of the default test alone. `rank` adds the one that failed a core that only `alone` failed.
PHASE_LOADS = tuple(Load(f"only-{p}", f"the phase {p} of the default CPU test alone", (p,)) for p in eng.PHASES_DEFAULT
                    if p != "idle")
# How the load arrives, on the core under test alone and on all cores: `rank` races these only when --loads names them.
ARRIVAL_LOADS = (
    Load("transition", "changes between idle, light code and heavy work (threads and storms), in all orders", ("transition",)),
    Load("transition-all", "the same on all cores: heavy work arrives on one, some or all of them, beside light code on another",
         ("transition",), all_cores=True),
    Load("jump-all", "a small storm that jumps to another core at random after 0.2 to 3 s", ("jump",), all_cores=True),
)
BY_NAME = {ld.name: ld for ld in LOADS + PHASE_LOADS + ARRIVAL_LOADS}
RACE = tuple(ld.name for ld in LOADS)       # what `rank` races without --loads

# The hot test of one core: these storms in turn, each right after all cores were loaded. They broke a table in the BIOS that
# 18 cool minutes of the loads above had passed (docs/METHOD.md). `rank` does not race the first one. All six failures seen
# in such tests came within 90 seconds of the end of the load on all cores, so the minutes go to more storms, not longer
# ones.
HOT = (Load("storm-full-gemm", "one storm without a pause: 3 processes at a time on the core's threads, each takes fresh "
            "memory, then runs gemm", ("storm",), "gemm", "3,0"), BY_NAME["storm-full"])
HOT_MINUTES = 2


def hot_parts(n, minutes=HOT_MINUTES):
    """n storms of the hot test as [(load, minutes)], HOT in turn."""
    return [(HOT[i % len(HOT)], minutes) for i in range(n)]


STAGE_DEFAULT = ("switch", "veryshort", "storm", "storm-full")      # the Curve Shaper stage

# All cores: (name, phases, mix, fixed storm, seconds). Between two parts every core idles for some seconds.
SWEEP = (*((f"full-{mix}", ("full",), mix, None, 10) for mix in eng.MIXES if mix != "mem"),
         ("storm-13", ("storm",), "fma", "13,1", 30), ("storm-36", ("storm",), "heavy", "36,0", 30),
         ("veryshort-13", ("storm",), "fma", "13,1,short", 30), ("veryshort-36", ("storm",), "heavy", "36,0,short", 30))


def sweep_minutes(rounds):
    return round(rounds * sum(part[-1] + eng.KMSG_SETTLE_S + 1 for part in SWEEP) / 60)


def sweep(engine, tag, rounds):
    """SWEEP on all cores, `rounds` times, until its first failure. Returns the last result."""
    for _ in range(rounds):
        for name, phases, mix, storm, seconds in SWEEP:
            r = engine.cpu(seconds, f"{tag}-{name}", phases=phases, mix=mix, mem=0, fixed_storm=storm, stop_on_error=True)
            r.segment = name
            if not r.passed:
                r.why = f"{r.why} (all cores, {name})"
                return r
    return r


@dataclass(frozen=True)
class AllCores:
    """A type of test of all cores together, between the tests of one core and the final check of a CO search."""
    title: str
    loaded: str                 # what loads the cores, for the test one by one
    what: str                   # what happens in it, for the log and `status`


# All but `together` are a phase of the engine with the same name. How each was found: docs/METHOD.md.
ALL_CORES = {
    # A Ryzen 5 9600X froze in this phase, with the FFT, which an hour of all phases gives each core for only about 5 seconds. So
    # the built-in plans give half of the time to the FFT, the other half to every kind of work.
    "join": AllCores("join test", "with one core busy while the others switch on and off",
                     "one core busy, all others switch on and off together; another busy core every few seconds"),
    # A test of one core alone never moves the load: a core that had passed alone failed right after a storm had moved onto it.
    "jump": AllCores("jump test", "with a storm that jumps between the cores",
                     "a small storm jumps to another core at random after 0.2 to 3 s"),
    "transition": AllCores("transition test", "with changes between idle, light and heavy work",
                           "all cores change between idle, light code and heavy work, in all orders"),
    # One load of SWEEP, each time from idle and in a process of its own. full-bigmul failed in about 1 of 18 runs although every
    # core had passed alone. It has the highest clock of the kernels that work hard: the others run into the power or heat limit.
    "together": AllCores("long test of all cores", "with all cores loaded", "one load on all cores, each time from idle"),
}


def together_runs(minutes, seconds):
    """How many runs of so many seconds, each with the pause after it, fill the test `together`."""
    return max(1, round(minutes * 60 / (seconds + eng.KMSG_SETTLE_S + 0.5)))


def all_cores(engine, tag, minutes, t):
    """The test t of a plan on all cores for so many minutes, until its first failure. Returns the last result."""
    if t["type"] == "together":
        name, phases, mix, storm, _ = next(part for part in SWEEP if part[0] == t["load"])
        n = together_runs(minutes, t["seconds"])
        runs = [(t["seconds"], mix, f"{name}, run {i} of {n}") for i in range(1, n + 1)]
        kw = {"phases": phases, "mem": 0, "fixed_storm": storm}
    else:                       # the mixes share the time; "all": the phase draws them
        name, mixes = t["type"], t["mixes"]
        runs = [(minutes * 60 / len(mixes), None if mix == "all" else mix, f"{name} test") for mix in mixes]
        kw = {"phases": (name,), "mem": MEM_GIB}
    for seconds, mix, where in runs:
        r = engine.cpu(seconds, f"{tag}-{t['type']}", mix=mix, stop_on_error=True, **kw)
        r.segment = name
        if not r.passed:
            r.why = f"{r.why} (all cores, {where})"
            return r
    return r


def named(name):
    """The load of this name, also of HOT, GENTLE and JOIN, or None."""
    return BY_NAME.get(name) or next((x for x in (*HOT, GENTLE, JOIN) if x.name == name), None)


def parse(text, default=None, all_cores=False):
    """The loads --loads names, comma-separated, in the order given and each once; the default without it. all_cores: loads
    that run on all cores are allowed. A search that tests one core cannot use them."""
    if text is None:
        return list(default)
    names = list(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))
    unknown = [x for x in names if x not in BY_NAME]
    if unknown or not names:
        raise TuneError(f"unknown load(s) {', '.join(unknown) or '(none given)'}; the loads are: {', '.join(BY_NAME)}")
    everywhere = [] if all_cores else [x for x in names if BY_NAME[x].all_cores]
    if everywhere:
        raise TuneError(f"{', '.join(everywhere)} run(s) on all cores: only `rank` without --band can use it")
    return names


def phase_load(where):
    """The `only-PHASE` load for a PHASE line of the engine's log (`storm on core 0 ...`, `square period=...`), or None."""
    if not where:
        return None
    if where.startswith("storm on core"):
        return "only-corestorm"
    name = "only-" + where.split()[0]
    return name if name in BY_NAME else None


def failed_last(history):
    """The name of the load that failed a core last, or None. history: its tests. A failure in a storm on a hot CPU does not
    count, as in first_to_fail()."""
    return next((h.get("load") for h in reversed(history) if not h["ok"] and not h.get("hot")), None)


def last_to_fail(names, history):
    """Of these loads the one that failed a core last, or None. history: the core's tests. A failure in a storm on a hot CPU
    (`hot`) does not count, also when it has the name of one of these loads: on a hot CPU it is another test, and the cool one
    may pass."""
    return next((h.get("load") for h in reversed(history) if not h["ok"] and not h.get("hot") and h.get("load") in names),
                None)


def first_to_fail(names, history):
    """These loads for the next test of a core, the one that failed it last first (last_to_fail): what a load fails, it mostly
    fails within seconds, and then the test is over."""
    last = last_to_fail(names, history)
    return [last] + [n for n in names if n != last] if last else list(names)
