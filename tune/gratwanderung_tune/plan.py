# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Search plans: the tests of a CO search, one line each, in the order they run (plans/zen5.plan). `--plan` names a built-in
one or a file. Every value stands in the plan: there are no defaults behind it.

A search keeps its plan in its state, as read() returns it: {"name", "tests": [{"name", "type", its values}, ...], "freeze": {its
values}}. A test is called after its type, with a number from the second one on: jump, jump 2."""

import functools
import math
import pkgutil
import re

from . import engine as eng
from . import loads as ld
from .state import TuneError

BUILT_IN = ("zen4", "zen5")
FAMILIES = {0x19: "zen4", 0x1A: "zen5"}     # CPUID family: the plan without --plan
ONE_CORE = ("short", "long", "end")         # the tests of one core
ONCE = (*ONE_CORE, "final", "freeze")       # only the tests of all cores (loads.ALL_CORES) can be there more than once


MOST = 100_000      # no number of a plan is above this (70 days in minutes): a slip of the hand, and no clock can show its end


def _number(low, kind=float):
    def parse(text):
        try:
            v = kind(text)
        except ValueError:
            v = math.nan
        if not low <= v < math.inf:
            raise ValueError(f"must be {low} or more" + (", a whole number" if kind is int else ""))
        if v > MOST:
            raise ValueError(f"must be {MOST} or less")
        return v
    return parse


def _mixes(text):
    names, allowed = text.split(","), ("all", *eng.MIXES)
    if set(names) - set(allowed):
        raise ValueError(f"must be one or more of: {', '.join(allowed)}")
    return names


def _sweep_load(text):
    allowed = [part[0] for part in ld.SWEEP]
    if text not in allowed:
        raise ValueError(f"must be one of: {', '.join(allowed)}")
    return text


# {type: {key: its parser}}. A test shorter than a minute tests nothing, and the engine reads a duration of 0 as "until stopped".
# With the others at their results (others-lift 0) a freeze would name no core.
_minutes, _phase = _number(1), {"minutes-per-core": _number(1), "mixes": _mixes}
KEYS = {
    "short": {"minutes": _minutes, "loads": ld.parse},
    "long": {"minutes": _minutes, "loads": ld.parse, "hot-storms": _number(0, int)},
    "end": {"minutes": _minutes, "loads": ld.parse, "hot-storms": _number(0, int)},
    "join": _phase,
    "jump": _phase,
    "transition": _phase,
    "together": {"minutes": _minutes, "load": _sweep_load, "seconds": _number(1, int)},
    "final": {"rounds": _number(1, int), "hours": _number(0.1)},
    "freeze": {"minutes": _minutes, "others-lift": _number(1, int)},
}


# ------------------------------------------------------------------ reading


def read(text, name):
    """The plan in a text. name: for the plan and its errors."""
    tests = []
    for number, line in enumerate(text.splitlines(), 1):
        words = re.sub(r"\s*([=,])\s*", r"\1", line.partition("#")[0]).split()
        if words:
            try:
                tests.append(_test(*words))
            except (ValueError, TuneError) as e:
                raise TuneError(f"plan {name}, line {number}: {e}") from None
    types = [t["type"] for t in tests]
    twice = [x for x in ONCE if types.count(x) > 1]
    if twice:
        raise TuneError(f"plan {name}: {twice[0]} is there twice; only {', '.join(ld.ALL_CORES)} can be")
    order = [x for x in types if x != "freeze"]
    if order[:1] != ["short"] or order[-1:] != ["final"] or "end" not in order or order == types:
        raise TuneError(f"plan {name}: the first test is short, the last one final, and end is between them (only that test of "
                        f"one core alone can show that a core needs a positive value); the line freeze has to be there too")
    if "long" in order[2:]:
        raise TuneError(f"plan {name}: long comes right after short, or not at all")
    for i, t in enumerate(tests):
        n = types[:i + 1].count(t["type"])
        t["name"] = t["type"] + (f" {n}" if n > 1 else "")
    freeze = tests.pop(types.index("freeze"))
    return {"name": name, "tests": tests, "freeze": freeze}


def _test(kind, *pairs):
    if kind not in KEYS:
        raise ValueError(f"there is no test {kind}; the tests are: {', '.join(KEYS)}")
    given = dict(x.partition("=")[::2] for x in pairs)
    if len(given) != len(pairs) or set(given) != set(KEYS[kind]):
        raise ValueError(f"{kind} takes exactly these, each once: {' '.join(f'{key}=...' for key in KEYS[kind])}")
    out = {"type": kind}
    for key, parse in KEYS[kind].items():
        try:
            out[key.replace("-", "_")] = parse(given[key])
        except ValueError as e:
            raise ValueError(f"{key} {e}") from None
    return out


def source(name):
    """The text of a built-in plan or of a file (./zen5: a file with the name of a built-in one)."""
    if name in BUILT_IN:
        return pkgutil.get_data(__package__, f"plans/{name}.plan").decode()
    try:
        with open(name, encoding="utf-8-sig") as f:
            return f.read()
    except FileNotFoundError:
        raise TuneError(f"there is no plan {name}: give {' or '.join(BUILT_IN)}, or a file") from None
    except (OSError, UnicodeDecodeError) as e:
        raise TuneError(f"cannot read the plan {name}: {e}") from None


@functools.lru_cache
def built_in(name):
    return read(source(name), name)


def load(name):
    return built_in(name) if name in BUILT_IN else read(source(name), name)


def with_loads(plan, loads):
    """The plan with these loads in every test of one core (`--loads`)."""
    return {**plan, "tests": [{**t, "loads": loads} if t["type"] in ONE_CORE else t for t in plan["tests"]]}


# ------------------------------------------------------------------ what is in a plan


def test(plan, name):
    """The test of this name, or None when the plan does not have it."""
    return next((t for t in plan["tests"] if t["name"] == name), None)


def all_core_tests(plan):
    """The tests of all cores before the final check, in their order."""
    return [t for t in plan["tests"] if t["type"] in ld.ALL_CORES]


def search_loads(plan):
    """The loads that decide what the limits of the cores mean: a search under way keeps them."""
    return {t["type"]: t["loads"] for t in plan["tests"] if t["type"] in ("short", "long")}


def same(a, b):
    """The same tests in the same order, whatever the plans are called."""
    return (a["tests"], a["freeze"]) == (b["tests"], b["freeze"])


def minutes(t, cores):
    """How long a test of all cores or the final check takes."""
    if t["type"] == "final":
        return ld.sweep_minutes(t["rounds"]) + t["hours"] * 60
    return t["minutes"] if "minutes" in t else t["minutes_per_core"] * cores


def title(t):
    """What the log and `status` call a test of all cores."""
    return ld.ALL_CORES[t["type"]].title + t["name"].removeprefix(t["type"])


def what(t):
    """What happens in a test of all cores."""
    if t["type"] == "together":
        return f"{t['load']} {ld.together_runs(t['minutes'], t['seconds'])} times, each from idle"
    return ld.ALL_CORES[t["type"]].what + ("" if t["mixes"] == ["all"] else f", with the mixes {', '.join(t['mixes'])}")


def lines(plan):
    """The plan as its lines, without comments."""
    def text(v):
        return ",".join(v) if isinstance(v, list) else v if isinstance(v, str) else f"{v:g}"
    return [" ".join([t["type"], *(f"{key}={text(t[key.replace('-', '_')])}" for key in KEYS[t["type"]])])
            for t in (*plan["tests"], plan["freeze"])]
