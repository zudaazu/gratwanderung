# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`gratwanderung-tune results`: every series on this machine, the archived ones too, with what it found. Reads only."""

import json
import os

from . import conditions
from .bios_series import CONFIGS, volts
from .smu import fmt
from .state import KINDS

NAMES = {"co": "CO search", "shaper": "Curve Shaper stage", "rank": "load ranking"}


def load(paths):
    """[(state, archived)] of every series, the oldest first, without the files that cannot be read or are no state."""
    files = [(paths.state(kind), False) for kind in KINDS]
    try:
        files += [(os.path.join(paths.archive, n), True) for n in os.listdir(paths.archive) if n.endswith(".json")]
    except OSError:
        pass
    out = []
    for path, archived in files:
        try:
            with open(path) as f:
                st = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(st, dict) and st.get("kind") in KINDS:
            out.append((st, archived))
    return sorted(out, key=lambda x: str(x[0].get("created")))


def what(st):
    """The series in words, with the part of a search that ran."""
    name = NAMES.get(st["kind"]) or f"{CONFIGS[st['kind']].title} series"
    if st["kind"] == "co" and "reopened" in st:
        cores = ", ".join(map(str, st["reopened"]))
        name += f", core(s) {cores} again" if cores else ", tests of all cores only"
    return name


def found(st):
    kind, phase, res = st["kind"], st.get("phase"), st.get("result")
    if kind == "co":
        return f"CO {fmt(res)}" if res else "no result"
    if kind == "shaper" and res:
        proven = {"done": "verified in the BIOS", "verify": "being verified", "table": "still being tested"}.get(
            phase, "passed when written at runtime, not verified in the BIOS" if st.get("table_rounds") else "not verified")
        return f"CO {fmt(res['co'])}, Curve Shaper {fmt(res['cs'])} ({proven})"
    if kind == "rank":
        return f"{len(st.get('tests') or [])} tests"
    if kind in CONFIGS:
        passed = [s["mv"] for s in st.get("steps") or [] if s.get("ok")]
        return f"passed down to {volts(min(passed))}" if passed else "nothing passed"
    return "no result"


def lines(paths):
    out = []
    for st, archived in load(paths):
        phase = str(st.get("phase"))
        ended = phase if not archived or phase in ("done", "enter") else f"ended in phase {phase}"
        head = f"{str(st.get('created'))[:16]}  {what(st)}: {found(st)}"
        crashes = st.get("crashes", 0)
        more = [ended, f"{crashes} crash" + ("" if crashes == 1 else "es")]
        if st.get("note"):
            more.append(str(st["note"]))
        tested = conditions.text(st.get("conditions") or {})
        out += [head, "    " + "; ".join(more) + (f"; {tested}" if tested else "")]
    if not out:
        return ["no series yet"]
    return [*out, "", "Values found with another BIOS version, memory speed, SoC voltage or boost limit do not have to hold now."]
