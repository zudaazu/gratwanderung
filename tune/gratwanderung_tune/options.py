# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""What the start commands share: how their options are read, and that an unfinished series keeps the settings it began with."""

import math
import re

from .state import TuneError


def number(text):
    """For argparse. float() also takes `nan` and `inf`, and no check of a smallest value stops a nan."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def integers(text):
    """A list like -20,-25,0 as numbers; None when it is none."""
    try:
        return [int(x) for x in text.split(",")]
    except ValueError:
        return None


def parse_cores(text, n):
    """The cores --cores names (0-based, e.g. 0,2-3), in the order given, each once."""
    out = []
    for part in text.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        lo, hi = (int(m.group(1)), int(m.group(2) or m.group(1))) if m else (1, 0)
        if lo > hi or hi >= n:
            raise TuneError(f"--cores takes core numbers from 0 to {n - 1}, as `gratwanderung-tune status` shows them, e.g. "
                            f"--cores 0,2-3")
        out += [k for k in range(lo, hi + 1) if k not in out]
    return out


def refuse_changes(what, start_over, differ):
    """TuneError when a start command would go on with an unfinished series and asks for other settings than it began with:
    what passed so far passed with those. start_over: the command that begins a new one. differ: {option: whether it was given
    and differs}."""
    changed = [option for option, other in differ.items() if other]
    if changed:
        raise TuneError(f"an unfinished {what} keeps the settings it started with: leave out {', '.join(changed)} to resume it, "
                        f"or start over with `sudo gratwanderung-tune {start_over}`. Nothing was changed.")
