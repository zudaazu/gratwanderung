# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""What the results of a series hold for: this one CPU, and the settings it was tested with.

A series records both when its service first runs (record) and compares them at every start of the service, so after every
boot: a BIOS may come back from a crash with its default settings, and what passes and fails then says nothing about the values
found before. What cannot be read is not compared.

  * Other settings (changes): the series pauses with the BIOS values in effect. The same start command goes on, with the old
    settings or the new ones; the CO search then repeats its tests at the end (co.forget_end).
  * Another CPU (other_cpu): the series has to start over. The core map (smu.changed_slots) and the serial number, where the
    kernel shows one, are proof. The firmware's ranking of the cores is a sign: it follows from the tests of each chip in the
    factory, but a BIOS could change it too, so `--same-cpu` overrules it. Two chips with the same ranking and the same core map
    are not told apart."""

import hashlib

from . import memory
from .smu import SYSFS_CPU, cores_in_order
from .state import TuneError, read_text

CLOCK_STEP_KHZ = 10_000         # a maximum clock that moved less is the same: the BIOS sets it in steps of 25 MHz
FLAG = "--same-cpu"
START_OVER = "sudo gratwanderung-tune co start --fresh"     # for every series: the others rest on the CO search's result


def _number(path):
    text = read_text(path) or ""
    return int(text) if text.isdigit() else None


def _serial(sysfs):
    """The CPU's serial number (PPIN) as a short hash, since a report carries it; None without one (most desktop CPUs)."""
    text = read_text(f"{sysfs}/cpu0/topology/ppin") or ""
    return hashlib.sha256(text.encode()).hexdigest()[:16] if text.strip("0x") else None


def _ranking(sysfs, cores):
    """The firmware's ranking of the cores, one number per core; None without one, or when all are the same (switched
    off)."""
    ranks = [_number(f"{sysfs}/cpu{cpus[0]}/cpufreq/amd_pstate_prefcore_ranking") for cpus in cores]
    return ranks if None not in ranks and len(set(ranks)) > 1 else None


def _memory(smu):
    """The speed of each memory channel in MT/s; None when a channel cannot be read."""
    if smu is None:
        return None
    try:
        with smu.lock:
            channels = memory.read_channels(smu.smn_read)
    except (OSError, TuneError):
        return None
    return [ch.t["speed"] for ch in channels] if channels and not any(ch.problem for ch in channels) else None


def read(system, sysfs=None, smu=None):
    """The CPU and the settings now, as a dict for a series' state; None for what cannot be read."""
    sysfs = sysfs or SYSFS_CPU
    cores = cores_in_order(sysfs)
    clocks = [_number(f"{sysfs}/cpu{cpu}/cpufreq/cpuinfo_max_freq") for c in cores for cpu in c]
    board = system.board()
    return {"serial": _serial(sysfs), "ranking": _ranking(sysfs, cores), "board": board["board"], "bios": board["bios"],
            "memory": _memory(smu), "max_khz": max((k for k in clocks if k), default=None)}


def _memory_text(speeds):
    same = sorted(set(speeds))
    return f"{len(speeds)} x DDR5-{same[0]}" if len(same) == 1 else ", ".join(f"DDR5-{s}" for s in speeds)


SETTINGS = {"board": ("board", str), "bios": ("BIOS", str), "memory": ("memory", _memory_text),
            "max_khz": ("maximum clock", lambda khz: f"{khz / 1e6:.3f} GHz")}


def text(rec):
    """The settings of a record in one line."""
    return ", ".join(f"{name} {show(rec[key])}" for key, (name, show) in SETTINGS.items() if rec.get(key) is not None)


def record(st, now):
    """Adds to the record of a series what it does not have yet. True when that was something."""
    rec = st.setdefault("conditions", {})
    new = {key: v for key, v in now.items() if v is not None and rec.get(key) is None}
    rec.update(new)
    return bool(new)


def accept(st, now):
    """The series goes on with the CPU and the settings of now."""
    st["conditions"] = {**(st.get("conditions") or {}), **{key: v for key, v in now.items() if v is not None}}


def _both(st, now, key):
    old = (st.get("conditions") or {}).get(key)
    return old, now.get(key), old is not None and now.get(key) is not None


def other_cpu(st, now):
    """(why this looks like another CPU than the one of the record, or None; whether that is certain)."""
    old, new, known = _both(st, now, "serial")
    if known:
        return ("the CPU has another serial number", True) if old != new else (None, True)
    old, new, known = _both(st, now, "ranking")
    if known and old != new:
        return f"the firmware ranks the cores {new}, at the start of the series it was {old}", False
    return None, False


def changes(st, now):
    out = []
    for key, (name, show) in SETTINGS.items():
        old, new, known = _both(st, now, key)
        if known and (abs(old - new) >= CLOCK_STEP_KHZ if key == "max_khz" else old != new):
            out.append(f"{name} {show(old)} -> {show(new)}")
    return out


def pause(st, now, command):
    """For the service: (note, text for the log) when the series must not go on by itself, or None."""
    why, sure = other_cpu(st, now)
    changed = changes(st, now)
    if why:
        note = f"{'this is' if sure else 'this looks like'} another CPU than the one the series started on ({why})"
        if changed:
            note += "; also changed: " + "; ".join(changed)
        return note, (f"{note}. What was found holds for the old CPU only: start over with `{START_OVER}`"
                      + ("" if sure else f". If it is the same CPU (a BIOS can change the ranking), `sudo gratwanderung-tune "
                                         f"{command} {FLAG}` goes on"))
    if changed:
        note = "the settings changed since the series started: " + "; ".join(changed)
        return note, (f"{note}. What passed before passed with the old ones. A BIOS can lose its settings in a crash: check "
                      f"them. Then `sudo gratwanderung-tune {command}` goes on, with the old settings or with these")
    return None


def at_start(st, now, same_cpu, what, log):
    """For a start by hand that goes on from the results in `st`: a TuneError on another CPU; other settings are named and
    accepted, since somebody is there to read it. True when the record is not the state of now."""
    why, sure = other_cpu(st, now)
    if why and (sure or not same_cpu):
        raise TuneError(f"{'this is' if sure else 'this looks like'} another CPU than the one the {what} ran on ({why}). Its "
                        f"results hold for that CPU only: start over with `{START_OVER}`. "
                        + ("" if sure else f"If it is the same CPU (a BIOS can change the ranking), add {FLAG}. ")
                        + "Nothing was changed.")
    changed = changes(st, now)
    if changed:
        log(f"NOTE: the settings changed since the {what} started: {'; '.join(changed)}. It goes on with the ones of now")
    return bool(why or changed)
