# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""What a run of the engine leaves behind, read only: its status file (JSON, rewritten every second) and its log (every line
synced to disk, so it survives a crash of the machine)."""

import contextlib
import json
import os
import re
import signal
import statistics

from .watch import Row

STATUS_SCHEMA = 1                 # the status file version this tuner reads


def read_status(path):
    """The engine's status, or None when there is none or it cannot be used (no information)."""
    try:
        with open(path) as f:
            st = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(st, dict) or st.get("schema") != STATUS_SCHEMA:
        return None
    return st


def int_or_none(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def failure_from_status(st):
    """(text, cpu) of the first error the status names, or of the engine's own crash."""
    if not st:
        return None, None
    fe = st.get("first_error")
    if isinstance(fe, dict):
        text = fe.get("text") or fe.get("kind") or "error"
        if fe.get("kind") and fe.get("kind") not in text:
            text = f"{fe['kind']}: {text}"
        return text, int_or_none(fe.get("cpu"))
    if st.get("state") == "crashed":
        crash = st.get("crash") if isinstance(st.get("crash"), dict) else {}
        cpu = int_or_none(crash.get("cpu"))
        return f"crashed: {signal_name(crash.get('signal'))}" + (f" on cpu {cpu}" if cpu is not None else ""), cpu
    return None, None


def errors_total(st):
    try:
        return int(st["errors"]["total"])
    except (KeyError, TypeError, ValueError):
        return 0


def signal_name(sig):
    try:
        return f"signal {sig} ({signal.Signals(sig).name})"
    except (ValueError, TypeError):
        return f"signal {sig}"


def processes(st):
    """(processes started, failed starts); (None, 0) without a status."""
    cpu = (st or {}).get("cpu")
    if not isinstance(cpu, dict):
        return None, 0
    return int_or_none(cpu.get("processes")), int_or_none(cpu.get("spawn_failures")) or 0


def latest_status(logdir):
    """(when it was written, the status) of the newest engine status file, or (None, None)."""
    found = []
    with contextlib.suppress(OSError):
        for f in os.scandir(logdir):
            if f.name.endswith(".status.json"):
                with contextlib.suppress(OSError):          # it can go in the meantime: the engine renames its new file over it
                    found.append((f.stat().st_mtime, f.path))
    for written, path in sorted(found, reverse=True):
        st = read_status(path)
        if st:
            return written, st
    return None, None


RUN_LOG = re.compile(r"\d{8}-\d{6}-(.+)\.log")
CPU_WATCH = re.compile(r"(SILENT|BACK) cpus=(\d+(?:,\d+)*)\b")
RUN_LINE = re.compile(r"\d\d:\d\d:\d\d\.\d+ \+(\d+):(\d\d):(\d\d) (.*)")


def crashed_run(logdir, since, tag=None):
    """What the engine's log says of the run that was going when the machine reset (tag: only that run), or None without a
    log since `since`. The log is synced line by line; the status file is not, and after a reset it is often gone. A dict:

        tag         the run
        seconds     up to the first error line ("!!!"), else up to the last line (one comes every second)
        error, cpu  that first error line and the CPU it names, or None
        silent      the CPUs that stopped first, before any error ("SILENT cpus=LIST", "BACK cpus=LIST": src/cpu_watch.hpp); or []
        phase       the text of the last PHASE line before them, with the phase's parameters
        log         the path of the log"""
    best = None
    try:
        names = os.listdir(logdir)
    except OSError:
        return None
    for n in names:
        m = RUN_LOG.fullmatch(n)
        if not m or (tag is not None and m.group(1) != tag):
            continue
        try:
            mtime = os.path.getmtime(os.path.join(logdir, n))
        except OSError:
            continue
        if mtime >= since - 1 and (best is None or (mtime, n) > best[:2]):
            best = (mtime, n, m.group(1))
    if best is None:
        return None
    path = os.path.join(logdir, best[1])
    run = read_run_log(path)
    return None if run is None else {"tag": best[2], "log": path, **run}


def read_run_log(path):
    """The log of one run up to its first error line or its end, as in crashed_run; None when it cannot be read. Lines that
    do not have the log's form are skipped (the last one may be cut by a reset)."""
    run = {"seconds": None, "error": None, "cpu": None, "silent": [], "phase": None}
    phase = None
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = RUN_LINE.match(line)
                if not m:
                    continue
                run["seconds"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                if m.group(4).startswith("PHASE "):
                    phase = m.group(4)[6:].strip()
                watch = CPU_WATCH.match(m.group(4))
                if watch and watch.group(1) == "BACK":
                    back = watch.group(2).split(",")
                    run["silent"] = [c for c in run["silent"] if str(c) not in back]
                elif watch and not run["silent"]:           # those that follow wait for an answer of the first
                    run["silent"] = [int(c) for c in watch.group(2).split(",")]
                if not run["silent"]:                       # the engine goes on to its next phase beside a silent CPU
                    run["phase"] = phase
                if m.group(4).startswith("!!! "):
                    run["error"] = m.group(4)[4:].strip()
                    cpu = re.search(r"\bcpu=(\d+)", run["error"])
                    run["cpu"] = int(cpu.group(1)) if cpu else None
                    break
    except OSError:
        return None
    return run


def crash_cpu(path):
    """The CPU of the engine's own crash from its log (`!!! ENGINE CRASHED ... cpu=N`), or None, also when another error came
    first. The status file may not show the crash: the thread that writes it every second can rename its own over the crash
    handler's before the process has ended. The log line is synced before that."""
    run = read_run_log(path)
    if not run or not run["error"] or not run["error"].startswith("ENGINE CRASHED"):
        return None
    return run["cpu"]


HB_CLOCK = re.compile(r" HB .*?\bfmax=([0-9.]+)GHz")
JOIN_ANCHOR = re.compile(r"join anchor cpus=(\d+(?:,\d+)*) busy\b")


def clock_samples(path):
    """The highest clock of the watched CPUs in GHz, one reading per second, from the heartbeat lines; [] without any."""
    try:
        with open(path, errors="replace") as f:
            return [float(m.group(1)) for m in map(HB_CLOCK.search, f) if m]
    except (OSError, TypeError):
        return []


def busy_clock_khz(path, cpus):
    """The lowest clock at which a failure of these CPUs (one core's) can have come about, in kHz, or None when the log does
    not tell. It tells for the busy core of a join phase (src/cpu_phases.cpp): that core never idles, so it runs no slower
    than all cores together do, and the lowest of the readings (clock_samples: the fastest CPU of each second) is at or below
    that. Any other core, and a core in any other phase, also idles: on its way up from idle it passes every clock."""
    run = read_run_log(path) if path else None
    who = set(cpus or ())
    anchor = JOIN_ANCHOR.match((run or {}).get("phase") or "")
    if not who or not anchor or {int(c) for c in anchor.group(1).split(",")} != who:
        return None
    failed = set(run["silent"]) or ({run["cpu"]} if run["cpu"] is not None else set())
    if not failed <= who:           # another core failed first; none named: the caller's core comes from a machine check
        return None
    clocks = clock_samples(path)
    return round(min(clocks) * 1e6) if clocks else None


HB_TEMP = re.compile(r"\d\d:\d\d:\d\d\.\d+ \+(\d+):(\d\d):(\d\d) HB .*?\bTctl=([0-9.]+)")
EARLY_TEMP_MIN = 10               # readings: with fewer the run was too short to say how hot it ran


def early_temp(path, seconds):
    """The median Tctl of a run's heartbeats (one a second) in its first `seconds`; None with fewer than EARLY_TEMP_MIN."""
    temps = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = HB_TEMP.match(line)
                if not m:
                    continue
                if int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) > seconds:
                    break
                temps.append(float(m.group(4)))
    except (OSError, TypeError, ValueError):
        return None
    return statistics.median(temps) if len(temps) >= EARLY_TEMP_MIN else None


WORD = r"([0-9a-f]{16})"
MEMORY_WORD = re.compile(rf"\bwant={WORD} got={WORD}|\bgot={WORD} want={WORD}")
CHILD_MEMORY = re.compile(r"\bCHILD MEMORY ERROR #\d+ pid=(\d+)")
CHILD_MEMORY_LINE = "storm process pid={pid} "       # the line the process itself wrote before it ended (src/storm.cpp)


def memory_error(why, logpath=None):
    """The wrong memory word behind a failure: {"bits": how many bits differ, "bit": the bit when it is one (0..63), "lane":
    that bit modulo 32, the data line of a DDR5 subchannel}; None when it is no memory error or its word cannot be read. The
    engine's own test names the word in its error line (`memory: RAM ERROR ... want=.. got=..`); of a storm process it
    reports only `CHILD MEMORY ERROR ... pid=N`, and the process wrote the word to the log itself."""
    if not why or "MEMORY ERROR" not in why and "RAM ERROR" not in why:
        return None
    m = None
    child = CHILD_MEMORY.search(why)
    if child:
        start = CHILD_MEMORY_LINE.format(pid=child.group(1))
        try:
            with open(logpath, errors="replace") as f:
                for line in f:
                    if start in line and "MEMORY ERROR" in line:
                        m = MEMORY_WORD.search(line)
                        break
        except (OSError, TypeError):
            return None
    elif "memory: " in why or why.lstrip().startswith(("RAM ERROR", "MEMORY ERROR")):
        m = MEMORY_WORD.search(why)
    if not m:
        return None
    a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    x = int(a, 16) ^ int(b, 16)
    bits = bin(x).count("1")
    if bits == 0:
        return None
    bit = x.bit_length() - 1 if bits == 1 else None
    return {"bits": bits, "bit": bit, "lane": None if bit is None else bit % 32}


def _clock(s):
    s = int(s or 0)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def grouped(n):
    """77880 -> "77 880", as the engine's display writes its counts."""
    return f"{n:,}".replace(",", " ") if isinstance(n, int) else str(n)


def watch_rows(st):
    """A running engine run for `status --watch`, in the rows of the engine's own display."""
    el, du = st.get("elapsed_s") or 0, st.get("duration_s") or 0
    rows = [Row(f"{_clock(el)} / {_clock(du)}   {st.get('test', '?')} test", bar=el / du if du else None)]
    if st.get("phase"):
        named = "mix=" in st["phase"]             # most phases name their mix themselves
        rows.append(Row(f"phase  {st['phase']}" + (f"   mix {st['mix']}" if st.get("mix") and not named else ""), hang=7))
    sens, smax = st.get("sensors") or {}, st.get("sensors_max") or {}
    parts = []
    if "tctl" in sens:
        parts.append(f"Tctl {sens['tctl']:.0f} °C (max {smax.get('tctl', sens['tctl']):.0f})")
    if "power_w" in sens:
        parts.append(f"{sens['power_w']:.0f} W (max {smax.get('power_w', sens['power_w']):.0f})")
    if sens.get("dimm"):                      # a reading that failed is null in the file: `?`, as in the engine's own display
        parts.append("DIMM " + "/".join("?" if t is None else f"{t:.0f}" for t in sens["dimm"]) + " °C")
    if "igpu" in sens:
        parts.append(f"iGPU {sens['igpu']:.0f} °C")
    if "vsoc_mv" in sens:
        low = vsoc_min(st)
        parts.append(f"VSOC {sens['vsoc_mv'] / 1000:.3f} V" + ("" if low is None else f" (min {low / 1000:.3f})"))
    if "fmax_ghz" in sens:
        parts.append(f"fmax {sens['fmax_ghz']:.1f} GHz")
    if parts:
        rows.append(Row("  ".join(parts)))
    counts = []
    ram, cpu = st.get("ram"), st.get("cpu")
    if isinstance(ram, dict):
        counts.append(f"memory {ram.get('tested_gib', '?')} GiB  locked {'yes' if ram.get('locked') else 'no'}"
                      f"  {ram.get('gb_per_s', '?')} GB/s  cycle {ram.get('cycles', '?')}")
    if isinstance(cpu, dict):
        counts.append(f"units/s {grouped(cpu.get('units_per_s', '?'))}  processes {grouped(cpu.get('processes', '?'))}")
    rows.append(Row("  ".join([*counts, f"errors {grouped(errors_total(st))}"]), bad=errors_total(st) > 0))
    text, ecpu = failure_from_status(st)
    if text:
        rows.append(Row(f"first error: {text}" + (f" (cpu {ecpu})" if ecpu is not None else ""), bad=True))
    return rows


def vsoc_min(st):
    """The lowest SoC voltage of the run in mV (the engine reads it once a second), or None."""
    return ((st or {}).get("sensors_min") or {}).get("vsoc_mv")


def dimm_max(st):
    """The hottest DIMM of the run in °C, or None. A sensor that gave no reading in the whole run is null in the file."""
    temps = [t for t in ((st or {}).get("sensors_max") or {}).get("dimm") or [] if t is not None]
    return max(temps) if temps else None
