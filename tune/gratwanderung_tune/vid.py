# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`gratwanderung-tune vid`: the voltage the cores ask for (VID), their clocks, and the core rail, for a few seconds.
Read-only, and it stays so: it starts no load, sets no clock limit and writes no CO value.

  * VID and the clock asked for: MSR 0xC0010293, the P-state now. Bits 21:14 are the VID. The clock is in bits 11:0 in steps of
    5 MHz on Zen 5, and 200 MHz * bits 7:0 / bits 13:8 on Zen 4 (the kernel's tools/power/cpupower/utils/helpers/amd.c).
    Volts = 0.245 + 0.005 * VID, 0 = off (coreboot, src/soc/amd/common/block/cpu/svi3.c).
  * The clock a CPU ran at while it was not idle: APERF / MPERF * the TSC's rate. The share of that time: MPERF / TSC.
  * The core rail, one for all cores: the SMU power table (memory.read_power_table). Reading it makes the ryzen_smu driver
    ask the SMU for a fresh copy, so it takes the series lock like every SMU call.

Measured on a Ryzen 5 9600X with one core under load (docs/SEARCHES.md); not known for a Zen 4 or two CCDs:
  * Every core's register shows the same VID and clock: those of the busy core, or for a moment those of an idle one that woke
    at a higher clock. So the VID says something about a core only while that core is the only busy one.
  * It contains the Curve Optimizer, and the Curve Shaper too: 10 CO steps at 4.2 GHz lowered the VID, and the volts asked for and
    measured in the power table, by 24 to 25 mV."""

import os
import statistics
import struct
from dataclasses import dataclass, field

from . import memory
from .hardware import HWMON, hwmon_input
from .smu import signed
from .state import TuneError, read_text

MSR_TSC, MSR_MPERF, MSR_APERF = 0x10, 0xE7, 0xE8
MSR_PSTATE_NOW = 0xC0010293
SAMPLE_GAP_S = 0.1
DEFAULT_SECONDS = 5


class MsrFiles:
    """The registers of each logical CPU through the kernel's msr driver, opened for reading only."""

    def __init__(self, path="/dev/cpu/{}/msr"):
        self.path = path
        self.fds = {}

    def read(self, cpu, reg):
        path = self.path.format(cpu)
        try:
            if cpu not in self.fds:
                self.fds[cpu] = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            return struct.unpack("<Q", os.pread(self.fds[cpu], 8, reg))[0]
        except FileNotFoundError as e:
            raise TuneError(f"{path} is not there: load the kernel's msr driver (sudo modprobe msr)") from e
        except (OSError, struct.error) as e:
            raise TuneError(f"cannot read register 0x{reg:x} of cpu {cpu}: {e}") from e

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds = {}


def read_tctl(hwmon=HWMON):
    """The CPU's temperature (k10temp Tctl) in C, or None."""
    path = hwmon_input("k10temp", "temp1", "Tctl", hwmon)
    text = (read_text(path) if path else None) or ""
    return int(text) / 1000 if text.lstrip("-").isdigit() else None


def vid_volts(code):
    """The voltage of an SVI3 VID code, None for 0 (off)."""
    return 0.245 + 0.005 * code if code else None


def decode_pstate(raw, family):
    """(volts, MHz) a core asks for, from its P-state register. None for a part that is off or not valid."""
    if family >= 0x1A:
        fid = raw & 0xFFF
        mhz = fid * 5 if fid > 0x0F else None
    else:
        did = raw >> 8 & 0x3F
        mhz = 200 * (raw & 0xFF) / did if did else None
    return vid_volts(raw >> 14 & 0xFF), mhz


@dataclass
class Core:
    cpus: list
    volts: list = field(default_factory=list)   # one per sample
    asked: list = field(default_factory=list)   # MHz, one per sample
    busy: float = 0.0                           # share of the time its busier thread was not idle
    ran: float | None = None                    # MHz of that thread while it was not idle


@dataclass
class Readings:
    cores: list
    seconds: float = 0.0
    samples: int = 0
    rail: list = field(default_factory=list)    # memory.PowerTable, one per sample
    tctl: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _counters(msrs, cpu, clock):
    return clock(), msrs.read(cpu, MSR_TSC), msrs.read(cpu, MSR_MPERF), msrs.read(cpu, MSR_APERF)


def take(msrs, cores, family, seconds, pm, tctl, clock, sleep):
    """Samples for this many seconds. cores: the logical CPUs of each core; pm() -> (version, bytes) of the power table, or
    None; tctl() -> C or None."""
    r = Readings([Core(list(c)) for c in cores])
    first = {cpu: _counters(msrs, cpu, clock) for c in cores for cpu in c}
    start = clock()
    while True:
        for c in r.cores:
            volts, mhz = decode_pstate(msrs.read(c.cpus[0], MSR_PSTATE_NOW), family)
            if volts is not None:
                c.volts.append(volts)
            if mhz is not None:
                c.asked.append(mhz)
        if pm is not None:
            try:
                pt = memory.read_power_table(*pm())
            except (OSError, TuneError, struct.error) as e:
                pt = memory.PowerTable(0, problem=str(e))
            if pt.problem or pt.vdd_mv is None:
                r.notes.append("core rail not read: " + (pt.problem or "the power table has no plausible value there"))
                pm = None
            else:
                r.rail.append(pt)
        t = tctl()
        if t is not None:
            r.tctl.append(t)
        r.samples += 1
        if clock() - start >= seconds:
            break
        sleep(SAMPLE_GAP_S)
    r.seconds = clock() - start
    for c in r.cores:
        for cpu in c.cpus:
            t0, tsc0, m0, a0 = first[cpu]
            t1, tsc1, m1, a1 = _counters(msrs, cpu, clock)
            if tsc1 <= tsc0 or m1 <= m0 or t1 <= t0:
                continue
            busy = (m1 - m0) / (tsc1 - tsc0)
            if busy > c.busy:
                c.busy = busy
                c.ran = (a1 - a0) / (m1 - m0) * (tsc1 - tsc0) / (t1 - t0) / 1e6
    return r


def _spread(values, digits, unit):
    """The median, and the lowest and highest when they differ."""
    if not values:
        return "?"
    mid, lo, hi = (f"{v:.{digits}f}" for v in (statistics.median(values), min(values), max(values)))
    return f"{mid} {unit}" + (f" ({lo}-{hi})" if lo != hi else "")


def one_for_all(cores):
    """True when every core shows the same VID and clock asked for (their medians): the table then has them once."""
    return len(cores) > 1 and all(c.volts and c.asked for c in cores) and len(
        {(statistics.median(c.volts), statistics.median(c.asked)) for c in cores}) == 1


def report_lines(r, name, co):
    """co: the CO in effect per core, or None when it could not be read."""
    def asked(cores):
        return (_spread([v for c in cores for v in c.volts], 3, "V"),
                _spread([m / 1000 for c in cores for m in c.asked], 3, "GHz"))
    same = one_for_all(r.cores)
    out = [f"{name}: {r.samples} samples in {r.seconds:.1f} s, medians (lowest-highest)", "",
           f"{'core':>4}  {'cpus':<7}{'CO':>4}  {'busy':>5}  "
           + ("" if same else f"{'VID':<24}{'clock asked for':<27}") + "clock it ran at"]
    for k, c in enumerate(r.cores):
        volts, mhz = asked([c])
        ran = f"{c.ran / 1000:.3f} GHz" if c.ran is not None else "?"
        out.append(f"{k:>4}  {','.join(map(str, c.cpus)):<7}{signed(co[k]) if co else '?':>4}  {c.busy:>5.0%}  "
                   + ("" if same else f"{volts:<24}{mhz:<27}") + ran)
    out.append("")
    if same:
        volts, mhz = asked(r.cores)
        out.append(f"VID, the same on every core: {volts}, clock asked for {mhz}")
    if r.rail:
        def rail(name):
            return [v for v in (getattr(pt, name) for pt in r.rail) if v is not None]
        sure = "" if r.rail[0].confirmed else " (the table's layout is not confirmed for this version)"
        out.append(f"core rail: measured {_spread([v / 1000 for v in rail('vdd_mv')], 3, 'V')}, asked for "
                   f"{_spread([v / 1000 for v in rail('vdd_vid_mv')], 3, 'V')}, {_spread(rail('vdd_a'), 0, 'A')}, VRM "
                   f"{_spread(rail('vrm_c'), 0, '°C')}{sure}")
    if r.tctl:
        out.append(f"Tctl: {_spread(r.tctl, 1, '°C')}")
    out += [f"note: {n}" for n in r.notes]
    out.append("Nothing was changed. Compare readings with one busy core, at the same clock and temperature.")
    return out
