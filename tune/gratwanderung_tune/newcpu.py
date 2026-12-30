# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`gratwanderung-tune report --new-cpu`: reads from a CPU what it takes to support it. It writes no value anywhere.

On Ryzen 7000 and 9000 it runs the checks of `co probe`. On any other CPU it sends no SMU command of its own, since nobody has
verified one there: it reads the versions and the power table the ryzen_smu driver offers, while one core after another is
loaded, and the core fuse where its address is known.

The text has the messages of the screen and between them every reading as it came, so that the checks can be repeated and a new
power table worked out without the machine:

  load cpu N                              the tables after this line were read while this CPU was loaded
  table HEX                               the power table: 32-bit floats, little-endian
  smn ADDRESS = VALUE                     a register
  rsmu_cmd COMMAND ARG -> STATUS REPLY    an SMU command that reads, with its six reply words
"""

import math
import time

from . import smu
from .state import TuneError, read_text

# (CPUID family, model) -> the register with the disabled cores, from ZenStates-Core (Cpu.cs, GetTopologyFuses). Read for the
# report only: no core map is made from it.
CORE_FUSES = {(0x19, 0x74): 0x5D528,        # Phoenix and Hawk Point (Ryzen 8000G, 8000F): bits 14:7, seen there on an 8400F
              (0x19, 0x75): 0x5D528}
READS = {("rsmu_cmd", p.get_co) for p in smu.PLATFORMS}
SECONDS_PER_CORE = 10
KERNEL_LINES = 10


class Recorder:
    """The transport, with every reading noted. It lets no command through that is not known to read."""

    def __init__(self, transport, note):
        self.t, self.note = transport, note

    def __getattr__(self, name):            # present, version, codename, ...
        return getattr(self.t, name)

    def command(self, mailbox, msg, arg0):
        if (mailbox, msg) not in READS:
            raise smu.SmuError(f"{mailbox} 0x{msg:02x} is no known read command: not sent")
        status, args = self.t.command(mailbox, msg, arg0)
        self.note(f"{mailbox} 0x{msg:02x} 0x{arg0:08x} -> 0x{status:02x} " + " ".join(f"{a:08x}" for a in args))
        return status, args

    def smn_read(self, addr):
        value = self.t.smn_read(addr)
        self.note(f"smn 0x{addr:08x} = 0x{value:08x}")
        return value

    def pm_table(self):
        raw = self.t.pm_table()
        self.note(f"table {raw.hex()}")
        return raw


def check(system):
    """The CPU, or TuneError when the stress engine cannot load its cores."""
    text = system.cpuinfo()
    cpu = smu.parse_cpuinfo(text)
    if cpu.vendor != "AuthenticAMD" or "avx512f" not in text.split():
        raise TuneError(f"only AMD CPUs with AVX-512 (Zen 4 and newer) can be added, and this one is a {cpu.name}")
    return cpu


def single_core_values(samples):
    """For every core: how many values of the power table rise with it, and at most a third as much with any other core.
    samples: smu.sample_cores."""
    idle, *loaded = samples
    counts = [0] * len(loaded)
    for i, base in enumerate(idle):
        rise = [s[i] - base for s in loaded]
        top = max(range(len(rise)), key=rise.__getitem__)
        if all(map(math.isfinite, rise)) and rise[top] > 1e-3 and all(
                rise[top] > 3 * abs(r) for k, r in enumerate(rise) if k != top):
            counts[top] += 1
    return counts


def _fact(log, what, read):
    try:
        log(f"{what}: {read()}")
    except (OSError, TuneError) as e:
        log(f"{what}: {e}")


def _read_unsupported(s, cores, load, log, sleep):
    addr = CORE_FUSES.get((s.cpu.family, s.cpu.model))
    if addr:
        _fact(log, f"core fuse 0x{addr:x}", lambda: f"0x{s.smn_read(addr):08x}")
    counts = single_core_values(smu.sample_cores(s, cores, load, sleep))
    log(f"values of the power table that rise with one core alone, per core: {counts}")
    if not all(counts):
        log("a core without such a value: did another program load the CPU? Then close it and run this once more")


def read(system, transport, lock, load_cpu, out, sysfs=None, sleep=time.sleep):
    """The text for the report. out gets its messages as they come, without the readings. What cannot be read is said in the
    text: that too is a result."""
    lines = []

    def log(msg):
        lines.append(msg)
        out(msg)

    def load(cpu):
        lines.append(f"load cpu {cpu}")
        return load_cpu(cpu)

    cpu = check(system)
    t = Recorder(transport, lines.append)
    groups = smu.ccd_groups(sysfs)
    cores = [c for g in groups for c in g]
    log(f"CPU: {cpu.name}, {smu.cpuid_text(cpu.family, cpu.model)}")
    log(f"cores (logical CPUs) by L3 cache: {groups}")
    top = [read_text(f"{sysfs or smu.SYSFS_CPU}/cpu{c[0]}/cpufreq/cpuinfo_max_freq") or "?" for c in cores]
    log(f"highest clock per core in kHz: {' '.join(top)}")
    if not t.present():
        log("the ryzen_smu driver does not load on this CPU. What the kernel says:")
        for line in [x for x in system.kernel_log_this_boot().splitlines() if smu.DRIVER_MODULE in x][-KERNEL_LINES:]:
            log(f"  {line}")
        return "\n".join(lines) + "\n"
    if t.users():
        log(f"WARNING: {smu.users_text(t.users())} also use(s) the driver and can disturb the readings")
    _fact(log, "ryzen_smu", t.version)
    _fact(log, "its code name for this CPU", t.codename)
    _fact(log, "SMU firmware", lambda: "v" + t.firmware())          # some have four numbers: with the v it is no IP address
    s = smu.Smu(t, None, lock, log, cpu)
    s.read_only = "a report writes nothing"

    def table_version():
        version, raw = s.pm_raw()
        return f"0x{version:06x}, {len(raw)} bytes"
    _fact(log, "power table", table_version)
    log(f"one core after another is loaded now, {len(cores)} cores in about "
        f"{math.ceil(len(cores) * SECONDS_PER_CORE / 60)} minute(s). Leave the PC alone meanwhile")
    try:
        if any((cpu.family, cpu.model) == (p.family, p.model) for p in smu.PLATFORMS):
            known = smu.Smu.open(t, system.cpuinfo(), lock, log)
            known.read_only = s.read_only
            slots = smu.probe(known, log, load, sysfs=sysfs, sleep=sleep)[1]
            log(f"SMU slot per core: {slots}")
        else:
            _read_unsupported(s, cores, load, log, sleep)
    except (TuneError, OSError, smu.CalibrationError) as e:
        log(f"stopped: {e}")
    return "\n".join(lines) + "\n"
