# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Curve Optimizer through the SMU (ryzen_smu driver): platform table, core-slot map, CO get/set.

Safety rules (they hold for every change to this file):
  * The command numbers and fuse addresses below are the ones verified on a Ryzen 5 9600X by read-back. Do not change them
    without the same verification.
  * Every CO write is read back; a different value stops everything.
  * Before a search, the core map from the fuses is cross-checked against the SMU power table: a disagreement stops it before
    any write, and so does a check without an answer.
  * Before a search, a write test sets each core to -1 alone and checks that no other core moved.
  * The platform comes from CPUID family/model, and the driver must agree.
  * Every SMU call holds the series lock, so two processes never interleave their argument and command writes.
  * An answer counts by the SMU's own response register, not by what the driver says about it (Smu._command).
  * The Curve Shaper is written only by `curve live-test`, and by the Curve Shaper stage on a machine where that test has
    shown, at the start of the stage, that the table takes effect and reads back. Every write is read back too.
  * No other register and no voltage is ever written from here.
"""

import math
import os
import re
import struct
import subprocess
import time
from dataclasses import dataclass

from .state import TuneError

DRV = "/sys/kernel/ryzen_smu_drv"
DRIVER_MODULE = "ryzen_smu"
TESTED_DRIVER = "0.1.7"         # the version of github.com/amkillam/ryzen_smu this project ran with
HARDWARE_REPORT_URL = "https://github.com/zudaazu/gratwanderung/issues/new?template=hardware-report.yml"
NEW_CPU_COMMAND = "sudo gratwanderung-tune report --new-cpu"         # newcpu.py: what is needed to support a CPU
SYSFS_CPU = "/sys/devices/system/cpu"

# SMU commands and fuse registers, from ZenStates-Core (Zen4Settings.cs, Zen5Settings.cs; Cpu.cs: GetTopologyFuses).
#   set CO:  MP1 SetDldoPsmMargin 0x35, arg0 = core mask | (margin & 0xFFFF)
#   read CO: RSMU GetDldoPsmMargin 0xD5, arg0 = core mask, reply low 16 bits = margin (verified on a 9600X)
#   core fuse of CCD n: core_fuse + n * 2^25, bits 7:0 = disabled core slots (Cpu.cs at commit 7c244b98, ReadCoreFusesNoLock:
#       the same stride for Raphael and Granite Ridge). Only CCD 0's address has been read on hardware here (the 9600X)
#   CCD fuses, one pair for all CCDs: ccd_fuse, ccd_fuse + 4 (present bits 23:22, down bits 31:30 and 5:0 of the second)
MSG_MP1_SET_CO = 0x35
# The Curve Shaper, Granite Ridge only, from ZenStates-Core (Zen5Settings.cs, commit ae877b6). Verified with the Low tier on
# a Ryzen 5 9600X, SMU 98.84.0 (`curve live-test`). Which byte is which temperature is not verified, so the stage writes one
# value in all three.
#   write: RSMU 0xA6, arg0 = high << 24 | med << 16 | low << 8 | 1 << 7 | tier. The tiers 0..4 are the frequency points Min,
#          Low, Med, High and Max; low, med and high are the temperature columns, signed bytes
#   read:  RSMU 0x84, the replies 0..4 are the tiers, the columns in the same bytes, the tier's number in the low byte
MSG_RSMU_SET_SHAPER = 0xA6
MSG_RSMU_GET_SHAPER = 0x84
SHAPER_TIERS = 5
SHAPER_NAMES = ("Min", "Low", "Med", "High", "Max")
SHAPER_MIN, SHAPER_MAX = -50, 30
CCD_CORE_FUSE_STRIDE = 1 << 25
# The highest CO this tool writes. The SMU takes -50..+50 (a signed 16-bit margin, read back the same way). A positive value
# raises the core's voltage: the search writes one only to a core that failed at 0, the BIOS baseline.
CO_MAX = 10
SLOTS_PER_CCD = 8
CALIBRATION_WAIT_S = 30         # a calibration load runs a few seconds; one that has not ended by then hangs


@dataclass(frozen=True)
class Platform:
    name: str
    codename: int          # what the ryzen_smu driver calls it (logged and cross-checked, never trusted alone)
    family: int            # CPUID family
    model: int             # CPUID model: the one desktop die (the notebook and server parts share it)
    co_min: int
    get_co: int
    ccd_fuse: int
    core_fuse: int


# Exactly these two models: a range would take in dies that do not exist yet, with SMU layouts nobody has seen. The notebook
# (Dragon Range, Fire Range) and EPYC 4004/4005 parts share them (hardware.py).
RAPHAEL = Platform("Raphael (Zen 4, Ryzen 7000)", codename=20, family=0x19, model=0x61,
                   co_min=-50, get_co=0xD5, ccd_fuse=0x5D3BC, core_fuse=0x30081CD0)
GRANITE_RIDGE = Platform("Granite Ridge (Zen 5, Ryzen 9000)", codename=23, family=0x1A, model=0x44,
                         co_min=-50, get_co=0xD5, ccd_fuse=0x5D3BC, core_fuse=0x304A03DC)
PLATFORMS = (RAPHAEL, GRANITE_RIDGE)


class SmuError(TuneError):
    pass


class UnsupportedCpu(SmuError):
    pass


class ProbeError(SmuError):
    """The core-slot map cannot be trusted. Nothing was written."""


class _FuseError(Exception):
    pass


class CalibrationError(Exception):
    """The power table gave no answer (probe: _inconclusive)."""


class _MapsDisagree(CalibrationError):
    """Blocks of the power table show different maps, and no rule says which one is real (_agreed_map)."""


@dataclass(frozen=True)
class CpuId:
    vendor: str
    family: int
    model: int
    name: str


def parse_cpuinfo(text):
    fields = {}
    for line in text.splitlines():
        if not line.strip():
            break
        k, _, v = line.partition(":")
        fields[k.strip()] = v.strip()
    try:
        return CpuId(fields.get("vendor_id", "?"), int(fields["cpu family"]), int(fields["model"]),
                     fields.get("model name", "?"))
    except (KeyError, ValueError) as e:
        raise UnsupportedCpu("cannot read the CPU family and model from /proc/cpuinfo") from e


def cpuid_text(family, model):
    return f"family {family} ({family:X}h), model {model} ({model:X}h)"


def platform_for(cpu):
    if cpu.vendor == "AuthenticAMD":
        for p in PLATFORMS:
            if cpu.family == p.family and cpu.model == p.model:
                return p
    raise UnsupportedCpu(f"this CPU ({cpu.name}, {cpu.vendor} {cpuid_text(cpu.family, cpu.model)}) is not supported "
                         f"by the CO search. Supported: " + "; ".join(
                             f"{p.name}, {cpuid_text(p.family, p.model)}" for p in PLATFORMS)
                         + f". To help add a Zen 4 or Zen 5 CPU: `{NEW_CPU_COMMAND}`")


def core_mask(slot):
    return ((slot // SLOTS_PER_CCD) << 28) | ((slot % SLOTS_PER_CCD) << 20)


def shaper_arg(tier, values):
    if not 0 <= tier < SHAPER_TIERS:
        raise ValueError(f"Curve Shaper tier {tier} outside 0..{SHAPER_TIERS - 1}")
    if len(values) != 3 or not all(SHAPER_MIN <= v <= SHAPER_MAX for v in values):
        raise ValueError(f"Curve Shaper values {values}: three of {SHAPER_MIN}..+{SHAPER_MAX} are needed")
    low, med, high = (v & 0xFF for v in values)
    return high << 24 | med << 16 | low << 8 | 1 << 7 | tier


def shaper_table(words):
    """The reply of the read command as [[low, med, high] per tier]."""
    def signed(b):
        return b - 0x100 if b >= 0x80 else b
    return [[signed(w >> shift & 0xFF) for shift in (8, 16, 24)] for w in words[:SHAPER_TIERS]]


def shaper_reply(words):
    """The table in the reply of the read command, or None when it is none: each word carries the number of its tier. (One
    firmware answers with zeros only: that is not a table of zeros.)"""
    if len(words) < SHAPER_TIERS or any(words[i] & 0x7F != i for i in range(SHAPER_TIERS)):
        return None
    return shaper_table(words)


def shaper_rows(values):
    return [[v] * 3 for v in values]


def shaper_text(table):
    return ", ".join(f"{name} {signed(t[0]) if len(set(t)) == 1 else fmt(t)}"
                     for name, t in zip(SHAPER_NAMES, table, strict=True))


def signed(v):
    """A CO or Curve Shaper value as text: -25, 0, +2."""
    return f"{v:+d}" if v else "0"


def fmt(values):
    return "[" + " ".join(map(signed, values)) + "]"


# ------------------------------------------------------------------ transport


def _write(path, data):
    fd = os.open(path, os.O_WRONLY)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _read(path, n=65536):
    fd = os.open(path, os.O_RDONLY)
    try:
        out = b""
        while True:
            b = os.read(fd, n)
            if not b:
                break
            out += b
            if len(out) >= n:
                break
        return out
    finally:
        os.close(fd)


class SysfsTransport:
    """The ryzen_smu driver's files. Tests inject a fake with the same methods."""

    def __init__(self, drv=DRV):
        self.drv = drv

    def present(self):
        return os.path.isdir(self.drv)

    def codename(self):
        code = _read(self.drv + "/codename").strip()
        try:
            return int(code.decode())
        except ValueError as e:
            raise SmuError(f"ryzen_smu reports an unreadable codename {code!r}") from e

    def version(self):
        return _read(self.drv + "/drv_version").strip().decode(errors="replace")

    def firmware(self):
        return _read(self.drv + "/version").strip().decode(errors="replace").removeprefix("SMU v")

    def command(self, mailbox, msg, arg0):
        _write(self.drv + "/smu_args", struct.pack("<6I", arg0 & 0xFFFFFFFF, 0, 0, 0, 0, 0))
        _write(self.drv + "/" + mailbox, struct.pack("<I", msg))
        status = struct.unpack("<I", _read(self.drv + "/" + mailbox, 4)[:4])[0]
        args = struct.unpack("<6I", _read(self.drv + "/smu_args", 24)[:24])
        return status, args

    def smn_read(self, addr):
        _write(self.drv + "/smn", struct.pack("<I", addr))
        return struct.unpack("<I", _read(self.drv + "/smn", 4)[:4])[0]

    def pm_table(self):
        return _read(self.drv + "/pm_table", 1 << 16)

    def users(self):
        return other_users(self.drv)

    def pm_table_version(self):
        raw = _read(self.drv + "/pm_table_version", 64)
        if len(raw) == 4:
            return struct.unpack("<I", raw)[0]
        try:
            return int(raw.decode().strip(), 0)
        except ValueError as e:
            raise SmuError(f"ryzen_smu reports an unreadable power table version {raw!r}") from e


def other_users(drv=DRV, proc="/proc", own=None):
    """(pid, name) of every other process that holds a file of the driver open. The series lock covers only this tool, and
    the driver has one argument buffer for all: a monitor's SMU commands can mix with ours. Without root only the own user's
    processes are seen."""
    own = os.getpid() if own is None else own
    found = []
    try:
        pids = [int(n) for n in os.listdir(proc) if n.isdigit()]
    except OSError:
        return found
    for pid in sorted(pids):
        if pid == own:
            continue
        fd_dir = f"{proc}/{pid}/fd"
        try:
            targets = [os.readlink(os.path.join(fd_dir, fd)) for fd in os.listdir(fd_dir)]
        except OSError:
            continue
        if any(t == drv or t.startswith(drv + "/") for t in targets):
            try:
                with open(f"{proc}/{pid}/comm") as f:
                    name = f.read().strip()
            except OSError:
                name = "?"
            found.append((pid, name))
    return found


def users_text(users):
    return ", ".join(f"{name} (pid {pid})" for pid, name in users)


# ------------------------------------------------------------------ CO get / set

# Mailbox statuses of the ryzen_smu driver (smu.h, enum smu_return_val): 0x01 OK and 0xFC..0xFF from the SMU, 0xF6..0xFB from
# the driver itself. Busy and timed out: the SMU did not take the command now, it can a moment later (SMU_TRANSIENT). Every
# other status does not change on a second try: it stops at once.
SMU_STATUS = {0x01: "OK", 0xFF: "failed", 0xFE: "unknown command", 0xFD: "rejected (prerequisite not met)",
              0xFC: "busy", 0xFB: "timed out", 0xFA: "invalid argument", 0xF9: "unsupported",
              0xF8: "insufficient size", 0xF7: "mapping failed", 0xF6: "PCI access failed", 0x100: "no answer"}
SMU_OK = 0x01
SMU_NO_ANSWER = 0x100           # no status of the SMU: its response register holds none (_response)
SMU_TRANSIENT = (0xFC, 0xFB, SMU_NO_ANSWER)
# The response register of each mailbox: the ones the driver polls itself (smu.c, the same for Raphael and Granite Ridge;
# ZenStates-Core: Zen4Settings.cs)
SMU_RESPONSE = {"rsmu_cmd": 0x03B10570, "mp1_smu_cmd": 0x03B1057C}
SMU_RETRIES = 5                 # tries after the first one, for a busy or timed-out command
SMU_RETRY_GAP_S = 0.5
FUSE_TRIES = 3                  # changed_slots


def status_text(status):
    return f"SMU status 0x{status:02x} ({SMU_STATUS.get(status, 'unknown')})"


class Smu:
    def __init__(self, transport, platform, lock, log=None, cpu=None):
        self.t = transport
        self.platform = platform
        self.lock = lock
        self.log = log or (lambda msg: None)
        self.cpu = cpu
        self.read_only = None       # why no CO may be written on this machine (a notebook), set by the caller
        self.wrote = None           # called before every CO write, set by the caller (state.note_co_write)

    @classmethod
    def open(cls, transport, cpuinfo_text, lock, log=None):
        cpu = parse_cpuinfo(cpuinfo_text)
        plat = platform_for(cpu)
        if not transport.present():
            raise SmuError("the ryzen_smu driver is not loaded and could not be loaded (is it installed for this "
                           "kernel?). `gratwanderung-tune doctor` shows how to install it")
        code = transport.codename()
        if code != plat.codename:
            raise SmuError(f"CPUID says {plat.name} (family {cpu.family}, model {cpu.model}), but ryzen_smu reports "
                           f"codename {code} instead of {plat.codename}: the driver may talk to the wrong mailboxes. "
                           f"Nothing was written.")
        return cls(transport, plat, lock, log, cpu)

    @property
    def co_min(self):
        return self.platform.co_min

    def _command(self, mailbox, msg, arg0):
        """(status, reply arguments) of one command. After an OK the SMU's own response register decides: ryzen_smu 0.1.7
        reports a command the SMU rejected as OK, with the arguments as they were sent (smu.c, smu_send_command), so a
        rejected CO read would read as 0. A driver without that bug reports the same status as the register."""
        with self.lock:
            status, args = self.t.command(mailbox, msg, arg0)
            if status == SMU_OK:
                status = self._response(mailbox)
        return status, args

    def _response(self, mailbox):
        """The status in the mailbox's response register. The register is 0 while a command runs (another program's), and the
        driver repeats the value of the read before when a read fails: what is no status is read once more, then it is no
        answer, and the callers try the command again."""
        for _ in range(2):
            status = self.t.smn_read(SMU_RESPONSE[mailbox])
            if status in SMU_STATUS and status != SMU_NO_ANSWER:
                return status
        return SMU_NO_ANSWER

    sleep = staticmethod(time.sleep)    # tests replace it

    def _retry_note(self, what, status, n, action):
        self.log(f"{what}: {status_text(status)}; {action} in {SMU_RETRY_GAP_S:g} s (retry {n} of {SMU_RETRIES})")
        self.sleep(SMU_RETRY_GAP_S)

    def _read(self, what, command):
        """The reply arguments of a command that only reads. A busy or timed-out one is tried again: a read changes nothing."""
        n = 0
        while True:
            status, args = command()
            if status == SMU_OK:
                return args
            if status not in SMU_TRANSIENT or n == SMU_RETRIES:
                raise SmuError(f"{what}: {status_text(status)}" + (f" after {n} retries" if n else ""))
            n += 1
            self._retry_note(what, status, n, "reading again")

    def co_get(self, slot):
        raw = self._read(f"GetDldoPsmMargin slot {slot}",
                         lambda: self._command("rsmu_cmd", self.platform.get_co, core_mask(slot)))[0] & 0xFFFF
        return raw - 0x10000 if raw >= 0x8000 else raw

    def co_get_all(self, slots):
        with self.lock:
            return [self.co_get(s) for s in slots]

    def co_set(self, slot, value):
        """Writes one CO value and reads it back. A busy or timed-out write is sent again only while the slot still shows the
        value from before it. Any other value stops everything (the SMU did something else than asked)."""
        if self.read_only:
            raise SmuError(f"no CO write on this machine: {self.read_only}")
        if not (self.co_min <= value <= CO_MAX):
            raise ValueError(f"CO value {value} outside {self.co_min}..+{CO_MAX}")
        what = f"SetDldoPsmMargin slot {slot} = {value}"
        if self.wrote:
            self.wrote()
        with self.lock:
            old = self.co_get(slot)
            for n in range(SMU_RETRIES + 1):
                status, _ = self._command("mp1_smu_cmd", MSG_MP1_SET_CO, core_mask(slot) | (value & 0xFFFF))
                if status == SMU_OK:
                    break
                if status not in SMU_TRANSIENT:
                    raise SmuError(f"{what}: {status_text(status)}")
                now = self.co_get(slot)
                if now == value:
                    self.log(f"{what}: {status_text(status)}, but the slot reads the new value")
                    break
                if now != old:
                    raise SmuError(f"{what}: {status_text(status)}, and the slot reads {now}, neither the value "
                                   f"before ({old}) nor the new one: stopping")
                if n == SMU_RETRIES:
                    raise SmuError(f"{what}: {status_text(status)} after {n} retries; the slot still reads {old}")
                self._retry_note(what, status, n + 1, f"the slot still reads {old}, sending again")
            got = self.co_get(slot)
        if got != value:
            raise SmuError(f"slot {slot}: wrote {value}, read back {got}")

    def apply_values(self, slots, values, quiet=False):
        with self.lock:
            for slot, v in zip(slots, values, strict=False):
                self.co_set(slot, v)
            got = [self.co_get(s) for s in slots]
        if got != list(values):
            raise SmuError(f"read back {got}, wanted {list(values)}")
        if not quiet:
            self.log(f"CO applied {fmt(values)}")

    def shaper_get(self):
        """(status, the six reply words) as they came: `curve live-test` finds out whether they are the table."""
        return self._command("rsmu_cmd", MSG_RSMU_GET_SHAPER, 0)

    def shaper_read(self):
        """The Curve Shaper in effect as [[low, med, high] per tier]; SmuError without one."""
        words = self._read("reading the Curve Shaper", self.shaper_get)
        table = shaper_reply(words)
        if table is None:
            raise SmuError("the SMU's answer is no Curve Shaper table: " + " ".join(f"{w:08x}" for w in words))
        return table

    def shaper_apply(self, table):
        """Writes the tiers that differ from this table, and reads the whole table back after each: any other one stops
        everything. A busy or timed-out write is sent again only while the table is still the one before it."""
        with self.lock:
            now = self.shaper_read()
            for tier, values in enumerate(table):
                if now[tier] == list(values):
                    continue
                want = [list(values) if i == tier else t for i, t in enumerate(now)]
                what = f"writing the Curve Shaper, {SHAPER_NAMES[tier]} = {fmt(values)}"
                for n in range(SMU_RETRIES + 1):
                    status = self.shaper_set(tier, values)
                    if status != SMU_OK and status not in SMU_TRANSIENT:
                        raise SmuError(f"{what}: {status_text(status)}")
                    got = self.shaper_read()
                    if got == want:
                        break
                    if status == SMU_OK or got != now:
                        raise SmuError(f"{what}: read back {shaper_text(got)}, wanted {shaper_text(want)}")
                    if n == SMU_RETRIES:
                        raise SmuError(f"{what}: {status_text(status)} after {n} retries; the table is still the old one")
                    self._retry_note(what, status, n + 1, "the table is still the old one, sending again")
                now = want

    def apply_with_shaper(self, slots, values, table):
        """The CO of every core and the Curve Shaper together. What goes up in the table is written first and what goes down
        last: on the way no clock gets less voltage than before and after."""
        with self.lock:
            now = self.shaper_read()
            self.shaper_apply([[max(a, b) for a, b in zip(x, y, strict=True)] for x, y in zip(now, table, strict=True)])
            self.apply_values(slots, values, quiet=True)
            self.shaper_apply(table)

    def reset_with_shaper(self, slots):
        """CO and Curve Shaper back to 0. The CO also when the table cannot be written."""
        zero = [0] * len(slots)
        with self.lock:
            try:
                self.apply_with_shaper(slots, zero, shaper_rows([0] * SHAPER_TIERS))
            except (SmuError, OSError):
                self.apply_values(slots, zero, quiet=True)
                raise

    def shaper_set(self, tier, values):
        """Writes (low, med, high) of one tier; the command's status. The callers read back (shaper_apply,
        `curve live-test`)."""
        if self.read_only:
            raise SmuError(f"no Curve Shaper write on this machine: {self.read_only}")
        if self.platform is not GRANITE_RIDGE:
            raise SmuError(f"the Curve Shaper exists on Ryzen 9000 only; this CPU is {self.platform.name}")
        if self.wrote:
            self.wrote()
        return self._command("rsmu_cmd", MSG_RSMU_SET_SHAPER, shaper_arg(tier, values))[0]

    def smn_read(self, addr):
        with self.lock:
            return self.t.smn_read(addr)

    def pm_raw(self):
        with self.lock:
            return self.t.pm_table_version(), self.t.pm_table()

    def read_pm(self):
        with self.lock:
            raw = self.t.pm_table()
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw[: n * 4]))


# ------------------------------------------------------------------ topology


def linux_cores(sysfs=None):
    """Physical cores in Linux core_id order: list of [logical cpus]."""
    cores = {}
    sysfs = sysfs or SYSFS_CPU
    for name in os.listdir(sysfs):
        if not re.fullmatch(r"cpu\d+", name):
            continue
        base = f"{sysfs}/{name}/topology/"
        try:
            with open(base + "core_id") as f:
                cid = int(f.read())
            with open(base + "physical_package_id") as f:
                pkg = int(f.read())
        except (OSError, ValueError):
            continue
        cores.setdefault((pkg, cid), []).append(int(name[3:]))
    return [sorted(cores[k]) for k in sorted(cores)]


def ccd_groups(sysfs=None):
    """Linux cores grouped by L3 cache: one group per CCD on these CPUs, in CCD order."""
    sysfs = sysfs or SYSFS_CPU
    groups = {}
    for cpus in linux_cores(sysfs):
        try:
            with open(f"{sysfs}/cpu{cpus[0]}/cache/index3/id") as f:
                l3 = int(f.read())
        except (OSError, ValueError):
            l3 = 0
        groups.setdefault(l3, []).append(cpus)
    return [groups[k] for k in sorted(groups)]


def cores_in_order(sysfs=None):
    """The logical CPUs of every core, CCD by CCD: core k of the tool is the k-th one."""
    return [cpus for group in ccd_groups(sysfs) for cpus in group]


def read_fuse(smu, addr, other):
    """A fuse register, read twice with a read of another register in between: the driver returns the previous value when a
    read fails, so a failed read shows up as two different values."""
    with smu.lock:
        first = smu.smn_read(addr)
        smu.smn_read(other)
        second = smu.smn_read(addr)
    if first != second:
        raise _FuseError(f"fuse 0x{addr:08x} read 0x{first:08x}, then 0x{second:08x}: the driver's reads are not "
                         f"reliable (does another program use ryzen_smu?)")
    return first


def fuse_slots(smu, groups, log):
    """SMU slot of every Linux core from the CCD and core fuses (ZenStates-Core's method): the n-th core Linux sees on a CCD
    is that CCD's n-th enabled core slot."""
    p = smu.platform
    f1, f2 = read_fuse(smu, p.ccd_fuse, p.ccd_fuse + 4), read_fuse(smu, p.ccd_fuse + 4, p.ccd_fuse)
    down = ((f1 >> 30) & 3) | ((f2 & 0x3F) << 2)
    enabled = ((f1 >> 22) & 3) & ~down
    ccds = [i for i in range(8) if enabled >> i & 1]
    log(f"CCD fuses 0x{f1:08x} 0x{f2:08x}: enabled CCD(s) {ccds}")
    if len(ccds) != len(groups):
        raise _FuseError(f"the CCD fuses show {len(ccds)} CCD(s) but Linux shows {len(groups)} L3 group(s)")
    slots, disabled = [], []
    for phys, grp in zip(ccds, groups, strict=True):
        addr = p.core_fuse + CCD_CORE_FUSE_STRIDE * phys
        v = read_fuse(smu, addr, p.ccd_fuse)
        if v == 0xFFFFFFFF:
            raise _FuseError(f"core fuse 0x{addr:08x} of CCD {phys} is unreadable")
        dis = [j for j in range(SLOTS_PER_CCD) if v >> j & 1]
        en = [j for j in range(SLOTS_PER_CCD) if not v >> j & 1]
        log(f"core fuse 0x{addr:08x} (CCD {phys}): disabled slots {dis}")
        if len(en) != len(grp):
            raise _FuseError(f"CCD {phys}: the fuse shows {len(en)} enabled core(s), Linux shows {len(grp)}")
        slots += [phys * SLOTS_PER_CCD + j for j in en]
        disabled.append(dis)
    return slots, disabled


def changed_slots(smu, groups, slots):
    """Why the core fuses do not give this core->slot map any more (another CPU of the same model), or None. SmuError when
    they cannot be read, but not at the first failure: another program on the driver disturbs a read, and an unwatched search
    would end."""
    for left in reversed(range(FUSE_TRIES)):
        try:
            now, _ = fuse_slots(smu, groups, lambda msg: None)
            break
        except (_FuseError, OSError) as e:
            if not left:
                raise SmuError(f"the core fuses, which say which SMU slot each core is, cannot be read: {e}") from e
            smu.sleep(SMU_RETRY_GAP_S)
    if now != list(slots):
        return f"its cores are in the SMU slots {now}, the series started with {list(slots)}"
    return None


def sample_pm(smu, sleep, count=6, gap=0.25):
    acc = None
    for _ in range(count):
        try:
            t = smu.read_pm()
        except OSError as e:            # ryzen_smu makes the file only for the table versions it knows
            raise CalibrationError(f"the ryzen_smu driver gives no power table for this CPU ({e}); the kernel log names the "
                                   f"table version it does not know") from e
        acc = t if acc is None else [a + b for a, b in zip(acc, t, strict=False)]
        sleep(gap)
    return [a / count for a in acc]


def sample_cores(smu, cores, load_cpu, sleep):
    """The power table with no core loaded, then with each core loaded alone: [idle, core 0, core 1, ...]."""
    sleep(3)
    samples = [sample_pm(smu, sleep)]
    for cpus in cores:
        p = load_cpu(cpus[0])
        sleep(3)
        samples.append(sample_pm(smu, sleep))
        try:
            rc = p.wait(timeout=CALIBRATION_WAIT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            raise CalibrationError(f"the calibration load on cpu {cpus[0]} did not end within "
                                   f"{CALIBRATION_WAIT_S} s") from None
        if rc != 0:
            raise CalibrationError(f"gratwanderung failed during calibration on cpu {cpus[0]} (exit {rc})")
        sleep(2.5)
    return samples


def calibrate_slots(smu, groups, fuse_disabled, load_cpu, log, sleep=time.sleep):
    """Loads one core at a time and finds which per-core PM-table value reacts (_block_map, _agreed_map); it needs no
    knowledge of the table's layout. groups: the Linux cores of each CCD; fuse_disabled: the disabled slots (0..7) of each
    CCD by its fuse. Returns each core's position in a block of 8 values per CCD, the n-th CCD's cores at 8n to 8n+7. With
    several CCDs it looks for one block across all of them first. Only when the table has none it looks for one block of 8
    per CCD: that pass sees each CCD's slots but not which CCD is which, so their blocks must follow in the order of the CCDs,
    and it never decides between two maps that the wide blocks show."""
    cores = [c for g in groups for c in g]
    log("calibration: finding which SMU slot each Linux core is (one core loaded at a time)")
    raw_samples = sample_cores(smu, cores, load_cpu, sleep)
    deltas = [[a - b for a, b in zip(s, raw_samples[0], strict=False)] for s in raw_samples[1:]]

    ccd = [g for g, grp in enumerate(groups) for _ in grp]
    width = SLOTS_PER_CCD * len(groups)
    zeros = [g * SLOTS_PER_CCD + j for g, dis in enumerate(fuse_disabled) for j in dis]
    try:
        return _agreed_map(deltas, raw_samples, list(range(len(cores))), [], width, zeros, log)[0]
    except _MapsDisagree:
        raise
    except CalibrationError as e:
        if len(groups) == 1:
            raise
        wide = e
    log(f"calibration: no block of {width} values for all CCDs ({wide}); trying one block of 8 per CCD")
    mapping, begins = [], []
    for g in range(len(groups)):
        mine = [k for k in range(len(cores)) if ccd[k] == g]
        others = [k for k in range(len(cores)) if ccd[k] != g]
        try:
            m, blocks = _agreed_map(deltas, raw_samples, mine, others, SLOTS_PER_CCD, fuse_disabled[g], log)
        except CalibrationError as e:
            raise CalibrationError(f"{wide}; and for CCD {g} alone: {e}") from None
        mapping += [g * SLOTS_PER_CCD + j for j in m]
        begins.append(blocks[0])
    if begins != sorted(begins):
        raise CalibrationError(f"{wide}; and the blocks of 8 per CCD do not follow in the order of the CCDs (their first ones "
                               f"begin at {begins})")
    return mapping


def _seen_later(real, at, other, window, width):
    """True when `other`, the map of the window at `window`, is the map `real` of the block at `at` seen through a window that
    begins later, across this block and the next: every core as many positions earlier as the window begins later."""
    d = (window - at) % width
    return d != 0 and all((r - o) % width == d for r, o in zip(real, other, strict=True))


def _agreed_map(deltas, raw_samples, members, others, width, zeros, log):
    """(the position of each member core in a block of `width` PM-table values, where the blocks begin that show it). At least
    two blocks must show it, and more than show any other map. others: cores that must leave the block alone; zeros: the
    positions the fuses call disabled."""
    found = {}
    for i in range(len(raw_samples[0]) - width + 1):
        mapping = _block_map(deltas, raw_samples, members, others, i, width)
        if mapping is not None:
            found.setdefault(tuple(mapping), []).append(i)
    if not found:
        raise CalibrationError(f"no block of {width} values in the PM table reacted cleanly to single-core load")
    # A window across two neighbouring per-core blocks shows up as a shifted map. A real block has its unused (zero) slots
    # exactly where the fuses say the disabled cores are.
    rejected = {m: b for m, b in found.items() if sorted(set(range(width)) - set(m)) != sorted(zeros)}
    if rejected:
        log(f"calibration: ignoring {sum(len(b) for b in rejected.values())} shifted PM-table window(s) whose zero "
            f"slots do not match the fuse registers: {rejected}")
    found = {m: b for m, b in found.items() if m not in rejected}
    if not found:
        raise CalibrationError(f"no PM-table block matches the fuse registers (disabled {sorted(zeros)})")
    # Without disabled slots (a CCD of 8 cores), or with the same ones on both CCDs, such a window passes that check too: it
    # shows every core some positions earlier, with two CCDs also the CCDs swapped. Per-core blocks lie back to back in a real
    # table (a 9600X: 301, 309 ... 341), so a row of three backs such a map twice. It is known by its place, right after a
    # block of the real map (_seen_later), and a row of blocks has one such window less than it has blocks. So the map that
    # the most blocks show is the real one, when every other map with two blocks or more is that map seen later. The caller
    # still checks it against the fuses: were this rule wrong, that would stop, unless the fuses were wrong the same way.
    mapping = max(found, key=lambda m: len(found[m]))
    blocks = found[mapping]
    rivals = {m: b for m, b in found.items() if m != mapping and len(b) > 1}
    across = {m: b for m, b in rivals.items() if len(b) < len(blocks)
              and all(any(_seen_later(mapping, at, m, w, width) for at in blocks) for w in b)}
    if len(rivals) > len(across) or (len(blocks) < 2 and len(found) > 1):
        raise _MapsDisagree(f"PM-table blocks disagree on the slot map: {found}")
    single = [b[0] for m, b in found.items() if m != mapping and len(b) == 1]
    if single:
        log(f"calibration: {len(single)} map(s) backed by one block only ignored (windows across two neighbouring "
            f"blocks, at {single[:6]})")
    if across:
        log(f"calibration: {len(across)} map(s) ignored that are the map below seen through windows across neighbouring "
            f"blocks, at {sorted(w for b in across.values() for w in b)[:6]}: fewer blocks show them")
    if len(blocks) < 2:
        raise CalibrationError(f"only one PM-table block supports the slot map {list(mapping)}")
    log(f"calibration: slot map {list(mapping)} (agreed by {len(blocks)} PM-table blocks at {blocks[:6]})")
    return list(mapping), blocks


def _block_map(deltas, raw_samples, members, others, i, width):
    """The map of the window at i, or None. Each member core must move exactly one value, by more than 3 times any other; no
    other core may move a value by a third of the weakest of those reactions; the values no member moves (fused slots) must
    read exactly 0 in every sample."""
    mapping = []
    weakest = math.inf
    for k in members:
        blk = deltas[k][i:i + width]
        if not all(math.isfinite(x) for x in blk):
            return None
        top = max(range(width), key=lambda j, blk=blk: blk[j])
        rest = max(abs(blk[j]) for j in range(width) if j != top)
        if not (blk[top] > 1e-3 and blk[top] > 3 * rest):
            return None
        mapping.append(top)
        weakest = min(weakest, blk[top])
    if len(set(mapping)) != len(members):
        return None
    for k in others:                    # a block of one CCD: the other CCDs' cores leave it alone
        blk = deltas[k][i:i + width]
        if not all(math.isfinite(x) for x in blk) or 3 * max(abs(x) for x in blk) >= weakest:
            return None
    unused = [j for j in range(width) if j not in mapping]
    if not all(s[i + j] == 0.0 for s in raw_samples for j in unused):
        return None
    return mapping


def probe(smu, log, load_cpu, *, write_test=False, writes=False, calibrate=True, sysfs=None, sleep=time.sleep):
    """Checks everything and returns (Linux cores, SMU slot per core). Nothing is written unless write_test is set, and then
    only -1 and back to 0, one core at a time. writes: the caller writes CO values with the map (write_test implies it): a
    cross-check without an answer then stops it (_inconclusive)."""
    writes = writes or write_test
    p = smu.platform
    cpu = smu.cpu
    version = smu.t.version()
    log(f"cpu: {cpu.name if cpu else '?'} (CPUID family {p.family}, model {cpu.model if cpu else '?'}) = {p.name}; "
        f"ryzen_smu {version}" + ("" if version == TESTED_DRIVER else f" (this project ran with {TESTED_DRIVER})")
        + f", codename {smu.t.codename()}; CO range {p.co_min}..+{CO_MAX}")

    groups = ccd_groups(sysfs)
    cores = [c for g in groups for c in g]
    log(f"linux cores (logical cpus), by CCD: {groups}")
    try:
        slots, disabled = fuse_slots(smu, groups, log)
    except (_FuseError, OSError) as e:
        raise ProbeError(f"cannot work out which SMU slot each core is: {e}. Nothing was written.") from e
    log(f"slot map from the fuses: {slots}")

    if not calibrate:
        log("PM-table cross-check skipped (read-only command)")
    else:
        try:
            cal = calibrate_slots(smu, groups, disabled, load_cpu, log, sleep)
        except CalibrationError as e:
            _inconclusive(e, writes, log)
        else:
            ccd = [g for g, grp in enumerate(groups) for _ in grp]
            want = [g * SLOTS_PER_CCD + s % SLOTS_PER_CCD for g, s in zip(ccd, slots, strict=True)]
            if cal != want:
                raise ProbeError(f"PM-table calibration ({cal}) and fuses ({want}) disagree: stopping, nothing was written")
            log("PM-table calibration agrees with the fuses")

    current = smu.co_get_all(slots)
    log(f"current CO per Linux core 0..{len(cores) - 1}: {fmt(current)}")

    if write_test:
        if any(current):
            raise ProbeError("the current CO values are not all 0. Set CO to 0 for all cores in the BIOS first: "
                             "after a crash the machine must come back to known-stable values.")
        log("write test: each slot to -1, read back, back to 0")
        for k, s in enumerate(slots):
            with smu.lock:
                try:
                    smu.co_set(s, -1)
                    others = smu.co_get_all(slots)
                finally:
                    smu.co_set(s, 0)        # also after an interrupt (SIGHUP, Ctrl-C): no core stays at -1
                want = [(-1 if j == k else 0) for j in range(len(slots))]
            if others != want:
                smu.apply_values(slots, [0] * len(slots), quiet=True)
                raise ProbeError(f"write test: writing core {k} (slot {s}) changed {others}: stopping")
        log("write test passed: every core can be set and read back on its own")
    return cores, slots


def _inconclusive(e, writes, log):
    """The cross-check found no answer, so the fuse map is unchecked: it is then never used for a write."""
    if writes:
        raise ProbeError(f"the cross-check of the core map is inconclusive on this CPU ({e}), and an unchecked map is never "
                         f"used: nothing was written. Another program that loads the CPU disturbs the check: close it and try "
                         f"again. If that does not help, please run `{NEW_CPU_COMMAND}` and send the file it writes as a "
                         f"hardware report ({HARDWARE_REPORT_URL}), so that the cross-check can learn this CPU's power table")
    log(f"PM-table cross-check inconclusive on this CPU ({e}): a search or `co set` would stop here. Another program that loads "
        f"the CPU disturbs the check. If it stays like this, please run `{NEW_CPU_COMMAND}` and send the file it writes: "
        f"{HARDWARE_REPORT_URL}")
