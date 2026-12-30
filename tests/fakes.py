# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Fakes for the tuner tests: a machine with an SMU, an engine and per-core CO limits. No root, no hardware.

Importing this module puts tune/ on sys.path, and every temporary file of the test run into one folder that goes when the
run ends.
"""

import argparse
import atexit
import contextlib
import copy
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tune"))

from gratwanderung_tune import engine as eng
from gratwanderung_tune import cli, co, freqwin, kernellog, loads, plan, vid
from gratwanderung_tune.context import Context, StopFlag  # noqa: E402
from gratwanderung_tune.smu import GRANITE_RIDGE, SMU_RESPONSE  # noqa: E402
from gratwanderung_tune.state import Paths, TuneError  # noqa: E402


def own_tempdir():
    """One folder for all the temporary files of this process, removed at its end. The tests make hundreds of folders with
    mkdtemp, which nobody removes: about 165 MB for a whole run, in RAM where /tmp is a tmpfs."""
    root, pid = tempfile.mkdtemp(prefix="gw-tests-"), os.getpid()

    def remove():
        if os.getpid() == pid:              # not in a forked child
            shutil.rmtree(root, ignore_errors=True)
    atexit.register(remove)
    tempfile.tempdir = root


own_tempdir()
SWEEP_TAGS = {part[0] for part in loads.SWEEP}
SHORT_MINUTES, LONG_MINUTES = 3, 15         # of the searches in the tests, which run one load


def co_plan(loads=("storm",), **changes):
    """The built-in search plan with these loads and lengths, and with `changes`: {test: its other values}."""
    p = copy.deepcopy(plan.with_loads(plan.built_in("zen5"), list(loads)))
    for name, values in {"short": {"minutes": SHORT_MINUTES}, "long": {"minutes": LONG_MINUTES}, **changes}.items():
        (p["freeze"] if name == "freeze" else plan.test(p, name)).update(values)
    return {**p, "name": "test"}


def plan_file(p):
    """A file with this plan, for --plan."""
    with tempfile.NamedTemporaryFile("w", suffix=".plan", delete=False) as f:
        f.write("\n".join(plan.lines(p)))
    return f.name


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def crashed_in(st, kind, **more):
    """The record of a CO search's test that an earlier boot ended, with its values in effect."""
    return {"kind": kind, "values": co.passed_values(st), "written": True, "boot": "an-earlier-boot", "t": 0, **more}


def co_params(p=None, **params):
    """The parameters of a CO search as co.new_params() writes them."""
    return {"floor": -50, "co_min": -50, "plan": p or co_plan(), "margin": 0, "chain": False, "stage2": None, **params}


def co_state(loads=("storm",)):
    """A new CO search of the 9600X with these loads."""
    return co.new_state(co_params(co_plan(loads)), CORES_9600X, SLOTS_9600X, GRANITE_RIDGE.name, "now")


def cpuinfo(name, family=26, model=68):
    """/proc/cpuinfo as the tuner reads it (the first CPU's block). Default: Granite Ridge."""
    return (f"processor\t: 0\nvendor_id\t: AuthenticAMD\ncpu family\t: {family}\nmodel\t\t: {model}\n"
            f"model name\t: {name}\nflags\t\t: fpu avx512f avx512dq avx512bw avx512vl\n\n")


def smt_cores(n):
    """n cores with SMT, numbered as Linux does: siblings k and k+n."""
    return [[k, k + n] for k in range(n)]


# The Ryzen 5 9600X: 6 cores, SMU slots 0 1 4 5 6 7 (slots 2 and 3 fused off), SMT siblings n and n+6.
CORES_9600X = smt_cores(6)
SLOTS_9600X = [0, 1, 4, 5, 6, 7]
CPUINFO_9600X = cpuinfo("AMD Ryzen 5 9600X 6-Core Processor")


class MachineReset(BaseException):
    """The machine crashed and rebooted: nothing after this point runs (not even `except Exception`)."""


# ------------------------------------------------------------------ kernel lines

# The per-core MCA banks of a Zen 5 core as the decoder names them, with their bank number on the 9600X and the
# IPID's McaType (HWID 0xB0); and some shared ones (L3: HWID 0xB0 McaType 7; UMC: HWID 0x96).
CORE_BANKS = {"Load Store Unit": (0, 0x10), "Instruction Fetch Unit": (1, 0x1), "L2 Cache": (2, 0x2),
              "Decode Unit": (3, 0x3), "Execution Unit": (5, 0x5), "Floating Point Unit": (6, 0x6)}
SHARED_BANKS = {"L3 Cache": (7, 0xB0, 0x7), "Unified Memory Controller": (17, 0x96, 0x0),
                "Power, Interrupts, etc.": (21, 0x2E, 0x1), "Coherent Station": (19, 0x2E, 0x2)}


def mce_lines(cpu, unit="L2 Cache", corrected=True, prefix=""):
    """The kernel lines of one machine check as the AMD decoder writes them (drivers/edac/mce_amd.c), with the
    "Machine check events logged" line of mce_log() before them. prefix: e.g. "Dec 11 kernel: " for a journal."""
    if unit in CORE_BANKS:
        bank, mcatype = CORE_BANKS[unit]
        hwid = 0xB0
    else:
        bank, hwid, mcatype = SHARED_BANKS[unit]
    status = 0x9C2040000000011B if corrected else 0xBEA0000000000108
    flags = "-|CE|MiscV|AddrV|-|-|SyndV|CECC|-|-|-" if corrected else "Over|UE|MiscV|AddrV|PCC|-|SyndV|UECC|-|-|-"
    ipid = (mcatype << 48) | (hwid << 32) | 0x7F00
    lines = ["mce: [Hardware Error]: Machine check events logged",
             "[Hardware Error]: " + ("Corrected error, no action required." if corrected else "System Fatal error."),
             f"[Hardware Error]: CPU:{cpu} (1a:44:0) MC{bank}_STATUS[{flags}]: 0x{status:016x}",
             "[Hardware Error]: Error Addr: 0x000000012a3b4c40",
             f"[Hardware Error]: IPID: 0x{ipid:016x}, Syndrome: 0x000000005c000002",
             f"[Hardware Error]: {unit} Ext. Error Code: 3",
             "[Hardware Error]: cache level: L2, tx: DATA, mem-tx: RD"]
    return [prefix + line for line in lines]


def generic_mce_lines(cpu, bank=2, hwid=0xB0, mcatype=0x2, corrected=True):
    """The same without the decoder: the core's own print (arch/x86/kernel/cpu/mce/core.c, __print_mce)."""
    status = 0x9C2040000000011B if corrected else 0xBEA0000000000108
    ipid = (mcatype << 48) | (hwid << 32) | 0x7F00
    return ["mce: [Hardware Error]: Machine check events logged",
            f"mce: [Hardware Error]: CPU {cpu}: Machine Check: 0 Bank {bank}: {status:016x}",
            f"mce: [Hardware Error]: TSC 0 ADDR 12a3b4c40 MISC d012000000000000 SYND 5c000002 IPID {ipid:x} ",
            "mce: [Hardware Error]: PROCESSOR 2:b40f40 TIME 1765400000 SOCKET 0 APIC 8 microcode b404023"]


def fake_machinecheck(root, cpus=12, interval="300"):
    """/sys/devices/system/machinecheck with one machinecheckN/check_interval per CPU. Returns the folder."""
    base = os.path.join(root, "machinecheck")
    for c in range(cpus):
        os.makedirs(os.path.join(base, f"machinecheck{c}"), exist_ok=True)
        with open(os.path.join(base, f"machinecheck{c}", "check_interval"), "w") as f:
            f.write(f"{interval}\n")
    return base


def check_intervals(base):
    """{machinecheckN: value} of a fake machinecheck folder."""
    out = {}
    for n in sorted(os.listdir(base)):
        with open(os.path.join(base, n, "check_interval")) as f:
            out[n] = f.read().strip()
    return out


class FakeKmsg:
    """/dev/kmsg: lines appended to `pending` are returned by the next errors(), filtered as the real reader does."""

    def __init__(self):
        self.pending = []
        self.closed = False
        self.opened = 1

    def errors(self, gpu=False):
        out = [line for line in self.pending if kernellog.HWERR.search(line) or (gpu and kernellog.GPUERR.search(line))]
        self.pending = []
        return out

    def close(self):
        self.closed = True


class FakeProc:
    """A run of the engine for engine.Engine (popen): spec rc (exit code), polls (polls before it ends), status (the
    status file it writes, or None), log (the lines of its log, or None), ignore_term, stuck."""
    def __init__(self, spec, cmd):
        self.cmd = cmd
        self.spec = spec
        self.pid = 4242
        self.returncode = None
        self.polls = 0
        self.terminated = self.killed = False
        self.waits = []
        status = cmd[cmd.index("--status") + 1]
        if spec.get("status") is not None:
            with open(status, "w") as f:
                json.dump(spec["status"], f)
        if spec.get("log") is not None:
            with open(cmd[cmd.index("--log") + 1], "w") as f:
                f.write("\n".join(spec["log"]) + "\n")

    def poll(self):
        self.polls += 1
        if self.returncode is None and self.polls > self.spec.get("polls", 1):
            self.returncode = self.spec.get("rc", 0)
        return self.returncode

    def terminate(self):
        self.terminated = True
        if self.returncode is None and not self.spec.get("ignore_term") and not self.spec.get("stuck"):
            self.returncode = -signal.SIGTERM

    def kill(self):
        self.killed = True
        if not self.spec.get("stuck"):
            self.returncode = -signal.SIGKILL

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake", timeout)       # never waits without a limit
        return self.returncode


class TimedKmsg:
    """lines: read at the next errors(); timed: (clock time, line) pairs that appear once the fake clock reaches them. Only the
    lines that the real reader (kernellog.Kmsg) takes for errors are returned."""
    lines = []
    timed = []
    clock = None
    opened = 0

    def __init__(self):
        TimedKmsg.opened += 1
        self.closed = False

    def errors(self, gpu=False):
        now = TimedKmsg.clock()
        due = [line for t, line in TimedKmsg.timed if t <= now]
        TimedKmsg.timed = [(t, line) for t, line in TimedKmsg.timed if t > now]
        out, TimedKmsg.lines = TimedKmsg.lines + due, []
        return [x for x in out if kernellog.HWERR.search(x) or (gpu and kernellog.GPUERR.search(x))]

    def close(self):
        self.closed = True


def run_engine(now, specs, stop=None, logdir=None, **kw):
    """A real engine.Engine on fake processes (specs: FakeProc specs, or callables cmd -> spec, used in order), the
    TimedKmsg reader and a fake clock (now: a one-element list, advanced by its sleep)."""
    TimedKmsg.clock = lambda: now[0]

    def popen(cmd, **_):
        spec = specs.pop(0)
        return FakeProc(spec(cmd) if callable(spec) else spec, cmd)

    def sleep(s):
        now[0] += s
    kw.setdefault("mce_interval", lambda: 2)
    return eng.Engine("/opt/gratwanderung", None, logdir or tempfile.mkdtemp(), stop or StopFlag(), popen=popen,
                      kmsg=TimedKmsg, clock=lambda: now[0], sleep=sleep, poll_s=0.5, oom_adj=lambda pid, v: None,
                      stamp=lambda: "x", **kw)


class FakeSystem:
    def __init__(self):
        self.boot = "boot-0"
        self.clock = 1_800_000_000.0
        self.suspended = 0.0
        self.root = True
        self.kernel_log = ""
        self.next_boot_log = ""              # the kernel log the next boot will have (a fake crash sets it)
        self.mem_gib = 30.0
        self.cpuinfo_text = CPUINFO_9600X
        self.chassis = 3                     # DMI chassis type: desktop
        self.dmi = {"board": "Fake Boards Inc. B650 TEST", "bios": "1001", "date": "01/02/2026"}
        self.runs = []
        self.run_result = {}
        self.missing = set()                 # programs and kernel modules that are not installed
        self.replaced = None                 # the running kernel's release, when a system update removed its modules

    def boot_id(self):
        return self.boot

    def new_boot(self):
        self.boot = "boot-" + uuid.uuid4().hex[:8]
        self.kernel_log, self.next_boot_log = self.next_boot_log, ""

    def suspended_seconds(self):
        return self.suspended

    def time(self):
        return self.clock

    def sleep(self, s):
        self.clock += s

    def uptime(self):
        return 600.0

    def is_root(self):
        return self.root

    def run(self, cmd, timeout=60):
        self.runs.append(list(cmd))
        return self.run_result.get(cmd[0], (0, ""))

    def kernel_log_this_boot(self):
        return self.kernel_log

    def mem_available_gib(self):
        return self.mem_gib

    def cpuinfo(self):
        return self.cpuinfo_text

    def chassis_type(self):
        return self.chassis

    def board(self):
        return dict(self.dmi)

    def which(self, name):
        return None if name in self.missing else f"/usr/bin/{name}"

    def has_module(self, name):
        return name not in self.missing

    def replaced_kernel(self):
        return self.replaced


class FakeSystemd:
    def __init__(self):
        self.calls = []
        self.active = False

    def install(self, python):
        self.calls.append("install")

    def restart(self):
        self.calls.append("restart")
        self.active = True

    def stop(self):
        self.calls.append("stop")
        self.active = False

    def is_active(self):
        return self.active

    def remove(self):
        self.calls.append("remove")
        self.active = False


def make_ctx(root=None):
    root = root or tempfile.mkdtemp(prefix="gw-tune-test-")
    paths = Paths.under(root)
    os.makedirs(paths.systemd_run)                  # systemd is the init system
    return Context(paths=paths, system=FakeSystem(), systemd=FakeSystemd(), echo=False)


def run_cli(app, *argv):
    """A command as the shell runs it: (its exit code, what it wrote to stderr)."""
    with contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            cli.main(list(argv), app=app)
        except SystemExit as e:
            return e.code, err.getvalue()
    raise AssertionError("the command ended without an exit code")


@contextlib.contextmanager
def changed_state(ctx, kind):
    """The stored state of a series, to be changed: `with changed_state(ctx, "co") as st`. Saved at the end."""
    with ctx.lock:
        st = ctx.store.load(kind)
        yield st
        ctx.store.save(kind, st)


@contextlib.contextmanager
def kept_signals():
    """`service` sets handlers for these signals; the test process gets its own back. Meanwhile they end nothing, so a service
    that sets no handler fails its test and not the whole run."""
    old = {s: signal.signal(s, lambda *_: None) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def bios_args(**kw):
    """The options of `soc start` and `dram start`."""
    return argparse.Namespace(**{"volts": None, "minutes": 30.0, "fresh": False, "rail": "vdd+vddq", "with_co": False,
                                 "no_gpu": False, **kw})


CCD_FUSE = 0x5D3BC
CORE_FUSE = {20: 0x30081CD0, 23: 0x304A03DC}    # by driver code name: Raphael, Granite Ridge; CCD n at + n * 2^25


class FakeTransport:
    """The ryzen_smu files: CO get/set by core mask, SMN fuse registers, PM table.

    slots: the enabled SMU slots, CCD n's at 8n to 8n+7; the CCD and core fuses (one per CCD) follow from them."""

    def __init__(self, lock=None, slots=SLOTS_9600X, codename=23):
        self.values = {}                     # slot -> CO
        self.bios = {}                       # slot -> CO set in the BIOS (back after every reboot)
        self.lock = lock                     # if given: every call must hold it
        self.code = codename
        self.loaded_slot = None              # for the PM table: the slot under single-core load
        self.crosstalk = None                # (from slot, to slot): a write to one also changes the other
        self.crash_on_write = None           # (slot, value) -> True: that CO write resets the machine at once
        self.statuses = {}                   # mailbox -> queue of statuses for its next commands: a number (the
                                             # SMU did not run the command) or (number, True) (it ran it anyway)
        self.hides_status = True             # as ryzen_smu 0.1.7: what the SMU rejects comes back as OK, with the arguments
                                             # as they were sent; only the response register has the SMU's status
        self.response = dict.fromkeys(SMU_RESPONSE, 1)       # that register, per mailbox
        self.shaper = [[0, 0, 0] for _ in range(5)]          # the Curve Shaper: (low, med, high) per tier
        self.bios_shaper = [[0, 0, 0] for _ in range(5)]     # the one in the BIOS (back after every reboot)
        self.shaper_reads = self.shaper_writes = True        # False: this firmware rejects the command
        self.crash_on_shaper = None          # tier -> True: that write of the table resets the machine at once
        self.history = []                    # (CO by slot, table) after every write of either
        self.calls = []
        self.unlocked_calls = 0
        self.loaded = True                   # the ryzen_smu driver is loaded
        self.other_users = []                # (pid, name) of other processes with a driver file open
        self.smn_fail = {}                   # address -> numbers (1, 2, ...) of its reads that fail
        self.smn_reads = {}                  # address -> reads so far
        self.smn_last = 0
        ccds = sorted({s // 8 for s in slots})
        self.smn = {CCD_FUSE: sum(1 << (22 + c) for c in ccds), CCD_FUSE + 4: 0}     # present bits 23:22, none down
        for c in ccds:
            self.smn[CORE_FUSE.get(codename, CORE_FUSE[23]) + (c << 25)] = sum(
                1 << j for j in range(8) if c * 8 + j not in slots)                  # disabled slots
        self.pm_blocks = (301, 333)
        self.pm_version = 0x620105
        self.pm_values = {}                  # byte offset -> float
        self.pm_map = {s: s for s in slots}  # slot -> position in a PM-table block (8 per CCD, CCD n at 8n)

    def _check_lock(self):
        if self.lock is not None and not self.lock.held:
            self.unlocked_calls += 1

    def present(self):
        return self.loaded

    def codename(self):
        return self.code

    def version(self):
        return "0.1.7"

    def firmware(self):
        return "98.84.0"

    def command(self, mailbox, msg, arg0):
        status, args = self._answer(mailbox, msg, arg0)
        if status in (0x01, 0xFC, 0xFD, 0xFE, 0xFF):         # from the SMU; the others are the driver's own
            self.response[mailbox] = status
            if status != 1 and self.hides_status:
                return 1, (arg0, 0, 0, 0, 0, 0)
        return status, args

    def _answer(self, mailbox, msg, arg0):
        self._check_lock()
        self.calls.append((mailbox, msg, arg0))
        slot = ((arg0 >> 28) & 0xF) * 8 + ((arg0 >> 20) & 0xF)
        if self.statuses.get(mailbox):
            status = self.statuses[mailbox].pop(0)
            if not isinstance(status, tuple):
                return status, (0,) * 6
            return status[0], self._run(mailbox, msg, arg0, slot)[1]
        return self._run(mailbox, msg, arg0, slot)

    def _run(self, mailbox, msg, arg0, slot):
        if mailbox == "mp1_smu_cmd" and msg == 0x35:
            raw = arg0 & 0xFFFF
            v = raw - 0x10000 if raw >= 0x8000 else raw
            assert slot in self.pm_map, f"a CO for slot {slot}, where this CPU has no core"
            if self.crash_on_write and self.crash_on_write(slot, v):
                raise MachineReset()
            self.values[slot] = v
            if self.crosstalk and self.crosstalk[0] == slot:
                self.values[self.crosstalk[1]] = v
            self.history.append((dict(self.values), [t[2] for t in self.shaper]))
            return 1, (0,) * 6
        if mailbox == "rsmu_cmd" and msg == 0xD5:
            return 1, (self.values.get(slot, 0) & 0xFFFF, 0, 0, 0, 0, 0)
        if mailbox == "rsmu_cmd" and msg == 0x84 and self.shaper_reads:
            return 1, (*(i | sum((v & 0xFF) << s for v, s in zip(t, (8, 16, 24), strict=True))
                         for i, t in enumerate(self.shaper)), 0)
        if mailbox == "rsmu_cmd" and msg == 0xA6 and self.shaper_writes:
            if self.crash_on_shaper and self.crash_on_shaper(arg0 & 0x7F):
                raise MachineReset()
            self.shaper[arg0 & 0x7F] = [b - 256 if b > 127 else b for b in (arg0 >> s & 0xFF for s in (8, 16, 24))]
            self.history.append((dict(self.values), [t[2] for t in self.shaper]))
            return 1, (0,) * 6
        return 0xFE, (0,) * 6

    def smn_read(self, addr):
        self._check_lock()
        self.smn_reads[addr] = self.smn_reads.get(addr, 0) + 1
        if self.smn_reads[addr] in self.smn_fail.get(addr, ()):
            return self.smn_last            # what the driver does when a read fails
        mailbox = next((m for m, a in SMU_RESPONSE.items() if a == addr), None)
        self.smn_last = self.response[mailbox] if mailbox else self.smn.get(addr, 0xFFFFFFFF)
        return self.smn_last

    def users(self):
        return self.other_users

    def pm_table(self):
        import struct
        self._check_lock()
        t = [0.0] * 512
        for base in self.pm_blocks:
            for slot, pos in self.pm_map.items():          # two slots at one position: it shows both
                t[base + pos] = max(t[base + pos], 1.0 + (5.0 if self.loaded_slot == slot else 0.0))
        for off, v in self.pm_values.items():
            t[off // 4] = v
        return struct.pack("<512f", *t)

    def pm_table_version(self):
        self._check_lock()
        return self.pm_version

    def reset(self):
        """A reboot: the BIOS values are back."""
        self.values = dict(self.bios)
        self.shaper = [list(t) for t in self.bios_shaper]


class NoMsrs:
    """No msr driver: the voltage cannot be read."""

    def read(self, cpu, reg):
        raise TuneError("/dev/cpu/0/msr is not there: load the kernel's msr driver (sudo modprobe msr)")

    def close(self):
        pass


class FollowingMsrs:
    """The VID register: 1000 mV at 4.2 GHz, and 2.5 mV for each step of the Low point (in codes of 5 mV). follows: the share
    of that by which the voltage does move."""

    def __init__(self, transport, follows=1):
        self.t, self.follows, self.closed = transport, follows, False

    def read(self, cpu, reg):
        if reg != vid.MSR_PSTATE_NOW:
            return 0
        mv = 1000 + 2.5 * self.t.shaper[1][1] * self.follows
        return 840 | round((mv - 245) / 5) << 14

    def close(self):
        self.closed = True


class ShapedMsrs:
    """The VID register of a CPU whose Curve Shaper has its points at `points` (MHz, Min to Max). The clock is the top of the
    CPU's frequency window in a fake cpufreq tree, at most `top` (what the core reaches). The voltage rises with the clock, and
    each step of the table adds step_mv(clock) in the share of its point: one point alone below the first and above the last,
    straight lines in between. In codes of 5 mV, as the real register has them."""

    def __init__(self, transport, sysfs, points, top=None, step_mv=lambda mhz: 2.5 + (mhz - 4200) / 800):
        self.t, self.sysfs, self.points, self.top, self.step_mv, self.closed = transport, sysfs, points, top, step_mv, False
        self.of_cpu = {}                    # logical CPU -> (its own points, its own top): a core of another CCD
        self.cpu = None                     # the CPU being read
        self.twice = set()                  # logical CPUs on which all points together add twice what they add one by one

    def share(self, t, mhz):
        p = self.of_cpu.get(self.cpu, (self.points, self.top))[0]
        if mhz <= p[0] or mhz >= p[-1]:
            return float(t == (0 if mhz <= p[0] else len(p) - 1))
        if t > 0 and p[t - 1] <= mhz <= p[t]:
            return (mhz - p[t - 1]) / (p[t] - p[t - 1])
        if t + 1 < len(p) and p[t] <= mhz <= p[t + 1]:
            return (p[t + 1] - mhz) / (p[t + 1] - p[t])
        return 0.0

    def read(self, cpu, reg):
        if reg != vid.MSR_PSTATE_NOW:
            return 0
        self.cpu = cpu
        mhz = min(read_window(self.sysfs, cpu)[1] // 1000, self.of_cpu.get(cpu, (None, self.top))[1] or 10 ** 6) // 5 * 5
        steps = sum(row[1] * self.share(t, mhz) for t, row in enumerate(self.t.shaper))
        if cpu in self.twice and all(row[1] for row in self.t.shaper):
            steps *= 2
        mv = 700 + 0.125 * (mhz - 2000) + self.step_mv(mhz) * steps
        return mhz // 5 | round((mv - 245) / 5) << 14

    def close(self):
        self.closed = True


class FakeEngine:
    """Runs a 'test' against the fake machine's current CO values and per-core limits.

    limits[k]: the lowest value core k passes at alone; allcore_limits[k] (default = limits) when all
    cores run. Below the limit by more than crash_depth the machine resets; closer to it the engine reports
    an error naming a CPU of that core. outcomes: a queue of forced Results (or exceptions) for the next runs.

    With band_limits[b][k] (the lowest CO core k passes at in frequency band b) and a fake cpufreq tree, a core
    held in a band's window is judged by that band's limit; a core without a window in a steady-phase run by
    limits; any other core by every band, with the Curve Shaper added to its CO: the transport's (as the SMU has it), and
    shaper[b], one in the BIOS that the SMU does not show. The transport's table counts as it is at the top of the window:
    linear between its points, which lie at points_khz (default: the tops of the five bands). A core held in limits that
    are no band's window and do not begin at the CPU's lowest clock (the join step of the stage: from Med's point up) is
    judged by the bands whose top lies inside them: as a free-running core, without the bands below.
    busy_limits[k]: the lowest CO core k holds as the busy core of a join phase, with the table as it is at busy_khz added
    (default: 100 MHz above the top of the window Slope, where a busy core of a 9600X ran): the --anchor core, or every core
    when the phase walks them. None: a busy core holds what any core holds.

    mce: failures show up as machine checks from the failing core's L2 bank (kernel lines, through
    engine.kernel_result), and a crash leaves them in the next boot's kernel log (system.next_boot_log) as a
    reset leaves them in the MCA banks. mask: per core, how far the other cores' CO hides a failure (one supply voltage
    for all, see co.py): limits then holds for a core beside all others at their limits, and beside a core that is
    less negative the value counts as v + mask * (the least negative other core - v).
    gentle_depth: the light load before a new value (loads.GENTLE) fails with an error, never a crash, when the core is more
    than this below its limit; None: it always passes.
    idle: also judge the cores that do not run (by `limits`), as a core that
    fails at its value while it idles.
    """

    def __init__(self, transport, limits, cpus=CORES_9600X, slots=SLOTS_9600X, allcore_limits=None, crash_depth=3,
                 band_limits=None, cpufreq=None, bands=None, mce=False, system=None, idle=False, mask=None):
        self.t = transport
        self.limits = limits
        self.allcore = allcore_limits or limits
        self.cpus = cpus
        self.slots = slots
        self.crash_depth = crash_depth
        self.outcomes = []
        self.by_tag = {}                     # tag -> queue of forced outcomes for runs with that tag
        self.runs = []
        self.aside = []                      # heating and the long tests of all cores: judged like every run, kept apart
        self.band_limits = band_limits
        self.cpufreq = cpufreq
        self.bands = bands
        self.shaper = [0] * 7               # the Curve Shaper in the BIOS (5 and 6: the windows Boost and Slope, no points)
        self.points_khz = [b.hi_khz for b in bands[:5]] if bands else None
        self.core_bands = None              # per core, the windows of its CCD (0 to 4, Boost, Slope or None) where the CCDs
                                            # have their own: a core is judged in those, and its points are their tops
        self.reach_khz = {}                 # logical CPU -> the highest clock it runs at under load_cpu (default: any)
        self.unheld = set()                 # logical CPUs that run at the CPU's maximum under load_cpu, whatever their limits
        self.busy_limits = None
        self.busy_khz = bands[6].hi_khz + 100_000 if bands and len(bands) > 6 and bands[6] else None
        self.tctl = None                    # reported as sensors_max.tctl when set
        self.fmax_ghz = None                # reported as sensors_max.fmax_ghz when set
        self.temp = None                    # temp(run) -> the temperature a run that passes began at (Result.temp_c);
                                            # run["after_heat"]: the run before it was the heating (a hot storm)
        self.last_tag = None
        self.note = None                    # set by the series, as on the real engine
        self.calibration_hangs = False      # load_cpu's process does not end by itself
        self.loads = []                     # (cpu, seconds, tag, mix) of every load_cpu
        self.mce = mce
        self.system = system
        self.idle = idle
        self.mask = mask
        self.gentle_depth = None

    def core_of(self, cpu):
        return next(k for k, c in enumerate(self.cpus) if cpu in c)

    def band_of(self, k):
        """The band whose window core k is held in, or None."""
        if not self.cpufreq or not self.bands:
            return None
        lo, hi = read_window(self.cpufreq, self.cpus[k][0])
        return next((b.index for b in self.bands_of(k) if b and (b.lo_khz, b.hi_khz) == (lo, hi)), None)

    def bands_of(self, k):
        return self.core_bands[k] if self.core_bands else self.bands

    def inside(self, k):
        """The bands whose top lies inside core k's limits, when those are no band's window and begin above the CPU's lowest
        clock; else None."""
        if not self.cpufreq or not self.bands:
            return None
        lo, hi = read_window(self.cpufreq, self.cpus[k][0])
        if lo <= self.bands_of(k)[0].lo_khz or self.band_of(k) is not None:
            return None
        return [b.index for b in self.bands_of(k)[:5] if lo < b.hi_khz <= hi]

    def table_at(self, b, khz=None, k=None):
        """What the transport's Curve Shaper gives at the top of window b, or at this clock. k: for this core, where the
        cores have windows and points of their CCD (core_bands)."""
        tiers = [t[2] for t in self.t.shaper]
        if not self.bands:
            return tiers[b]
        own = k is not None and self.core_bands
        bands = self.core_bands[k] if own else self.bands
        at, pts = khz or next(x.hi_khz for x in bands if x and x.index == b), self.points_khz
        if own:
            pts = [x.hi_khz for x in bands[:5]]
        if at <= pts[0]:
            return tiers[0]
        for i in range(4):
            if at <= pts[i + 1]:
                share = (at - pts[i]) / (pts[i + 1] - pts[i])
                return round(tiers[i] + share * (tiers[i + 1] - tiers[i]), 6)
        return tiers[4]

    def busy_margin(self, k, v, phases, anchor):
        """As margin(), for core k as the busy core of a join phase (busy_limits); None when it is not that."""
        if self.busy_limits is None or phases != ("join",) or (anchor and self.cpus[k][0] not in anchor):
            return None
        return v + self.table_at(None, self.busy_khz) - self.busy_limits[k]

    def margin(self, k, v, single, phases):
        """CO minus the limit that applies (negative: below the limit)."""
        if self.mask:
            def others(values):
                return max(x for j, x in enumerate(values) if j != k)
            now = others([self.t.values.get(s, 0) for s in self.slots])
            needs = self.limits[k] + self.mask[k] * max(0, others(self.limits) - self.limits[k])
            return math.floor(v + self.mask[k] * max(0, now - v) - needs + 1e-9)
        if self.band_limits is None:
            return v - (self.limits if single else self.allcore)[k]
        b = self.band_of(k)
        if b is not None:
            return v + self.shaper[b] + self.table_at(b, k=k) - self.band_limits[b][k]
        if phases == ("steady",):
            return v - (self.limits if single else self.allcore)[k]
        return min(v + self.shaper[b] + self.table_at(b, k=k) - self.band_limits[b][k] for b in self.inside(k) or range(5))

    def status(self):
        smax = {}
        if self.tctl is not None:
            smax["tctl"] = self.tctl
        if self.fmax_ghz is not None:
            smax["fmax_ghz"] = self.fmax_ghz
        return {"sensors_max": smax} if smax else None

    def slow_poll(self):
        return False

    def cpu(self, seconds, tag, *, cpus=None, phases=None, mix=None, mem=None, gpu=None, stop_on_error=False,
            anchor=None, ecc_fails=False, fixed_storm=None, settle_s=None):
        eng.cpu_args(cpus, phases, mix, mem, stop_on_error, anchor, fixed_storm)        # refuses what the engine does not know
        gentle = tag.endswith("-gentle")
        beside = (gentle or tag == "heat" or tag.split("-", 1)[-1] in SWEEP_TAGS
                  or tag.endswith(tuple(f"-{x}" for x in loads.ALL_CORES)))
        after_heat, self.last_tag = self.last_tag == "heat", tag
        (self.aside if beside else self.runs).append({"tag": tag, "seconds": seconds, "cpus": cpus, "phases": phases, "mix": mix,
                          "mem": mem, "after_heat": after_heat, "settle_s": settle_s,
                          "gpu": gpu, "anchor": anchor, "ecc_fails": ecc_fails, "co": dict(self.t.values),
                          "stop_on_error": stop_on_error, "fixed_storm": fixed_storm,
                          "values": [self.t.values.get(s, 0) for s in self.slots],
                          "table": [t[2] for t in self.t.shaper],
                          "window": read_window(self.cpufreq, (cpus or [0])[0]) if self.cpufreq else None})
        queue = self.by_tag.get(tag) or ([] if beside else self.outcomes)
        if queue:
            o = queue.pop(0)
            if isinstance(o, BaseException):
                raise o
            if callable(o):
                o = o()
            if o is not None:
                return o
        cores = [self.core_of(cpus[0])] if cpus else range(len(self.cpus))
        if gentle:
            k = cores[0]
            if (self.gentle_depth is None
                    or -self.margin(k, self.t.values.get(self.slots[k], 0), True, tuple(phases)) <= self.gentle_depth):
                return eng.Result(eng.Outcome.PASS, status=self.status())
            return eng.Result(eng.Outcome.FAIL, "gratwanderung: compute error", self.cpus[k][0], from_status=True)
        worst = None
        for k in cores:
            v = self.t.values.get(self.slots[k], 0)
            m, busy = self.margin(k, v, bool(cpus), tuple(phases or ())), self.busy_margin(k, v, tuple(phases or ()), anchor)
            m = m if busy is None else min(m, busy)
            if m < 0 and (worst is None or m < worst[1]):
                worst = (k, m)
        if self.idle and cpus:
            for k in range(len(self.cpus)):
                m = self.t.values.get(self.slots[k], 0) - self.limits[k]
                if k not in cores and m < 0 and (worst is None or m < worst[1]):
                    worst = (k, m)
        if worst is None:
            temp = self.temp((self.aside if beside else self.runs)[-1]) if self.temp else None      # before the status
            return eng.Result(eng.Outcome.PASS, status=self.status(), temp_c=temp)
        k, depth = worst
        if -depth > self.crash_depth:
            if self.mce and self.system is not None:
                self.system.next_boot_log = "\n".join(mce_lines(self.cpus[k][0], corrected=False,
                                                                 prefix="Dec 11 kernel: "))
            raise MachineReset()
        if self.mce:
            return eng.kernel_result(mce_lines(self.cpus[k][0]), self.status(), None)
        return eng.Result(eng.Outcome.FAIL, f"gratwanderung: child_crash: signal 11 on cpu {self.cpus[k][0]}",
                          self.cpus[k][0], status=self.status(), from_status=True)

    def ram(self, seconds, tag):
        return self.cpu(seconds, tag)

    def load_cpu(self, cpu, seconds, tag="calibration", mix="fma"):
        core = self.core_of(cpu)
        self.loads.append((cpu, seconds, tag, mix))
        self.t.loaded_slot = self.slots[core]
        if self.cpufreq:                     # under load the core runs at the top of its window
            d = os.path.join(self.cpufreq, f"cpu{cpu}", "cpufreq")
            with open(os.path.join(d, "cpuinfo_max_freq")) as f:
                most = int(f.read())
            khz = most if cpu in self.unheld else min(read_window(self.cpufreq, cpu)[1], self.reach_khz.get(cpu, most))
            with open(os.path.join(d, "scaling_cur_freq"), "w") as f:
                f.write(str(khz))
        t = self.t

        hang = self.calibration_hangs

        class Proc:
            killed = False

            def wait(self, timeout=None):
                if hang and not self.killed:
                    raise subprocess.TimeoutExpired("calibration", timeout)
                t.loaded_slot = None
                return 0

            def kill(self):
                self.killed = True

            def terminate(self):
                self.killed = True
        return Proc()


def fake_sysfs_cpus(root, cores=CORES_9600X, l3=lambda k: 0):
    """/sys/devices/system/cpu with topology and L3 ids."""
    base = os.path.join(root, "cpu")
    for k, cpus in enumerate(cores):
        for c in cpus:
            d = os.path.join(base, f"cpu{c}")
            os.makedirs(os.path.join(d, "topology"), exist_ok=True)
            os.makedirs(os.path.join(d, "cache", "index3"), exist_ok=True)
            with open(os.path.join(d, "topology", "core_id"), "w") as f:
                f.write(str(k))
            with open(os.path.join(d, "topology", "physical_package_id"), "w") as f:
                f.write("0")
            with open(os.path.join(d, "cache", "index3", "id"), "w") as f:
                f.write(str(l3(k)))
    return base


def fake_ranking(sysfs, ranks, max_khz=5_678_948, cores=CORES_9600X):
    """What the firmware says of this one CPU: its ranking of the cores and the maximum clock."""
    for cpus, rank in zip(cores, ranks, strict=True):
        for c in cpus:
            d = os.path.join(sysfs, f"cpu{c}", "cpufreq")
            os.makedirs(d, exist_ok=True)
            for name, v in (("amd_pstate_prefcore_ranking", rank), ("cpuinfo_max_freq", max_khz)):
                with open(os.path.join(d, name), "w") as f:
                    f.write(f"{v}\n")


def reboot_cpufreq(sysfs, saved_path, max_khz=5_678_948, min_khz=615_790):
    """A reboot: the kernel's own limits, and /run is empty."""
    for d in os.listdir(sysfs):
        if d.startswith("cpu") and d[3:].isdigit():
            for name, v in (("scaling_min_freq", min_khz), ("scaling_max_freq", max_khz)):
                with open(os.path.join(sysfs, d, "cpufreq", name), "w") as f:
                    f.write(f"{v}\n")
    if os.path.exists(saved_path):
        os.remove(saved_path)


def fake_sysfs_cpufreq(root, cpus=12, driver="amd-pstate-epp", min_khz=615_790, max_khz=5_678_948):
    """/sys/devices/system/cpu/cpu*/cpufreq of amd-pstate with one policy per CPU. Returns the cpu folder."""
    base = os.path.join(root, "cpu")
    for c in range(cpus):
        d = os.path.join(base, f"cpu{c}", "cpufreq")
        os.makedirs(d, exist_ok=True)
        files = [("scaling_driver", driver), ("cpuinfo_min_freq", min_khz), ("cpuinfo_max_freq", max_khz),
                 ("scaling_min_freq", min_khz), ("scaling_max_freq", max_khz), ("scaling_cur_freq", max_khz)]
        for name, v in files:
            with open(os.path.join(d, name), "w") as f:
                f.write(f"{v}\n")
    return base


def read_window(sysfs, cpu):
    """(scaling_min_freq, scaling_max_freq) of a CPU in a fake cpufreq tree."""
    d = os.path.join(sysfs, f"cpu{cpu}", "cpufreq")
    with open(os.path.join(d, "scaling_min_freq")) as a, open(os.path.join(d, "scaling_max_freq")) as b:
        return int(a.read()), int(b.read())


def fake_root(files, root=None):
    """A file system tree for the read-only checks of /etc, /proc and /sys: {relative path: text or bytes}."""
    root = root or tempfile.mkdtemp(prefix="gw-root-")
    for rel, data in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
    return root


class AppTest(unittest.TestCase):
    """The commands of the tuner on a fake machine with one 9600X whose cores fail below -20."""

    def setUp(self):
        self.ctx = make_ctx()
        self.t = FakeTransport(lock=self.ctx.lock)
        self.engine = FakeEngine(self.t, [-20] * 6)
        self.lines = []
        root = tempfile.mkdtemp(prefix="gw-cli-")
        self.cpufreq = fake_sysfs_cpufreq(root)
        self.sysfs = fake_sysfs_cpus(root)
        self.windows = freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.cpufreq)
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=self.engine,
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None,
                           windows=self.windows, probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})

    def main(self, *argv):
        return run_cli(self.app, *argv)

    def new_co_search(self, created="now"):
        st = co.new_state(co_params(), CORES_9600X, SLOTS_9600X, GRANITE_RIDGE.name, created)
        self.ctx.store.save("co", st)
        self.ctx.store.set_active("co")
