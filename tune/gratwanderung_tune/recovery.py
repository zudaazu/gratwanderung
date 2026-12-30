# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Crash recovery while a series runs: the hardware watchdog and runtime kernel settings.

Armed by the service when a test run starts, removed when it ends. Nothing is written to /etc: the old kernel settings are
saved in /run and restored at the end (a reboot restores them too), and the service itself holds the watchdog open. If it
dies without closing it, the machine resets 30 s later, which is what a hang needs.

One of the settings is the machine-check poll interval. The kernel finds a corrected machine check (an error the CPU fixed
itself) only when it polls the MCA banks, every check_interval seconds (300 by default): a test of a few minutes would see
its own errors reported during the next one. What writing it does (arch/x86/kernel/cpu/mce/core.c: store_int_with_restart,
mce_restart, mce_cpu_restart): the value is one global for every CPU's file; a changed value restarts the machine-check setup
on every CPU, which polls every bank at once (machine_check_poll with MCP_UC | MCP_QUEUE_LOG, as at boot; the status
registers are cleared), logs what it found, and starts each CPU's poll timer at the new interval. The timer halves its
interval while it finds errors and doubles it back up to check_interval. The same value written again changes nothing."""

import errno
import fcntl
import os
import re
import struct
import threading
import time

from .state import SCHEMA, Paths, TuneError, read_json, read_text, read_value, remove_quietly, write_json_atomic, write_value

WDIOC_SETTIMEOUT = 0xC0045706        # _IOWR('W', 6, int)
WATCHDOG_TIMEOUT_S = 30
KEEPALIVE_S = 5
STALL_S = 180                        # no progress of the tuner's main loop for this long: stop feeding the watchdog
WATCHDOG_MODULE = "sp5100_tco"
RECOVERY_TEST_WAIT_S = 120           # no reset by then: the test failed

# Lockups panic, and a panic reboots after 10 s.
SYSCTLS = {
    "kernel.watchdog": "1",
    "kernel.nmi_watchdog": "1",
    "kernel.softlockup_panic": "1",
    "kernel.hardlockup_panic": "1",
    "kernel.panic": "10",
}
MCE_CHECK_INTERVAL_S = 2             # machine-check poll while armed: a corrected error is reported about this late


def read_check_interval(machinecheck=Paths.machinecheck):
    """The kernel's machine-check poll interval in seconds, or None when it cannot be read."""
    text = read_text(os.path.join(machinecheck, "machinecheck0", "check_interval")) or ""
    return int(text) if text.isdigit() else None


class KernelSettings:
    """The SYSCTLS and the machine-check poll interval at runtime; the old values are saved once (a restart of the service
    keeps the first copy) and restored on every way out: the end of the series, `stop`, a reboot."""

    def __init__(self, saved_path, log, proc_sys="/proc/sys", machinecheck=Paths.machinecheck):
        self.saved_path = saved_path
        self.log = log
        self.proc_sys = proc_sys
        self.machinecheck = machinecheck

    def _path(self, name):
        return os.path.join(self.proc_sys, *name.split("."))

    def _intervals(self):
        """{machinecheckN: path of its check_interval} of every CPU the kernel shows."""
        try:
            names = [n for n in os.listdir(self.machinecheck) if re.fullmatch(r"machinecheck\d+", n)]
        except OSError:
            return {}
        paths = {n: os.path.join(self.machinecheck, n, "check_interval") for n in sorted(names, key=lambda n: int(n[12:]))}
        return {n: p for n, p in paths.items() if os.path.exists(p)}

    def apply(self):
        present = [n for n in SYSCTLS if os.path.exists(self._path(n))]
        intervals = self._intervals()
        if read_json(self.saved_path) is None:
            write_json_atomic(self.saved_path, {"schema": SCHEMA, "kind": "sysctl",
                                                "values": {n: read_value(self._path(n)) for n in present},
                                                "check_interval": {n: read_value(p) for n, p in intervals.items()}})
        changed = []
        for n in present:
            try:
                if read_value(self._path(n)) != SYSCTLS[n]:
                    write_value(self._path(n), SYSCTLS[n])
                    changed.append(f"{n}={SYSCTLS[n]}")
            except OSError as e:
                self.log(f"recovery: cannot set {n}: {e}")
        missing = [n for n in SYSCTLS if n not in present]
        self.log("recovery: kernel settings " + (", ".join(changed) if changed else "already set")
                 + (f" (not on this kernel: {', '.join(missing)})" if missing else ""))
        self._apply_intervals(intervals)

    def _apply_intervals(self, intervals):
        """It is one value in the kernel: after the first write the other CPUs' files read it already."""
        if not intervals:
            self.log("recovery: no machine-check poll interval on this kernel: corrected machine checks may be "
                     "reported minutes late, during a later test")
            return
        want, was, failed = str(MCE_CHECK_INTERVAL_S), set(), []
        for n, p in intervals.items():
            try:
                old = read_value(p)
                if old != want:
                    was.add(old)
                    write_value(p, want)
            except OSError as e:
                failed.append(f"{n}: {e}")
        if failed:
            self.log(f"recovery: cannot set the machine-check poll interval ({'; '.join(failed[:3])}): corrected "
                     f"machine checks may be reported minutes late, during a later test")
        elif was:
            self.log(f"recovery: machine-check poll every {want} s on {len(intervals)} CPUs (was "
                     f"{', '.join(sorted(was))} s)")
        else:
            self.log(f"recovery: machine-check poll every {want} s already")

    def restore(self):
        """The saved values back, then the file goes. It stays while one is not back: the next restore tries again."""
        saved = read_json(self.saved_path)
        if saved is None:
            return
        failed = []
        for n, v in saved["values"].items():
            try:
                write_value(self._path(n), v)
            except OSError as e:
                failed.append(f"{n}={v}: {e}")
        for n, v in saved["check_interval"].items():
            p = os.path.join(self.machinecheck, n, "check_interval")
            try:
                if read_value(p) != v:
                    write_value(p, v)
            except FileNotFoundError:
                pass                    # that CPU is offline now; the value is one global anyway
            except OSError as e:
                failed.append(f"machine-check poll of {n} every {v} s: {e}")
        if failed:
            self.log(f"recovery: {len(failed)} kernel setting(s) are not back ({'; '.join(failed[:3])}); a reboot brings "
                     f"them back")
            return
        os.remove(self.saved_path)
        self.log("recovery: kernel settings restored")


class Watchdog:
    """The hardware watchdog, held open by this process with a keep-alive thread."""

    def __init__(self, log, run, sysfs="/sys/class/watchdog", dev="/dev", ioctl=fcntl.ioctl, opener=os.open,
                 heartbeat=None):
        self.log = log
        self.run = run
        self.sysfs = sysfs
        self.dev = dev
        self.ioctl = ioctl
        self.opener = opener
        self.heartbeat = heartbeat          # if given: feed only while heartbeat.age() < STALL_S
        self.fd = None
        self._stalled = False
        self._stop = threading.Event()
        self._thread = None

    def _find(self):
        """(device path, sysfs folder, identity), preferring the SP5100 TCO; or None."""
        try:
            names = sorted(n for n in os.listdir(self.sysfs) if n.startswith("watchdog"))
        except OSError:
            return None
        best = None
        for n in names:
            folder = os.path.join(self.sysfs, n)
            ident = read_text(os.path.join(folder, "identity")) or ""
            cand = (os.path.join(self.dev, n), folder, ident)
            if "SP5100" in ident.upper():
                return cand
            best = best or cand
        return best

    def arm(self, timeout=WATCHDOG_TIMEOUT_S, keepalive=True):
        """True if this process now holds the watchdog."""
        self.run(["modprobe", WATCHDOG_MODULE])
        found = self._find()
        if not found:
            self.log("WARNING: no hardware watchdog. A total hang then needs the power button; after that the "
                     "series resumes by itself.")
            return False
        path, folder, ident = found
        if "SP5100" not in ident.upper():
            self.log(f"recovery: no SP5100 TCO watchdog; using {path} ({ident or 'unknown'})"
                     + (". softdog is not a hardware watchdog: it does not reset a machine that is frozen hard"
                        if "software watchdog" in ident.lower() or "softdog" in ident.lower() else ""))
        if read_text(os.path.join(folder, "nowayout")) == "1":
            self.log(f"recovery: {path} has nowayout set, so closing it at the end would not stop it; it is not used")
            return False
        try:
            # held at once: an interrupt anywhere below leaves an fd that disarm() closes with the magic close
            self.fd = self.opener(path, os.O_WRONLY | os.O_CLOEXEC)
        except OSError as e:
            if e.errno == errno.EBUSY:
                self.log(f"recovery: {path} is held by another program (systemd with RuntimeWatchdogSec?); "
                         f"it stays as it is")
            else:
                self.log(f"recovery: cannot open {path}: {e}")
            return False
        within = f"{timeout} s"
        try:
            self.ioctl(self.fd, WDIOC_SETTIMEOUT, struct.pack("i", timeout))
        except OSError as e:
            self.log(f"recovery: cannot set the watchdog timeout ({e}); using the driver's default")
            within = "the driver's own timeout"
        if keepalive:
            self._stalled = False
            if self.heartbeat is not None:
                self.heartbeat.beat()
            self._stop.clear()
            self._thread = threading.Thread(target=self._keepalive, name="watchdog", daemon=True)
            self._thread.start()
        self.log(f"recovery: hardware watchdog {path} armed ({within})")
        return True

    def _keepalive(self):
        while not self._stop.wait(KEEPALIVE_S):
            try:
                self.feed()
            except OSError as e:
                self.log(f"recovery: cannot feed the watchdog ({e}): the machine resets in about "
                         f"{WATCHDOG_TIMEOUT_S} s")
                return

    def feed(self):
        """One keep-alive, unless the tuner's main loop has stalled. True if the watchdog was fed."""
        if self.heartbeat is not None and self.heartbeat.age() > STALL_S:
            if not self._stalled:
                self._stalled = True
                self.log(f"recovery: the tuner made no progress for {STALL_S} s; the watchdog is no longer fed")
            return False
        os.write(self.fd, b"\0")
        return True

    def disarm(self):
        """Magic close: write 'V', then close. The watchdog stops."""
        if self.fd is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        try:
            os.write(self.fd, b"V")
        finally:
            os.close(self.fd)
            self.fd = None
        self.log("recovery: hardware watchdog disarmed")


class Recovery:
    """`with Recovery(...)`: armed inside, removed on every way out."""

    def __init__(self, watchdog, settings):
        self.watchdog = watchdog
        self.settings = settings

    def __enter__(self):
        try:
            self.settings.apply()
            self.watchdog.arm()
        except BaseException:
            # an interrupt (SIGHUP, Ctrl-C) after the device was opened: close it, or the machine resets. A failure half way
            # through the settings: the ones that were changed go back
            try:
                self.watchdog.disarm()
            finally:
                self.settings.restore()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.watchdog.disarm()
        finally:
            self.settings.restore()
        return False


def recovery_test(paths, system, watchdog, log, out=print):
    """Arms the watchdog and never feeds it: the machine must reset within about 30 s. Raises when no reset happened. Whatever
    else ends the test, Ctrl-C for one: the watchdog is disarmed, and no record stays that a later reboot would look like a
    result of."""
    result = None

    def record():
        write_json_atomic(paths.recovery_test, {"schema": SCHEMA, "kind": "recovery-test", "boot": system.boot_id(),
                                                "t": system.time(), "result": result})
    try:
        record()
        os.sync()
        if not watchdog.arm(keepalive=False):
            result = "no usable hardware watchdog"
            raise TuneError("no usable hardware watchdog (see the lines above): the test cannot run")
        log(f"recovery test: watchdog armed and not fed; the machine should reset within about {WATCHDOG_TIMEOUT_S} s")
        t0 = time.monotonic()
        while time.monotonic() - t0 < RECOVERY_TEST_WAIT_S:
            out(f"  {time.monotonic() - t0:4.0f} s", flush=True)
            system.sleep(5)
        result = f"no reset within {RECOVERY_TEST_WAIT_S} s"
        raise TuneError(f"{result}: the hardware watchdog does not reset this machine")
    finally:
        watchdog.disarm()
        if result:
            record()
        else:
            remove_quietly(paths.recovery_test)


def recovery_test_report(paths, system):
    try:
        r = read_json(paths.recovery_test)
    except TuneError:
        return None
    if not r:
        return None
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.get("t", 0)))
    if r.get("result"):
        return f"recovery test {when}: FAILED, {r['result']}"
    if r.get("boot") != system.boot_id():
        reasons = [line.split("kernel:", 1)[-1].strip() for line in system.kernel_log_this_boot().splitlines()
                   if "reset reason" in line.lower()]
        if any("watchdog" in x.lower() for x in reasons):
            return f"recovery test {when}: passed, the hardware watchdog reset the machine ({reasons[0][:120]})"
        if reasons:
            return f"recovery test {when}: the machine restarted, but not by the watchdog? kernel: {reasons[0][:120]}"
        return (f"recovery test {when}: the machine restarted since the test (the kernel log of this boot names no "
                f"reset reason; run `status` with sudo to read it)")
    return f"recovery test {when}: armed in this boot, no reset yet"
