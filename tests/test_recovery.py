# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""recovery.py: runtime kernel settings saved and restored, the watchdog with fake devices."""

import errno
import json
import os
import shutil
import struct
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import recovery
from gratwanderung_tune.state import TuneError


def proc_sys(root, values):
    for name, v in values.items():
        p = os.path.join(root, *name.split("."))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(v + "\n")


def read(root, name):
    with open(os.path.join(root, *name.split("."))) as f:
        return f.read().strip()


class Settings(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.saved = os.path.join(self.root, "run", "sysctl.json")
        proc_sys(self.root, {"kernel.watchdog": "1", "kernel.nmi_watchdog": "0", "kernel.softlockup_panic": "0",
                             "kernel.panic": "0"})                 # no hardlockup_panic on this kernel
        self.lines = []
        self.mc = fakes.fake_machinecheck(self.root, cpus=12, interval="300")
        self.ks = recovery.KernelSettings(self.saved, self.lines.append, proc_sys=self.root, machinecheck=self.mc)

    def test_apply_and_restore(self):
        self.ks.apply()
        self.assertEqual([read(self.root, n) for n in ("kernel.nmi_watchdog", "kernel.softlockup_panic", "kernel.panic")],
                         ["1", "1", "10"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "kernel", "hardlockup_panic")))
        self.assertIn("hardlockup_panic", self.lines[-2])
        self.ks.apply()                                            # a restarted service keeps the first saved copy
        self.ks.restore()
        self.assertEqual([read(self.root, n) for n in ("kernel.nmi_watchdog", "kernel.softlockup_panic", "kernel.panic")],
                         ["0", "0", "0"])
        self.assertFalse(os.path.exists(self.saved))
        self.ks.restore()                                          # nothing saved: nothing to do

    def test_machine_check_interval(self):
        """Every CPU's check_interval to a few seconds while armed, the old value back at the end."""
        want = str(recovery.MCE_CHECK_INTERVAL_S)
        self.ks.apply()
        self.assertEqual(set(fakes.check_intervals(self.mc).values()), {want})
        self.assertIn(f"machine-check poll every {want} s on 12 CPUs (was 300 s)", "\n".join(self.lines))
        with open(self.saved) as f:
            self.assertEqual(json.load(f)["check_interval"], {f"machinecheck{c}": "300" for c in range(12)})
        self.ks.apply()                                            # a restart: the first copy stays
        self.assertIn(f"machine-check poll every {want} s already", self.lines[-1])
        self.ks.restore()
        self.assertEqual(set(fakes.check_intervals(self.mc).values()), {"300"})

    def test_another_process_restores(self):
        """`stop` does, after a killed service: with a KernelSettings of its own, from the saved copy alone."""
        self.ks.apply()
        recovery.KernelSettings(self.saved, lambda m: None, proc_sys=self.root, machinecheck=self.mc).restore()
        self.assertEqual(set(fakes.check_intervals(self.mc).values()), {"300"})

    def test_no_machine_check_folder(self):
        ks = recovery.KernelSettings(self.saved, self.lines.append, proc_sys=self.root,
                                     machinecheck=os.path.join(self.root, "none"))
        ks.apply()
        self.assertIn("no machine-check poll interval on this kernel", self.lines[-1])
        ks.restore()
        self.assertFalse(os.path.exists(self.saved))

    def test_a_cpu_gone_offline_is_skipped_on_restore(self):
        self.ks.apply()
        shutil.rmtree(os.path.join(self.mc, "machinecheck11"))
        self.ks.restore()
        self.assertEqual(set(fakes.check_intervals(self.mc).values()), {"300"})
        self.assertIn("kernel settings restored", self.lines[-1])

    def test_what_is_not_back_stays_saved(self):
        """A setting that cannot be written back: the log says so, and the next restore tries again."""
        for name, path in (("kernel.panic", self.ks._path("kernel.panic")),
                           ("machinecheck3", os.path.join(self.mc, "machinecheck3", "check_interval"))):
            self.ks.apply()
            real = recovery.write_value

            def write(p, v, path=path, real=real):
                if p == path:
                    raise OSError(errno.EIO, "no")
                real(p, v)
            with mock.patch.object(recovery, "write_value", write):
                self.ks.restore()
            self.assertIn("1 kernel setting(s) are not back", self.lines[-1])
            self.assertIn(name, self.lines[-1])
            self.assertTrue(os.path.exists(self.saved))
        self.ks.restore()
        self.assertEqual((read(self.root, "kernel.panic"), set(fakes.check_intervals(self.mc).values())), ("0", {"300"}))
        self.assertFalse(os.path.exists(self.saved))


class FakeDevices:
    def __init__(self, root, nowayout="0", identity="SP5100 TCO timer", busy=False):
        self.sysfs = os.path.join(root, "class")
        self.dev = os.path.join(root, "dev")
        os.makedirs(os.path.join(self.sysfs, "watchdog0"))
        os.makedirs(self.dev)
        with open(os.path.join(self.sysfs, "watchdog0", "identity"), "w") as f:
            f.write(identity + "\n")
        with open(os.path.join(self.sysfs, "watchdog0", "nowayout"), "w") as f:
            f.write(nowayout + "\n")
        self.devfile = os.path.join(self.dev, "watchdog0")
        with open(self.devfile, "w"):
            pass
        self.busy = busy
        self.ioctls = []

    def opener(self, path, flags):
        if self.busy:
            raise OSError(errno.EBUSY, "busy")
        return os.open(path, os.O_WRONLY | os.O_APPEND)

    def ioctl(self, fd, req, arg):
        self.ioctls.append((req, struct.unpack("i", arg)[0]))
        return arg

    def watchdog(self, lines, runs):
        return recovery.Watchdog(lines.append, runs.append, sysfs=self.sysfs, dev=self.dev, ioctl=self.ioctl,
                                 opener=self.opener)

    def written(self):
        with open(self.devfile, "rb") as f:
            return f.read()


class WatchdogTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.lines, self.runs = [], []

    def test_arm_and_magic_close(self):
        d = FakeDevices(self.root)
        wd = d.watchdog(self.lines, self.runs)
        self.assertTrue(wd.arm(keepalive=False))
        self.assertEqual(self.runs, [["modprobe", "sp5100_tco"]])
        self.assertEqual(d.ioctls, [(recovery.WDIOC_SETTIMEOUT, 30)])
        self.assertTrue(self.lines[-1].endswith("armed (30 s)"), self.lines)
        wd.disarm()
        self.assertEqual(d.written(), b"V")
        self.assertIsNone(wd.fd)
        wd.disarm()                                                # twice is harmless

    def test_keepalive_thread_stops(self):
        d = FakeDevices(self.root)
        wd = d.watchdog(self.lines, self.runs)
        self.assertTrue(wd.arm())
        thread = wd._thread
        self.assertTrue(thread.is_alive())
        wd.disarm()
        self.assertFalse(thread.is_alive())
        self.assertTrue(d.written().endswith(b"V"))

    def test_a_driver_that_keeps_its_own_timeout(self):
        """The timeout cannot be set: that is logged, and the watchdog is used all the same."""
        d = FakeDevices(self.root)
        with mock.patch.object(d, "ioctl", side_effect=OSError(errno.EOPNOTSUPP, "not supported")):
            wd = d.watchdog(self.lines, self.runs)
        self.assertTrue(wd.arm(keepalive=False))
        self.assertIn("cannot set the watchdog timeout", self.lines[0])
        self.assertTrue(self.lines[-1].endswith("armed (the driver's own timeout)"), self.lines)     # not "30 s": it was not set
        wd.disarm()
        self.assertEqual(d.written(), b"V")

    def test_stalled_tuner_stops_feeding(self):
        from gratwanderung_tune.context import Heartbeat
        now = [0.0]
        hb = Heartbeat(clock=lambda: now[0])
        d = FakeDevices(self.root)
        wd = recovery.Watchdog(self.lines.append, self.runs.append, sysfs=d.sysfs, dev=d.dev, ioctl=d.ioctl,
                               opener=d.opener, heartbeat=hb)
        self.assertTrue(wd.arm(keepalive=False))
        self.assertTrue(wd.feed())
        now[0] += recovery.STALL_S + 1
        self.assertFalse(wd.feed())
        self.assertFalse(wd.feed())
        self.assertEqual(sum("no progress" in x for x in self.lines), 1)
        hb.beat()
        self.assertTrue(wd.feed())
        wd.disarm()
        self.assertEqual(d.written(), b"\0\0V")

    def test_another_watchdog_is_named(self):
        d = FakeDevices(self.root, identity="Software Watchdog")
        wd = d.watchdog(self.lines, self.runs)
        self.assertTrue(wd.arm(keepalive=False))
        self.assertIn("no SP5100 TCO watchdog", self.lines[0])
        self.assertIn("softdog is not a hardware watchdog", self.lines[0])
        wd.disarm()

    def test_a_feeding_error_is_logged(self):
        d = FakeDevices(self.root)
        wd = d.watchdog(self.lines, self.runs)
        old = recovery.KEEPALIVE_S
        recovery.KEEPALIVE_S = 0.01
        try:
            def broken():
                raise OSError(5, "Input/output error")
            wd.feed = broken
            self.assertTrue(wd.arm())
            wd._thread.join(5)
            self.assertFalse(wd._thread.is_alive())
        finally:
            recovery.KEEPALIVE_S = old
            wd.disarm()
        self.assertTrue(any("cannot feed the watchdog" in x and "Input/output error" in x for x in self.lines))

    def test_nowayout_is_not_used(self):
        d = FakeDevices(self.root, nowayout="1")
        self.assertFalse(d.watchdog(self.lines, self.runs).arm())
        self.assertIn("nowayout", self.lines[-1])

    def test_busy_is_left_alone(self):
        d = FakeDevices(self.root, busy=True)
        self.assertFalse(d.watchdog(self.lines, self.runs).arm())
        self.assertIn("held by another program", self.lines[-1])

    def test_no_watchdog(self):
        wd = recovery.Watchdog(self.lines.append, self.runs.append, sysfs=os.path.join(self.root, "none"))
        self.assertFalse(wd.arm())
        self.assertIn("no hardware watchdog", self.lines[-1])

    def test_recovery_context(self):
        d = FakeDevices(self.root)
        proc_sys(self.root, {"kernel.panic": "0"})
        ks = recovery.KernelSettings(os.path.join(self.root, "run", "s.json"), self.lines.append, proc_sys=self.root,
                                     machinecheck=fakes.fake_machinecheck(self.root))
        with self.assertRaises(RuntimeError):
            with recovery.Recovery(d.watchdog(self.lines, self.runs), ks):
                self.assertEqual(read(self.root, "kernel.panic"), "10")
                raise RuntimeError("the series failed")
        self.assertEqual(read(self.root, "kernel.panic"), "0")
        self.assertEqual(d.written(), b"V")

    def test_a_failure_while_the_settings_are_applied_takes_them_back(self):
        d = FakeDevices(self.root)
        proc_sys(self.root, {"kernel.panic": "0"})
        ks = recovery.KernelSettings(os.path.join(self.root, "run", "s.json"), self.lines.append, proc_sys=self.root,
                                     machinecheck=fakes.fake_machinecheck(self.root))
        wd = d.watchdog(self.lines, self.runs)
        with mock.patch.object(ks, "_apply_intervals", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            with self.assertRaises(OSError), recovery.Recovery(wd, ks):
                self.fail("not reached")
        self.assertEqual(read(self.root, "kernel.panic"), "0")     # it was 10 when the failure came
        self.assertIsNone(wd.fd)
        self.assertEqual(self.runs, [])                            # the watchdog was never touched

    def test_an_interrupt_while_arming_disarms(self):
        """A SIGHUP or Ctrl-C (KeyboardInterrupt) inside arm(), after the device was opened: the watchdog is closed
        with the magic close, or the machine would reset 30 s after the process exits."""
        for where in ("ioctl", "log"):
            root = tempfile.mkdtemp()
            d = FakeDevices(root)
            proc_sys(root, {"kernel.panic": "0"})
            lines = []

            def log(msg, where=where, lines=lines):
                lines.append(msg)
                if where == "log" and "armed (" in msg:
                    raise KeyboardInterrupt

            def ioctl(fd, req, arg, where=where):
                if where == "ioctl":
                    raise KeyboardInterrupt
                return arg
            wd = recovery.Watchdog(log, self.runs.append, sysfs=d.sysfs, dev=d.dev, ioctl=ioctl, opener=d.opener)
            ks = recovery.KernelSettings(os.path.join(root, "run", "s.json"), lines.append, proc_sys=root,
                                         machinecheck=fakes.fake_machinecheck(root))
            with self.assertRaises(KeyboardInterrupt), recovery.Recovery(wd, ks):
                self.fail("not reached")
            self.assertIsNone(wd.fd, where)
            self.assertIsNone(wd._thread, where)
            self.assertTrue(d.written().endswith(b"V"), where)
            self.assertEqual(read(root, "kernel.panic"), "0")


class RecoveryTestReport(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()

    def test_reset_happened(self):
        system = self.ctx.system
        recovery.write_json_atomic(self.ctx.paths.recovery_test, {"schema": 1, "kind": "recovery-test",
                                                                  "boot": "old", "t": 0, "result": None})
        system.kernel_log = "kernel: x86/amd: Previous system reset reason [0x02000800]: hardware watchdog timer expired"
        self.assertIn("passed", recovery.recovery_test_report(self.ctx.paths, system))
        system.kernel_log = ""
        self.assertIn("restarted since the test", recovery.recovery_test_report(self.ctx.paths, system))
        system.boot = "old"
        self.assertIn("no reset yet", recovery.recovery_test_report(self.ctx.paths, system))

    def test_no_report(self):
        self.assertIsNone(recovery.recovery_test_report(self.ctx.paths, self.ctx.system))

    def test_an_interrupt_ends_the_test(self):
        """Ctrl-C: the watchdog is disarmed, or the machine would still reset, and `status` shows no test."""
        root = tempfile.mkdtemp()
        d = FakeDevices(root)
        wd = d.watchdog([], [])

        def out(*a, **k):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            recovery.recovery_test(self.ctx.paths, self.ctx.system, wd, lambda m: None, out=out)
        self.assertIsNone(wd.fd)
        self.assertEqual(d.written(), b"V")
        self.assertIsNone(recovery.recovery_test_report(self.ctx.paths, self.ctx.system))

    def test_no_record_stays_of_a_test_that_did_not_end(self):
        """After the next ordinary reboot it would look like a result."""
        def fail(error):
            def f(*a, **k):
                raise error
            return f
        for error, where in ((KeyboardInterrupt(), "sync"), (BrokenPipeError(), "out"), (OSError("no"), "sleep")):
            d = FakeDevices(tempfile.mkdtemp())
            wd = d.watchdog([], [])
            out = fail(error) if where == "out" else lambda *a, **k: None
            with mock.patch.object(recovery.os, "sync", fail(error) if where == "sync" else lambda: None), \
                    mock.patch.object(self.ctx.system, "sleep", fail(error) if where == "sleep" else lambda s: None), \
                    self.assertRaises(type(error)):
                recovery.recovery_test(self.ctx.paths, self.ctx.system, wd, lambda m: None, out=out)
            self.assertIsNone(wd.fd, where)
            self.assertFalse(os.path.exists(self.ctx.paths.recovery_test), where)

    def test_the_record_stays_when_the_watchdog_cannot_be_disarmed(self):
        """The machine may still reset then, and the record says why."""
        wd = FakeDevices(tempfile.mkdtemp()).watchdog([], [])
        with mock.patch.object(wd, "disarm", side_effect=OSError("no")), self.assertRaises(OSError):
            recovery.recovery_test(self.ctx.paths, self.ctx.system, wd, lambda m: None,
                                   out=mock.Mock(side_effect=KeyboardInterrupt))
        self.assertIn("no reset yet", recovery.recovery_test_report(self.ctx.paths, self.ctx.system))

    def test_no_reset(self):
        """The watchdog was armed, and the machine still runs two minutes later: disarmed, and `status` says that it failed."""
        d, system = FakeDevices(tempfile.mkdtemp()), self.ctx.system
        wd = d.watchdog([], [])
        with mock.patch.object(recovery.time, "monotonic", system.time), \
                self.assertRaisesRegex(TuneError, "no reset within 120 s: the hardware watchdog does not reset this machine"):
            recovery.recovery_test(self.ctx.paths, system, wd, lambda m: None, out=lambda *a, **k: None)
        self.assertEqual(d.written(), b"V")
        self.assertIn("FAILED, no reset within 120 s", recovery.recovery_test_report(self.ctx.paths, system))

    def test_no_watchdog_fails_cleanly(self):
        wd = recovery.Watchdog(lambda m: None, lambda c: None, sysfs="/nonexistent")
        with self.assertRaises(TuneError):
            recovery.recovery_test(self.ctx.paths, self.ctx.system, wd, lambda m: None, out=lambda *a, **k: None)
        self.assertIn("FAILED", recovery.recovery_test_report(self.ctx.paths, self.ctx.system))


if __name__ == "__main__":
    unittest.main()
