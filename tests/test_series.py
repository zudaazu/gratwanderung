# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""state.py, runtime.py, install.py: state schema, atomic writes, the lock, crash accounting by boot ID, suspend
detection, one active series, the unit."""

import contextlib
import errno
import fcntl
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import context, install, runtime, state
from gratwanderung_tune.state import Lock, Paths, StateError, TuneError


class TemporaryFiles(unittest.TestCase):
    """The tests leave nothing in /tmp (fakes.own_tempdir)."""
    CODE = ("import fakes, os, sys, tempfile\n"
            "made = [tempfile.mkdtemp(), fakes.make_ctx().paths.state('co')]\n"
            "print(tempfile.gettempdir(), *made)\n"
            "sys.stdout.flush()\n"
            "pid = os.fork()\n"
            "if pid == 0: sys.exit()\n"                                     # a child that ends must not take it away
            "os.waitpid(pid, 0)\n"
            "print(os.path.isdir(made[0]))\n")

    def test_the_folder_of_a_run_goes_when_the_run_ends(self):
        for end in ("", "raise KeyboardInterrupt", "sys.exit(1)"):
            p = subprocess.run([sys.executable, "-c", self.CODE + end], cwd=os.path.dirname(os.path.abspath(__file__)),
                               capture_output=True, text=True, timeout=60, check=False)
            (root, *made), kept = (line.split() for line in p.stdout.splitlines())
            self.assertIn("gw-tests-", os.path.basename(root))
            self.assertTrue(all(x.startswith(root + "/") for x in made), made)
            self.assertEqual((kept, os.path.exists(root)), (["True"], False), (end, p.stderr))


class StateFiles(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()

    def test_round_trip_and_schema(self):
        self.ctx.store.save("co", {"phase": "search"})
        st = self.ctx.store.load("co")
        self.assertEqual((st["schema"], st["kind"], st["phase"]), (state.SCHEMA, "co", "search"))
        self.assertFalse(os.path.exists(self.ctx.paths.state("co") + ".tmp"))
        self.assertEqual(os.stat(self.ctx.paths.state("co")).st_mode & 0o777, 0o644)   # `status` runs without root

    def test_other_schema_is_refused(self):
        path = self.ctx.paths.state("co")
        state.write_json_atomic(path, {"schema": 1, "kind": "co"})         # before the Curve Shaper stage
        with self.assertRaisesRegex(StateError, "schema 1.*--fresh"):
            self.ctx.store.load("co")
        state.write_json_atomic(path, {"version": 1, "phase": "search"})         # no state file of this tool
        with self.assertRaises(StateError):
            self.ctx.store.load("co")

    def test_other_kind_is_refused(self):
        state.write_json_atomic(self.ctx.paths.state("soc"), {"schema": state.SCHEMA, "kind": "dram"})
        with self.assertRaisesRegex(StateError, "holds a"):
            self.ctx.store.load("soc")

    def test_unreadable(self):
        os.makedirs(self.ctx.paths.var, exist_ok=True)
        with open(self.ctx.paths.state("dram"), "w") as f:
            f.write("{broken")
        with self.assertRaises(StateError):
            self.ctx.store.load("dram")
        self.assertIsNone(self.ctx.store.load("soc"))

    def test_the_save_before_is_kept_and_used(self):
        store, path = self.ctx.store, self.ctx.paths.state("co")
        warned = []
        store.warn = warned.append
        store.save("co", {"phase": "search", "n": 1})
        self.assertFalse(os.path.exists(path + ".bak"))
        store.save("co", {"phase": "search", "n": 2})
        with open(path, "w") as f:
            f.write('{"schema": 2, "kind": "co", "ph')                     # a write that did not complete
        self.assertEqual(store.load("co")["n"], 1)
        self.assertIn("using the copy of the save before", warned[0])
        self.assertEqual(store.load("co")["n"], 1)                          # put back in place (as root)
        archived = os.listdir(self.ctx.paths.archive)
        self.assertEqual(len(archived), 1)
        self.assertTrue(archived[0].endswith("-unreadable.json"))
        store.save("co", {"phase": "search"}, new=True)                     # a new series: no old copy
        self.assertFalse(os.path.exists(path + ".bak"))
        with open(path, "w") as f:
            f.write("{broken")
        with self.assertRaises(StateError):
            store.load("co")

    def test_paths_under(self):
        p = Paths.under("/tmp/x")
        self.assertEqual(p.state("co"), "/tmp/x/var/lib/gratwanderung/co.json")
        self.assertEqual(p.unit, "/tmp/x/etc/systemd/system/gratwanderung-tune.service")
        self.assertEqual(Paths().lib, "/usr/local/lib/gratwanderung")


class LockTest(unittest.TestCase):
    def test_reentrant_and_exclusive(self):
        path = tempfile.mkdtemp() + "/lock"
        lock = Lock(path)
        other = os.open(path, os.O_RDWR | os.O_CREAT)
        try:
            with lock:
                with lock:
                    self.assertTrue(lock.held)
                    with self.assertRaises(BlockingIOError):   # another process (open file) cannot take it
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertTrue(lock.held)
            self.assertFalse(lock.held)
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)     # free again
            fcntl.flock(other, fcntl.LOCK_UN)
        finally:
            os.close(other)

    def test_every_state_change_takes_the_lock(self):
        paths = Paths.under(tempfile.mkdtemp())

        class Recording(Lock):
            entered = 0

            def __enter__(self):
                Recording.entered += 1
                return super().__enter__()
        store = state.Store(paths, Recording(paths.lock))
        store.save("co", {"phase": "search"})
        store.set_active("co")
        store.set_stop(True)
        self.assertEqual(Recording.entered, 3)
        fd = os.open(paths.lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)        # and none of them left it held
        finally:
            os.close(fd)


class CrashAccounting(unittest.TestCase):
    def test_take_crash(self):
        st = {"testing": {"mv": 1200, "boot": "a"}}
        self.assertIsNone(runtime.take_crash(st, "a"))              # same boot: still running
        self.assertIsNotNone(st["testing"])
        t = runtime.take_crash(st, "b")                              # new boot: it crashed
        self.assertEqual(t["mv"], 1200)
        self.assertIsNone(st["testing"])
        self.assertIsNone(runtime.take_crash({"testing": None}, "b"))

    def test_boot_log_hint(self):
        system = fakes.FakeSystem()
        system.kernel_log = ("Dec 06 kernel: x86/amd: Previous system reset reason [0x02000800]: "
                             "hardware watchdog timer expired\n"
                             "Dec 06 kernel: usb 1-1: new device\n"
                             "Dec 06 kernel: mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 1\n")
        lines = []
        hint = runtime.boot_log_hint(system, lines.append)
        self.assertIn("hardware watchdog timer expired", hint)
        self.assertIn("CPU 4: Machine Check", hint)
        self.assertNotIn("usb", hint)
        self.assertEqual(len(lines), 2)
        system.kernel_log = ""
        self.assertEqual(runtime.boot_log_hint(system, lines.append), "")

    def test_crash_core(self):
        """The core the boot log after a crash names: a per-core machine check's, if they name one core only; none
        for a shared bank or for several cores (after a hang every core may log a watchdog timeout); else the CPU a
        line mentions, as before."""
        st = {"cpus": fakes.CORES_9600X}
        reason = "Dec 11 kernel: x86/amd: Previous system reset reason [0x08000800]: data fabric sync flood event"
        core = fakes.mce_lines(9, "Decode Unit", corrected=False, prefix="Dec 11 kernel: ")
        self.assertEqual(runtime.crash_core(st, [reason] + core), (3, True))
        self.assertEqual(runtime.crash_core(st, fakes.mce_lines(9, "L3 Cache") + core), (3, True))
        self.assertEqual(runtime.crash_core(st, core + fakes.mce_lines(3, "Execution Unit")), (3, True))   # siblings
        every = [line for cpu in range(12) for line in fakes.mce_lines(cpu, "Execution Unit", corrected=False)]
        self.assertEqual(runtime.crash_core(st, every), (None, False))
        self.assertEqual(runtime.crash_core(st, fakes.mce_lines(9, "Coherent Station", corrected=False)), (None, False))
        self.assertEqual(runtime.crash_core(st, ["Dec 11 kernel: mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 1"]),
                         (4, False))                                    # no IPID: the bank is not known
        self.assertEqual(runtime.crash_core(st, [reason]), (None, False))
        # a slow poll: a corrected machine check may be minutes old and names no core; an uncorrected one does
        self.assertEqual(runtime.crash_core(st, fakes.mce_lines(9), slow_poll=True), (None, False))
        self.assertEqual(runtime.crash_core(st, core, slow_poll=True), (3, True))

    def test_suspend(self):
        system = fakes.FakeSystem()
        w = runtime.SuspendWatch(system)
        system.suspended += 3
        self.assertIsNone(w.problem())
        system.suspended += 10
        self.assertIn("suspended for 13 s", w.problem())


class OneSeries(unittest.TestCase):
    def test_claim(self):
        ctx = fakes.make_ctx()
        store = ctx.store
        state.claim_series(store, "co")
        store.save("co", {"phase": "search"})
        with self.assertRaisesRegex(TuneError, "co series is active"):
            state.claim_series(store, "soc")
        state.claim_series(store, "co")                            # the same one: fine
        store.set_stop(True)                                        # stopped: another may start
        state.claim_series(store, "soc")
        self.assertEqual(store.active(), "soc")
        store.set_stop(False)
        store.save("soc", {"phase": "done"})
        state.claim_series(store, "dram")                          # a finished one does not block
        self.assertEqual(store.active(), "dram")

    def test_running(self):
        self.assertTrue(state.series_running("co", {"phase": "final"}))
        self.assertFalse(state.series_running("co", {"phase": "aborted"}))
        self.assertTrue(state.series_running("dram", {"phase": "active"}))
        self.assertFalse(state.series_running("soc", None))


class Unit(unittest.TestCase):
    def test_unit_text(self):
        p = Paths()
        text = install.unit_text(p, "/usr/bin/python3")
        for want in ("OOMScoreAdjust=-500", "TimeoutStopSec=90", "ConditionPathExists=!/var/lib/gratwanderung/STOP",
                     "ExecStartPre=/usr/bin/python3 -I /usr/local/lib/gratwanderung/gratwanderung-tune boot-wait",
                     "/usr/local/lib/gratwanderung/gratwanderung-tune service", "WantedBy=multi-user.target",
                     '"--why=stability series running"'):
            self.assertIn(want, text)

    def test_install_and_remove(self):
        ctx = fakes.make_ctx()
        sd = install.Systemd(ctx.paths, ctx.system)
        sd.install("/usr/bin/python3")
        self.assertTrue(os.path.exists(ctx.paths.unit))
        self.assertIn(["systemctl", "enable", install.UNIT_NAME], ctx.system.runs)
        sd.remove()
        self.assertFalse(os.path.exists(ctx.paths.unit))
        self.assertIn(["systemctl", "disable", install.UNIT_NAME], ctx.system.runs)
        ctx.system.run_result["systemctl"] = (1, "")
        with self.assertRaises(TuneError):
            sd.restart()

    def test_install_and_remove_sync(self):
        """The enable and the removal reach the disk at once: a crash right after must not undo them."""
        ctx = fakes.make_ctx()
        sd = install.Systemd(ctx.paths, ctx.system)
        events = []
        run = ctx.system.run
        ctx.system.run = lambda cmd, timeout=60: (events.append(cmd[1]), run(cmd, timeout))[1]
        with mock.patch("os.sync", lambda: events.append("sync")):
            sd.install("/usr/bin/python3")
            self.assertEqual(events, ["daemon-reload", "enable", "sync"])
            events.clear()
            sd.remove()
            self.assertEqual(events, ["disable", "daemon-reload", "sync"])

    def test_the_stop_file_is_synced(self):
        """The unit starts only without the stop file: its creation and removal survive a crash."""
        ctx = fakes.make_ctx()
        with mock.patch.object(state, "sync_folder") as sync:
            ctx.store.set_stop(True)
            ctx.store.set_stop(False)
            self.assertEqual([c.args for c in sync.call_args_list], [(ctx.paths.var,)] * 2)
            ctx.store.set_stop(False)                       # nothing to remove: nothing to sync
            self.assertEqual(sync.call_count, 2)

    def test_install_files_builds_the_zipapp(self):
        ctx = fakes.make_ctx()
        exe = os.path.join(tempfile.mkdtemp(), "gratwanderung")
        with open(exe, "w") as f:
            f.write("#!/bin/sh\n")
        install.install_files(ctx.paths, {"gratwanderung": exe, "gratwanderung-gpu": None})
        tuner = os.path.join(ctx.paths.lib, "gratwanderung-tune")
        self.assertTrue(os.access(tuner, os.X_OK))
        import zipfile
        names = zipfile.ZipFile(tuner).namelist()
        self.assertIn("gratwanderung_tune/cli.py", names)
        self.assertIn("__main__.py", names)
        self.assertFalse(any("__pycache__" in n for n in names))
        self.assertTrue(os.access(os.path.join(ctx.paths.lib, "gratwanderung"), os.X_OK))
        self.assertFalse(os.path.exists(os.path.join(ctx.paths.lib, "gratwanderung-gpu")))


class Files(unittest.TestCase):
    def test_atomic_write(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "sub", "x.json")
        state.write_json_atomic(p, {"a": 1})
        state.write_json_atomic(p, {"a": 2})
        with open(p) as f:
            self.assertEqual(json.load(f), {"a": 2})
        self.assertEqual(os.listdir(os.path.dirname(p)), ["x.json"])

    def test_log(self):
        d = tempfile.mkdtemp()
        log = context.Log(os.path.join(d, "co.log"), echo=False, clock=lambda: 0)
        log("one")
        log("two")
        self.assertEqual([x.split(" ", 2)[2] for x in log.tail(5)], ["one", "two"])

    def test_a_log_that_cannot_be_written_does_not_raise(self):
        """A full or read-only disk: the line goes to stderr (the journal), and the series goes on to its error
        path, which sets the CO back to 0."""
        d = tempfile.mkdtemp()
        log = context.Log(os.path.join(d, "co.log"), echo=False, clock=lambda: 0)
        for e in (OSError(errno.ENOSPC, "No space left on device"), OSError(errno.EIO, "I/O error"),
                  OSError(errno.EROFS, "Read-only file system")):
            with mock.patch("os.fdatasync", side_effect=e), contextlib.redirect_stderr(io.StringIO()) as err:
                log("three")
            self.assertTrue(err.getvalue().endswith(" three\n"), e)


if __name__ == "__main__":
    unittest.main()
