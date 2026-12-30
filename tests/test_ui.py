# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The full-screen display on a real (pseudo) terminal: it must fit the window, and the terminal must be back
to normal on every way out (q, Ctrl-C, SIGTERM, a crash). Through a pipe the output must be plain lines.

The engine runs its idle phase without memory under test here, so these tests put no load on the machine.
"""
import fcntl
import json
import os
import pty
import re
import resource
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
import unittest

import fakes  # noqa: F401  (puts tune/ on the path)
from gratwanderung_tune import smu
from real_engine import ENGINE, needs_engine

ENTER, LEAVE = b"\x1b[?1049h", b"\x1b[?1049l"
ANSI = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]")


class Terminal:
    """The engine on a pseudo-terminal of a given size."""

    def __init__(self, args, cols=80, rows=24, lang="C.UTF-8", term="xterm"):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "test.log")
        self.out = b""
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.environ.update({"TERM": term, "LANG": lang, "LC_ALL": lang})
            os.environ.pop("NO_COLOR", None)
            try:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))    # the crash test must not leave a core dump
                fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
                os.execv(ENGINE, [ENGINE] + args + ["--log", self.log])
            finally:
                os._exit(127)

    def resize(self, cols, rows):
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def read_until(self, what, seconds=10):
        """Reads until `what` shows up after the current end of the output."""
        start, end = len(self.out), time.monotonic() + seconds
        while what not in self.out[start:]:
            left = end - time.monotonic()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                raise AssertionError(f"{what!r} did not come within {seconds} s; got {self.out[start:][-300:]!r}")
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                data = b""
            if not data:
                raise AssertionError(f"the engine ended before {what!r}; got {self.out[-300:]!r}")
            self.out += data

    def wait_for_line_mode(self, seconds=10):
        """Waits until the terminal takes whole lines again, as a shell left it: the engine has given it back."""
        end = time.monotonic() + seconds
        while not termios.tcgetattr(self.fd)[3] & termios.ICANON:
            if time.monotonic() > end:
                raise AssertionError(f"the terminal did not get its own settings back within {seconds} s")
            time.sleep(0.002)

    def frames(self, count):
        """Waits for `count` more complete frames (each ends with "clear to the end of the screen")."""
        for _ in range(count):
            self.read_until(b"\x1b[J")

    def send(self, data):
        os.write(self.fd, data)

    def finish(self, seconds=15):
        """Reads the rest and returns the exit status as subprocess does (negative = signal)."""
        end = time.monotonic() + seconds
        status = None
        while time.monotonic() < end:
            if select.select([self.fd], [], [], 0.05)[0]:
                try:
                    data = os.read(self.fd, 65536)
                except OSError:
                    data = b""
                self.out += data
            done, st = os.waitpid(self.pid, os.WNOHANG)
            if done:
                status = st
                break
        if status is None:
            os.kill(self.pid, signal.SIGKILL)
            os.waitpid(self.pid, 0)
            raise AssertionError("the engine did not end")
        while select.select([self.fd], [], [], 0.2)[0]:     # what is still in the terminal's buffer
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                break
            if not data:
                break
            self.out += data
        self.lflag_after = termios.tcgetattr(self.fd)[3]
        os.close(self.fd)
        try:
            with open(self.log, "rb") as f:
                self.log_text = f.read()
        except OSError:
            self.log_text = b""
        self.tmp.cleanup()
        return -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)

    def last_frame(self):
        """The lines of the last complete frame, without escape sequences."""
        body = self.out.split(LEAVE)[0]
        frame = body.split(b"\x1b[H")[-1] if body.endswith(b"\x1b[J") else body.split(b"\x1b[H")[-2]
        # the engine ends its lines with CR LF and the terminal turns the LF into CR LF again
        return [ANSI.sub(b"", ln).rstrip(b"\r").decode("utf-8") for ln in frame.split(b"\n")]


IDLE = ["cpu", "--phases", "idle", "--mem", "0", "--duration", "60s"]


@needs_engine
class Display(unittest.TestCase):
    def assert_terminal_restored(self, t):
        self.assertIn(ENTER, t.out)
        self.assertIn(LEAVE, t.out)
        self.assertLess(t.out.rindex(ENTER), t.out.rindex(LEAVE), "the alternate screen was left open")
        self.assertIn(b"\x1b[?25h", t.out, "the cursor stayed hidden")
        self.assertTrue(t.lflag_after & termios.ICANON and t.lflag_after & termios.ECHO, "the terminal stayed in raw mode")

    def test_q_stops_and_leaves_the_result_on_the_normal_screen(self):
        t = Terminal(IDLE)
        t.frames(1)
        t.send(b"q")
        self.assertEqual(t.finish(), 3)                     # stopped before --duration ended
        self.assert_terminal_restored(t)
        after = t.out[t.out.rindex(LEAVE):]
        self.assertIn(b"DONE errors=0", after)              # the summary is not only on the alternate screen
        self.assertIn(b"log: ", after)

    def test_ctrl_c(self):
        t = Terminal(IDLE)
        t.frames(1)
        t.send(b"\x03")
        self.assertEqual(t.finish(), 3)
        self.assert_terminal_restored(t)

    def test_sigterm(self):
        t = Terminal(IDLE)
        t.frames(1)
        os.kill(t.pid, signal.SIGTERM)
        self.assertEqual(t.finish(), 3)
        self.assert_terminal_restored(t)

    def test_crash_restores_the_terminal(self):
        t = Terminal(IDLE)
        t.frames(1)
        os.kill(t.pid, signal.SIGSEGV)
        self.assertEqual(t.finish(), -signal.SIGSEGV)
        self.assert_terminal_restored(t)
        self.assertIn(b"ENGINE CRASHED", t.out[t.out.rindex(LEAVE):])

    def test_sigquit_stops_like_ctrl_c(self):
        t = Terminal(IDLE)
        t.frames(1)
        os.kill(t.pid, signal.SIGQUIT)
        self.assertEqual(t.finish(), 3)
        self.assert_terminal_restored(t)

    def test_ctrl_z_leaves_the_screen_and_fg_comes_back(self):
        t = Terminal(IDLE)
        t.frames(1)
        # The engine is the leader of its own session here, an orphaned process group: the kernel does not stop
        # it, but the handler must still give the terminal back, and SIGCONT must bring the display back.
        os.kill(t.pid, signal.SIGTSTP)
        t.read_until(LEAVE)
        # A shell continues a job only after it has stopped. Nothing stops here, so wait for the last thing the engine does
        # for the stop: a SIGCONT between its two steps would be answered first, and the terminal would end in line mode.
        t.wait_for_line_mode()
        os.kill(t.pid, signal.SIGCONT)
        t.read_until(ENTER)
        t.frames(1)
        t.send(b"q")
        self.assertEqual(t.finish(), 3)
        self.assert_terminal_restored(t)

    def test_ctrl_s_does_not_stop_the_display(self):
        t = Terminal(IDLE)
        t.frames(1)
        t.send(b"\x13")                                    # Ctrl-S: XOFF, unless the display turned it off
        t.frames(2)
        t.send(b"q")
        self.assertEqual(t.finish(), 3)

    def test_a_setup_error_stays_on_the_screen_and_in_the_log(self):
        t = Terminal(["ram", "--mem", "100000", "--duration", "60s"])
        self.assertEqual(t.finish(), 2)
        self.assertIn(b"more than the available memory", t.out[t.out.rindex(LEAVE):])
        self.assertIn(b"cannot start: --mem 100000.0 GiB is more than the available memory", t.log_text)

    def test_dumb_terminal_gets_plain_lines(self):
        t = Terminal(["cpu", "--phases", "idle", "--mem", "0", "--duration", "2s"], term="dumb")
        self.assertEqual(t.finish(), 0)
        self.assertNotIn(b"\x1b[", t.out)
        self.assertIn(b"DONE errors=0", t.out)

    def test_end_of_duration(self):
        t = Terminal(["cpu", "--phases", "idle", "--mem", "0", "--duration", "2s"])
        self.assertEqual(t.finish(), 0)
        self.assert_terminal_restored(t)

    def check_frame(self, t, cols, rows, boxed):
        lines = t.last_frame()
        self.assertLessEqual(len(lines), rows)
        for ln in lines:
            self.assertLessEqual(len(ln), cols, ln)
        self.assertIn("Gratwanderung cpu", lines[0])
        self.assertEqual(lines[0].startswith("┌"), boxed)
        if boxed:
            self.assertEqual({len(ln) for ln in lines}, {min(cols, 100)}, "the box has ragged sides")
            self.assertTrue(lines[-1].startswith("└ q = stop"))
            text = "\n".join(lines)
            # A CPU with two CCDs has two tables of cores, 4 rows more: below 20 rows the totals and the events have no room.
            most = ("├ totals", "├ events") if rows >= 20 else ()
            for want in ("phase  idle", "├ cores", "core  ", "load  ", "GHz   ", "errors", *most):
                self.assertIn(want, text)

    def test_a_core_has_its_number_in_the_machine(self):
        """A test of one core shows that core's number, as the PHASE lines and the tuner count the cores: not 0 for the
        first core of the test."""
        cpu = max(os.sched_getaffinity(0))
        number = next((k for k, cpus in enumerate(smu.linux_cores()) if cpu in cpus), 0)
        if number == 0:
            self.skipTest("needs a second core, and core ids in sysfs")
        t = Terminal(["cpu", "--phases", "idle", "--mem", "0", "--duration", "2s", "--cpus", str(cpu)])
        t.frames(1)
        row = next(ln for ln in t.last_frame() if "core  " in ln)
        self.assertEqual(row.strip("│ ").split(), ["core", str(number)])
        self.assertEqual(t.finish(), 0)

    def test_sizes(self):
        for cols, rows, boxed in ((80, 24, True), (120, 40, True), (50, 12, False), (60, 16, True), (60, 20, True),
                                  (59, 30, False)):
            with self.subTest(cols=cols, rows=rows):
                t = Terminal(IDLE, cols, rows)
                t.frames(2)
                self.check_frame(t, cols, rows, boxed)
                t.send(b"q")
                self.assertEqual(t.finish(), 3)

    def test_resize_while_running(self):
        t = Terminal(IDLE, 80, 24)
        t.frames(2)                                         # the first frame is drawn before the first phase starts
        self.check_frame(t, 80, 24, True)
        t.resize(120, 40)
        t.frames(2)                                         # the size is read for every frame
        self.check_frame(t, 120, 40, True)
        t.resize(50, 12)
        t.frames(2)
        self.check_frame(t, 50, 12, False)
        t.send(b"q")
        self.assertEqual(t.finish(), 3)
        self.assert_terminal_restored(t)

    def test_ascii_without_a_utf8_locale(self):
        t = Terminal(IDLE, lang="C")
        t.frames(2)
        frame = t.out.split(b"\x1b[H")[-1]
        self.assertTrue(all(b < 0x80 for b in frame), "non-ASCII bytes in a C locale")
        self.assertIn(b"+ Gratwanderung cpu", frame)
        t.send(b"q")
        t.finish()

    def test_plain_on_a_terminal(self):
        t = Terminal(["cpu", "--phases", "idle", "--mem", "0", "--duration", "2s", "--plain"])
        self.assertEqual(t.finish(), 0)
        self.assertNotIn(b"\x1b[", t.out)
        self.assertIn(b"DONE errors=0", t.out)

    def test_plain_through_a_pipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([ENGINE, "cpu", "--phases", "idle", "--mem", "0", "--duration", "2s", "--log", tmp + "/x.log"],
                               check=False, capture_output=True, env={**os.environ, "TERM": "xterm"})
        self.assertEqual(r.returncode, 0)
        self.assertNotIn(b"\x1b[", r.stdout)
        self.assertIn(b"DONE errors=0", r.stdout)
        self.assertRegex(r.stdout.decode(), r"gratwanderung \S+  test=cpu")


@needs_engine
class PlainOutput(unittest.TestCase):
    def test_no_arguments_gives_a_short_usage(self):
        r = subprocess.run([ENGINE], check=False, capture_output=True)
        self.assertEqual(r.returncode, 2)
        self.assertEqual(r.stdout, b"")
        self.assertEqual(len(r.stderr.decode().splitlines()), 2)
        self.assertTrue(r.stderr.startswith(b"usage: gratwanderung"))

    def test_a_short_run_says_it_proves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([ENGINE, "cpu", "--phases", "idle", "--mem", "0", "--duration", "2s", "--log", tmp + "/x.log"],
                               check=False, capture_output=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn(b"proves nothing about stability", r.stdout)

    def test_output_that_nobody_reads_does_not_stop_the_test(self):
        # A pipe of 4 KiB, full before the engine starts and never read: the heartbeats cannot be written, but the
        # status file must go on and the run must end on time.
        rfd, wfd = os.pipe()
        try:
            fcntl.fcntl(wfd, fcntl.F_SETPIPE_SZ, 4096)
            fcntl.fcntl(wfd, fcntl.F_SETFL, os.O_NONBLOCK)
            try:
                while True:
                    os.write(wfd, b"x" * 512)
            except BlockingIOError:
                pass
            fcntl.fcntl(wfd, fcntl.F_SETFL, 0)
            with tempfile.TemporaryDirectory() as tmp:
                status = os.path.join(tmp, "s.json")
                p = subprocess.Popen([ENGINE, "cpu", "--phases", "idle", "--mem", "0", "--duration", "6s", "--plain",
                                      "--log", tmp + "/x.log", "--status", status], stdout=wfd, stderr=subprocess.DEVNULL)
                try:
                    self.assertEqual(p.wait(timeout=20), 0)
                finally:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
                with open(status) as f:
                    st = json.load(f)
                self.assertEqual(st["state"], "done")
                self.assertGreaterEqual(st["elapsed_s"], 5)
                with open(tmp + "/x.log", "rb") as f:
                    self.assertIn(b"DONE errors=0", f.read())
        finally:
            os.close(rfd)
            os.close(wfd)


if __name__ == "__main__":
    unittest.main()
