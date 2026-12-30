# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""What every series needs from its surroundings: the machine, the log, the stop flag, the heartbeat, and the
Context that holds them with the store and systemd."""

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

from .hardware import read_board, read_chassis_type
from .install import Systemd
from .state import Lock, Paths, Store


class Stopped(Exception):
    """A stop was requested (SIGTERM from `gratwanderung-tune stop`, systemd or shutdown)."""


class Heartbeat:
    """The main loop beats; the watchdog keep-alive feeds the hardware watchdog only while beats are recent.
    So a tuner that is stuck (in a wait that never returns) gets the reset a hang needs."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.last = clock()

    def beat(self):
        self.last = self.clock()

    def age(self):
        return self.clock() - self.last


def replaced_kernel(running, folder="/lib/modules"):
    """The running kernel's release when its modules are gone while another kernel's are there: a system update replaced it, and
    no driver can be loaded before a restart. Else None, also where the modules are kept elsewhere (NixOS)."""
    try:
        kernels = [n for n in os.listdir(folder) if os.path.exists(os.path.join(folder, n, "modules.dep"))]
    except OSError:
        return None
    return running if kernels and running not in kernels else None


class StopFlag:
    """Set by the SIGTERM handler, so a run that ends at the same moment is not taken as a crash."""

    def __init__(self):
        self.requested = False

    def request(self):
        self.requested = True


# ------------------------------------------------------------------ log


SYSTEM_PATH = ("/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin")

DATED = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ")          # how a line of a series log begins


class Log:
    """One line per event, with the time, printed and appended to the series' log with fdatasync."""

    def __init__(self, path, echo=True, clock=time.time):
        self.path = path
        self.echo = echo
        self.clock = clock

    def __call__(self, msg):
        """Never raises: a series logs in its error paths too, and a full or read-only disk must not stop the one
        that sets the CO back to 0."""
        line = time.strftime("%Y-%m-%d %H:%M:%S ", time.localtime(self.clock())) + msg
        echoed = False
        if self.echo:
            try:
                print(line, flush=True)
                echoed = True
            except OSError:
                self.echo = False       # the terminal is gone (a dropped SSH session): the file still gets it
        try:
            os.makedirs(os.path.dirname(self.path), mode=0o755, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
            try:
                os.write(fd, (line + "\n").encode())
                os.fdatasync(fd)
            finally:
                os.close(fd)
        except PermissionError:
            pass                        # not root: a read-only command has nothing to keep
        except OSError:
            if not echoed:              # under systemd stderr is the journal
                try:
                    print(line, file=sys.stderr, flush=True)
                except OSError:
                    pass

    def lines(self, since=None):
        """The lines of the log. since: the start of a series, as its state has it in `created` (a resume keeps it): then from
        the first line of that time on. A kind of series has one log for good, so the earlier ones stand before that line."""
        try:
            with open(self.path, errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            return []
        if since and DATED.match(since + " "):
            first = next((i for i, x in enumerate(lines) if DATED.match(x) and x[:len(since)] >= since), len(lines))
            return lines[first:]
        return lines

    def tail(self, n, since=None):
        return self.lines(since)[-n:] if n > 0 else []


# ------------------------------------------------------------------ the machine


class System:
    """Everything the series asks the running machine. Tests inject a fake with the same methods."""

    def boot_id(self):
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()

    def suspended_seconds(self):
        """Time spent in suspend since boot (BOOTTIME counts it, MONOTONIC does not)."""
        return time.clock_gettime(time.CLOCK_BOOTTIME) - time.clock_gettime(time.CLOCK_MONOTONIC)

    def time(self):
        return time.time()

    def sleep(self, seconds):
        time.sleep(seconds)

    def uptime(self):
        with open("/proc/uptime") as f:
            return float(f.read().split()[0])

    def is_root(self):
        return os.geteuid() == 0

    def run(self, cmd, timeout=60):
        """(exit code, stdout). A missing program gives 127, a timeout 124; never raises for those."""
        try:
            r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            return r.returncode, r.stdout
        except FileNotFoundError:
            return 127, ""
        except subprocess.TimeoutExpired:
            return 124, ""

    def kernel_log_this_boot(self):
        return self.run(["journalctl", "-k", "-b", "0", "--no-pager", "-q"], timeout=30)[1]

    def mem_available_gib(self):
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
        return 0.0

    def cpuinfo(self):
        with open("/proc/cpuinfo") as f:
            return f.read()

    def chassis_type(self):
        """The DMI chassis type (3 desktop, 10 notebook, ...), or None."""
        return read_chassis_type()

    def board(self):
        """The board and its BIOS (hardware.read_board)."""
        return read_board()

    def which(self, name):
        """A program on PATH or in the system folders (a user's PATH lacks /usr/sbin on Debian and openSUSE)."""
        return shutil.which(name, path=os.pathsep.join([os.environ.get("PATH", ""), *SYSTEM_PATH]))

    def replaced_kernel(self):
        return replaced_kernel(os.uname().release)

    def has_module(self, name):
        """True when a kernel module is installed for the running kernel or built in: from the kernel's module
        lists, else from modinfo (NixOS keeps the modules elsewhere)."""
        want = name.replace("-", "_")
        folder = f"/lib/modules/{os.uname().release}"
        for listing in ("modules.dep", "modules.builtin"):
            try:
                with open(os.path.join(folder, listing)) as f:
                    for line in f:
                        mod = os.path.basename(line.split(":", 1)[0].strip()).split(".ko")[0]
                        if mod.replace("-", "_") == want:
                            return True
            except OSError:
                continue
        return self.run([self.which("modinfo") or "modinfo", "-n", name])[0] == 0


@dataclass
class Context:
    """What every series needs from its surroundings. cli.py builds the real one; tests build fakes."""
    paths: Paths = field(default_factory=Paths)
    system: System = field(default_factory=System)
    systemd: Systemd | None = None
    stop: StopFlag = field(default_factory=StopFlag)
    echo: bool = True
    heartbeat: Heartbeat = field(default_factory=Heartbeat)

    def __post_init__(self):
        self.lock = Lock(self.paths.lock)
        self.store = Store(self.paths, self.lock, clock=self.system.time)
        if self.systemd is None:
            self.systemd = Systemd(self.paths, self.system)

    def log(self, kind):
        return Log(self.paths.log(kind), echo=self.echo, clock=self.system.time)

    def check_stop(self):
        self.heartbeat.beat()
        if self.stop.requested:
            raise Stopped("stop requested")

    def finish_service(self):
        """The series ended (done, aborted or halted): the unit goes away, nothing stays in /etc."""
        self.systemd.remove()
