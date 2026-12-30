# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`gratwanderung-tune report`: one zip file with what a hardware report needs. It changes nothing, sends nothing, and takes
out what names the user or the machine (Redactor)."""

import os
import pwd
import re
import socket
import time
import zipfile

from . import __version__
from .runlog import RUN_LOG
from .state import KINDS, TuneError

SERIES_LOGS = (*KINDS, "recovery")
RUN_LINES = 60                  # of the log of an engine run that did not end without an error: its last lines,
RUNS = 300                      # of at most this many runs, the newest ones
TAIL_BYTES = 64 * 1024

README = """\
A report of gratwanderung-tune {version}, {date}.

info.txt      the CPU, its cores, the sensors, memory and watchdog (gratwanderung info)
doctor.txt    what the searches need and found
status.txt    the state and the results of every search
newcpu.txt    only with --new-cpu: what the SMU says of the cores, with the raw readings
state/        the same as files: every test with its value and its result
logs/         the logs of the searches
runs/         the last lines of every engine run that failed, crashed or was stopped

Home folders, the host name, UUIDs, and MAC and IPv4 addresses are replaced. Read it all the same before you send it.
"""


class Redactor:
    PATTERNS = ((re.compile(r"(?<=\d\d:\d\d:\d\d )[\w.-]+(?= kernel:)"), "HOST"),       # in the kernel's log, whatever its name
                (re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I), "UUID"),
                (re.compile(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", re.I), "MAC"),
                (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "IP"))

    def __init__(self, homes, host, keep=""):
        """homes: the home folders of the people with an account here. A user name is replaced there only: as a word it could
        be one of the report's own. keep: a text that must stay readable (the CPU's name): a host name inside it is replaced
        in the kernel's log lines only."""
        self.rules = [(re.compile(re.escape(h.rstrip("/")) + r"(?![\w.-])"), "/home/USER") for h in homes if len(h) > 2]
        for name in dict.fromkeys((host, host.split(".")[0])):
            if len(name) > 1:
                where = r"(?= kernel:)" if name.lower() in keep.lower() else r"(?![\w-])"
                self.rules.append((re.compile(rf"(?<![\w-]){re.escape(name)}{where}", re.I), "HOST"))
        self.rules += self.PATTERNS

    def __call__(self, text):
        for rx, name in self.rules:
            text = rx.sub(name, text)
        return text


def home_folders():
    return sorted({p.pw_dir for p in pwd.getpwall() if 1000 <= p.pw_uid < 60000})


def read_tail(path, limit=TAIL_BYTES):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - limit))
        return f.read().decode(errors="replace")


def failed_runs(logdir):
    """(name, its last lines) of the engine runs whose log does not end with a result without errors, the newest first."""
    try:
        names = sorted((n for n in os.listdir(logdir) if RUN_LOG.fullmatch(n)), reverse=True)
    except OSError:
        return []
    out = []
    for name in names:
        try:
            text = read_tail(os.path.join(logdir, name))
        except OSError:
            continue
        if " DONE errors=0 " not in text:
            out.append((name, "\n".join(text.splitlines()[-RUN_LINES:]) + "\n"))
            if len(out) == RUNS:
                break
    return out


def collect(paths, info, doctor, status, new_cpu=None):
    """[(name in the archive, text)]. info, doctor, status: the outputs of these commands; new_cpu: newcpu.read."""
    out = [("info.txt", info), ("doctor.txt", doctor), ("status.txt", status)]
    if new_cpu:
        out.append(("newcpu.txt", new_cpu))
    for folder, sub, pick in ((paths.var, "state", lambda n: n.endswith(".json")),
                              (paths.logdir, "logs", lambda n: n.removesuffix(".log") in SERIES_LOGS and n.endswith(".log"))):
        try:
            names = sorted(n for n in os.listdir(folder) if pick(n))
        except OSError:
            continue
        for n in names:
            try:
                with open(os.path.join(folder, n), errors="replace") as f:
                    out.append((f"{sub}/{n}", f.read()))
            except OSError:
                out.append((f"{sub}/{n}", "could not be read (run the report as root)\n"))
    return out + [(f"runs/{n}", text) for n, text in failed_runs(paths.logdir)]


def exists_already(path):
    return TuneError(f"{path} exists already; give another name: gratwanderung-tune report FILE.zip")


def write(path, files, redact, now):
    """Writes the archive, as the user who called sudo. Never over an existing file."""
    folder = "gratwanderung-report"
    files = [("README.txt", README.format(version=__version__, date=time.strftime("%Y-%m-%d", time.localtime(now)))), *files]
    try:
        with open(path, "xb") as f, zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
            for name, text in files:
                z.writestr(f"{folder}/{redact(name)}", redact(text))
        if os.geteuid() == 0 and os.environ.get("SUDO_UID", "").isdigit() and os.environ.get("SUDO_GID", "").isdigit():
            os.chown(path, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    except FileExistsError:
        raise exists_already(path) from None
    except OSError as e:
        raise TuneError(f"cannot write {path}: {e}") from e


def make(paths, path, now, info, doctor, status, cpu_name, new_cpu=None):
    """Collects and writes the report. Returns its path and the number of files in it."""
    path = path or time.strftime("gratwanderung-report-%Y%m%d-%H%M%S.zip", time.localtime(now))
    files = collect(paths, info, doctor, status, new_cpu)
    write(path, files, Redactor(home_folders(), socket.gethostname(), keep=cpu_name), now)
    return os.path.abspath(path), len(files) + 1

