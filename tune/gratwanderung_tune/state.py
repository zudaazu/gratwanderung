# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""State files: paths, JSON written atomically, the one lock, the store, the schema, and the claim that only one series is
active. Library code raises exceptions; only cli.py turns them into messages and exit codes."""

import fcntl
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass

SCHEMA = 2                      # of every state file this package writes; checked on load
KINDS = ("co", "shaper", "soc", "dram", "rank")
UNIT_NAME = "gratwanderung-tune.service"


class TuneError(Exception):
    """An error the user has to act on. cli.py prints the text and exits with 1."""


class StateError(TuneError):
    """A state file that cannot be used (unreadable, other schema, other kind)."""


# ------------------------------------------------------------------ paths


@dataclass(frozen=True)
class Paths:
    lib: str = "/usr/local/lib/gratwanderung"
    var: str = "/var/lib/gratwanderung"
    archive: str = f"{var}/archive"
    lock: str = f"{var}/lock"
    stopfile: str = f"{var}/STOP"
    active: str = f"{var}/active.json"
    recovery_test: str = f"{var}/recovery-test.json"
    points: str = f"{var}/points.json"            # where the Curve Shaper's frequency points lie on this CPU (points.py)
    logdir: str = "/var/log/gratwanderung"
    run: str = "/run/gratwanderung"
    cpufreq_saved: str = f"{run}/cpufreq.json"
    co_written: str = f"{run}/co-written"
    sysctl_saved: str = f"{run}/sysctl.json"
    unit_dir: str = "/etc/systemd/system"
    unit: str = f"{unit_dir}/{UNIT_NAME}"
    systemd_run: str = "/run/systemd/system"      # exists while systemd is the init system
    machinecheck: str = "/sys/devices/system/machinecheck"   # the kernel's machine-check settings, one folder per CPU

    @classmethod
    def under(cls, root):
        """The same layout below another root (tests)."""
        return cls(**{k: os.path.join(root, getattr(cls, k).lstrip("/")) for k in cls.__dataclass_fields__})

    def state(self, kind):
        return f"{self.var}/{kind}.json"

    def log(self, kind):
        return f"{self.logdir}/{kind}.log"


# ------------------------------------------------------------------ files


def write_json_atomic(path, obj):
    """Write to a temp file, fsync, rename, fsync the folder: after a crash the file is the old or the new one."""
    write_bytes_atomic(path, json.dumps(obj, indent=1).encode())


def write_bytes_atomic(path, data):
    folder = os.path.dirname(path)
    os.makedirs(folder, mode=0o755, exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o644)
    try:
        while data:
            data = data[os.write(fd, data):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp, path)
    sync_folder(folder)


def sync_folder(folder):
    dfd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def note_co_write(paths, boot_id):
    """Notes that a CO value is written at runtime in this boot, for `curve verify`: with a Curve Shaper table in the BIOS,
    such values passed where the same ones entered in the BIOS failed within minutes (on one CPU, docs/METHOD.md), so a test
    after a write says nothing about what the BIOS will do alone."""
    if not co_written(paths, boot_id):
        write_bytes_atomic(paths.co_written, boot_id.encode())


def co_written(paths, boot_id):
    """True when note_co_write() was called in this boot. /run is empty after a reboot; the ID is for a file that outlived one."""
    return read_text(paths.co_written) == boot_id


def read_value(path):
    """What a small file says (a kernel setting, a sensor), without the space around it."""
    with open(path) as f:
        return f.read().strip()


def read_text(path):
    """As read_value(), but None when the file cannot be read."""
    try:
        return read_value(path)
    except (OSError, ValueError):
        return None


def write_value(path, value):
    """Writes a kernel setting."""
    with open(path, "w") as f:
        f.write(str(value))


def read_json(path):
    """The parsed file, or None if it does not exist. Raises StateError if it cannot be parsed."""
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise StateError(f"cannot read {path}: {e}") from e


class Lock:
    """One flock on one lock file around every state change and every SMU call. Re-entrant within the process: an SMU write
    and its read-back, or a load-change-save, nest."""

    def __init__(self, path):
        self.path = path
        self._fd = None
        self._depth = 0
        self._mutex = threading.RLock()

    def __enter__(self):
        self._mutex.acquire()
        try:
            if self._depth == 0:
                os.makedirs(os.path.dirname(self.path), mode=0o755, exist_ok=True)
                fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(fd)
                    raise
                self._fd = fd
            self._depth += 1
        except BaseException:
            self._mutex.release()
            raise
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
        self._mutex.release()
        return False

    @property
    def held(self):
        return self._depth > 0


class Store:
    """The state files: /var/lib/gratwanderung/KIND.json (KINDS), and active.json (the series the service runs)."""

    def __init__(self, paths, lock, clock=time.time, warn=None):
        self.paths = paths
        self.lock = lock
        self.clock = clock
        self.warn = warn or (lambda msg: print(f"gratwanderung-tune: {msg}", file=sys.stderr))

    def load(self, kind):
        """The state, or None without one. A file that does not parse falls back to the copy of the save before (X.json.bak);
        as root the broken file is then archived and the copy put in its place."""
        path = self.paths.state(kind)
        try:
            st = read_json(path)
        except StateError as e:
            st = self._previous(kind, e)
        if st is None:
            return None
        check_schema(st, path, kind)
        if kind == "shaper":
            fill_in_stage(st)
        return st

    def _previous(self, kind, error):
        path = self.paths.state(kind)
        try:
            with open(path + ".bak", "rb") as f:
                data = f.read()
            st = json.loads(data)
        except (OSError, ValueError):
            raise error from None
        kept = ""
        try:
            with self.lock:
                kept = self.archive(kind)
                write_bytes_atomic(path, data)
            kept = f"; the broken file is kept as {kept}"
        except OSError:
            pass                    # without root: read the copy, change nothing
        self.warn(f"{error}; using the copy of the save before ({path}.bak){kept}")
        return st

    def save(self, kind, st, new=False):
        """The file it replaces stays as X.json.bak. new: a new series, where an old copy would belong to the one it replaces."""
        st["schema"] = SCHEMA
        st["kind"] = kind
        path = self.paths.state(kind)
        with self.lock:
            if new:
                remove_quietly(path + ".bak")
            else:
                try:
                    with open(path, "rb") as f:
                        data = f.read()
                    json.loads(data)
                    write_bytes_atomic(path + ".bak", data)
                except FileNotFoundError:
                    pass
                except ValueError:
                    pass            # a broken file is no copy to fall back to
            write_json_atomic(path, st)

    def archive(self, kind):
        """Copies the state file of `kind` as it is to the archive folder. Returns the copy's path, or None without a file."""
        with self.lock:
            try:
                with open(self.paths.state(kind), "rb") as f:
                    data = f.read()
            except FileNotFoundError:
                return None
            try:
                phase = str(json.loads(data).get("phase"))
            except (ValueError, AttributeError):
                phase = "unreadable"
            phase = re.sub(r"[^a-z0-9]", "", phase.lower()) or "unknown"
            stamp = time.strftime("%Y-%m-%d-%H%M%S", time.localtime(self.clock()))
            base = f"{self.paths.archive}/{kind}-{stamp}-{phase}"
            path, n = base + ".json", 2
            while os.path.exists(path):
                path, n = f"{base}-{n}.json", n + 1
            write_bytes_atomic(path, data)
        return path

    def discard(self, kind):
        """Archives the state file of `kind`, then removes it with its copy. Returns the archived copy's path, or None."""
        with self.lock:
            path = self.archive(kind)
            if path:
                os.remove(self.paths.state(kind))
                remove_quietly(self.paths.state(kind) + ".bak")
                sync_folder(self.paths.var)
        return path

    def newest_archived(self):
        """(path, number of archived files) of the newest archived state, or (None, 0)."""
        try:
            names = [n for n in os.listdir(self.paths.archive) if n.endswith(".json")]
        except OSError:
            return None, 0
        if not names:
            return None, 0
        paths = [os.path.join(self.paths.archive, n) for n in names]
        return max(paths, key=lambda p: (os.path.getmtime(p), p)), len(paths)

    def active(self):
        a = read_json(self.paths.active)
        if a is None:
            return None
        check_schema(a, self.paths.active, "active")
        return a.get("series") if a.get("series") in KINDS else None

    def set_active(self, kind):
        with self.lock:
            write_json_atomic(self.paths.active, {"schema": SCHEMA, "kind": "active", "series": kind})

    def stopping(self):
        return os.path.exists(self.paths.stopfile)

    def set_stop(self, on):
        with self.lock:
            if on:
                os.makedirs(self.paths.var, mode=0o755, exist_ok=True)
                with open(self.paths.stopfile, "w"):
                    pass
            elif os.path.exists(self.paths.stopfile):
                os.remove(self.paths.stopfile)
            else:
                return
            sync_folder(self.paths.var)     # the unit starts only without this file: it must survive a crash


def remove_quietly(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def check_schema(st, path, kind):
    if not isinstance(st, dict):
        raise StateError(f"{path} is not a state file of this tool")
    if st.get("schema") != SCHEMA:
        raise StateError(f"{path} has schema {st.get('schema')!r}; this version reads schema {SCHEMA}. "
                         f"Start a new series with --fresh (the old file is replaced).")
    if st.get("kind") != kind:
        raise StateError(f"{path} holds a {st.get('kind')!r} state, not {kind!r}")


def fill_in_stage(st):
    """A Curve Shaper stage put back from the archive can be older than these fields: what its version took instead."""
    st.setdefault("live", False)                    # its search did not write the table
    st.setdefault("co_result", list(st["base"]))    # it raised no CO
    st.setdefault("co_tests", 3)                    # the CO search tests in High and Max (shaper_policy.HIGH)
    st["params"].setdefault("loads", ["switch", "veryshort", "storm"])
    st.setdefault("slope", None)                    # it had no window between Med and Max
    st["bandstate"] += [None] * (7 - len(st["bandstate"]))
    for bs in filter(None, st["bandstate"]):        # its tests of all cores, without those of the table
        failed = [{"value": v, "ok": False} for v, level, _ in bs.get("search", {}).get("tested", ()) if level == "allcore"]
        passed = [] if bs.get("allcore") is None else [{"value": bs["allcore"], "ok": True}]
        bs.setdefault("allcore_history", failed + passed)


def series_running(kind, st):
    """True while a series still has work to do (it may be paused by `stop`)."""
    if not st:
        return False
    if kind == "co":
        return st.get("phase") in ("search", "final")
    if kind == "shaper":
        return st.get("phase") in ("search", "table", "verify")
    return st.get("phase") == "active"


def claim_series(store, kind):
    """Only one series can be active. Another unfinished one blocks, unless it was stopped."""
    other = store.active()
    if other and other != kind and not store.stopping() and series_running(other, store.load(other)):
        raise TuneError(f"a {other} series is active; let it finish or stop it first (sudo gratwanderung-tune stop)")
    store.set_active(kind)
