# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The self-install (the copies in /usr/local/lib/gratwanderung) and the one systemd unit."""

import os
import shutil
import zipapp

from .state import UNIT_NAME, TuneError

TUNER_NAME = "gratwanderung-tune"
ENGINE_NAME = "gratwanderung"
GPU_NAME = "gratwanderung-gpu"
# the service waits until the machine is up this long: the boot has settled then (a desktop has its login screen within 10 s)
BOOT_WAIT_S = 20


def unit_text(paths, python, inhibit="/usr/bin/systemd-inhibit"):
    tuner = f"{paths.lib}/{TUNER_NAME}"
    inhibit_args = '--what=sleep:idle --mode=block --who=gratwanderung-tune "--why=stability series running"'
    return f"""# Written by gratwanderung-tune while a series is active; removed when it ends (stop, done, uninstall).
[Unit]
Description=gratwanderung-tune: unattended stability series (resumes after crashes)
After=multi-user.target
ConditionPathExists=!{paths.stopfile}

[Service]
Type=simple
ExecStartPre={python} -I {tuner} boot-wait
ExecStart={inhibit} {inhibit_args} {python} -I {tuner} service
TimeoutStopSec=90
OOMScoreAdjust=-500

[Install]
WantedBy=multi-user.target
"""


class Systemd:
    def __init__(self, paths, system):
        self.paths = paths
        self.system = system

    def _ctl(self, *args, check=False):
        rc, _ = self.system.run(["systemctl", *args])
        if check and rc != 0:
            raise TuneError(f"systemctl {' '.join(args)} failed (exit {rc}); see: journalctl -u {UNIT_NAME}")
        return rc

    def install(self, python):
        inhibit = self.system.which("systemd-inhibit") or "/usr/bin/systemd-inhibit"
        os.makedirs(self.paths.unit_dir, exist_ok=True)
        tmp = self.paths.unit + ".tmp"
        with open(tmp, "w") as f:
            f.write(unit_text(self.paths, python, inhibit))
        os.chmod(tmp, 0o644)
        os.replace(tmp, self.paths.unit)
        self._ctl("daemon-reload", check=True)
        self._ctl("enable", UNIT_NAME, check=True)
        # On disk before the service writes its first CO value: a file system can hold new files in memory for half a minute
        # (btrfs commits every 30 s), and a crash in that time would lose them, so the search would not resume.
        os.sync()

    def restart(self):
        self._ctl("restart", UNIT_NAME, check=True)

    def stop(self):
        self._ctl("stop", UNIT_NAME)

    def is_active(self):
        return self._ctl("is-active", "-q", UNIT_NAME) == 0

    def remove(self):
        """Nothing of the series stays in /etc."""
        self._ctl("disable", UNIT_NAME)
        if os.path.exists(self.paths.unit):
            os.remove(self.paths.unit)
            self._ctl("daemon-reload")
        os.sync()                       # a removal lost in a crash would start the service again at boot


def preflight_problems(paths, system):
    """What stops a series from installing and starting its service, one sentence each. Checked before a start changes
    anything (on NixOS, for one, the unit folder is read-only)."""
    out = []
    if not os.path.isdir(paths.systemd_run):
        out.append("the series run as a systemd service, and systemd is not the init system here")
    elif not system.which("systemctl"):
        out.append("systemctl was not found, so the service cannot be started")
    for d in (paths.unit_dir, os.path.dirname(paths.lib)):
        if read_only(d):
            out.append(f"{d} is on a read-only file system (NixOS? an image-based distribution?), so the service "
                       f"cannot be installed")
    old = system.replaced_kernel()
    if old:
        out.append(f"a system update replaced the kernel that runs ({old}), so the drivers for the SMU and the watchdog cannot "
                   f"be loaded: restart the PC, then give the command again")
    return out


def read_only(path):
    """True when the folder, or the nearest one above it that exists, is on a read-only file system."""
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent
    try:
        return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    except OSError:
        return False


def tuner_origin():
    """('archive', path) when running from the zipapp, else ('source', the folder that holds the package)."""
    parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return ("archive" if os.path.isfile(parent) else "source"), parent


def home_dir():
    """The folder the tuner was started from: the zipapp's folder, or the repository root for the source tree."""
    kind, where = tuner_origin()
    return os.path.dirname(where)


def find_binary(name, paths):
    """Next to the tuner, then in the installed copy, then on PATH."""
    for d in (home_dir(), paths.lib):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return shutil.which(name)


def _copy_file(src, dst):
    if os.path.exists(dst) and os.path.samefile(src, dst):
        return
    tmp = dst + ".new"
    shutil.copy2(src, tmp)              # copy, then rename: works while the old copy is running
    os.chmod(tmp, 0o755)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, dst)


def install_files(paths, binaries):
    """binaries: {name: source path}."""
    os.makedirs(paths.lib, mode=0o755, exist_ok=True)
    kind, where = tuner_origin()
    dst = os.path.join(paths.lib, TUNER_NAME)
    if kind == "archive":
        _copy_file(where, dst)
    else:
        tmp = dst + ".new"
        zipapp.create_archive(where, tmp, interpreter="/usr/bin/env python3", main="gratwanderung_tune.cli:main",
                              filter=lambda p: "__pycache__" not in p.parts and p.parts[0] == "gratwanderung_tune")
        os.chmod(tmp, 0o755)
        os.replace(tmp, dst)
    for name, src in binaries.items():
        if src:
            _copy_file(src, os.path.join(paths.lib, name))
    os.sync()
