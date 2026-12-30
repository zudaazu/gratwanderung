# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""For the tests that run the engine itself: where it is, whether it runs on this CPU, and a run with its log and status."""
import json
import os
import subprocess
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "gratwanderung")
UNIT = os.path.join(ROOT, os.environ.get("BUILD", "build"), "unit")


def runs_here(program):
    """True when the program is built and this CPU has what it needs: exit code 2 is the refusal of its CPU check. (--version
    would not tell: it works on every CPU.) A program that ends in any other way is broken, and its tests have to fail."""
    return os.access(program, os.X_OK) and subprocess.run([program, "--help"], check=False, capture_output=True).returncode != 2


needs_engine = unittest.skipUnless(runs_here(ENGINE), "gratwanderung is not built, or this CPU does not run it")
needs_unit = unittest.skipUnless(runs_here(UNIT), f"{UNIT} is not built (run `make check`), or this CPU does not run it")


class Run:
    """The engine, running in the background with plain output; wait() gives its results."""

    def __init__(self, *args, before=(), engine=ENGINE, stdout=subprocess.DEVNULL):
        """before: a command that starts the engine, for example systemd-run with its options."""
        self.folder = tempfile.TemporaryDirectory()
        self.log_file, self.status_file = (os.path.join(self.folder.name, name) for name in ("run.log", "run.status.json"))
        self.started = time.monotonic()
        self.process = subprocess.Popen([*before, engine, *args, "--plain", "--log", self.log_file, "--status", self.status_file],
                                        stdout=stdout, stderr=subprocess.DEVNULL)

    def status_now(self):
        """The status file, or None while there is none."""
        try:
            with open(self.status_file) as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def wait(self, timeout=60):
        """Sets code (the exit code), seconds, status (the last one), log (the text) and files (what the run left)."""
        try:
            self.code = self.process.wait(timeout)
        finally:
            self.process.kill()             # does nothing once it has ended
            self.process.wait()
        self.seconds = time.monotonic() - self.started
        self.status, self.files = self.status_now(), sorted(os.listdir(self.folder.name))
        with open(self.log_file) as f:
            self.log = f.read()
        self.folder.cleanup()
        return self

    def phases(self):
        """The texts of the PHASE lines."""
        return [line.split(" PHASE ", 1)[1] for line in self.log.splitlines() if " PHASE " in line]
