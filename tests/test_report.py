# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""report.py: the archive for a hardware report: what is in it, and what must not be."""

import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import fakes
from gratwanderung_tune import cli, report, state

UUID = "0b7ad1c2-3344-5566-7788-99aabbccddee"


class Redaction(unittest.TestCase):
    def test_what_is_replaced(self):
        r = report.Redactor(["/home/ana", "/srv/people/bo/"], "workshop.example.org", keep="AMD Ryzen 5 9600X 6-Core Processor")
        for text, want in (
                ("log /home/ana/x.log", "log /home/USER/x.log"), ("/home/anastasia/x", "/home/anastasia/x"),
                ("/srv/people/bo/gw", "/home/USER/gw"), ("core ana is no path", "core ana is no path"),
                ("Dec 16 23:42:01 workshop kernel: mce", "Dec 16 23:42:01 HOST kernel: mce"), ("workshops", "workshops"),
                ("Dec 16 23:42:01 installer-name kernel: mce", "Dec 16 23:42:01 HOST kernel: mce"), ("on Workshop.", "on HOST."),
                (f"root=UUID={UUID}", "root=UUID=UUID"), ("link 00:1a:2b:3c:4d:5e up", "link MAC up"),
                ("from 192.168.1.20:22", "from IP:22"), ("ryzen_smu 0.1.7", "ryzen_smu 0.1.7"),
                ("13:09:02.123 +01:00:00 HB fmax=5.52GHz", "13:09:02.123 +01:00:00 HB fmax=5.52GHz")):
            self.assertEqual(r(text), want)

    def test_a_host_named_like_the_cpu(self):
        """The author's machine is called 9600X: the CPU's name must stay readable."""
        r = report.Redactor([], "9600X", keep="AMD Ryzen 5 9600X 6-Core Processor")
        self.assertEqual(r("AMD Ryzen 5 9600X 6-Core; Dec 16 9600X kernel: mce"),
                         "AMD Ryzen 5 9600X 6-Core; Dec 16 HOST kernel: mce")


class Report(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.lines = []
        self.app = cli.App(self.ctx, fakes.FakeTransport(lock=self.ctx.lock), out=self.lines.append)
        self.folder = tempfile.mkdtemp()
        os.makedirs(self.ctx.paths.logdir)
        for name, text in (("co.log", "2026-12-16 10:00:00 TEST core 0\n"), ("other.log", "x\n"),
                           ("20261216-100000-core0-storm.log", "14:00 HB\n14:01 DONE errors=0 (compute 0)\n"),
                           ("20261216-110000-core1-storm.log", "".join(f"line {i}\n" for i in range(100)))):
            with open(os.path.join(self.ctx.paths.logdir, name), "w") as f:
                f.write(text)
        state.write_json_atomic(self.ctx.paths.state("co"), {"boot": UUID})

    def make(self, *argv):
        with mock.patch.object(self.app, "status_text", return_value="the status"), \
                mock.patch.object(report, "home_folders", return_value=["/home/ana"]), \
                mock.patch.object(report.socket, "gethostname", return_value="workshop"), \
                mock.patch.object(cli.install, "find_binary", return_value="/opt/gratwanderung"):
            self.ctx.system.run_result["/opt/gratwanderung"] = (0, f"cmdline root={UUID} /home/ana\n")
            return self.app.command(cli.build_parser().parse_args(["report", *argv]))

    def test_what_is_in_it(self):
        self.ctx.system.root = False
        path = os.path.join(self.folder, "r.zip")
        self.assertEqual(self.make(path), 0)
        with zipfile.ZipFile(path) as z:
            files = {n.split("/", 1)[1]: z.read(n).decode() for n in z.namelist()}
        self.assertEqual(set(files), {"README.txt", "info.txt", "doctor.txt", "status.txt", "state/co.json", "logs/co.log",
                                      "runs/20261216-110000-core1-storm.log"})                # not the run that passed
        self.assertEqual(files["info.txt"], "cmdline root=UUID /home/USER\n")
        self.assertEqual(json.loads(files["state/co.json"])["boot"], "UUID")
        self.assertEqual(files["runs/20261216-110000-core1-storm.log"].splitlines(), [f"line {i}" for i in range(40, 100)])
        self.assertIn("Read it all the same before you send it", files["README.txt"])
        self.assertIn("Nothing was sent", self.lines[-1])
        self.assertTrue(files["doctor.txt"].strip())

    def test_an_existing_file_is_never_replaced(self):
        path = os.path.join(self.folder, "r.zip")
        with open(path, "w") as f:
            f.write("mine")
        with self.assertRaisesRegex(state.TuneError, "exists already"):
            self.make(path)
        with open(path) as f:
            self.assertEqual(f.read(), "mine")

    def test_nothing_has_run_yet(self):
        self.ctx = fakes.make_ctx()
        self.app.ctx = self.ctx
        self.assertEqual(self.make(os.path.join(self.folder, "r.zip")), 0)


if __name__ == "__main__":
    unittest.main()
