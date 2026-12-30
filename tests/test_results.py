# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""results.py: `gratwanderung-tune results` lists every series, the archived ones too; `doctor` names the board."""

import json
import os
import unittest

import fakes
from gratwanderung_tune import cli, doctor, results


class Results(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.lines = []
        self.app = cli.App(self.ctx, fakes.FakeTransport(lock=self.ctx.lock), out=self.lines.append)
        self.ctx.system.root = False

    def put(self, name, **st):
        path = os.path.join(self.ctx.paths.var, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(json.dumps({"schema": 2, **st}) if st else "{ broken")

    def test_nothing_yet(self):
        self.assertEqual(self.app.cmd_results(None), 0)
        self.assertEqual(self.lines, ["no series yet"])

    def test_the_list(self):
        self.put("co.json", kind="co", phase="final", created="2026-12-25 09:29:41", crashes=1, reopened=[], result=None,
                 conditions={"bios": "4004", "memory": [5600, 5600]})
        self.put("archive/co-1.json", kind="co", phase="done", created="2026-12-22 08:33:52", crashes=2, reopened=[5],
                 result=[-20, 0, 1])
        self.put("archive/co-2.json", kind="co", phase="final", created="2026-12-12 01:55:47", crashes=8, note="halted: why")
        self.put("archive/shaper-1.json", kind="shaper", phase="done", created="2026-12-23 00:16:43", crashes=0,
                 result={"co": [-20, -24], "cs": [-16, -2]})
        self.put("archive/rank-1.json", kind="rank", phase="done", created="2026-12-13 01:12:43", crashes=11, tests=[1, 2])
        self.put("archive/soc-1.json", kind="soc", phase="done", created="2026-12-10 01:12:43",
                 steps=[{"mv": 1200, "ok": True}, {"mv": 1180, "ok": True}, {"mv": 1160, "ok": False}])
        self.put("archive/broken.json")
        self.put("archive/other.json", kind="something else")
        self.app.cmd_results(None)
        heads = [x for x in self.lines if x.startswith("2026")]
        self.assertEqual([h[:10] for h in heads],
                         ["2026-12-10", "2026-12-12", "2026-12-13", "2026-12-22", "2026-12-23", "2026-12-25"])
        self.assertIn("passed down to 1.180 V", heads[0])
        self.assertTrue(heads[1].endswith("CO search: no result"))
        self.assertEqual(heads[3], "2026-12-22 08:33  CO search, core(s) 5 again: CO [-20 0 +1]")
        self.assertIn("CO [-20 -24], Curve Shaper [-16 -2] (verified in the BIOS)", heads[4])
        self.assertIn("CO search, tests of all cores only: no result", heads[5])
        text = "\n".join(self.lines)
        self.assertRegex(text, "ended in phase final; 8 crashes.*halted: why")
        self.assertIn("    final; 1 crash; BIOS 4004, memory 2 x DDR5-5600", self.lines)          # under way: it did not end

    def test_every_kind_has_a_name(self):
        for kind in results.KINDS:
            self.assertTrue(results.what({"kind": kind}))


class Doctor(unittest.TestCase):
    def test_board_and_bios(self):
        system, seen = fakes.make_ctx().system, []
        doctor._check_board(lambda *line: seen.append(line), system)
        system.dmi = {"board": None, "bios": None, "date": None}
        doctor._check_board(lambda *line: seen.append(line), system)
        self.assertEqual(seen, [("ok", "board Fake Boards Inc. B650 TEST, BIOS 1001 of 01/02/2026"),
                                ("note", "board unknown, BIOS unknown")])


if __name__ == "__main__":
    unittest.main()
