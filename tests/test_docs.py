# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The documents: every command they name is one that the tuner or the engine takes, and every link inside the repository leads
somewhere."""

import contextlib
import glob
import io
import os
import re
import shlex
import unittest

import fakes  # noqa: F401  (it puts tune/ on the path)
from gratwanderung_tune import cli, loads

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DOCS = [p for pattern in ("*.md", "docs/*.md", "docs/dev/*.md", ".github/ISSUE_TEMPLATE/*.yml")
        for p in sorted(glob.glob(os.path.join(ROOT, pattern))) if os.path.basename(p) != "RELEASE_PLAN.md"]
COMMAND = r"(?:sudo )?(?:\./|/usr/local/bin/)?gratwanderung-tune ([^`\n]+)"
ENGINE_COMMAND = r"(?m)(?:^ *|`)(?:sudo )?(?:\./|/usr/local/bin/)?gratwanderung ((?:cpu|ram|selftest|info)\b[^`\n]*)"


def read(path):
    with open(path) as f:
        return f.read()


class Docs(unittest.TestCase):
    def test_every_command_exists(self):
        seen = 0
        for path in DOCS:
            text = read(path)
            inline = re.findall("`" + COMMAND + "`", text)
            for found in inline + re.findall(r"(?m)^ *" + COMMAND, text):
                cmd = re.split(r"\s{2,}|\s[#>]", found.replace("[--watch]", "--watch"))[0].strip()
                if cmd in ("soc", "dram") or not re.match(r"-?[a-z]", cmd) or "…" in cmd:     # a name, or not a whole command
                    continue
                err = io.StringIO()
                with self.subTest(path=os.path.relpath(path, ROOT), cmd=cmd), contextlib.redirect_stderr(err), \
                        contextlib.redirect_stdout(io.StringIO()):
                    try:
                        cli.build_parser().parse_args(cli.fix_negative_values(shlex.split(cmd)))
                    except SystemExit as e:
                        self.assertFalse(e.code, err.getvalue()[-200:])
                seen += 1
        self.assertGreater(seen, 50)

    def test_every_command_of_the_engine_exists(self):
        """Read from src/options.cpp, so that it also runs where the engine is not built or does not run."""
        source = read(os.path.join(ROOT, "src", "options.cpp"))
        tests = {option: re.search(r'only\("([a-z ]+)"\)', rest) for option, rest in
                 re.findall(r'a == "(--[a-z-]+)"\) \{(.*?)(?=\} else)', source, re.S)}
        self.assertEqual((tests["--duration"][1], tests["--dimm-limit"][1], tests["--plain"]), ("cpu ram", "ram", None))
        seen = 0
        for path in DOCS:
            for cmd in re.findall(ENGINE_COMMAND, read(path)):
                words = re.split(r"\s{2,}|\s[#>&|]", cmd)[0].split()
                with self.subTest(path=os.path.relpath(path, ROOT), cmd=cmd):
                    for option in (w for w in words if w.startswith("--")):
                        self.assertIn(option, tests)
                        self.assertIn(words[0], tests[option][1].split() if tests[option] else ("cpu", "ram", "selftest"))
                seen += 1
        self.assertGreater(seen, 15)

    def test_every_link_leads_somewhere(self):
        for path in DOCS:
            for target, anchor in re.findall(r"\]\(([^)#\s]*)(?:#([^)]*))?\)", read(path)):
                if target.startswith("http"):
                    continue
                to = os.path.normpath(os.path.join(os.path.dirname(path), target)) if target else path
                with self.subTest(path=os.path.relpath(path, ROOT), link=target, anchor=anchor):
                    self.assertTrue(os.path.exists(to))
                    if anchor:
                        heads = [re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-")
                                 for h in re.findall(r"(?m)^#+ (.*)$", read(to))]
                        self.assertIn(anchor, heads)

    def test_the_guide_names_every_load(self):
        guide = read(os.path.join(ROOT, "docs", "SEARCHES.md"))
        for load in loads.LOADS:
            self.assertIn(f"`{load.name}`", guide)


if __name__ == "__main__":
    unittest.main()
