# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""watch.py: the screen of `status --watch`: its frame, the keys that scroll it, and the log it shows."""

import io
import os
import re
import termios
import time
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import cli, watch


class Watch(fakes.AppTest):
    def framed(self, sections, log, cols=80, rows=24, view=watch.AT_START, style=None, **more):
        if sections and isinstance(sections[0], str):
            sections = [watch.Section("", sections)]
        style = watch.Style(color=False) if style is None else style
        return watch.frame("Gratwanderung tune: CO search", "12:00:00", sections, log, cols, rows, view, style, **more)

    def frame(self, sections, log, cols=80, rows=24, top=0, style=None):
        """(the lines, the first line of the sections that is shown, the highest there is)."""
        shown, view, reach = self.framed(sections, log, cols, rows, watch.View(top), style)
        return shown, view.top, reach.last

    def test_frame_never_scrolls_or_wraps(self):
        """From the field (2026-12-13): a status longer than the window scrolled, one more copy every 2 s."""
        body = [f"line {i} " + "x" * 200 for i in range(40)]
        log = [f"entry {i}" for i in range(20)]
        for cols, rows in ((80, 24), (200, 70), (317, 60), (40, 10), (20, 3), (100, 45), (59, 30), (60, 16)):
            for view in (watch.AT_START, watch.View(7, 3), watch.View(10_000, 10_000, False)):
                for style in (watch.Style(), watch.Style(utf8=False, color=False)):
                    shown, at, reach = self.framed(body, log, cols, rows, view, style)
                    self.assertLessEqual(len(shown), max(rows, 4), (cols, rows))
                    self.assertLessEqual(max(len(re.sub("\x1b\\[[0-9;]*m", "", x)) for x in shown), cols)
                    self.assertFalse(any("\n" in x for x in shown))
                    self.assertEqual(at.top, min(view.top, reach.last))
                    self.assertIn("Gratwanderung tune: CO search"[:cols], shown[0])
                    if cols >= 60 and rows >= 16:                                             # a box with straight sides
                        self.assertEqual({len(x) for x in shown}, {cols}, (cols, rows, view))
        shown, _, last = self.frame(body, log)
        self.assertEqual([x[2:10].strip() for x in shown[-5:-1]], ["entry 16", "entry 17", "entry 18", "entry 19"])   # the newest
        self.assertEqual(len(shown), 24)
        self.assertEqual([x[2:5] for x in shown].count("ent"), 8)                             # the log: two fifths of the window
        # a part that is not shown whole says where it is in the line that heads it: the sections in the top line
        self.assertRegex(shown[0], "^┌ Gratwanderung tune: CO search ─+ lines 1-13 of 120 ── 12:00:00 ┐$")
        self.assertEqual(shown[-1], "└ q = close   ↑ ↓ PgUp PgDn Home End = scroll the log   Tab = the upper part ──┘")
        self.assertEqual(last, 107)
        tall, _, _ = self.frame(body[:3], [f"entry {i}" for i in range(60)], 80, 60)          # room: the log takes it
        self.assertEqual(([x[2:5] for x in tall].count("ent"), tall[-2][2:10]), (watch.LOG_MAX, "entry 59"))
        shown, at, last = self.frame(["a"], log[:2], top=5)                                   # all fits: no scrolling
        self.assertEqual((at, last), (0, 0))
        self.assertRegex(shown[0], "^┌ Gratwanderung tune: CO search ─+ 12:00:00 ┐$")
        self.assertEqual([x.rstrip("─┐┤┘│ ") for x in shown[1:]], ["│ a", "├ log", "│ entry 0", "│ entry 1", "└ q = close"])
        self.assertEqual({len(x) for x in shown}, {80})                                       # a box with straight sides

    def test_frame_looks_like_the_display_of_the_engine(self):
        """Sections with their names in a rule, errors in red, and plain characters without a UTF-8 locale."""
        sections = [watch.Section("", ["search   crashes 2"]), watch.Section("test", [watch.Row("44 % done", bar=0.44)]),
                    watch.Section("cores", ["  core  pass", watch.Row("     3  none", bad=True)]), watch.Section("empty", [])]
        log = ["12:00:01 PASS core 1 at -29", "12:00:02 FAIL core 2 at -23: gratwanderung crashed"]
        shown, _, _ = self.frame(sections, log, style=watch.Style())
        self.assertEqual([x[:9] for x in shown], ["┌ Gratwan", "│ search ", "├ test ──", "│ ███████", "├ cores ─", "│   core ",
                                                  "│ \x1b[1;31m", "├ empty ─", "├ log ───", "│ 12:00:0", "│ \x1b[1;31m",
                                                  "└ q = clo"])
        self.assertIn("████████▓░░░░░░░░░░░ 44 %     44 % done", shown[3])              # 8.8 cells: the ninth in a shade
        self.assertTrue(shown[6].endswith("\x1b[0m │"))                                        # the frame itself stays plain
        plain, _, _ = self.frame(sections, log, style=watch.Style(utf8=False, color=False))
        self.assertEqual([x[:9] for x in plain], ["+ Gratwan", "| search ", "+ test --", "| #######", "+ cores -", "|   core ",
                                                  "|      3 ", "+ empty -", "+ log ---", "| 12:00:0", "| 12:00:0", "+ q = clo"])
        self.assertFalse(any(ord(c) > 127 or c == "\x1b" for x in plain for c in x))
        self.assertEqual(plain[3][:26], "| ########=........... 44 ")
        # the lines of a plain `status` as sections, for the series without a layout of their own
        self.assertEqual(watch.sections_from_lines(["VSOC series (active):", "  started today", "", "  1.20 V  pass",
                                                    "  1.19 V  FAIL", "\nfailures:", "  core 0 at -25: crashed", "", "",
                                                    "failures per minute (the hardest load first)", "  load    fail/min",
                                                    "    storm     0.06", "", "Next: 1.21 V"]),
                         [watch.Section("", ["VSOC series (active):", "  started today"]),     # the first one has no name
                          watch.Section("", ["  1.20 V  pass", "  1.19 V  FAIL"]),
                          watch.Section("failures", ["core 0 at -25: crashed"]),
                          watch.Section("failures per minute (the hardest load first)", ["load    fail/min", "  storm     0.06"]),
                          watch.Section("", ["Next: 1.21 V"])])
        self.assertEqual(watch.plain_lines(sections[:3]), ["search   crashes 2", "", "test:", "  44 %   44 % done", "", "cores:",
                                                           "    core  pass", "       3  none"])
        self.assertEqual(watch.style_of({"LANG": "de_CH.UTF-8"}), watch.Style(True, True))
        self.assertEqual(watch.style_of({"LANG": "de_CH.UTF-8", "LC_ALL": "C", "NO_COLOR": "1"}), watch.Style(False, False))

    def test_the_bar_moves_in_parts_of_a_cell(self):
        """From the field (2026-12-22): with cells that are full or empty the bar moved in steps of 5 %. The cell at the
        front is a shade, not a block that fills a part of it: the rest of such a cell is black on a dark terminal."""
        def bar(share, style):
            row = self.frame([watch.Section("", [watch.Row("x", bar=share)])], [], style=style)[0][1]
            return row[2:2 + watch.BAR]
        for style, steps in ((watch.Style(color=False), 3), (watch.Style(utf8=False, color=False), 3)):
            bars = [bar(i / (watch.BAR * steps), style) for i in range(watch.BAR * steps + 1)]
            self.assertEqual(len(set(bars)), watch.BAR * steps + 1)                        # every step looks different
            self.assertEqual({len(x) for x in bars}, {watch.BAR})                            # and the bar keeps its length
        self.assertEqual([bar(x, watch.Style(color=False)) for x in (0, 0.5, 0.52, 0.54, 1, 7)],
                         ["░" * 20, "█" * 10 + "░" * 10, "█" * 10 + "▒" + "░" * 9, "█" * 10 + "▓" + "░" * 9, "█" * 20, "█" * 20])
        self.assertEqual([bar(x, watch.Style(utf8=False, color=False)) for x in (0, 0.5, 0.52, 0.54, 1)],
                         ["." * 20, "#" * 10 + "." * 10, "#" * 10 + "-" + "." * 9, "#" * 10 + "=" + "." * 9, "#" * 20])
        self.assertFalse(set("".join(watch.UTF8.part)) & set("▏▎▍▌▋▊▉"))                    # white and grey only

    def test_a_small_window_gets_the_lines_without_the_frame(self):
        """Under 60 columns or 16 rows, as for the engine's display: every row cut to the window, and it still scrolls."""
        body = [f"line {i} " + "x" * 80 for i in range(30)]
        shown, top, last = self.frame([watch.Section("cores", body)], ["entry"], 40, 10, 3)
        self.assertEqual(shown[0], "Gratwanderung tune: CO search  12:00:00")
        self.assertEqual(shown[1][:8] + shown[1][-1], "line 2 x…")
        self.assertEqual((shown[-1], top, last, len(shown)), ("q = close   lines 4-11 of 31", 3, 23, 10))
        self.assertEqual(self.frame([watch.Section("cores", body)], [], 40, 10, 0)[0][1], "cores:")

    def test_the_cpu_model_in_the_top_line(self):
        """Before the clock, so that a picture of the screen says which CPU the values belong to. In a window too narrow for
        all of the top line the model goes first, then the place in the sections, the clock last."""
        def top(cols, rows=24, body=("a",), right=("AMD Ryzen 9 9950X", "12:00:00")):
            return watch.frame("Gratwanderung tune: CO search", right, [watch.Section("", list(body))], [], cols, rows,
                               watch.AT_START, watch.Style(color=False))[0][0]
        self.assertRegex(top(80), "^┌ Gratwanderung tune: CO search ─+ AMD Ryzen 9 9950X ── 12:00:00 ┐$")
        long = [f"line {i}" for i in range(60)]
        self.assertRegex(top(90, body=long),
                         "^┌ Gratwanderung tune: CO search ─+ AMD Ryzen 9 9950X ── lines 1-22 of 60 ── 12:00:00 ┐$")
        self.assertRegex(top(70, body=long), "^┌ Gratwanderung tune: CO search ─+ lines 1-22 of 60 ── 12:00:00 ┐$")
        self.assertRegex(top(60), "^┌ Gratwanderung tune: CO search ─+ 12:00:00 ┐$")
        self.assertEqual(top(40, 10), "Gratwanderung tune: CO search  12:00:00")            # no frame: the clock alone
        self.assertEqual({len(top(cols)) for cols in range(60, 120)}, set(range(60, 120)))  # always the window's width
        self.assertRegex(top(80, right=("", "12:00:00")), "^┌ Gratwanderung tune: CO search ─+ 12:00:00 ┐$")   # no name known
        self.assertEqual(top(80, right="12:00:00"), top(80, right=("", "12:00:00")))        # one text, as before

    def test_watch_names_the_cpu(self):
        """`status --watch` reads the name once, from the kernel, without its "6-Core Processor". Without a name the top
        line has the clock alone, and nothing fails."""
        self.new_co_search()
        frames, _ = self.watched([[]], ("Gratwanderung tune: CO search", [watch.Section("", ["a"])], []))
        self.assertRegex(frames[0][0], "^┌ Gratwanderung tune: CO search ─+ AMD Ryzen 5 9600X ── \\d\\d:\\d\\d:\\d\\d ┐$")
        self.ctx.system.cpuinfo_text = fakes.cpuinfo("AMD Ryzen 9 9950X 16-Core Processor")
        self.assertEqual(self.app.cpu_model(), "AMD Ryzen 5 9600X")                        # read once: a CPU does not change
        for text in ("", "processor\t: 0\ncpu family\t: 26\nmodel\t\t: 68\n\n"):          # unreadable, and without a name
            self.setUp()
            self.new_co_search()
            self.ctx.system.cpuinfo_text = text
            frames, _ = self.watched([[]], ("Gratwanderung tune: CO search", [watch.Section("", ["a"])], []))
            self.assertRegex(frames[0][0], "^┌ Gratwanderung tune: CO search ─+ \\d\\d:\\d\\d:\\d\\d ┐$")

    def test_scrolling_reaches_every_line(self):
        body, log = [f"line {i}" for i in range(50)], ["entry"]
        seen, top = set(), 0
        while True:
            shown, top, last = self.frame(body, log, top=top)
            self.assertEqual([x[2:7] for x in shown[-3:-1]], ["log ─", "entry"])            # the log stays where it is
            seen |= {x[2:].rstrip(" │") for x in shown if x.startswith("│ line ")}
            if top == last:
                break
            top = watch.scrolled(top, ["pgdn"], last, 12)
        self.assertEqual(seen, set(body))
        self.assertIn(f"─ lines {last + 1}-50 of 50 ── 12:00:00 ┐", shown[0])
        self.assertTrue(shown[-1].startswith("└ q = close   ↑ ↓ PgUp PgDn Home End = scroll ─"))   # all of the log is shown
        for keys, want in ((["up"], 0), (["down", "down"], 2), (["end"], last), (["end", "down"], last),
                           (["end", "up"], last - 1), (["pgdn", "pgup", "pgup"], 0), (["end", "home"], 0), (["quit"], 0)):
            self.assertEqual(watch.scrolled(0, keys, last, 12), want, keys)

    def test_keys(self):
        """From a terminal: every key at once and not shown, its settings back at the end; nothing else is a key."""
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        before = termios.tcgetattr(slave)
        with os.fdopen(slave) as stdin, mock.patch.object(cli.sys, "stdin", stdin), \
                mock.patch.object(cli.os, "tcgetpgrp", return_value=os.getpgrp()):
            with watch.Keys() as keys:
                self.assertFalse(termios.tcgetattr(slave)[3] & (termios.ICANON | termios.ECHO))
                self.assertTrue(termios.tcgetattr(slave)[3] & termios.ISIG)                  # Ctrl-C ends it
                self.assertEqual(keys.wait(0), [])
                os.write(master, b"\x1b[B\x1b[Bx\x1bOA\x1b[6~\x1b[5~\x1b[H\x1b[4~\x1b[C\x1b")
                self.assertEqual(keys.wait(5), ["down", "down", "up", "pgdn", "pgup", "home", "end"])
                os.write(master, b"\x1b[Bq")                                                   # q closes, as in the engine
                self.assertEqual(keys.wait(5), ["down", "quit"])
                os.write(master, b"\t\x1b[Z\x1b[1q\x1b[AQ")                                     # Tab, also with Shift; a q in a
                self.assertEqual(keys.wait(5), ["tab", "tab", "up", "quit"])                   # sequence is no key
            self.assertEqual(termios.tcgetattr(slave), before)
        with mock.patch.object(cli.sys, "stdin", io.StringIO()), mock.patch.object(cli.time, "sleep") as sleep:
            with watch.Keys() as keys:                                                         # no terminal: it only waits
                self.assertEqual(keys.wait(2), [])
            sleep.assert_called_once_with(2)

    def test_keys_when_the_terminal_goes_away(self):
        r, w = os.pipe()
        self.addCleanup(os.close, r)
        keys = watch.Keys()
        keys.fd = r
        os.close(w)
        self.assertEqual((keys.wait(5), keys.fd), ([], None))                                # and no busy loop after it

    def test_frame_wraps_a_long_row(self):
        """From the field (2026-12-16): the end of a long row, with the temperature of a band, was cut off."""
        row = "   core 2: " + " ".join(f"-{i}ok(long)" for i in range(10, 22)) + "  max Tctl 97 °C"
        table = watch.Row("     0  0,6  done   " + " ".join(f"-{i}X" for i in range(10, 40)), hang=19)
        shown, _, _ = self.frame([row, "short", table, watch.Row("y" * 90, cut=True)], ["entry"], 60)
        text = [x[2:-2] for x in shown]
        self.assertEqual(text[1][:11], "   core 2: ")
        self.assertEqual(" ".join(" ".join(text[1:text.index("short".ljust(56))]).split()), " ".join(row.split()))
        self.assertTrue(all(x.startswith(" " * 7) and x[7] != " " for x in text[2:text.index("short".ljust(56))]))
        rest = text[text.index("short".ljust(56)) + 1:]
        more = rest[1:rest.index("y" * 55 + "…")]
        self.assertTrue(len(more) > 2 and all(x.startswith(" " * 19 + "-") for x in more))      # under the first value
        self.assertEqual(" ".join(" ".join(rest[:1 + len(more)]).split()), " ".join(table.text.split()))

    def test_the_log_wraps_a_long_entry(self):
        """From the field (2026-12-24): the end of a long entry, with the values under test, was cut off, and the frame stayed
        at 140 columns in a wider window. The entry goes on under its text, all of it as red as its first line."""
        said = "FINAL check failed with [-20 -24 -14 -28 -34 -34]: " + " ".join(f"word{i}" for i in range(20))
        log = ["12-24 22:10:18 " + said, "22:10:19 " + said, "  goes on " + said, "22:10:20 short"]
        for cols in (60, 90, 141, 250):
            shown = self.framed(["a"], log, cols, 50, style=watch.Style())[0]
            rows = shown[3:-1]
            plain = [re.sub("\x1b\\[[0-9;]*m", "", x)[2:-2] for x in rows]
            self.assertEqual({len(x) for x in plain}, {cols - 4})
            self.assertEqual(" ".join(" ".join(plain).split()), " ".join(" ".join(log).split()))       # every word of it
            self.assertFalse(any("…" in x for x in plain))
            self.assertEqual([x.startswith("│ \x1b[1;31m") for x in rows], [True] * (len(rows) - 1) + [False])
            starts = [i for i, x in enumerate(plain) if x.startswith(("12-24", "22:10", "  goes"))]
            self.assertEqual(len(starts), 4)
            for first, end, hang in zip(starts, [*starts[1:], len(plain)], (15, 9, 6, 9), strict=True):
                self.assertTrue(all(x[:hang].isspace() and x[hang] != " " for x in plain[first + 1:end]), (cols, hang))
        self.assertEqual(len(rows), 4)                                                          # a wide window: one line each
        # the keys go through the lines of the screen, so every part of a long entry can be reached
        log = [f"22:10:{i:02d} " + " ".join(f"entry{i}w{j}" for j in range(40)) for i in range(30)]
        view, seen = watch.View(0, 0), set()
        while True:
            shown, view, reach = self.framed(["a"], log, view=view)
            seen |= {w for x in shown for w in x.split() if w.startswith("entry")}
            if view.log_top is None:
                break
            view = watch.moved(view, ["pgdn"], reach)
        self.assertEqual(seen, {f"entry{i}w{j}" for i in range(30) for j in range(40)})
        self.assertEqual(len([x for x in self.framed(["a"], log, log_rows=5)[0] if "entry" in x]), 5)   # -n: lines of the screen

    def test_watch_on_a_terminal(self):
        """The alternate screen, every frame drawn over the last one without a line end at its bottom, the terminal
        restored at the end; only the active series."""
        self.new_co_search()
        with mock.patch.object(cli.sys, "stdout") as out, mock.patch.object(cli.sys, "stdin", io.StringIO()), \
                mock.patch.object(cli.time, "sleep", side_effect=[None, KeyboardInterrupt]), \
                mock.patch.dict(os.environ, {"LC_ALL": "C.UTF-8"}), \
                mock.patch.object(watch.shutil, "get_terminal_size", return_value=os.terminal_size((90, 20))):
            # (the locale decides whether the frame is drawn with lines or with ASCII: watch.style_of)
            out.isatty.return_value = True
            parts = []
            self.app.out = lambda text, end="\n", flush=False: parts.append(text + end)
            self.assertEqual(self.app.cmd_status(cli.build_parser().parse_args(["status", "--watch"])), 0)
        self.assertEqual((parts[0], parts[-1]), ("\x1b[?1049h\x1b[?25l", "\x1b[?25h\x1b[?1049l"))
        self.assertEqual(len(parts), 4)
        for frame in parts[1:3]:
            self.assertTrue(frame.startswith("\x1b[H\x1b[K"))
            self.assertTrue(frame.split("\n")[-1].startswith("\x1b[J"))              # cleared before it is written
            self.assertFalse(any(x.endswith(("\x1b[K", "\x1b[J")) and len(x) > 6 for x in frame.split("\n")))
            self.assertLess(frame.count("\n"), 20)
            self.assertIn(" Gratwanderung tune: CO search ", frame.split("\n")[0])
            self.assertIn("│ core  cpus  pass  fail", frame)
            self.assertNotIn("== co", frame)

    def watched(self, keys, parts, *argv):
        """(the frames of a `status --watch` in a terminal of 90 x 24, each as its lines, the mock that read the status):
        after every frame the next of these key presses arrives, after the last one Ctrl-C."""
        pressed = iter([*keys, KeyboardInterrupt()])

        class FakeKeys(watch.Keys):
            def __enter__(self):
                self.fd, self.saved = 0, None
                return self

            def wait(self, seconds):
                k = next(pressed)
                if isinstance(k, BaseException):
                    raise k
                return k
        written = []
        self.app.out = lambda text, end="\n", flush=False: written.append(text + end)
        with mock.patch.object(watch, "Keys", FakeKeys), mock.patch.object(cli.sys, "stdout") as out, \
                mock.patch.object(self.app, "watch_parts", return_value=parts) as read, \
                mock.patch.object(watch.shutil, "get_terminal_size", return_value=os.terminal_size((90, 24))):
            out.isatty.return_value = True
            self.assertEqual(self.app.cmd_status(cli.build_parser().parse_args(["status", "--watch", *argv])), 0)
        return [re.sub("\x1b\\[[HJK]", "", x).split("\n") for x in written[1:-1]], read

    def test_watch_scrolls_with_the_keys(self):
        """A key moves the body at once, without reading the status again."""
        body = [f"line {i}" for i in range(60)]
        frames, read = self.watched([["down"], ["end"]], ("title", [watch.Section("", body)], []))
        self.assertEqual(read.call_count, 1)
        self.assertEqual([frame[1][2:9].strip() for frame in frames], ["line 0", "line 1", "line 38"])

    def test_watch_scrolls_the_log_with_the_keys(self):
        """From the field (2026-12-22): the screen showed the last lines of the log and no way to the ones before. The
        keys go through all of it; -n is the rows it gets, not what there is of it."""
        log = [f"entry {i}" for i in range(100)]
        parts = ("title", [watch.Section("", ["a"])], log)
        frames, read = self.watched([["up"], ["pgup"], ["home"], ["end"]], parts)
        self.assertEqual([(frame[3][2:10].strip(), frame[-2][2:10].strip()) for frame in frames],       # its first and last row
                         [("entry 80", "entry 99"), ("entry 79", "entry 98"), ("entry 60", "entry 79"), ("entry 0", "entry 19"),
                          ("entry 80", "entry 99")])
        self.assertEqual(read.call_count, 1)
        read.assert_called_with(log=True)
        frames, read = self.watched([["up"]], parts, "-n", "4")
        self.assertEqual([[x[2:10].strip() for x in frame[3:-1]] for frame in frames],
                         [["entry 96", "entry 97", "entry 98", "entry 99"], ["entry 95", "entry 96", "entry 97", "entry 98"]])
        frames, read = self.watched([], parts, "-n", "0")                                    # no log wanted: none read
        read.assert_called_with(log=False)

    def test_the_log_scrolls(self):
        """The log shows its newest lines and follows what is written, until a key moves it: then it stays on its lines,
        its rule says which they are, and End goes back to the newest."""
        log = [f"entry {i}" for i in range(100)]

        def entries(shown):
            return [int(x[8:12]) for x in shown if x.startswith("│ entry ")]
        shown, view, reach = self.framed(["a"], log)                                         # 80 x 24: 20 rows of the log
        self.assertEqual((entries(shown), view, reach), (list(range(80, 100)), watch.AT_START, watch.Reach(0, 80, 12, 19)))
        self.assertRegex(shown[2], "^├ log ─+┤$")                                            # at its end: as a log is
        self.assertTrue(shown[-1].startswith("└ q = close   ↑ ↓ PgUp PgDn Home End = scroll the log ─"))
        for keys, first in ((["up"], 79), (["up", "up", "down"], 79), (["pgup"], 61), (["home"], 0), (["home", "up"], 0),
                            (["home", "pgdn"], 19), (["up", "end"], 80), (["up", "down"], 80), (["down"], 80), (["tab"], 80)):
            moved = watch.moved(view, keys, reach)
            self.assertEqual(moved, watch.View(0, None if first == 80 else first), keys)
            self.assertEqual(entries(self.framed(["a"], log, view=moved)[0]), list(range(first, first + 20)), keys)
        back, longer = watch.moved(view, ["pgup"], reach), [*log, "entry 100", "entry 101"]
        shown, same, reach = self.framed(["a"], longer, view=back)
        self.assertEqual((entries(shown), same), (list(range(61, 81)), back))                # new lines do not move it
        self.assertRegex(shown[2], "^├ log ─+ lines 62-81 of 102 ┤$")
        shown, view, _ = self.framed(["a"], longer, view=watch.moved(same, ["end"], reach))
        self.assertEqual((entries(shown)[-1], view), (101, watch.AT_START))                  # at its end it follows again
        shown, view, _ = self.framed(["a"], log, 80, 40, watch.View(0, 79))                  # a taller window reaches the end
        self.assertEqual((entries(shown), view), (list(range(64, 100)), watch.AT_START))
        shown, _, reach = self.framed(["a"], log, log_rows=5)                                # -n: its rows
        self.assertEqual((entries(shown), reach.log_last), ([95, 96, 97, 98, 99], 95))
        for nothing in (self.framed(["a"], log, log_rows=0), self.framed(["a"], log[:5]), self.framed(["a"], log, 40, 10)):
            self.assertNotIn("scroll", nothing[0][-1])                                       # no log, or all of it is shown
            self.assertEqual((nothing[2].log_last, watch.moved(nothing[1], ["up"], nothing[2])), (0, watch.AT_START))
        red = self.framed(["a"], ["12:00:02 FAIL core 2 at -23", *log], view=watch.View(0, 0), style=watch.Style())[0]
        self.assertTrue(red[3].startswith("│ \x1b[1;31m12:00:02 FAIL"))                      # an old error is as red as a new one
        for line, bad in (("CRASH during the long test of all cores with [-20 -24]; boot log: watchdog", True),
                          ("FINAL check failed with [-20 -24]: CHILD COMPUTE ERROR", True),
                          ("end test: core 1 failed alone at -24; core 1 moves up by 1", True),
                          ("PASS all cores together at [-20 -24]", False), ("core(s) 4, 5 left", False)):
            self.assertEqual(bool(watch.LOG_BAD.search(line)), bad, line)

    def test_tab_changes_what_the_keys_scroll(self):
        """Where the sections do not fit either, the keys scroll the log, and the sections after Tab. The bottom line says
        which; where each part is stands in the line that heads it."""
        body, log = [f"line {i}" for i in range(50)], [f"entry {i}" for i in range(100)]
        shown, view, reach = self.framed(body, log)                          # 13 rows of the sections, 8 of the log
        self.assertEqual(reach, watch.Reach(37, 92, 12, 7))
        self.assertEqual(watch.moved(view, ["down", "pgup"], reach), watch.View(0, 85))
        tabbed = watch.moved(view, ["tab", "down", "pgdn"], reach)
        self.assertEqual(tabbed, watch.View(13, None, False))
        shown, view, reach = self.framed(body, log, view=tabbed)
        self.assertEqual(shown[-1], "└ q = close   ↑ ↓ PgUp PgDn Home End = scroll the upper part   Tab = the log ──┘")
        self.assertRegex(shown[0], "─ lines 14-26 of 50 ── 12:00:00 ┐$")
        self.assertEqual(shown[1][:10], "│ line 13 ")
        shown, view, reach = self.framed(body, log, view=watch.moved(view, ["tab", "up"], reach))
        self.assertEqual(view, watch.View(13, 91))
        self.assertRegex(shown[14], "^├ log ─+ lines 92-99 of 100 ┤$")
        self.assertIn("= scroll the log   Tab = the upper part ─", shown[-1])
        # one part alone has more lines than fit: the keys are its keys, and Tab changes nothing
        _, view, reach = self.framed(["a"], log)
        self.assertEqual(watch.moved(view, ["tab", "up"], reach), watch.View(0, 79))
        self.assertEqual(watch.moved(watch.View(0, None, False), ["up"], reach), watch.View(0, 79, False))
        _, view, reach = self.framed(body, log[:3])
        self.assertEqual(watch.moved(view, ["tab", "down"], reach), watch.View(1))
        # a narrow window: the name of a key that does not fit goes (the key works), and the place of the sections
        narrow = self.framed(body, log, 60)[0]
        self.assertTrue(narrow[-1].startswith("└ q = close   ↑ ↓ PgUp PgDn Home End = scroll the log ─"))
        self.assertRegex(narrow[0], "^┌ Gratwanderung tune: CO search ─+ 12:00:00 ┐$")
        self.assertEqual({len(x) for x in narrow}, {60})

    def test_the_log_begins_with_the_search_that_runs(self):
        """From the field (2026-12-23): a kind of search has one log for good, so the keys went on into the searches before.
        What the search logged before a crash or a stop stays: it keeps its start when it resumes."""
        self.new_co_search("2026-12-23 00:16:43")
        path = self.ctx.log("co").path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("2026-12-22 23:42:13 an earlier search\n  goes on\n2026-12-23 00:16:43 begins\n  goes on\n"
                    "2026-12-23 03:00:00 before the crash\n2026-12-23 03:01:00 resumed\n")
        want = ["12-23 00:16:43 begins", "  goes on", "12-23 03:00:00 before the crash", "12-23 03:01:00 resumed"]
        self.assertEqual(self.app.watch_parts()[2], want)
        self.assertEqual(self.app.status_text(50).split("\n")[-5:],
                         ["log:", *("  2026-" + x if x[0] != " " else "  " + x for x in want)])
        log = self.ctx.log("co")
        self.assertEqual(log.tail(1, "2026-12-23 00:16:43"), ["2026-12-23 03:01:00 resumed"])
        self.assertEqual(log.lines("2026-12-24 00:00:00"), [])                       # it has not logged a line yet
        for unknown in (None, "", "now"):                                            # no start that can be read: all of it
            self.assertEqual(len(log.lines(unknown)), 6)

    def test_watch_gets_the_whole_log(self):
        """Every line of the search's log, for the keys that scroll through it: of today's lines the date goes, of older ones
        the year. Without a terminal the last ones are printed, as before."""
        self.new_co_search("2026-01-02 03:04:05")
        path, today = self.ctx.log("co").path, time.strftime("%Y-%m-%d")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("2026-01-02 03:04:05 one\n  goes on\n" + "".join(f"{today} 10:00:{i:02d} line {i}\n" for i in range(50)))
        log = self.app.watch_parts()[2]
        self.assertEqual((len(log), log[:3]), (52, ["01-02 03:04:05 one", "  goes on", "10:00:00 line 0"]))
        self.assertEqual(self.app.watch_parts(log=False)[2], [])
        written = []
        self.app.out = lambda text, end="\n", flush=False: written.append(text)
        with mock.patch.object(cli.sys, "stdout") as out, mock.patch.object(cli.time, "sleep", side_effect=KeyboardInterrupt):
            out.isatty.return_value = False
            self.assertEqual(self.app.cmd_status(cli.build_parser().parse_args(["status", "--watch", "-n", "2"])), 0)
        self.assertEqual(written[0].split("\n")[-4:], ["log:", "  10:00:48 line 48", "  10:00:49 line 49", ""])
        self.assertRegex(written[0].split("\n")[0], "^\\d\\d:\\d\\d:\\d\\d  Gratwanderung tune: CO search   AMD Ryzen 5 9600X$")


if __name__ == "__main__":
    unittest.main()
