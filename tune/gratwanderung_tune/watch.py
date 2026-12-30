# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The full screen of `status --watch`: the frame and the sections of the engine's own display (src/ui.cpp), the log of the
series at its foot, and the keys that scroll."""

import contextlib
import functools
import os
import re
import select
import shutil
import sys
import termios
import textwrap
import time
import tty
import typing

EVERY_S = 2             # the status is read again this often
LOG_MAX, LOG_MIN = 36, 3     # rows of the log at the foot: at most (three times the engine's events), and at least
BAR = 20                # cells of a progress bar, as the engine's; the cell at the front is drawn in shades


class Row(typing.NamedTuple):
    """One line of a section. bad: an error, in red. A row that is too long goes on in the next lines at column `hang` (None:
    4 right of its own start); `cut` cuts it instead. bar: a share 0..1, drawn as a bar before the text."""
    text: str
    bad: bool = False
    cut: bool = False
    hang: int | None = None
    bar: float | None = None


class Section(typing.NamedTuple):
    title: str          # "" for rows that need no heading (the top of the screen)
    rows: list          # of Row, or of str for plain rows


class View(typing.NamedTuple):
    """What the keys have moved: the first line shown of the sections (top) and of the log (log_top; None: its end, which
    follows what the series writes). on_log: where both have more lines than fit, the keys scroll the log (Tab: the sections)."""
    top: int = 0
    log_top: int | None = None
    on_log: bool = True


class Reach(typing.NamedTuple):
    """How far the keys can move a view: the highest `top` and `log_top` (0: that part is shown whole), and the lines a page
    key moves each by. Lines are those of the screen: a long entry of the log has several."""
    last: int = 0
    log_last: int = 0
    page: int = 1
    log_page: int = 1


class Style(typing.NamedTuple):
    utf8: bool = True   # box and block characters; ASCII otherwise
    color: bool = True  # red for errors


class Glyphs(typing.NamedTuple):
    h: str
    v: str
    tl: str
    tr: str
    bl: str
    br: str
    ml: str
    mr: str
    full: str
    part: str           # a cell that is partly full, in equal steps, as shades. (Not the blocks that fill a part of the cell: the
                        # rest of such a cell has the colour of the terminal's background, a black gap.)
    empty: str
    more: str           # ends a row that was cut
    keys: str


PLAIN_STYLE = Style()
AT_START = View()       # nothing scrolled: the top of the sections, the end of the log
UTF8 = Glyphs("─", "│", "┌", "┐", "└", "┘", "├", "┤", "█", "▒▓", "░", "…", "↑ ↓ PgUp PgDn Home End = scroll")
ASCII = Glyphs("-", "|", "+", "+", "+", "+", "+", "+", "#", "-=", ".", ">", "Up Down PgUp PgDn Home End = scroll")
RED, NORMAL = "\033[1;31m", "\033[0m"
# lines of the log that say that something went wrong: red, as the engine's "!!!" lines
LOG_BAD = re.compile(r"\b(FAIL|IGNORED|NOT TESTED|WARNING|ERROR|halted|aborted|crash(ed)?|CRASH|failed)\b")
LOG_TIME = re.compile(r"(\d\d-\d\d )?\d\d:\d\d:\d\d ")        # how an entry of the log begins here: its date goes, or the year


def style_of(environ=None):
    """As the engine's display decides: box characters with a UTF-8 locale, no colour when NO_COLOR is set."""
    env = os.environ if environ is None else environ
    locale = env.get("LC_ALL") or env.get("LC_CTYPE") or env.get("LANG") or ""
    return Style("UTF-8" in locale.upper() or "UTF8" in locale.upper(), not env.get("NO_COLOR"))


def as_row(row):
    return row if isinstance(row, Row) else Row(row)


def sections_from_lines(lines):
    """The lines of a `status` as sections, for the series without a layout of their own. A blank line ends a section; its
    first line names it when it ends with a colon or all others are indented more. The first section of all has no name."""
    def indent(x):
        return len(x) - len(x.lstrip())

    out, block = [], []
    for line in [*lines, ""]:
        for part in line.split("\n"):
            if part.strip():
                block.append(part)
                continue
            first, rest = (block[0], block[1:]) if block else ("", [])
            if out and rest and (first.rstrip().endswith(":") or all(indent(x) > indent(first) for x in rest)):
                cut = min(map(indent, rest))
                out.append(Section(first.strip().rstrip(":"), [x[cut:] for x in rest]))
            elif block:
                out.append(Section("", block))
            block = []
    return out


def plain_lines(sections):
    out = []
    for sec in sections:
        if out:
            out.append("")
        if sec.title:
            out.append(sec.title + ":")
        for row in map(as_row, sec.rows):
            share = "" if row.bar is None else f"{100 * min(1.0, max(0.0, row.bar)):.0f} %   "
            out.append(("  " if sec.title else "") + share + row.text)
    return out


def _fold(row, width, g, cut=False):
    """The row's text in lines of at most `width` cells. cut: every row is cut, none goes on in the next line."""
    text = row.text
    if row.bar is not None:
        # the front cell in shades: the bar moves by a third of a cell (1.7 %), not by a whole one (5 %)
        share = min(1.0, max(0.0, row.bar))
        full, part = divmod(int(share * BAR * (len(g.part) + 1) + 0.5), len(g.part) + 1)
        bar = g.full * full + (g.part[part - 1] if part else "") + g.empty * (BAR - full - bool(part))
        text = bar + f" {100 * share:.0f} %     " + text
    if len(text) <= width:
        return [text]
    if cut or row.cut:
        return [text[:max(0, width - 1)] + g.more]
    start = len(text) - len(text.lstrip())
    hang = start + 4 if row.hang is None else row.hang
    return textwrap.wrap(text, width, subsequent_indent=" " * min(hang, width // 2), break_on_hyphens=False) or [""]


@functools.lru_cache(maxsize=1 << 14)
def _log_entry(line, width):
    """One line of the log as the lines of the screen, (text, bad) each: a long one goes on right of its time. Kept, since
    the whole log is folded for every frame, on the machine under test."""
    at = LOG_TIME.match(line)
    bad = bool(LOG_BAD.search(line))
    return tuple((x, bad) for x in _fold(Row(line, hang=at.end() if at else None), width, UTF8))


def _content(sections, width, g, cut):
    """The lines of the sections as (kind, text, bad): a rule with its name before each one."""
    content = []
    for i, sec in enumerate(sections):
        if sec.title or i:
            content.append(("rule", sec.title, False))
        for row in map(as_row, sec.rows):
            content += [("row", x, row.bad) for x in _fold(row, width, g, cut)]
    return content


def _log_rows(lines, content, room):
    """The rows the log gets of `room`: those that the sections leave. When not all fits it gives way first, down to two
    fifths of the window, and to LOG_MIN rows in a small one."""
    return max(0, min(lines, LOG_MAX, max(LOG_MIN, room * 2 // 5, room - content - 1)))


def keys_on_log(on_log, reach):
    """Whether the keys scroll the log: when it does not fit, unless the sections do not either and Tab chose those."""
    return bool(reach.log_last) and (on_log or not reach.last)


def frame(title, right, sections, log, cols, rows, view=AT_START, style=PLAIN_STYLE, log_rows=LOG_MAX):
    """One `status --watch` screen as (its lines, the view as it is shown, how far the keys can move it): at most `rows`
    lines of at most `cols` cells, so the terminal never scrolls or wraps. A part that is not shown whole says where it is:
    the sections in the top line, the log in its rule (not while it shows its end). A window too small for the frame (under
    60 columns or 16 rows, as for the engine) gets the lines of the sections alone, each cut to the window. right: the text
    at the right end of the top line (the clock), or several of them, the clock last: in a window too narrow for all of them
    the first ones go."""
    g = UTF8 if style.utf8 else ASCII
    rights = [right] if isinstance(right, str) else list(right)
    page = max(1, rows // 2)
    cols, rows = max(cols, 1), max(rows, 4)
    boxed = cols >= 60 and rows >= 16
    width = cols - 4 if boxed else cols
    content = _content(sections, width, g, cut=not boxed)
    log = [x for line in log for x in _log_entry(line, width)] if boxed and log_rows else []
    room = rows - 2                         # without the top and the bottom line
    n = _log_rows(min(len(log), log_rows), len(content), room) if boxed else 0
    room -= n + bool(n)                     # and without the log under its rule
    reach = Reach(max(0, len(content) - room), len(log) - n if n else 0, page, max(1, n - 1))
    top = min(max(0, view.top), reach.last)
    log_top = reach.log_last if view.log_top is None else min(max(0, view.log_top), reach.log_last)
    view = View(top, None if log_top == reach.log_last else log_top, view.on_log)
    where = f"lines {top + 1}-{top + room} of {len(content)}" if reach.last else ""
    shown = content[top:top + room]

    def paint(text, bad):
        return RED + text + NORMAL if bad and style.color else text

    if not boxed:
        lines = [f"{title}  {rights[-1]}"[:cols]]
        lines += [paint((text + ":" if kind == "rule" and text else text)[:cols], bad) for kind, text, bad in shown]
        return [*lines, ("q = close" if not where else f"q = close   {where}")[:cols]], view, reach

    def line_with(left, label, right_texts, corner):
        # exactly the frame's width. What does not fit goes: the right texts from the first on, then the end of the label
        a = f"{left} {label} " if label else left
        texts = [x for x in right_texts if x]
        while True:
            b = f" {f' {g.h * 2} '.join(texts)} " if texts else ""
            fill = width + 4 - len(a) - len(b) - 1
            if fill >= 0:
                return a + g.h * fill + b + corner
            if not texts:
                return a[:width + 3] + corner
            del texts[0]

    def row_line(text, bad):
        return f"{g.v} {paint(text.ljust(width), bad)} {g.v}"

    lines = [line_with(g.tl, title, [*rights[:-1], where, rights[-1]], g.tr)]
    lines += [line_with(g.ml, text, [], g.mr) if kind == "rule" else row_line(text, bad) for kind, text, bad in shown]
    if n:
        back = view.log_top is not None
        lines.append(line_with(g.ml, "log", [f"lines {log_top + 1}-{log_top + n} of {len(log)}" if back else ""], g.mr))
        lines += [row_line(text, bad) for text, bad in log[log_top:log_top + n]]
    keys = ["q = close"]
    if reach.last or reach.log_last:
        on_log = keys_on_log(view.on_log, reach)
        keys.append(g.keys + (" the log" if on_log else " the upper part" if reach.log_last else ""))
        if reach.last and reach.log_last:
            keys.append("Tab = " + ("the upper part" if on_log else "the log"))
    while len(keys) > 1 and len("   ".join(keys)) > width:          # a narrow window: the keys work without their names
        del keys[-1]
    return [*lines, line_with(g.bl, "   ".join(keys), [], g.br)], view, reach


class Keys:
    """The keys, read from the terminal while it waits. Without one on stdin, or in the background, it only waits. (Many
    terminals send the mouse wheel as the arrow keys to a full-screen program: there it scrolls as well.)"""
    # what terminals send, in normal and in application mode; Tab with Shift is a sequence
    NAMES = {b"[A": "up", b"OA": "up", b"[B": "down", b"OB": "down", b"[5~": "pgup", b"[6~": "pgdn", b"[H": "home", b"OH": "home",
             b"[1~": "home", b"[7~": "home", b"[F": "end", b"OF": "end", b"[4~": "end", b"[8~": "end", b"[Z": "tab"}
    KEY = re.compile(rb"\x1b(\[[0-9;]*[A-Za-z~]|O[A-Za-z])|[\tqQ]")       # a sequence as a whole, so a letter in it is no key

    def __enter__(self):
        self.fd = self.saved = None
        try:
            fd = sys.stdin.fileno()
            if os.isatty(fd) and os.tcgetpgrp(fd) == os.getpgrp():      # setting the terminal from the background stops a process
                self.saved = termios.tcgetattr(fd)
                tty.setcbreak(fd)                                       # each key at once, and not shown
                self.fd = fd
        except (OSError, ValueError, termios.error):
            pass
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            with contextlib.suppress(OSError, termios.error):
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.saved)

    def wait(self, seconds):
        """The names of the keys pressed, as soon as there are any; [] after this time."""
        if self.fd is None:
            time.sleep(seconds)
            return []
        if not select.select([self.fd], [], [], seconds)[0]:
            return []
        try:
            data = os.read(self.fd, 1024)
        except OSError:
            data = b""
        if not data:
            self.fd = None                                              # the terminal is gone: no more keys, and no busy loop
        names = []
        for key in self.KEY.finditer(data):
            names.append(self.NAMES.get(key.group(1)) if key.group(1) else "tab" if key.group() == b"\t" else "quit")
        return [x for x in names if x]


def scrolled(top, keys, last, page):
    """The first line to show after these keys. page: lines a page key moves by."""
    for key in keys:
        top = {"up": top - 1, "down": top + 1, "pgup": top - page, "pgdn": top + page, "home": 0, "end": last}.get(key, top)
        top = min(max(0, top), last)
    return top


def moved(view, keys, reach):
    """The view after these keys. They scroll the log or the sections (keys_on_log); where both have more lines than fit, Tab
    changes between the two. The log follows what is written again once it shows its end."""
    top, log_top, on_log = view.top, reach.log_last if view.log_top is None else view.log_top, view.on_log
    for key in keys:
        if key == "tab":
            on_log = not on_log if reach.last and reach.log_last else on_log
        elif keys_on_log(on_log, reach):
            log_top = scrolled(log_top, [key], reach.log_last, reach.log_page)
        else:
            top = scrolled(top, [key], reach.last, reach.page)
    return View(top, None if log_top >= reach.log_last else log_top, on_log)


def screen(read, out, style=None, log_rows=LOG_MAX):
    """Full screen until q or Ctrl-C. read(), every EVERY_S seconds: (title, right, sections, the whole log) for frame()."""
    view = AT_START
    style = style_of() if style is None else style
    try:
        # the alternate screen: nothing goes into the scrollback
        out("\033[?1049h\033[?25l", end="")
        with Keys() as keys:
            while True:
                parts, due = read(), time.monotonic() + EVERY_S
                while True:
                    size = shutil.get_terminal_size()
                    shown, view, reach = frame(*parts, size.columns, size.lines, view, style, log_rows)
                    # each row is cleared before it is written: after a row as wide as the window the cursor still stands on
                    # its last character, and clearing from there would take it away
                    rows = ["\033[K" + x for x in shown[:-1]] + ["\033[J" + shown[-1]]
                    out("\033[H" + "\n".join(rows), end="", flush=True)
                    pressed = keys.wait(max(0, due - time.monotonic()))
                    if "quit" in pressed:
                        return 0
                    if not pressed and (keys.fd is None or time.monotonic() >= due):
                        break
                    view = moved(view, pressed, reach)
    except KeyboardInterrupt:
        return 0
    finally:
        out("\033[?25h\033[?1049l", end="", flush=True)
