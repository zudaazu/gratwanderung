# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`curve live-test`: can the Curve Shaper be written and read back while the system runs? `curve start` runs it before
its search (cli.App.table_check): where both work the stage writes the table for its tests, elsewhere it emulates it with the CO.

The commands are known from ZenStates-Core (smu.MSG_RSMU_SET_SHAPER, MSG_RSMU_GET_SHAPER). Whether the read answers with the table
depends on the SMU firmware: one report (98.81.0) has only zeros from it, on a Ryzen 5 9600X with 98.84.0 both work
(docs/SEARCHES.md). So the voltage proves the write, not the read. In about 40 seconds:

  * One core runs under load at the top of the Low window (4.2 GHz). Its voltage is measured before, with and after the Low
    point STEPS steps higher, which is more voltage and so can make nothing unstable.
  * The table is read back after each write, also after three different small values (SIGNS, for a moment and without a load):
    are the temperature columns kept apart, with their signs? Which column is for which temperature it does not show.

Whatever happens, the values from the first read go back at the end (0 when it did not answer). A reboot brings back the
BIOS values in any case."""

import statistics

from . import vid
from .smu import SHAPER_MAX, SHAPER_NAMES, SMU_OK, fmt, shaper_table, status_text
from .state import TuneError

TIER, TIER_NAME = 1, "Low"      # the frequency point that is written: a low clock, so far from any voltage limit
STEPS = 10
SIGNS = (-1, -2, 3)             # low, med, high temperature
MV_PER_STEP = 2.5               # at 4.2 GHz, measured with the CO on a Ryzen 5 9600X (vid.py)
MOVED_SHARE = 0.4               # of the expected change: at least this much has to show, before and after
LOAD_S, SETTLE_S, SAMPLE_S = 8, 2, 4


def words_text(words):
    return " ".join(f"{w:08x}" for w in words)


def table_text(table):
    return "  ".join(f"{name} {fmt(t)}" for name, t in zip(SHAPER_NAMES, table, strict=True))


class LiveTest:
    def __init__(self, smu, windows, engine, msrs, cores, family, out, clock, sleep):
        self.smu, self.windows, self.engine, self.msrs = smu, windows, engine, msrs
        self.cores, self.family, self.out, self.clock, self.sleep = cores, family, out, clock, sleep

    def read(self, when):
        """The table, or None when the SMU rejects the command."""
        status, words = self.smu.shaper_get()
        if status != SMU_OK:
            self.out(f"  read {when}: {status_text(status)}")
            return None
        self.out(f"  read {when}: {words_text(words)}")
        self.out(f"    as [low med high] temperature: {table_text(shaper_table(words))}")
        return shaper_table(words)

    def write(self, values):
        status = self.smu.shaper_set(TIER, values)
        self.out(f"  write {TIER_NAME} {fmt(values)}: {status_text(status)}")
        return status == SMU_OK

    def volts(self, when):
        """The voltage that core 0 asks for under load, in mV."""
        p = self.engine.load_cpu(self.cores[0][0], LOAD_S, tag="live-test")
        try:
            self.sleep(SETTLE_S)
            r = vid.take(self.msrs, self.cores, self.family, SAMPLE_S, None, lambda: None, self.clock, self.sleep)
        finally:
            p.wait()
        core = r.cores[0]
        if not core.volts or not core.asked:
            raise TuneError("the voltage of core 0 cannot be read (gratwanderung-tune vid)")
        mv = statistics.median(core.volts) * 1000
        self.out(f"  voltage {when}: {mv:.0f} mV at {statistics.median(core.asked) / 1000:.2f} GHz")
        return mv

    def run(self):
        """(the write changed the voltage, the read gave back what was written)."""
        before = self.read("at the start")
        old = before[TIER] if before else [0, 0, 0]
        up = [min(SHAPER_MAX, v + STEPS) for v in old]
        band = self.windows.bands()[TIER]
        read_ok = []
        try:
            self.windows.set([cpu for c in self.cores for cpu in c], band.lo_khz, band.hi_khz)
            low = self.volts("before")
            try:
                accepted = self.write(up)
                read_ok.append(self.matches(before, up, self.read("after the write")))
                high = self.volts(f"with {TIER_NAME} {STEPS} steps higher")
                accepted = self.write(list(SIGNS)) and accepted
                read_ok.append(self.matches(before, list(SIGNS), self.read("after the write")))
            finally:
                self.write(old)
            read_ok.append(self.matches(before, old, self.read("after the way back")))
            back = self.volts("after the way back")
        finally:
            self.windows.restore()
        moved = min(high - low, high - back)
        self.out(f"  {STEPS} steps moved the voltage by {moved:+.0f} mV (about {STEPS * MV_PER_STEP:+.0f} are expected)")
        return accepted and moved >= MOVED_SHARE * STEPS * MV_PER_STEP, all(read_ok)

    @staticmethod
    def matches(before, values, now):
        """True when the table read now is the one from the start with these values in the tier that was written."""
        return bool(before and now) and now == [values if i == TIER else t for i, t in enumerate(before)]


def verdict(writes, reads):
    if writes and reads:
        return ("RESULT: the Curve Shaper can be written AND read back on this machine: `curve start` tests "
                "the real table here")
    if writes:
        return ("RESULT: writing the Curve Shaper works (the voltage followed), but reading it back does not: a search could "
                "not check what it wrote, so `curve start` emulates the table with the CO here")
    if reads:
        return ("RESULT: the table reads back as written, but the voltage did not follow: the values have no effect, so "
                "`curve start` emulates the table with the CO here")
    return "RESULT: the Curve Shaper cannot be written at runtime on this machine: `curve start` emulates it with the CO here"
