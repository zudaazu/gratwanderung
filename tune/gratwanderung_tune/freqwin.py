# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Frequency windows: a core held inside one frequency band through the cpufreq limits of amd-pstate. The original limits are
saved once to /run/gratwanderung/cpufreq.json and restored in a `finally` of every test, by `stop`, and at every service
start. /run is a tmpfs, so a reboot also brings the kernel's own limits back."""

import os
import time
from dataclasses import dataclass

from .smu import SYSFS_CPU
from .state import SCHEMA, TuneError, read_json, read_text, read_value, write_json_atomic, write_value

BAND_NAMES = ("Min", "Low", "Med", "High", "Max")
BOOST = 5                                       # the index of the window between High and Max (boost_band)
SLOPE = 6                                       # the index of the window between Med and Max (slope_band)
BOOST_SHARE_PCT = 40                            # its top: this far up from High to Max
BOOST_MIN_GAP_KHZ = 200_000                     # no such window when High and Max are closer than this
DEFAULT_POINTS_MHZ = (3600, 4200, 4800, 5300)   # Curve Shaper points Min..High; Max is the CPU's own maximum
MEASURED_MAX_MHZ = 5700                         # of the CPU these points were measured on, a 9950X (default_points)
POINT_STEP_MHZ = 25                             # a point that is worked out is rounded down to this
HELD_TOLERANCE_KHZ = 25_000                     # amd-pstate may round a limit to its performance steps
PROBE_LOAD_S = 6
PROBE_SAMPLES = 8
PROBE_SLACK = 0.03                              # observed clocks may exceed the window by this share
# A reading this far above the window's top is out of it. More than CLOCK_SHARE of a run's readings (one per second), and
# more than CLOCK_FEW of them, make the result invalid. Not a single one: for a core that idles most of a second the kernel's
# clock is sometimes far off (on a 9600X in 7 of 16352 readings of 112 tests that held, never two in a row, one of them 5.54
# GHz under a cap of 4.2).
FMAX_SLACK = 0.03
CLOCK_SHARE, CLOCK_FEW = 0.05, 2


@dataclass(frozen=True)
class Band:
    index: int          # 0 = Min .. 4 = Max; BOOST, SLOPE: the windows that are no shaper point
    name: str
    point_mhz: int      # the shaper point the band stands for
    lo_khz: int
    hi_khz: int

    def text(self):
        return f"{self.name} ({self.lo_khz / 1000:.0f}-{self.hi_khz / 1000:.0f} MHz)"

    def to_json(self):
        return {"index": self.index, "name": self.name, "point_mhz": self.point_mhz, "lo_khz": self.lo_khz,
                "hi_khz": self.hi_khz}

    @classmethod
    def from_json(cls, d):
        return cls(d["index"], d["name"], d["point_mhz"], d["lo_khz"], d["hi_khz"])


def default_points(max_khz):
    """The points Min..High in MHz for a CPU with this maximum, when --points gives none: DEFAULT_POINTS_MHZ where High lies
    below the maximum, by more than a limit may be off and still count as held. A CPU that boosts less (a 9800X3D: 5.2 GHz)
    gets the same shares of its own maximum. Nobody has measured where its points lie, and the stage takes High's point to be
    anywhere from the one given up to the maximum."""
    if max_khz - DEFAULT_POINTS_MHZ[-1] * 1000 > 2 * HELD_TOLERANCE_KHZ:
        return list(DEFAULT_POINTS_MHZ)
    return [p * max_khz // (MEASURED_MAX_MHZ * 1000) // POINT_STEP_MHZ * POINT_STEP_MHZ for p in DEFAULT_POINTS_MHZ]


def make_bands(points_mhz, min_khz, max_khz):
    """Five windows from the four points and the CPU's range. Each ends at its own point and starts at the point below (Min:
    at the CPU's minimum); Max ends at the CPU's maximum. A core under load runs at the top of its window, so it is tested at
    the frequency its shaper value is for (`curve probe` on a 9600X: within a few MHz of the top edge)."""
    pts = [int(p) for p in points_mhz]
    if len(pts) != 4 or any(b <= a for a, b in zip(pts, pts[1:], strict=False)):
        raise TuneError(f"--points needs 4 rising frequencies in MHz (Min, Low, Med, High), not {pts}")
    khz = [p * 1000 for p in pts] + [max_khz]
    if khz[0] <= min_khz or khz[3] >= max_khz:
        raise TuneError(f"the points {pts} MHz do not fit this CPU: it runs from {min_khz / 1000:.0f} to "
                        f"{max_khz / 1000:.0f} MHz, so every point must lie in between (--points)")
    edges = [min_khz] + khz
    return [Band(i, BAND_NAMES[i], khz[i] // 1000, edges[i], edges[i + 1]) for i in range(5)]


def boost_band(bands):
    """The window between the High point and the CPU's maximum, or None when they are closer than BOOST_MIN_GAP_KHZ. High and
    Max act there together, and with all cores loaded the CPU runs there."""
    high, top = bands[3].hi_khz, bands[4].hi_khz
    if top - high < BOOST_MIN_GAP_KHZ:
        return None
    hi = high + -(-(top - high) * BOOST_SHARE_PCT // 100)       # rounded up
    return Band(BOOST, "Boost", hi // 1000, high, hi)


def slope_band(bands):
    """The window from the Med point to halfway to the CPU's maximum: the table goes from Med's value to High's there, and
    with all cores loaded a CPU runs about there. None when the High point is below its top: High's window then does not
    reach it."""
    med, high, top = bands[2].hi_khz, bands[3].hi_khz, bands[4].hi_khz
    hi = -(-(med + top) // 2)               # rounded up: Med's share there is at most half
    return Band(SLOPE, "Slope", hi // 1000, med, hi) if high >= hi else None


def above_window(clocks, band):
    """The readings (GHz, one per second of a run: runlog.clock_samples) above the band's window, or [] when they are few
    enough for the run to count."""
    over = [f for f in clocks if f * 1e6 > band.hi_khz * (1 + FMAX_SLACK)]
    return over if len(over) > max(CLOCK_FEW, CLOCK_SHARE * len(clocks)) else []


def driver(sysfs=SYSFS_CPU):
    """The cpufreq driver of cpu0, or None (read-only, no root needed)."""
    return read_text(os.path.join(sysfs, "cpu0", "cpufreq", "scaling_driver"))


class FreqWindows:
    """The cpufreq limits of the CPUs. Raises nothing for a missing file before set(); set() raises TuneError."""

    def __init__(self, saved_path, log=lambda msg: None, sysfs=SYSFS_CPU):
        self.saved_path = saved_path
        self.log = log
        self.sysfs = sysfs

    def _path(self, cpu, name):
        return os.path.join(self.sysfs, f"cpu{cpu}", "cpufreq", name)

    def _read(self, cpu, name):
        return read_value(self._path(cpu, name))

    def _write(self, cpu, name, value):
        write_value(self._path(cpu, name), int(value))

    def cpus(self):
        out = []
        try:
            names = os.listdir(self.sysfs)
        except OSError:
            return out
        for n in names:
            if n.startswith("cpu") and n[3:].isdigit() and os.path.isdir(self._path(int(n[3:]), "")):
                out.append(int(n[3:]))
        return sorted(out)

    def problem(self):
        """Why the windows cannot be used here, or None."""
        cpus = self.cpus()
        if not cpus:
            return "no cpufreq policy in /sys/devices/system/cpu/cpu*/cpufreq"
        try:
            driver = self._read(cpus[0], "scaling_driver")
        except OSError as e:
            return f"cannot read the cpufreq driver: {e}"
        if not driver.startswith("amd-pstate"):
            return (f"the cpufreq driver is {driver}, not amd-pstate (boot with amd_pstate=active or "
                    f"amd_pstate=guided)")
        for c in cpus:
            for name in ("scaling_min_freq", "scaling_max_freq"):
                if not os.access(self._path(c, name), os.W_OK):
                    return f"cpu{c}/cpufreq/{name} is not writable (needs root)"
        return None

    def range_khz(self, cpu=None):
        """(lowest, highest) frequency the CPU reports, in kHz: of its first logical CPU, or of this one (the first of a
        CCD: the cores of a CCD can have a maximum of their own)."""
        c = self.cpus()[0] if cpu is None else cpu
        return int(self._read(c, "cpuinfo_min_freq")), int(self._read(c, "cpuinfo_max_freq"))

    def bands(self, points_mhz=None):
        """The five windows of this CPU; points_mhz None: with default_points()."""
        lo, hi = self.range_khz()
        return make_bands(points_mhz or default_points(hi), lo, hi)

    def _save_once(self):
        if read_json(self.saved_path) is not None:
            return
        values = {str(c): [int(self._read(c, "scaling_min_freq")), int(self._read(c, "scaling_max_freq"))]
                  for c in self.cpus()}
        write_json_atomic(self.saved_path, {"schema": SCHEMA, "kind": "cpufreq", "values": values})

    def _set_one(self, cpu, lo_khz, hi_khz):
        # min to the lowest first, then max, then min: no step ever asks for min > max
        self._write(cpu, "scaling_min_freq", self._read(cpu, "cpuinfo_min_freq"))
        self._write(cpu, "scaling_max_freq", hi_khz)
        self._write(cpu, "scaling_min_freq", lo_khz)

    def set(self, cpus, lo_khz, hi_khz):
        """Hold these CPUs between lo and hi kHz. The original limits of every CPU are saved the first time."""
        try:
            self._save_once()
            for c in cpus:
                self._set_one(c, lo_khz, hi_khz)
        except OSError as e:
            raise TuneError(f"cannot set the frequency window {lo_khz / 1000:.0f}-{hi_khz / 1000:.0f} MHz: {e}") from e

    def held(self, cpus, lo_khz, hi_khz):
        """None when every CPU still has this window, else what differs."""
        for c in cpus:
            try:
                got = int(self._read(c, "scaling_min_freq")), int(self._read(c, "scaling_max_freq"))
            except (OSError, ValueError) as e:
                return f"cannot read the limits of cpu{c}: {e}"
            if abs(got[0] - lo_khz) > HELD_TOLERANCE_KHZ or abs(got[1] - hi_khz) > HELD_TOLERANCE_KHZ:
                return (f"the frequency window of cpu{c} changed: {got[0] / 1000:.0f}-{got[1] / 1000:.0f} MHz "
                        f"instead of {lo_khz / 1000:.0f}-{hi_khz / 1000:.0f} MHz")
        return None

    def restore(self):
        """The saved limits back, then the file goes. It stays while a CPU does not take its limits back: the next restore (at the
        next test, or `stop`) tries again. True when there were saved limits and all are back."""
        try:
            saved = read_json(self.saved_path)
        except TuneError as e:
            self.log(f"frequency windows: {e}")
            saved = None
        if saved is None:
            return False
        failed = []
        for c, (lo, hi) in (saved.get("values") or {}).items():
            try:
                self._write(int(c), "scaling_min_freq", self._read(int(c), "cpuinfo_min_freq"))
                self._write(int(c), "scaling_max_freq", hi)
                self._write(int(c), "scaling_min_freq", lo)
            except OSError as e:
                failed.append(f"cpu{c}: {e}")
        if failed:
            self.log(f"frequency windows: the cpufreq limits of {len(failed)} CPU(s) are not back ({'; '.join(failed[:3])}); "
                     f"a reboot brings them back")
            return False
        os.remove(self.saved_path)
        self.log("frequency windows: the original cpufreq limits are back")
        return True

    def observed_khz(self, cpu):
        """The clock of a CPU right now: the APERF/MPERF average where the kernel has it."""
        for name in ("cpuinfo_avg_freq", "scaling_cur_freq"):
            try:
                return int(self._read(cpu, name))
            except (OSError, ValueError):
                continue
        return None


def probe(windows, bands, cpus, load, out, sleep=time.sleep, reach=False):
    """`curve probe`: each band's window on one core under load; prints wanted and observed. True when every window held.
    load(cpu, seconds) starts the load and returns a process (wait() ends it). reach: the window of High or of Max holds
    as well when it begins above what this core reaches and the kernel has its limits: the core runs at its own maximum
    there, the clock it had in the window below (the cores of a second CCD reach less than the first's). A core that stays
    below a lower window is held down by something else, and that window does not hold."""
    ok, most = True, 0
    try:
        for b in bands:
            windows.set(cpus, b.lo_khz, b.hi_khz)
            p = load(cpus[0], PROBE_LOAD_S)
            seen = []
            try:
                sleep(1.0)
                for _ in range(PROBE_SAMPLES):
                    f = windows.observed_khz(cpus[0])
                    if f:
                        seen.append(f)
                    sleep((PROBE_LOAD_S - 2) / PROBE_SAMPLES)
            finally:
                p.wait()
            held = windows.held(cpus, b.lo_khz, b.hi_khz)
            if not seen:
                verdict, good = "no clock reading (cpuinfo_avg_freq / scaling_cur_freq)", False
            else:
                seen.sort()
                top, mid = seen[-1], seen[len(seen) // 2]
                good = held is None and top <= b.hi_khz * (1 + PROBE_SLACK) and mid >= b.lo_khz * (1 - PROBE_SLACK)
                above = (reach and b.index >= 3 and not good and held is None and top <= b.hi_khz * (1 + PROBE_SLACK)
                         and most and mid >= most * (1 - PROBE_SLACK))
                verdict = (f"observed {seen[0] / 1000:.0f}-{top / 1000:.0f} MHz (median {mid / 1000:.0f})  "
                           + ("held" if good else "above what this core reaches: it runs at its own maximum there" if above
                              else "NOT HELD" + (f": {held}" if held else "")))
                good, most = good or above, max(most, mid)
            ok = ok and good
            out(f"  {b.name:<4} wanted {b.lo_khz / 1000:>5.0f}-{b.hi_khz / 1000:<5.0f} MHz  {verdict}")
    finally:
        windows.restore()
    return ok
