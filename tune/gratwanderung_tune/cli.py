# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""gratwanderung-tune: command line. The only module that prints errors and exits."""

import argparse
import contextlib
import os
import re
import shutil
import signal
import struct
import sys
import time

from . import (__version__, bios_series, co, conditions, curve, engine, freqwin, hardware, install, livetest, loads, memory,
               newcpu, options, plan, points, rank, recovery, report, results, runlog, runtime, shaper, shaper_policy, smu, vid,
               watch)
from .bios_series import CONFIGS, DRAM, RAILS, SOC
from .context import DATED, Context
from .install import ENGINE_NAME, GPU_NAME
from .state import KINDS, TuneError, note_co_write, series_running
from .watch import Row, Section

DESCRIPTION = """\
Finds the lowest values at which a Ryzen 7000 / 9000 desktop CPU is stable: per-core Curve Optimizer and, on
Ryzen 9000, the Curve Shaper (at runtime, through the ryzen_smu driver and the cpufreq limits).
A search runs as the systemd service gratwanderung-tune.service and resumes by itself after a crash (a hardware
watchdog resets a frozen machine). Expect crashes: that is how a limit is found. Back up your data first.
Before the first write the tool checks that it knows which core is which; notebooks get no CO writes.

  gratwanderung-tune doctor                                    what is missing, and how to install it
  sudo gratwanderung-tune co start [--loads L1,L2,...]         CO search (BIOS: CO 0 on every core)
  sudo gratwanderung-tune curve start [--loads L1,L2,...]      Ryzen 9000: the Curve Shaper on top of the CO
                                                               search's result (BIOS: CO 0, Curve Shaper 0)
  sudo gratwanderung-tune curve verify                         after entering the result in the BIOS
  gratwanderung-tune status [--watch]                          progress, results, what to do next
  gratwanderung-tune results                                   every search so far with its result
  gratwanderung-tune plan [FILE]                               the tests of a CO search; checks a plan of your own
  sudo gratwanderung-tune stop                                 pause (CO and Curve Shaper back to 0); `start` resumes

  sudo gratwanderung-tune rank start [--cores K,...] [--band B]   which loads make the cores of this CPU fail, and so
                                                               which ones to search with
  sudo gratwanderung-tune co probe | co get | co set V0,V1,... the core map (read-only); the CO now; by hand
  sudo gratwanderung-tune curve probe                          do the frequency windows hold? (30 s)
  sudo gratwanderung-tune recovery test --yes-reset-this-machine   check that the watchdog resets
  gratwanderung-tune report                                    one file with results and logs for a hardware report
  sudo gratwanderung-tune report --new-cpu                     the same from a CPU nobody has reported yet: also what it
                                                               takes to support it (read-only, about 10 s per core)
  sudo gratwanderung-tune uninstall [--purge-logs]             service, copies, state (logs stay)

Experimental: series in which you change the voltage in the BIOS, and what the memory runs at
  sudo gratwanderung-tune soc start --volts 1.20 | soc volts 1.18
  sudo gratwanderung-tune dram start --volts 1.35 | dram volts [1.30] | dram fail 1.22
  sudo gratwanderung-tune memory [--raw]
Experimental: the voltage the cores ask for, their clocks, and the voltage and current of the core rail (read-only)
  sudo gratwanderung-tune vid [--seconds S]
Experimental: can the Curve Shaper be written and read back at runtime here? (40 s; the values go back at the end)
  sudo gratwanderung-tune curve live-test
Experimental: where the Curve Shaper's frequency points lie on this CPU (about 8 minutes a core; it only raises the table)
  sudo gratwanderung-tune curve points [--cores K,...|all]
"""

SYSTEM_BIN = ("/usr/bin", "/bin", "/usr/local/bin")
MSR_FILE = "/dev/cpu/0/msr"         # there once the kernel's msr driver is loaded


# ------------------------------------------------------------------ wiring


class CoHook:
    """For the VSOC series: the CO search result (--with-co) and the CO in effect, through the SMU."""

    def __init__(self, app):
        self.app = app

    def _co_state(self):
        try:
            return self.app.ctx.store.load("co")
        except TuneError:
            return None

    def current(self):
        st = self._co_state()
        if not st:
            return None
        try:
            s = self.app.open_smu(lambda msg: None)
            slots = self.app.stored_slots(st, s)
            return s.co_get_all(slots) if slots else None
        except (TuneError, OSError, struct.error):          # struct.error: a driver file that was read short
            return None

    def apply_result(self):
        st = self._co_state()
        if not st or not st.get("result"):
            raise TuneError("--with-co needs a finished CO search (no result yet)")
        s = self.app.open_smu(self.app.ctx.log("soc"))
        why = self.app.other_machine(st, s)
        if why:
            raise TuneError(f"--with-co: the CO search ran on another machine ({why}); its result does not hold here")
        s.apply_values(st["slots"], st["result"])
        return st["result"]

    def release(self):
        """CO back to 0 on every core, read back. False when nothing was written because nothing was applied either: without
        a CO search, or with one of another machine (apply_result() refuses both), whose core->slot map is not this CPU's."""
        st = self._co_state()
        s = self.app.open_smu(self.app.ctx.log("soc")) if st else None
        slots = self.app.stored_slots(st, s)
        if slots:
            s.apply_values(slots, [0] * len(slots), quiet=True)
        return bool(slots)


class App:
    def __init__(self, ctx=None, transport=None, out=print, engine=None, recovery=None, dimms=None, vsoc=None,
                 windows=None, probe_kw=None, msrs=None, tctl=None):
        self.ctx = ctx or Context()
        self.transport = transport or smu.SysfsTransport()
        self.out = out
        self._engine = engine
        self.recovery = recovery or self.real_recovery
        self.dimms = dimms or memory.read_dimms          # -> (DIMMs with their power chip readings, notes)
        self.vsoc = vsoc or bios_series.read_vsoc        # -> mV from the iGPU sensor, or None
        self.windows = windows or freqwin.FreqWindows(self.ctx.paths.cpufreq_saved)
        self.msrs = msrs or vid.MsrFiles()
        self.tctl = tctl or vid.read_tctl                 # -> C, or None
        self.probe_kw = probe_kw                          # tests: a fake sysfs for the core topology
        self._cpu_model = None

    def real_recovery(self, log):
        return recovery.Recovery(recovery.Watchdog(log, self.ctx.system.run, heartbeat=self.ctx.heartbeat),
                                 recovery.KernelSettings(self.ctx.paths.sysctl_saved, log,
                                                         machinecheck=self.ctx.paths.machinecheck))

    def need_root(self):
        if not self.ctx.system.is_root():
            raise TuneError("needs root (sudo)")

    @property
    def engine(self):
        if self._engine is None:
            p = self.ctx.paths
            self._engine = engine.Engine(install.find_binary(ENGINE_NAME, p), install.find_binary(GPU_NAME, p),
                                         p.logdir, self.ctx.stop, heartbeat=self.ctx.heartbeat.beat,
                                         mce_interval=lambda: recovery.read_check_interval(p.machinecheck))
        return self._engine

    def machine(self):
        return hardware.machine(self.ctx.system, (self.probe_kw or {}).get("sysfs"))

    def open_smu(self, log):
        self.load_smu_driver(log)
        s = smu.Smu.open(self.transport, self.ctx.system.cpuinfo(), self.ctx.lock, log)
        s.read_only = hardware.notebook_reason(s.cpu, self.ctx.system.chassis_type())
        s.wrote = lambda: note_co_write(self.ctx.paths, self.ctx.system.boot_id())
        others = self.transport.users()
        if others:
            log(f"WARNING: {smu.users_text(others)} also use(s) the ryzen_smu driver. Its argument buffer is shared, "
                f"and the lock of this tool does not cover them: close them while a search runs")
        return s

    def load_smu_driver(self, log):
        """Nothing loads ryzen_smu at boot, and the service starts again after every crash. Nothing is written to /etc."""
        if self.transport.present() or not self.ctx.system.is_root():
            return
        rc, _ = self.ctx.system.run(["modprobe", smu.DRIVER_MODULE])
        if rc == 0 and self.transport.present():
            log(f"loaded the {smu.DRIVER_MODULE} driver")
        else:
            log(f"could not load the {smu.DRIVER_MODULE} driver (modprobe exit {rc})")

    def memory_report(self):
        """What the memory runs at, from every source this machine offers. Read-only; never raises."""
        smn = pm = None
        notes = []
        self.load_smu_driver(lambda msg: None)
        if self.transport.present():
            try:
                s = self.open_smu(lambda msg: None)
                smn, pm = s.smn_read, s.pm_raw
            except (TuneError, OSError) as e:
                notes.append(f"ryzen_smu not used: {e}")
        rep = memory.collect(smn, pm, self.dimms, self.vsoc)
        if notes:
            rep.notes = notes + [n for n in rep.notes if not n.startswith("timings not read: the ryzen_smu")]
        return rep

    def python(self, executable=None):
        """The interpreter the unit runs the tuner with, at boot and as root: from a system folder, and 3.10 or newer. One in
        a home folder or a virtual environment may be gone or unreadable at boot."""
        exe = executable or sys.executable
        if exe and os.path.dirname(exe) in SYSTEM_BIN:
            return exe
        cand = shutil.which("python3", path=os.pathsep.join(SYSTEM_BIN))
        if cand:
            rc, out = self.ctx.system.run([cand, "-c", "import sys; print(sys.version_info >= (3, 10))"], timeout=30)
            if rc == 0 and out.strip() == "True":
                return cand
        raise TuneError(f"the service needs Python 3.10 or newer in {', '.join(SYSTEM_BIN)} (this tuner runs with "
                        f"{exe}, {cand or 'no python3'} is there): install it from the distribution's packages")

    def launch(self):
        p = self.ctx.paths
        binaries = {ENGINE_NAME: install.find_binary(ENGINE_NAME, p), GPU_NAME: install.find_binary(GPU_NAME, p)}
        if not binaries[ENGINE_NAME]:
            raise TuneError(f"the stress engine `{ENGINE_NAME}` was not found next to gratwanderung-tune (build it with make)")
        install.install_files(p, binaries)
        self.ctx.systemd.install(self.python())
        self.ctx.systemd.restart()

    def watchdog_available(self):
        if os.path.isdir("/sys/class/watchdog") and os.listdir("/sys/class/watchdog"):
            return True
        return self.ctx.system.has_module(recovery.WATCHDOG_MODULE)

    def started(self, what):
        self.out(f"\nThe {what} runs as the systemd service gratwanderung-tune. Progress: gratwanderung-tune status   "
                 f"Stop: sudo gratwanderung-tune stop")

    def preflight(self):
        """First thing of every command that starts the service: a refusal here changes nothing."""
        problems = install.preflight_problems(self.ctx.paths, self.ctx.system)
        if problems:
            raise TuneError(f"{problems[0]}. Nothing was changed.")

    def sysfs(self):
        return (self.probe_kw or {}).get("sysfs") or smu.SYSFS_CPU

    def other_machine(self, st, s):
        """Why this is not the machine the stored series `st` started on, or None. Its core->slot map is then another CPU's:
        a write through it goes to hardware that no check of this tool has seen, and a reading names other cores."""
        return runtime.other_machine(st, s, smu.ccd_groups(self.sysfs()))

    def stored_slots(self, st, s):
        """The core->slot map of the stored series `st`; None without a series, or with one of another machine."""
        return st["slots"] if st and not self.other_machine(st, s) else None

    def series(self, kind):
        if kind == "co":
            return co.CoSeries(self.ctx, self.open_smu(self.ctx.log("co")), self.engine, self.sysfs())
        if kind == "shaper":
            return shaper.ShaperSeries(self.ctx, self.open_smu(self.ctx.log("shaper")), self.engine, self.windows,
                                       self.sysfs())
        if kind == rank.KIND:
            return rank.RankSeries(self.ctx, self.open_smu(self.ctx.log(rank.KIND)), self.engine, self.windows, self.sysfs())
        cfg = CONFIGS[kind]
        return bios_series.BiosSeries(cfg, self.ctx, self.engine, sensor=self.vsoc if cfg is SOC else None,
                                      co=CoHook(self) if cfg is SOC else None, memory=self.memory_report)

    # -------------------------------------------------- commands

    def cmd_co(self, a):
        self.need_root()
        log = self.ctx.log("co")
        if a.action == "start":
            self.preflight()
            co.start(self.ctx, self.open_smu, self.engine, a, self.launch, self.watchdog_available, self.probe_kw)
            self.started("search")
            return 0
        if a.action == "set":
            hardware.refuse_notebook(self.machine())
            values = options.integers(a.values)
            if values is None:
                raise TuneError("give one integer per core, separated by commas, e.g. -20,-25,-20,-10,-30,-30")
        st = self.ctx.store.load("co")
        quiet = print if a.action == "probe" else (lambda msg: None)
        s = self.open_smu(quiet)
        kw = self.probe_kw or {}
        if a.action == "get":
            slots = self.stored_slots(st, s) or smu.probe(s, quiet, None, calibrate=False, **kw)[1]
            self.out("CO per core: " + smu.fmt(s.co_get_all(slots)))
            return 0
        if a.action == "probe":
            self.no_series_runs()       # it loads every core for some seconds: beside a test that would be the test's failure
            _, slots = smu.probe(s, print, lambda cpu: self.engine.load_cpu(cpu, co.CALIBRATION_LOAD_S), **kw)
            self.out("\nLinux core -> SMU slot: " + ", ".join(f"{k}->{x}" for k, x in enumerate(slots)))
            return 0
        # never under a running series: a CO search would lose its values, the others test with the CO as set
        self.no_series_runs()
        slots = self.stored_slots(st, s) or smu.probe(s, quiet, lambda cpu: self.engine.load_cpu(cpu, co.CALIBRATION_LOAD_S),
                                                      writes=True, **kw)[1]
        if len(values) != len(slots):
            raise TuneError(f"need {len(slots)} values, one per core")
        if not all(s.co_min <= v <= smu.CO_MAX for v in values):
            raise TuneError(f"CO values must be between {s.co_min} and +{smu.CO_MAX}")
        s.log = log
        s.apply_values(slots, values)
        self.out("applied (lost at the next reboot): " + smu.fmt(values))
        self.out("With a Curve Shaper table in the BIOS these values do not test what the BIOS would do with them: enter "
                 "them there for that.")
        if any(v > 0 for v in values):
            self.out("A positive value raises that core's voltage. The CO searches give one only to a core that fails "
                     "at 0 (unstable at stock settings), and never more than +" + str(smu.CO_MAX) + ".")
        return 0

    def cmd_curve(self, a):
        self.need_root()
        kw = self.probe_kw or {}
        if a.action == "probe":
            ok = curve.curve_probe(self.windows, self.engine, a.points, self.out, kw.get("sysfs"), kw.get("sleep", time.sleep))
            return 0 if ok else 1
        if a.action == "live-test":
            return self.live_test(a)
        if a.action == "points":
            return self.curve_points(a)
        self.preflight()            # start and verify
        if a.action == "verify":
            curve.curve_verify(self.ctx, self.open_smu, a, self.launch, self.sysfs())
            self.started("verification")
            return 0
        curve.curve_start(self.ctx, self.open_smu, self.engine, self.windows, a, self.launch, self.watchdog_available,
                           self.out, self.probe_kw, live_check=self.table_check, points_check=self.stage_points)
        self.started("search")
        return 0

    def table_check(self, s):
        """For `curve start`, before the stage writes anything: can the Curve Shaper be written and read back at runtime here
        (livetest.py)? TuneError when a table is in effect already: the search needs 0 in every field."""
        if self.ctx.systemd.is_active():        # one that is only unfinished does not disturb the check
            self.no_series_runs()
        zero = smu.shaper_rows([0] * smu.SHAPER_TIERS)
        why = None
        try:
            now = s.shaper_read()
        except smu.SmuError as e:
            why = str(e)
        else:
            if now != zero:
                raise TuneError(f"the Curve Shaper is not 0 ({smu.shaper_text(now)}). Set every field of it to 0 in the BIOS, "
                                f"reboot, then run this again. Nothing was changed.")
        details = []
        if why is None:
            self.out("checking whether the Curve Shaper can be written at runtime (about 40 s; its points go up for a moment):")
            try:
                if not os.path.exists(MSR_FILE):            # nothing loads it at boot; the check reads the voltage there
                    self.ctx.system.run(["modprobe", "msr"])
                cores = smu.cores_in_order(self.sysfs())
                if not all(livetest.LiveTest(s, self.windows, self.engine, self.msrs, cores, s.platform.family, details.append,
                                             self.ctx.system.time, self.ctx.system.sleep).run()):
                    why = "the voltage or the table did not follow a write"
                else:                           # every point takes a write: not to be found out after the search
                    try:
                        s.shaper_apply(smu.shaper_rows([1] * smu.SHAPER_TIERS))
                    finally:
                        s.shaper_apply(zero)
            except TuneError as e:
                why = str(e)
            finally:
                self.msrs.close()
            if s.shaper_read() != zero:
                raise TuneError("the Curve Shaper did not go back to 0 after the check: reboot to get the BIOS values back. The "
                                "search was not started.")
        if why is None:
            self.out("  yes: every test of the search writes the real table, and the whole table is then tested and raised until "
                     "it passes. You enter only that one in the BIOS")
            return True
        for line in [*details, f"  no ({why}): the search emulates the table with the CO, and only `curve verify` tests the "
                               f"table itself, in the BIOS"]:
            self.out(line)
        return False

    def live_test(self, a):
        """`curve live-test` (livetest.py): at the BIOS values, and with no series under way."""
        m = self.machine()
        hardware.refuse_notebook(m)
        if m.platform is not smu.GRANITE_RIDGE:
            raise TuneError(f"the Curve Shaper exists on Ryzen 9000 only; this CPU is {m.platform.name}")
        self.no_series_runs()
        why = self.windows.problem()
        if why:
            raise TuneError(f"frequency windows are not available here, and the voltage is compared at one clock: {why}")
        log = self.ctx.log("shaper")
        s = self.open_smu(log)
        slots = smu.probe(s, lambda msg: None, None, calibrate=False, **(self.probe_kw or {}))[1]
        co_now = s.co_get_all(slots)
        if any(co_now):
            raise TuneError(f"the CO in effect is {smu.fmt(co_now)}: set it to 0 on every core in the BIOS (or stop the search "
                            f"that wrote it), then run this again. Nothing was changed.")
        self.out(f"{m.cpu.name}, SMU firmware {self.transport.firmware()}, ryzen_smu {self.transport.version()}")
        log("Curve Shaper live test: writes one point of the table for some seconds, then its old values")
        cores = smu.cores_in_order(self.sysfs())
        try:
            writes, reads = livetest.LiveTest(s, self.windows, self.engine, self.msrs, cores, m.platform.family, self.out,
                                              self.ctx.system.time, self.ctx.system.sleep).run()
        finally:
            self.msrs.close()
        self.out(livetest.verdict(writes, reads))
        log(livetest.verdict(writes, reads))
        return 0

    def cpu_points(self, s, slots):
        """(what names this CPU for points.py, the logical CPUs of its cores, the CCD of each core)."""
        groups = smu.ccd_groups(self.sysfs())
        name = s.cpu.name if s.cpu else "?"
        return (points.cpu_key(name, s.platform.name, slots), [cpus for g in groups for cpus in g],
                [n for n, g in enumerate(groups) for _ in g])

    def kept_points(self, cpu, cores):
        """The stored results of this CPU's cores (points.py): what `curve start` judges."""
        return {k: r for k, r in points.load(self.ctx.paths.points, cpu).items() if k < len(cores)}

    def judged_points(self, results, cores, ccd):
        """(points, None) or (None, why there are none), as `curve start` takes them from these results: the four points Min
        to High when every measured core has the same (points.agreed). Else, on a CPU with more than one CCD, four for each
        CCD (points.per_ccd). A CPU with one CCD is judged as before there were windows for each CCD."""
        tops = [self.windows.range_khz(cores[ccd.index(n)][0])[1] for n in sorted(set(ccd))]
        got, why = points.agreed(results, tops[0])
        if got is None and len(tops) > 1:
            got, why = points.per_ccd(results, ccd, tops)
        return got, why

    def measure_points(self, s, cores, chosen, cpu, steps=points.STEPS):
        """Measures these cores one after the other, keeps each result at once, and says it. Returns {core: result}."""
        results = {}
        sweep = points.Sweep(s, self.windows, self.engine, self.msrs, s.platform.family, self.ctx.system.time,
                             self.ctx.system.sleep, steps)
        try:
            for k in chosen:
                self.out(f"core {k}: held at one clock after another, about {points.MINUTES_A_CORE} minutes ...")
                readings = sweep.run(cores, k)
                results[k] = {**points.evaluate(readings), "steps": steps, "readings": readings}
                points.save(self.ctx.paths.points, cpu, {k: results[k]}, self.ctx.system.time())
                for line in points.lines(k, cores[k], results[k]):
                    self.out(line)
        finally:
            self.msrs.close()
        return results

    def curve_points(self, a):
        """`curve points` (points.py): at the BIOS values, with no series under way. It measures, also when a result is
        there."""
        m = self.machine()
        hardware.refuse_notebook(m)
        if m.platform is not smu.GRANITE_RIDGE:
            raise TuneError(f"the Curve Shaper exists on Ryzen 9000 only; this CPU is {m.platform.name}")
        if not 1 <= a.steps <= points.STEPS_MOST:
            raise TuneError(f"--steps takes 1 to {points.STEPS_MOST}")
        self.no_series_runs()
        why = self.windows.problem()
        if why:
            raise TuneError(f"frequency windows are not available here, and each reading is taken at one clock: {why}")
        log = self.ctx.log("shaper")
        s = self.open_smu(log)
        slots = smu.probe(s, lambda msg: None, None, calibrate=False, **(self.probe_kw or {}))[1]
        co_now = s.co_get_all(slots)
        if any(co_now):
            raise TuneError(f"the CO in effect is {smu.fmt(co_now)}: set it to 0 on every core in the BIOS (or stop the search "
                            f"that wrote it), then run this again. Nothing was changed.")
        now = s.shaper_read()
        if now != smu.shaper_rows([0] * smu.SHAPER_TIERS):
            raise TuneError(f"the Curve Shaper is not 0 ({smu.shaper_text(now)}): the points are measured from a table of 0. "
                            f"Set every field of it to 0 in the BIOS, reboot, then run this again. Nothing was changed.")
        cpu, cores, ccd = self.cpu_points(s, slots)
        chosen = ([ccd.index(n) for n in sorted(set(ccd))] if a.cores is None else        # the first core of each CCD
                  list(range(len(cores))) if a.cores == "all" else options.parse_cores(a.cores, len(cores)))
        if not os.path.exists(MSR_FILE):
            self.ctx.system.run(["modprobe", "msr"])
        self.out(f"{m.cpu.name}, SMU firmware {self.transport.firmware()}: core(s) {', '.join(map(str, chosen))}, one after the "
                 f"other. Each point of the table is raised by {a.steps} steps for a moment, never lowered.")
        log(f"Curve Shaper points: measuring core(s) {chosen}; the table is raised by {a.steps} steps, one point at a time")
        self.measure_points(s, cores, chosen, cpu, a.steps)
        # judged as `curve start` will: every core of this CPU that has a result, also from an earlier run
        results = self.kept_points(cpu, cores)
        rest = sorted(set(ccd) - {ccd[k] for k in results})
        got, why = self.judged_points(results, cores, ccd) if not rest else points.agreed(results, self.windows.range_khz()[1])
        text = (f"RESULT: the CCDs of this CPU have different points Min to High, {points.per_ccd_text(got)}: `curve start` "
                f"searches with a window for each CCD" if got and isinstance(got[0], list) else
                "RESULT: the points Min to High of this CPU are " + ", ".join(map(str, got)) + " MHz"
                + (": `curve start` searches with them" if not rest else
                   f" on the cores measured so far. CCD {', '.join(map(str, rest))} has none yet: `curve start` measures one, "
                   f"and searches with these points if it has the same")
                if got else f"RESULT: no points for `curve start`, which keeps the assumed ones: {why}")
        self.out(text)
        log(text)
        return 0

    def stage_points(self, s):
        """For `curve start`, where the table can be written (table_check): the points Min to High of this CPU, measured once
        and kept (points.py): four, or four for each CCD where the CCDs have different ones (judged_points). None when they
        are to be the assumed ones. A failure of the measurement is no failure of the start."""
        try:
            slots = smu.probe(s, lambda msg: None, None, calibrate=False, **(self.probe_kw or {}))[1]
            cpu, cores, ccd = self.cpu_points(s, slots)
            results = self.kept_points(cpu, cores)
            missing = [ccd.index(n) for n in sorted(set(ccd) - {ccd[k] for k in results})]      # a core of every CCD
            if missing:
                self.out(f"measuring where the Curve Shaper's points lie on this CPU, once (core(s) "
                         f"{', '.join(map(str, missing))}; each point is raised for a moment, never lowered):")
                results.update(self.measure_points(s, cores, missing, cpu))
            while len(set(ccd)) > 1 and (more := points.next_cores(results, ccd)):
                self.out(f"  the readings of a core did not count, so another core of its CCD is measured (core(s) "
                         f"{', '.join(map(str, more))}):")
                results.update(self.measure_points(s, cores, more, cpu))
            got, why = self.judged_points(results, cores, ccd)
        except (TuneError, OSError) as e:
            got, why = None, str(e)
        if got and isinstance(got[0], list):
            self.out(f"  the CCDs of this CPU have different points Min to High, measured: {points.per_ccd_text(got)}. Each "
                     f"CCD gets its own frequency windows")
        elif got:
            self.out("  the points Min to High, measured on this CPU: " + ", ".join(map(str, got)) + " MHz")
        else:
            self.out(f"  no measured points ({why}): the search keeps the assumed ones. `sudo gratwanderung-tune curve points` "
                     f"measures again")
        return got

    def cmd_plan(self, a):
        """The text of a plan, which is a plan again, and as a comment how long it takes. A wrong one is an error (plan.read)."""
        name = a.name
        if name is None:
            try:
                name = plan.FAMILIES[self.machine().platform.family]
            except TuneError:
                name = plan.BUILT_IN[-1]        # on another CPU plans can still be read and checked
        text = plan.source(name)
        cores = len(smu.linux_cores(self.sysfs()))
        hours = co.least_hours(plan.read(text, name), cores)
        self.out(f"{text.rstrip()}\n\n# About {hours:.1f} h on {cores} cores when nothing fails at the end; every failure "
                 f"adds to it.")
        return 0

    def cmd_results(self, a):
        for line in results.lines(self.ctx.paths):
            self.out(line)
        return 0

    def no_series_runs(self):
        active = self.ctx.store.active()
        if active and not self.ctx.store.stopping() and series_running(active, self.ctx.store.load(active)):
            raise TuneError(f"a {active} series is running; stop it first (sudo gratwanderung-tune stop)")

    def cmd_rank(self, a):
        self.need_root()
        self.preflight()
        rank.start(self.ctx, self.open_smu, self.engine, self.windows, a, self.launch, self.watchdog_available, self.probe_kw)
        self.started("experiment")
        return 0

    def cmd_bios(self, a):
        self.need_root()
        cfg = CONFIGS[a.cmd]
        if a.action in ("start", "volts"):
            self.preflight()
        if a.action == "start":
            def gpu_usable():
                ok, text = self.engine.gpu_selftest()
                if not ok:
                    self.out(f"no usable iGPU load ({text}): the test runs without the iGPU part")
                return ok
            st = bios_series.start(self.ctx, cfg, a, self.launch, sensor=self.vsoc if cfg is SOC else None,
                                   gpu_usable=gpu_usable,
                                   co_gate=lambda: hardware.refuse_notebook(self.machine()))
            if st.get("sensor"):
                self.out(f"Testing the current VSOC now (after the boot wait of {install.BOOT_WAIT_S} s if the machine "
                         f"just started). "
                         "Progress: gratwanderung-tune status")
            elif st.get("pending") is not None:
                self.out(f"Testing {bios_series.volts(st['pending'])} now ({st['minutes']:g} min). "
                         f"Progress: gratwanderung-tune status")
            else:
                self.out(bios_series.next_step(st, cfg).text)
            return 0
        if a.action == "volts":
            mv = bios_series.enter_volts(self.ctx, cfg, a.volts, self.launch)
            self.out(f"Testing {bios_series.volts(mv)} now. Progress: gratwanderung-tune status")
            return 0
        adv = bios_series.enter_fail(self.ctx, cfg, a.volts)
        self.out(adv.text)
        return 0

    def status_text(self, lines=12):
        body, log = self.status_parts(lines)
        return "\n".join(body + (["", *log] if log else []))

    def status_parts(self, lines):
        """(the lines on the series, the last lines the active one logged since its start)."""
        store, boot = self.ctx.store, self.ctx.system.boot_id()
        out, started = [], None
        try:
            active = store.active()
        except TuneError as e:
            active = None
            out.append(str(e))
        shown = 0
        for kind in sorted(KINDS, key=lambda k: k != active):
            try:
                st = store.load(kind)
            except TuneError as e:
                out += [str(e), ""]
                continue
            if not st:
                continue
            shown += 1
            mark = ""
            if kind == active:
                started = st.get("created")
                mark = "  [paused: STOP]" if store.stopping() and series_running(kind, st) else "  [active]"
            out.append(f"== {status_title(kind, st)}{mark}")
            if st.get("error"):
                out.append(f"the service stopped with an error: {st['error']} (it tries again at the next boot; "
                           f"journalctl -u {install.UNIT_NAME} has the details)")
            out += self.series_lines(kind, st, boot)
            out.append("")
        if not shown:
            out.append("no series yet")
        path, n = store.newest_archived()
        if path:
            out.append(f"earlier series: {n} (gratwanderung-tune results), the newest {path}")
        if active:
            out.append(f"service {install.UNIT_NAME}: {'running' if self.ctx.systemd.is_active() else 'not running'}")
        rep = recovery.recovery_test_report(self.ctx.paths, self.ctx.system)
        if rep:
            out.append(rep)
        tail = self.ctx.log(active).tail(lines, started) if active and lines > 0 else []
        return "\n".join(out).split("\n"), (["log:"] + ["  " + t for t in tail] if tail else [])

    def series_lines(self, kind, st, boot):
        if kind == "co":
            return co.status_lines(st, boot, self.ctx.system.time())
        if kind == "shaper":
            return curve.status_lines(st, boot, self.ctx.system.time())
        if kind == rank.KIND:
            try:
                found = self.ctx.store.load("co")
            except TuneError:
                found = None
            return rank.status_lines(rank.judged_by(st, found), boot, rank.result_path(self.ctx.paths, st),
                                     self.ctx.system.time())
        return bios_series.status_lines(st, CONFIGS[kind], boot)

    def watch_parts(self, log=True):
        """`status --watch`: (title, sections, the log since the start of the active series) for watch.frame(). First what
        changes every second. Read every two seconds on the machine under test, so nothing is read that is not shown."""
        store, boot = self.ctx.store, self.ctx.system.boot_id()
        top, sections, kinds, started = [], [], [], None
        try:
            active = store.active()
            kinds = [active] if active else KINDS
        except TuneError as e:
            active = None
            top.append(Row(str(e), bad=True))
        for kind in kinds:
            try:
                st = store.load(kind)
            except TuneError as e:
                top.append(Row(str(e), bad=True))
                continue
            if not st:
                continue
            if active:
                started = st.get("created")
            if st.get("error"):
                top.append(Row(f"the service stopped with an error: {st['error']} (it tries again at the next boot; "
                               f"journalctl -u {install.UNIT_NAME} has the details)", bad=True))
            if kind == "co":
                own = co.watch_sections(st, boot, self.ctx.system.time())
            elif kind == "shaper":
                own = curve.watch_sections(st, boot, self.ctx.system.time())
            else:
                own = watch.sections_from_lines(self.series_lines(kind, st, boot))
            head, rest = (list(own[0].rows), own[1:]) if own and not own[0].title else ([], own)
            if active:
                top = [*head, *top]
            else:                                   # no active series: every one there is, under its name
                rest = [Section(series_name(kind), head), *rest]
            if active and store.stopping() and series_running(kind, st):
                top.append(Row("paused: stopped with `gratwanderung-tune stop`; its start command resumes it", bad=True))
            sections += rest
        if not sections and not top:
            top.append("no series yet")
        if active:
            service = f"service {'running' if self.ctx.systemd.is_active() else 'not running'}"
            if top and isinstance(top[0], str):
                top[0] += f"   {service}"
            else:
                top.insert(0, service)
        written, est = runlog.latest_status(self.ctx.paths.logdir)
        if est and est.get("state") == "running" and time.time() - written < 30:
            test = next((s for s in sections if s.title == "test"), None)
            if test is None:
                test = Section("test", [])
                sections.insert(0, test)
            test.rows.extend(runlog.watch_rows(est))
        sections = [Section("", top)] + [s for s in sections if s.rows]
        today = time.strftime("%Y-%m-%d ")
        lines = self.ctx.log(active).lines(started) if active and log else []
        # the date goes: of today all of it, of another day its year
        return (f"Gratwanderung tune{': ' + series_name(active) if active else ''}", sections,
                [t[len(today):] if t.startswith(today) else t[5:] if DATED.match(t) else t for t in lines])

    def cpu_model(self):
        """The CPU's name for the top line of `status --watch`, read once: "AMD Ryzen 9 9950X", or "" when the kernel names
        none. A screenshot or a report of the screen then says which CPU the values belong to."""
        if self._cpu_model is None:
            try:
                self._cpu_model = hardware.short_name(smu.parse_cpuinfo(self.ctx.system.cpuinfo()).name)
            except (TuneError, OSError):
                self._cpu_model = ""
        return self._cpu_model

    def cmd_status(self, a):
        if not a.watch:
            self.out(self.status_text(12 if a.lines is None else a.lines))
            return 0
        with interrupt_on_hangup():
            return self.watch(a)

    def watch(self, a):
        rows = watch.LOG_MAX if a.lines is None else a.lines            # of the log

        def read():
            title, sections, log = self.watch_parts(log=rows > 0)
            return title, (self.cpu_model(), time.strftime("%H:%M:%S")), sections, log
        if sys.stdout.isatty():
            return watch.screen(read, self.out, log_rows=rows)
        try:                        # not a terminal: the same as plain lines, again and again
            while True:
                title, (cpu, clock), sections, log = read()
                log = ["", "log:", *("  " + t for t in log[-rows:])] if log else []
                self.out("\n".join([f"{clock}  {title}{'   ' + cpu if cpu else ''}", "", *watch.plain_lines(sections), *log, ""]),
                         flush=True)
                time.sleep(watch.EVERY_S)
        except KeyboardInterrupt:
            return 0

    def stop_series(self):
        """STOP file, service stopped and removed, recovery settings and frequency limits restored. Of a series that is under
        way, the test that ran is no crash, and CO (and Curve Shaper) go back to 0, unless the BIOS holds the values under
        test (`curve verify`). One that is not (finished, or halted for good) has nothing applied, and its result may be in
        the BIOS by now: nothing is written. Returns (the active series, None when it was stopped, else its phase), (None,
        None) without one."""
        store = self.ctx.store
        store.set_stop(True)
        self.ctx.systemd.stop()
        self.ctx.systemd.remove()
        recovery.KernelSettings(self.ctx.paths.sysctl_saved, lambda msg: None,
                                machinecheck=self.ctx.paths.machinecheck).restore()
        self.windows.restore()
        kind = store.active()
        st = store.load(kind) if kind else None
        if not st:
            return None, None
        if not series_running(kind, st):
            return kind, st.get("phase")
        log = self.ctx.log(kind)
        with self.ctx.lock:
            st = store.load(kind)
            # Stopped on purpose: not a crash, even if the service was killed. But a test that an earlier boot left is a
            # crash that the service has not counted yet (it waits some seconds after the boot): that record stays.
            changed = runtime.timer_stop(st, self.ctx.system.time())    # a service that was killed did not stop it
            if (st.get("testing") or {}).get("boot") == self.ctx.system.boot_id():
                st["testing"] = None
                changed = True
            if changed:
                store.save(kind, st)
        if kind in CONFIGS:
            if st.get("with_co"):
                try:
                    if CoHook(self).release():
                        log("CO back to 0 (BIOS)")
                except (TuneError, OSError) as e:
                    log(f"could not reset CO to 0: {e} (a reboot does it)")
            log(f"stopped. {bios_series.next_step(st, CONFIGS[kind]).text}")
        elif kind == "shaper" and st["phase"] == "verify":
            log("stopped; the BIOS values stay (the verification writes nothing). `sudo gratwanderung-tune curve "
                "verify` resumes it.")
        else:
            resume, what = {"co": (co.RESUME, "search"), "shaper": ("curve start", "search"),
                            rank.KIND: (rank.COMMAND, "experiment")}[kind]
            try:
                s = self.open_smu(log)
                why = self.other_machine(st, s)
                if why:
                    # as the service (RuntimeSeries.service): another machine means a power cycle, the BIOS values hold
                    log(f"stopped; nothing was written: this is not the machine the series started on ({why}), so the "
                        f"BIOS values are in effect")
                elif kind == "shaper" and st.get("live"):
                    s.reset_with_shaper(st["slots"])
                    log(f"stopped; CO and Curve Shaper back to 0 (BIOS). `sudo gratwanderung-tune {resume}` resumes the {what}.")
                else:
                    s.apply_values(st["slots"], [0] * len(st["slots"]))
                    log(f"stopped; CO back to 0 (BIOS). `sudo gratwanderung-tune {resume}` resumes the {what}.")
            except (TuneError, OSError) as e:
                log(f"stopped; could not reset the values to 0: {e} (a reboot does it)")
        return kind, None

    def cmd_stop(self, a):
        self.need_root()
        kind, phase = self.stop_series()
        if kind is None:
            self.out("no series to stop")
        elif phase is not None:
            self.out(f"no series is running (the {series_name(kind)}: {phase}): nothing was stopped, and the CO values "
                     f"were not touched")
        return 0

    def cmd_uninstall(self, a):
        self.need_root()
        p = self.ctx.paths
        try:
            self.stop_series()
        except TuneError as e:
            self.out(f"note: {e}")
        self.ctx.systemd.remove()
        for d in (p.lib, p.var, p.run) + ((p.logdir,) if a.purge_logs else ()):
            if os.path.exists(d):
                shutil.rmtree(d)
                self.out(f"removed {d}")
        if not a.purge_logs and os.path.exists(p.logdir):
            self.out(f"kept the logs in {p.logdir} (--purge-logs deletes them)")
        self.out("Done. The BIOS values stay as you set them.")
        return 0

    def cmd_recovery(self, a):
        self.need_root()
        if not a.yes_reset_this_machine:
            raise TuneError("this resets the machine: add --yes-reset-this-machine")
        if self.ctx.systemd.is_active():
            raise TuneError("a series is running; stop it first (sudo gratwanderung-tune stop)")
        log = self.ctx.log("recovery")
        self.out("Arming the hardware watchdog without feeding it. Save your work: the machine resets in about "
                 f"{recovery.WATCHDOG_TIMEOUT_S} s. After the reboot, `gratwanderung-tune status` shows the result.")
        recovery.recovery_test(self.ctx.paths, self.ctx.system, recovery.Watchdog(log, self.ctx.system.run), log)
        return 1

    def cmd_service(self, a):
        self.need_root()
        stop = self.ctx.stop

        def on_signal(signum, frame):
            stop.request()            # the engine loop sees it within 0.5 s and ends the test (no async raise)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, on_signal)
        store = self.ctx.store
        kind = store.active()
        if kind is None:
            self.out("no active series")
            self.ctx.finish_service()
            return 0
        # Armed only while a series runs. One that hands over to the next (the CO search to the Curve Shaper stage) runs that
        # one in the same process. Checked again at each series: a CO search that was done with the hand-over still pending
        # (a crash in between) was not running at the start, but the stage is.
        with contextlib.ExitStack() as stack:
            armed = False
            while True:
                try:
                    if not armed and series_running(kind, store.load(kind)) and not store.stopping():
                        stack.enter_context(self.recovery(self.ctx.log(kind)))
                        armed = True
                    self.clear_error(kind)
                    self.series(kind).service()
                except Exception as e:
                    self.note_error(kind, e)
                    raise
                nxt = store.active()
                if nxt == kind or nxt is None or store.stopping() or not series_running(nxt, store.load(nxt)):
                    break
                kind = nxt
        return 0

    def note_error(self, kind, e):
        """Stored in the state, so `status` shows it. The service tries again at the next boot. The running time stops, also
        after an error that came before the series ran (the driver is gone after a freeze): until then nothing counts."""
        try:
            with self.ctx.lock:
                st = self.ctx.store.load(kind)
                if st is not None:
                    st["error"] = f"{type(e).__name__}: {e}"[:300]
                    runtime.timer_stop(st, self.ctx.system.time())
                    self.ctx.store.save(kind, st)
        except (TuneError, OSError):
            pass

    def clear_error(self, kind):
        with self.ctx.lock:
            st = self.ctx.store.load(kind)
            if st is not None and "error" in st:
                del st["error"]
                self.ctx.store.save(kind, st)

    def cmd_boot_wait(self, a):
        up = self.ctx.system.uptime()
        if up < install.BOOT_WAIT_S:
            self.ctx.system.sleep(install.BOOT_WAIT_S - up)   # let the boot settle
        return 0

    def cmd_memory(self, a):
        self.need_root()
        for line in memory.report_lines(self.memory_report(), raw=a.raw):
            self.out(line)
        return 0

    def cmd_vid(self, a):
        self.need_root()
        if not 1 <= a.seconds <= 3600:
            raise TuneError("--seconds takes 1 to 3600")
        cpu = smu.parse_cpuinfo(self.ctx.system.cpuinfo())
        family = smu.platform_for(cpu).family           # the register's layout is known for these CPUs only
        cores = smu.cores_in_order(self.sysfs())
        co_now = pm = None
        notes = []
        try:
            s = self.open_smu(notes.append)
            pm = s.pm_raw
            slots = (self.stored_slots(self.ctx.store.load("co"), s)
                     or smu.probe(s, lambda msg: None, None, calibrate=False, **(self.probe_kw or {}))[1])
            co_now = s.co_get_all(slots)
        except (TuneError, OSError) as e:
            notes.append(f"{'CO' if pm else 'CO and core rail'} not read: {e}")
        try:
            r = vid.take(self.msrs, cores, family, a.seconds, pm, self.tctl, self.ctx.system.time, self.ctx.system.sleep)
        finally:
            self.msrs.close()
        r.notes = notes + r.notes
        for line in vid.report_lines(r, cpu.name, co_now):
            self.out(line)
        return 0

    def cmd_doctor(self, a, out=None):
        from .doctor import doctor
        return doctor(self.ctx, out or self.out, (self.probe_kw or {}).get("sysfs"))

    def read_new_cpu(self, file):
        """What `report --new-cpu` reads on top (newcpu.py)."""
        self.need_root()
        self.no_series_runs()
        newcpu.check(self.ctx.system)
        if file and os.path.exists(file):           # before the minutes the readings take
            raise report.exists_already(file)
        if not install.find_binary(ENGINE_NAME, self.ctx.paths):
            raise TuneError(f"{ENGINE_NAME}, which loads the cores, was not found: keep the two programs in one folder")
        self.load_smu_driver(self.out)
        if not self.transport.present() and not self.ctx.system.has_module(smu.DRIVER_MODULE):
            raise TuneError(f"the {smu.DRIVER_MODULE} driver is not installed, and everything needed is read through it. "
                            f"`gratwanderung-tune doctor` shows how to install it")
        return newcpu.read(self.ctx.system, self.transport, self.ctx.lock,
                           lambda cpu: self.engine.load_cpu(cpu, co.CALIBRATION_LOAD_S), self.out, **(self.probe_kw or {}))

    def cmd_report(self, a):
        new_cpu = self.read_new_cpu(a.file) if a.new_cpu else None
        exe = install.find_binary(ENGINE_NAME, self.ctx.paths)
        rc, info = self.ctx.system.run([exe, "info"]) if exe else (127, "")
        if rc:
            info += f"(gratwanderung info ended with exit code {rc})\n"
        lines = []
        self.cmd_doctor(a, lines.append)
        path, n = report.make(self.ctx.paths, a.file, self.ctx.system.time(), info, "\n".join(lines) + "\n",
                              self.status_text() + "\n", smu.parse_cpuinfo(self.ctx.system.cpuinfo()).name, new_cpu)
        self.out(f"wrote {path} ({n} files: CPU, requirements, results, logs). Home folders, the host name, UUIDs and "
                 f"addresses are replaced. Nothing was sent: read it, then attach it to a hardware report:\n"
                 f"{smu.HARDWARE_REPORT_URL}")
        return 0

    def run(self, a):
        if a.cmd == "service":
            return self.cmd_service(a)          # it handles SIGTERM and SIGHUP itself
        with interrupt_on_hangup():
            return self.command(a)

    def command(self, a):
        return {"co": self.cmd_co, "curve": self.cmd_curve, "soc": self.cmd_bios, "dram": self.cmd_bios,
                "status": self.cmd_status, "stop": self.cmd_stop, "uninstall": self.cmd_uninstall, "recovery": self.cmd_recovery,
                "service": self.cmd_service, "boot-wait": self.cmd_boot_wait, "doctor": self.cmd_doctor,
                "memory": self.cmd_memory, "vid": self.cmd_vid, "rank": self.cmd_rank, "report": self.cmd_report,
                "results": self.cmd_results, "plan": self.cmd_plan}[a.cmd](a)


@contextlib.contextmanager
def interrupt_on_hangup():
    """A foreground command ends on SIGTERM and SIGHUP (a closed terminal, a dropped SSH session) as on Ctrl-C, so its
    finally blocks run (watchdog closed, kernel settings, frequency windows and CO back). Further ones are ignored meanwhile."""
    sigs = (signal.SIGTERM, signal.SIGHUP)

    def handler(signum, frame):
        for s in sigs:
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt(signal.Signals(signum).name)

    old = {s: signal.signal(s, handler) for s in sigs}
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


# ------------------------------------------------------------------ arguments


def build_parser():
    ap = argparse.ArgumentParser(prog="gratwanderung-tune", description=DESCRIPTION,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"gratwanderung-tune {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    c = sub.add_parser("co", help="Curve Optimizer search, per core, at runtime")
    cs = c.add_subparsers(dest="action", required=True, metavar="ACTION")
    s = cs.add_parser("start", help="start (or resume) the search")
    add_co_options(s)
    cs.add_parser("get", help="show the current CO values")
    se = cs.add_parser("set", help="apply CO values by hand (lost at the next reboot)")
    se.add_argument("values", help="comma-separated, one per core, e.g. -20,-25,-20,-10,-30,-30")
    cs.add_parser("probe", help="read-only checks and the core-slot map")

    cv = sub.add_parser("curve", help="Ryzen 9000: the Curve Shaper stage, on top of the CO search's result")
    cvs = cv.add_subparsers(dest="action", required=True, metavar="ACTION")
    s = cvs.add_parser("start", help="start (or resume) the Curve Shaper stage; without a finished CO search that "
                                     "search runs first, and the stage follows it")
    add_co_options(s, curve=True)
    sd = shaper_policy.DEFAULTS
    s.add_argument("--range", type=int, default=None,
                   help=f"shaper values from -R to +R (default {sd['range']})")
    s.add_argument("--points", type=points_mhz, default=None, metavar="MIN,LOW,MED,HIGH",
                   help="the Curve Shaper frequency points in MHz (default "
                        + ",".join(str(x) for x in freqwin.DEFAULT_POINTS_MHZ) + ", or the same shares of the CPU's maximum "
                        "when that is not more than 50 MHz above the last one; Max is the CPU's maximum)")
    s.add_argument("--band-core-minutes", type=options.number, default=None,
                   help=f"the long test of a core in a band (default {sd['core_minutes']:g})")
    s.add_argument("--band-minutes", type=options.number, default=None,
                   help=f"the all-core test of each band, and of each band alone in `curve verify` (default "
                        f"{sd['band_minutes']:g}); once it has failed in a band, at least "
                        f"{shaper_policy.ALLCORE_AGAIN_MINUTES:g} there")
    p = cvs.add_parser("probe", help="check that the frequency windows hold under load (about 30 s)")
    p.add_argument("--points", type=points_mhz, default=None, metavar="MIN,LOW,MED,HIGH",
                   help="the Curve Shaper frequency points in MHz")
    t = cvs.add_parser("live-test", help="experiment: can the table be written and read back at runtime here? (40 s; CO 0 "
                                         "in the BIOS; the values go back at the end)")
    pt = cvs.add_parser("points", help="experiment: measure where the frequency points of the Curve Shaper lie on this CPU "
                                       f"(about {points.MINUTES_A_CORE} minutes a core; CO and Curve Shaper 0 in the BIOS; the "
                                       "table is only raised, and goes back at the end). `curve start` does it once by itself")
    pt.add_argument("--cores", metavar="K,...|all",
                    help="the cores to measure, as `status` numbers them (default: the first core of each CCD)")
    pt.add_argument("--steps", type=int, default=points.STEPS,
                    help=f"how far a point is raised (default {points.STEPS}, at most {points.STEPS_MOST})")
    v = cvs.add_parser("verify", help="after entering the result in the BIOS and rebooting: test the real values")
    v.add_argument("--final-hours", type=options.number, default=None,
                   help=f"the hours of all phases that end the tests of all cores (default {sd['verify_hours']:g}); the whole "
                        f"verification takes about 8 h on 6 cores")
    v.add_argument("--table-entered", action="store_true",
                   help="go on although the tool reads another Curve Shaper than the result: you have checked the fields in "
                        "the BIOS")
    add_same_cpu_option(v)

    for cfg in (SOC, DRAM):
        b = sub.add_parser(cfg.kind, help=f"{cfg.title} series (you change the value in the BIOS)")
        bs = b.add_subparsers(dest="action", required=True, metavar="ACTION")
        s = bs.add_parser("start", help="start a series (or continue it) and test the current BIOS value")
        s.add_argument("--volts", type=options.number, help=f"{cfg.title} set in the BIOS right now, e.g. {cfg.example} "
                                                   f"(needed for a new series)")
        s.add_argument("--minutes", type=options.number, default=None,
                       help=f"test length per step (default {bios_series.DEFAULT_MINUTES:g})")
        s.add_argument("--fresh", action="store_true", help="forget earlier steps")
        if cfg is SOC:
            s.add_argument("--with-co", action="store_true", help="apply the CO search result during the tests")
            s.add_argument("--no-gpu", action="store_true", help="no iGPU load during the tests")
        else:
            s.add_argument("--rail", choices=sorted(RAILS), default=None,
                           help=f"which BIOS voltage you change (default {bios_series.DEFAULT_RAIL})")
        v = bs.add_parser("volts", help="after a BIOS change and reboot: the value now set; starts its test")
        v.add_argument("volts", type=options.number, nargs="?", help=f"e.g. {cfg.example} (default: the advised value)")
        f = bs.add_parser("fail", help="record a value that did not boot (or did not train)")
        f.add_argument("volts", type=options.number)

    rk = sub.add_parser("rank", help="experiment: find the load that makes a core fail fastest, just past its "
                                     "CO limit")
    rks = rk.add_subparsers(dest="action", required=True, metavar="ACTION")
    s = rks.add_parser("start", help="start (or resume) the experiment")
    rank.add_start_options(s)
    add_same_cpu_option(s)

    st = sub.add_parser("status", help="progress, results and the next value")
    st.add_argument("--watch", action="store_true",
                    help=f"full screen in the look of the engine's display, new every {watch.EVERY_S} s: the active series, "
                         f"its running test and its log; the arrow keys, PgUp, PgDn, Home and End scroll through the "
                         f"log (End: back to its newest lines), and after Tab through the part above it when that "
                         f"does not fit; q closes it (the series runs on)")
    st.add_argument("-n", "--lines", type=int, default=None,
                    help=f"log lines to show (default 12; with --watch the rows of the log: as many as the window has "
                         f"room for, at most {watch.LOG_MAX})")
    pl = sub.add_parser("plan", help="show the search plan, the tests that `co start` runs, or check one of your own")
    pl.add_argument("name", nargs="?", metavar="PLAN",
                    help=f"{' or '.join(plan.BUILT_IN)}, or a file (default: the plan for this CPU). To write your own: "
                         f"gratwanderung-tune plan > my.plan")
    sub.add_parser("results", help="every series on this machine with its result, the archived ones too")
    sub.add_parser("stop", help="stop the series (CO and Curve Shaper back to 0); start resumes it")
    m = sub.add_parser("memory", help="memory speed, timings and voltages as they are now (read-only)")
    m.add_argument("--raw", action="store_true", help="also print the register values (for a bug report)")
    vi = sub.add_parser("vid", help="the voltage the cores ask for, their clocks, and the core rail (read-only)")
    vi.add_argument("--seconds", type=options.number, default=vid.DEFAULT_SECONDS,
                    help=f"how long to sample (default {vid.DEFAULT_SECONDS}). It starts no load: run one in another terminal")
    sub.add_parser("doctor", help="check what is needed and print the install commands for what is missing")
    rp = sub.add_parser("report", help="one file with the CPU, the results and the logs, to attach to a hardware report")
    rp.add_argument("file", nargs="?", metavar="FILE.zip", help="where to write it (default: a new file in this folder)")
    rp.add_argument("--new-cpu", action="store_true",
                    help="on a CPU nobody has reported yet: also read what it takes to support it. Loads one core after another, "
                         "about 10 s each; writes no value (root)")
    u = sub.add_parser("uninstall", help="remove the service, the copies and the state")
    u.add_argument("--purge-logs", action="store_true", help="also delete the logs")
    r = sub.add_parser("recovery", help="crash recovery")
    rs = r.add_subparsers(dest="action", required=True, metavar="ACTION")
    t = rs.add_parser("test", help="arm the hardware watchdog and let it reset the machine")
    t.add_argument("--yes-reset-this-machine", action="store_true", help="required: the machine resets")
    sub.add_parser("service")          # hidden: no help, so argparse does not list it
    sub.add_parser("boot-wait")        # hidden
    sub.choices = HiddenChoices(sub.choices, ("service", "boot-wait"))
    return ap


class HiddenChoices(dict):
    """The command table that does not list the internal commands (the "invalid choice" error); they are still accepted."""

    def __init__(self, choices, hidden):
        super().__init__(choices)
        self.hidden = hidden

    def __iter__(self):
        return (k for k in super().__iter__() if k not in self.hidden)


def add_co_options(s, curve=False):
    """`curve start` takes them for a CO search that it has to run first; there --fresh is the stage's, without --cores."""
    co_ = "the CO search: " if curve else ""
    s.add_argument("--plan", metavar="PLAN",
                   help=f"{co_}the tests, their order, loads and lengths: {' or '.join(plan.BUILT_IN)}, or a file (default: "
                        f"the one for this CPU; `gratwanderung-tune plan` shows it). A search under way goes on with it")
    s.add_argument("--floor", type=int, default=None,
                   help=f"{co_}most negative value tried (default: the CPU's limit, -50)")
    s.add_argument("--margin", type=int, default=None,
                   help=f"{co_}added to each limit for the tests at the end (default 0); also changes a "
                        f"running search")
    s.add_argument("--loads", metavar="LIST",
                   help=f"the loads a core is tested with, comma-separated (default: "
                        f"{','.join(loads.STAGE_DEFAULT) if curve else 'as the plan says'}): `rank` finds the ones this CPU "
                        f"needs; the loads are: {', '.join(n for n, x in loads.BY_NAME.items() if not x.all_cores)}")
    s.add_argument("--known-fail", metavar="V0,V1,...",
                   help=f"{co_}per-core values already known to fail at the same boost override, e.g. from Windows "
                        "(write --known-fail=-42,-48,...); each core is then searched above that value")
    if curve:
        s.add_argument("--fresh", action="store_true",
                       help="start the Curve Shaper stage over; the CO search's result stays (`co start --fresh` "
                            "starts that search over)")
    else:
        s.add_argument("--fresh", action="store_true", help="discard an unfinished search and start over")
        s.add_argument("--cores", metavar="K,...",
                       help="search only these cores again (numbers as `status` shows them) over a finished search: the "
                            "other cores keep their results, the old state is archived (with a Curve Shaper stage that "
                            "rested on it: `curve start` then runs the stage again)")
        s.add_argument("--final-only", action="store_true",
                       help="over a finished search: every core keeps its result, and only the tests of all cores together run "
                            "again (the old state is archived, as with --cores)")
    add_same_cpu_option(s)


def add_same_cpu_option(s):
    s.add_argument(conditions.FLAG, action="store_true",
                   help="go on although the firmware ranks the cores in another order than before: it is the same CPU, and a "
                        "BIOS change moved the ranking. On another CPU start over with `co start --fresh`")


def points_mhz(text):
    try:
        return [int(x) for x in text.split(",")]
    except ValueError as e:
        raise argparse.ArgumentTypeError("give 4 frequencies in MHz, e.g. 3600,4200,4800,5300") from e


SERIES_NAMES = {"co": "CO search", "shaper": "Curve Shaper stage", rank.KIND: "load ranking"}


def series_name(kind):
    return SERIES_NAMES.get(kind) or f"{CONFIGS[kind].title} series"


def status_title(kind, st):
    if kind in SERIES_NAMES:
        return f"{'curve' if kind == 'shaper' else kind} ({SERIES_NAMES[kind]})"
    return kind


def fix_negative_values(argv):
    """`co set -20,-25,...` would look like an option (but `co set --help` is one): the values go last, after `--`."""
    argv = list(argv)
    if argv[:2] == ["co", "set"]:
        for i in range(2, len(argv)):
            if argv[i] == "--":
                break
            if re.match(r"-?\d", argv[i]):
                return argv[:i] + argv[i + 1:] + ["--", argv[i]]
    return argv


def main(argv=None, app=None):
    argv = fix_negative_values(sys.argv[1:] if argv is None else argv)
    a = build_parser().parse_args(argv)
    app = app or App()
    try:
        rc = app.run(a)
    except TuneError as e:
        print(f"gratwanderung-tune: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
