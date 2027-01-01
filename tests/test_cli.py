# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""cli.py: arguments, root checks, status without root, stop, the service dispatch, uninstall."""

import contextlib
import io
import os
import shutil
import signal
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import bios_series, cli, install, runtime, state
from gratwanderung_tune.context import Stopped


class Arguments(unittest.TestCase):
    def parse(self, *argv):
        return cli.build_parser().parse_args(cli.fix_negative_values(argv))

    def test_co_set_negative_values(self):
        a = self.parse("co", "set", "-20,-25,-20,-10,-30,-30")
        self.assertEqual((a.cmd, a.action, a.values), ("co", "set", "-20,-25,-20,-10,-30,-30"))

    def test_co_start(self):
        a = self.parse("co", "start", "--known-fail=-42,-48,-42,-26,-49,-49", "--plan", "my.plan")
        self.assertEqual((a.known_fail, a.plan, a.loads, a.margin), ("-42,-48,-42,-26,-49,-49", "my.plan", None, None))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.parse("co", "start", "--step", "5")                 # no fixed stepping: --step is no option

    def test_a_number_must_be_one(self):
        """float() takes nan and inf, and a check of the smallest value lets both through."""
        for argv in (("rank", "start", "--minutes"), ("soc", "start", "--minutes"), ("dram", "start", "--volts"),
                     ("curve", "start", "--band-minutes"), ("curve", "start", "--band-core-minutes"),
                     ("curve", "verify", "--final-hours")):
            for value in ("nan", "inf", "x"):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                    self.parse(*argv, value)
                self.assertIn(f"invalid number value: '{value}'", err.getvalue(), argv)

    def test_co_set_help(self):
        self.assertEqual(cli.fix_negative_values(["co", "set", "--help"]), ["co", "set", "--help"])
        self.assertEqual(cli.fix_negative_values(["co", "set", "-5"]), ["co", "set", "--", "-5"])
        self.assertEqual(cli.fix_negative_values(["co", "set", "-5,-6", "--help"]), ["co", "set", "--help", "--", "-5,-6"])
        self.assertEqual(cli.fix_negative_values(["co", "set", "--", "-5"]), ["co", "set", "--", "-5"])
        for values in ("-5,-6", "5,6", "-5,x"):                 # a wrong one gets the message of the command, not argparse's
            self.assertEqual(self.parse("co", "set", values).values, values)
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()) as out:
            self.parse("co", "set", "--help")
        self.assertEqual(e.exception.code, 0)
        self.assertIn("comma-separated", out.getvalue())

    def test_curve(self):
        a = self.parse("curve", "start")
        self.assertEqual((a.cmd, a.action, a.range, a.points, a.band_minutes, a.band_core_minutes, a.plan, a.fresh),
                         ("curve", "start", None, None, None, None, None, False))
        a = self.parse("curve", "start", "--points", "3500,4100,4700,5200", "--band-core-minutes", "15",
                       "--known-fail=-30,-30,-30,-30,-30,-30")
        self.assertEqual((a.points, a.band_core_minutes, a.known_fail),
                         ([3500, 4100, 4700, 5200], 15.0, "-30,-30,-30,-30,-30,-30"))
        self.assertEqual(self.parse("curve", "verify", "--final-hours", "2").final_hours, 2.0)
        self.assertEqual(self.parse("curve", "probe").points, None)
        for gone in (["--stage", "2"], ["--cores", "3"]):               # one stage, and its table is one for all cores
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.parse("curve", "start", *gone)

    def test_bios_commands(self):
        self.assertEqual(self.parse("dram", "volts").volts, None)
        self.assertEqual(self.parse("dram", "volts", "1.30").volts, 1.30)
        self.assertEqual(self.parse("soc", "fail", "1.15").volts, 1.15)
        a = self.parse("soc", "start", "--volts", "1.20", "--no-gpu")
        self.assertEqual((a.volts, a.no_gpu, a.with_co), (1.20, True, False))
        self.assertEqual(self.parse("dram", "start", "--volts", "1.35", "--rail", "vdd").rail, "vdd")

    def test_other_commands(self):
        self.assertTrue(self.parse("status", "--watch").watch)
        self.assertTrue(self.parse("uninstall", "--purge-logs").purge_logs)
        self.assertTrue(self.parse("recovery", "test", "--yes-reset-this-machine").yes_reset_this_machine)

    def test_help_hides_internal_commands(self):
        text = cli.build_parser().format_help()
        self.assertNotIn("boot-wait", text)
        self.assertNotIn("SUPPRESS", text)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            self.parse("bogus")
        self.assertIn("'recovery'", err.getvalue())
        self.assertNotIn("service", err.getvalue())
        self.assertNotIn("boot-wait", err.getvalue())
        self.assertEqual(self.parse("service").cmd, "service")      # still accepted


class Commands(fakes.AppTest):
    def test_status_without_root(self):
        self.ctx.system.root = False
        self.assertEqual(self.main("status"), (0, ""))
        self.assertEqual(self.lines, ["no series yet"])
        self.new_co_search()
        self.lines.clear()
        self.main("status")
        self.assertIn("core 5 (cpus [5, 11], slot 7)", self.lines[0])
        self.assertIn("== co (CO search)  [active]", self.lines[0])

    def test_root_needed(self):
        self.ctx.system.root = False
        for argv in (("co", "get"), ("stop",), ("dram", "volts", "1.3"), ("uninstall",), ("service",)):
            code, err = self.main(*argv)
            self.assertEqual(code, 1, argv)
            self.assertIn("needs root", err)

    def test_boot_wait(self):
        """The service starts 20 s after boot: the wait is what is left of it, and none once the machine is up longer."""
        system = self.ctx.system
        for up, waited in ((6.5, 13.5), (19.0, 1.0), (20.0, 0.0), (600.0, 0.0)):
            system.uptime = lambda up=up: up
            before = system.time()
            self.assertEqual(self.app.cmd_boot_wait(None), 0)
            self.assertAlmostEqual(system.time() - before, waited)

    def test_errors_exit_1(self):
        code, err = self.main("dram", "volts", "1.30")
        self.assertEqual(code, 1)
        self.assertIn("no active DRAM voltage series", err)

    def test_ryzen_smu_is_loaded_when_needed(self):
        """After a reboot nothing has loaded ryzen_smu: the tool loads it as root, as it loads the watchdog."""
        self.t.loaded = False
        real = self.ctx.system.run

        def run(cmd, timeout=60):
            if cmd == ["modprobe", "ryzen_smu"]:
                self.t.loaded = True
            return real(cmd, timeout)
        self.ctx.system.run = run
        self.assertEqual(self.main("co", "get")[0], 0)
        self.assertIn(["modprobe", "ryzen_smu"], self.ctx.system.runs)
        logged = []
        self.t.loaded = False
        self.app.load_smu_driver(logged.append)
        self.assertEqual(logged, ["loaded the ryzen_smu driver"])
        self.ctx.system.runs.clear()
        self.main("co", "get")
        self.assertEqual(self.ctx.system.runs, [])           # loaded: nothing to do

    def test_ryzen_smu_missing(self):
        self.t.loaded = False
        self.ctx.system.run_result["modprobe"] = (1, "")
        code, err = self.main("co", "get")
        self.assertEqual(code, 1)
        self.assertIn("could not be loaded", err)
        self.ctx.system.root = False
        self.ctx.system.runs.clear()
        self.app.load_smu_driver(lambda msg: None)
        self.assertEqual(self.ctx.system.runs, [])           # without root nothing is tried

    def test_co_get_and_set(self):
        self.new_co_search()
        code, err = self.main("co", "set", "-1,-2,-3,-4,-5,-6")
        self.assertIn("running", err)                           # refused while the search is active
        self.ctx.store.set_stop(True)
        self.assertEqual(self.main("co", "set", "-1,-2,-3,-4,-5,-6")[0], 0)
        self.assertEqual(self.lines, ["applied (lost at the next reboot): [-1 -2 -3 -4 -5 -6]",
                                      "With a Curve Shaper table in the BIOS these values do not test what the BIOS would do "
                                      "with them: enter them there for that."])
        self.lines.clear()
        self.main("co", "get")
        self.assertEqual(self.lines, ["CO per core: [-1 -2 -3 -4 -5 -6]"])
        self.assertEqual(self.main("co", "set", "-1,-2")[0], 1)
        before, runs = dict(self.t.values), len(self.engine.runs)
        code, err = self.main("co", "set", "-1,-2,-3,-4,-5,x")
        self.assertEqual((code, len(self.engine.runs), self.t.values), (1, runs, before), err)      # before any load runs
        for bad in ("-1,-2,-3,-4,-5,-60", "-1,-2,-3,-4,-5,11"):
            code, err = self.main("co", "set", bad)
            self.assertIn("between -50 and +10", err)
            self.assertEqual(self.t.values, before)             # nothing written
        self.lines.clear()
        self.assertEqual(self.main("co", "set", "-1,-2,-3,-4,-5,10")[0], 0)     # up to +10, as the search writes
        self.assertEqual(self.lines[0], "applied (lost at the next reboot): [-1 -2 -3 -4 -5 +10]")
        self.assertIn("Curve Shaper table in the BIOS", self.lines[1])
        self.assertIn("A positive value raises that core's voltage", self.lines[2])
        self.lines.clear()
        self.main("co", "get")
        self.assertEqual(self.lines, ["CO per core: [-1 -2 -3 -4 -5 +10]"])

    def test_co_set_refuses_under_any_running_series(self):
        bios_series.start(self.ctx, bios_series.DRAM, fakes.bios_args(volts=1.35), lambda: None)
        code, err = self.main("co", "set", "-1,-2,-3,-4,-5,-6")
        self.assertEqual(code, 1)
        self.assertIn("a dram series is running", err)
        self.assertEqual(self.t.values, {})

    def test_other_users_of_the_driver_are_named(self):
        self.t.other_users = [(4321, "zenmonitor")]
        lines = []
        self.app.open_smu(lines.append)
        self.assertIn("WARNING: zenmonitor (pid 4321) also use(s) the ryzen_smu driver", lines[0])

    def test_an_error_in_the_service_is_shown_by_status(self):
        self.new_co_search()
        with fakes.kept_signals():
            self.engine.outcomes = [RuntimeError("something broke")]
            with self.assertRaises(RuntimeError):
                cli.main(["service"], app=self.app)
            self.assertEqual(self.ctx.store.load("co")["error"], "RuntimeError: something broke")
            self.assertIn("the service stopped with an error: RuntimeError: something broke", self.app.status_text(0))
            self.engine.limits, self.engine.crash_depth = [-12] * 6, 100
            self.assertEqual(self.main("service")[0], 0)            # the next boot: it runs, the error goes
        self.assertNotIn("error", self.ctx.store.load("co"))

    def test_the_unit_gets_a_system_interpreter(self):
        self.assertEqual(self.app.python("/usr/bin/python3"), "/usr/bin/python3")
        cand = shutil.which("python3", path=os.pathsep.join(cli.SYSTEM_BIN))
        if cand is None:
            self.skipTest("no python3 in a system folder")
        self.ctx.system.run_result[cand] = (0, "True\n")
        self.assertEqual(self.app.python("/home/u/.venv/bin/python"), cand)
        self.ctx.system.run_result[cand] = (0, "False\n")         # a system python3 older than 3.10
        with self.assertRaisesRegex(cli.TuneError, "Python 3.10 or newer"):
            self.app.python("/home/u/.venv/bin/python")

    def test_an_error_before_the_series_runs_stops_its_running_time(self):
        """After a freeze the time runs on. If the service then fails before it has the series (the driver is gone), nothing
        runs: the time stops with the error, and `status` does not count on."""
        self.new_co_search()
        with fakes.changed_state(self.ctx, "co") as st:
            runtime.timer_new(st)
            runtime.timer_start(st, self.ctx.system.time())             # as the freeze left it
        self.ctx.system.clock += 60
        with fakes.kept_signals(), mock.patch.object(self.app, "open_smu", side_effect=RuntimeError("no driver")):
            with self.assertRaises(RuntimeError):
                cli.main(["service"], app=self.app)
        st = self.ctx.store.load("co")
        self.assertEqual((st["error"], st["run_s"], st["run_from"]), ("RuntimeError: no driver", 60.0, None))
        self.ctx.system.clock += 500
        self.assertIn("   started now   ran 0:01:00   crashes: 0", self.app.status_text())
        # the same when the watchdog and the kernel settings cannot be set up: that comes before the series as well
        with fakes.changed_state(self.ctx, "co") as st:
            st.pop("error")
            runtime.timer_start(st, self.ctx.system.time())
        self.ctx.system.clock += 30
        with fakes.kept_signals(), mock.patch.object(self.app, "recovery", side_effect=RuntimeError("no watchdog")):
            with self.assertRaises(RuntimeError):
                cli.main(["service"], app=self.app)
        st = self.ctx.store.load("co")
        self.assertEqual((st["error"], st["run_s"], st["run_from"]), ("RuntimeError: no watchdog", 90.0, None))

    def test_stop(self):
        self.new_co_search()
        self.t.values = {0: -10}
        self.assertEqual(self.main("stop")[0], 0)
        self.assertTrue(self.ctx.store.stopping())
        self.assertEqual(self.t.values.get(0), 0)               # CO back to 0
        self.assertIsNone(self.ctx.store.load("co")["testing"])
        self.assertIn("remove", self.ctx.systemd.calls)

    def test_stop_ends_the_running_time_that_a_killed_service_left(self):
        """The service stops its timer when it ends. One that was killed did not: `stop` does it then, so a stopped search
        never counts on."""
        self.new_co_search()
        with fakes.changed_state(self.ctx, "co") as st:
            runtime.timer_new(st)
            runtime.timer_start(st, self.ctx.system.time())
        self.ctx.system.clock += 90
        self.assertIn("   started now   running 0:01:30   crashes: 0", self.app.status_text())
        self.assertEqual(self.main("stop")[0], 0)
        st = self.ctx.store.load("co")
        self.assertEqual((st["run_s"], st["run_from"]), (90.0, None))
        self.ctx.system.clock += 500
        self.assertIn("   started now   ran 0:01:30   crashes: 0", self.app.status_text())

    def test_co_probe_is_refused_beside_a_running_series(self):
        """It loads every core for some seconds: beside a test that would be the test's failure. A paused series lets it run."""
        self.new_co_search()
        code, err = self.main("co", "probe")
        self.assertEqual((code, self.engine.loads), (1, []))
        self.assertIn("a co series is running; stop it first", err)
        self.ctx.store.set_stop(True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.main("co", "probe")[0], 0)
        self.assertEqual(len(self.engine.loads), 6)
        self.assertIn("PM-table calibration agrees with the fuses", out.getvalue())

    def test_stop_keeps_a_crash_that_is_not_counted_yet(self):
        """After a reset the service waits some seconds before it counts the crash. A `stop` in that time must leave the record
        of the test that an earlier boot left: the next start counts it. A record of this boot is no crash and goes."""
        self.new_co_search()
        for boot, kept in (("an-earlier-boot", True), (self.ctx.system.boot_id(), False)):
            with fakes.changed_state(self.ctx, "co") as st:
                st["testing"] = {"kind": "step", "core": 3, "value": -30, "boot": boot, "t": 0}
            self.assertEqual(self.main("stop")[0], 0)
            self.assertEqual(self.ctx.store.load("co")["testing"] is not None, kept, boot)
            self.ctx.store.set_stop(False)

    def test_stop_after_a_finished_search_writes_nothing(self):
        """A finished search has nothing applied, and its result may be in the BIOS by now: `stop` and `uninstall` must
        not set those values to 0 until the next reboot, nor say that a search can be resumed."""
        self.new_co_search()
        with self.ctx.lock:
            st = self.ctx.store.load("co")
            st.update(phase="done", result=[-5] * 6)
            self.ctx.store.save("co", st)
        in_bios = {s: -5 for s in fakes.SLOTS_9600X}
        for command in ("stop", "uninstall"):
            self.t.values = dict(in_bios)
            self.lines.clear()
            self.assertEqual(self.main(command)[0], 0)
            self.assertEqual(self.t.values, in_bios, command)
            self.assertNotIn("resumes", "\n".join(self.ctx.log("co").tail(5)), command)
            if command == "stop":
                self.assertEqual(self.lines, ["no series is running (the CO search: done): nothing was stopped, and the CO "
                                              "values were not touched"])

    def from_another_cpu(self, kind="co"):
        """The stored series started on another CPU: Linux shows other cores, and its core->slot map is another one."""
        with self.ctx.lock:
            st = self.ctx.store.load(kind)
            st.update(cpus=fakes.smt_cores(8)[:6], slots=st["slots"][::-1])
            self.ctx.store.save(kind, st)

    def test_stop_on_another_machine_writes_nothing(self):
        """A CPU swapped since the series started: the stored core->slot map is the old CPU's, and the service refuses to
        write through it. So does `stop`; the swap was a power cycle, so the BIOS values are in effect already."""
        self.new_co_search()
        self.from_another_cpu()
        self.t.values = {0: -10}
        self.assertEqual(self.main("stop")[0], 0)
        self.assertEqual(self.t.values, {0: -10})
        self.assertIn("stopped; nothing was written: this is not the machine the series started on",
                      self.ctx.log("co").tail(1)[0])
        self.assertIsNone(self.ctx.store.load("co")["testing"])
        self.assertTrue(self.ctx.store.stopping())

    def test_co_get_and_set_on_another_machine_take_a_fresh_map(self):
        """With a stored search of another CPU, `co get` and `co set` work out the map again: through the stored one each
        value would go to another core than the one named."""
        self.new_co_search()
        self.from_another_cpu()
        self.ctx.store.set_stop(True)
        self.t.values = dict(zip(fakes.SLOTS_9600X, [-1, -2, -3, -4, -5, -6], strict=True))
        self.main("co", "get")
        self.assertEqual(self.lines, ["CO per core: [-1 -2 -3 -4 -5 -6]"])
        self.t.values = {}
        self.assertEqual(self.main("co", "set", "-6,-5,-4,-3,-2,-1")[0], 0)
        self.assertEqual(self.t.values, dict(zip(fakes.SLOTS_9600X, [-6, -5, -4, -3, -2, -1], strict=True)))

    def test_with_co_on_another_machine_reads_and_writes_nothing(self):
        """--with-co with a CO search of another CPU: the service refuses to apply its result, and neither the reset after
        a test nor `stop` writes zeros through its map (that would take the BIOS values of this CPU away)."""
        self.with_co_series()
        self.from_another_cpu()
        in_bios = {s: -7 for s in fakes.SLOTS_9600X}
        self.t.values = dict(in_bios)
        self.assertIsNone(cli.CoHook(self.app).current())
        with self.assertRaisesRegex(cli.TuneError, "--with-co: the CO search ran on another machine"):
            self.app.series("soc").service()
        self.assertEqual(self.t.values, in_bios)
        self.assertNotIn("CO back to 0", "\n".join(self.ctx.log("soc").tail(5)))
        self.assertEqual(self.main("stop")[0], 0)
        self.assertEqual(self.t.values, in_bios)
        self.assertNotIn("CO back to 0", "\n".join(self.ctx.log("soc").tail(5)))

    def test_stop_restores_the_frequency_limits(self):
        """Left by a killed service (the Curve Shaper stage, or a race of `rank` in a band)."""
        self.windows.set([1, 7], 615_790, 3_600_000)
        self.assertEqual(self.main("stop")[0], 0)
        self.assertEqual(fakes.read_window(self.sysfs, 1), (615_790, 5_678_948))

    def test_soc_with_co_applies_the_result_for_the_test_only(self):
        """--with-co: the CO search result is in effect during each test, and back at 0 after it and after stop."""
        self.with_co_series()
        seen = []
        self.engine.outcomes = [lambda: seen.append([self.t.values.get(s, 0) for s in fakes.SLOTS_9600X])] * 3
        self.app.series("soc").service()
        self.assertEqual(seen, [[-5] * 6] * 3)                  # every part of the step ran with the result
        self.assertEqual([self.t.values.get(s, 0) for s in fakes.SLOTS_9600X], [0] * 6)
        self.assertIn("CO back to 0", "\n".join(self.ctx.log("soc").tail(5)))
        st = self.ctx.store.load("soc")
        self.assertEqual(st["steps"][0]["co"], [-5] * 6)
        self.t.values = {s: -5 for s in fakes.SLOTS_9600X}      # stopped during a test
        self.assertEqual(self.main("stop")[0], 0)
        self.assertEqual([self.t.values.get(s, 0) for s in fakes.SLOTS_9600X], [0] * 6)

    def with_co_series(self):
        self.new_co_search()
        with fakes.changed_state(self.ctx, "co") as st:
            st.update(phase="done", result=[-5] * 6)
        bios_series.start(self.ctx, bios_series.SOC, fakes.bios_args(volts=1.2, with_co=True, no_gpu=True), lambda: None)

    def test_soc_with_co_records_the_step_before_the_co_write(self):
        """A VSOC that cannot hold the CO result crashes the machine at its write: that crash is charged to the
        step at the next boot, so the same step does not repeat at every boot."""
        self.with_co_series()
        self.t.crash_on_write = lambda slot, v: v != 0
        with self.assertRaises(fakes.MachineReset):
            self.app.series("soc").service()
        self.t.reset()
        self.ctx.system.new_boot()
        self.t.crash_on_write = None
        self.app.series("soc").service()
        steps = self.ctx.store.load("soc")["steps"]
        self.assertEqual((steps[0]["mv"], steps[0]["ok"]), (1200, False))
        self.assertIn("machine crashed", steps[0]["why"])

    def test_soc_with_co_without_a_result_is_no_crash(self):
        """The CO result cannot be applied (no finished search): the record goes, so no crash is counted."""
        self.with_co_series()
        with fakes.changed_state(self.ctx, "co") as st:
            st["result"] = None
        with self.assertRaisesRegex(cli.TuneError, "no result yet"):
            self.app.series("soc").service()
        self.assertIsNone(self.ctx.store.load("soc")["testing"])

    def test_soc_with_co_from_another_machine_is_refused(self):
        self.with_co_series()
        with fakes.changed_state(self.ctx, "co") as st:
            st["cpus"] = fakes.smt_cores(8)[:6]
        with self.assertRaisesRegex(cli.TuneError, "--with-co: the CO search ran on another machine"):
            self.app.series("soc").service()
        self.assertFalse(any(c[0] == "mp1_smu_cmd" and c[2] & 0xFFFF for c in self.t.calls))   # only zeros written
        self.assertIsNone(self.ctx.store.load("soc")["testing"])

    def test_service_runs_the_active_series(self):
        self.new_co_search()
        self.engine.limits = [-12] * 6
        self.engine.crash_depth = 100
        with fakes.kept_signals():
            self.assertEqual(self.main("service")[0], 0)
        st = self.ctx.store.load("co")
        self.assertEqual((st["phase"], st["result"]), ("done", [-12] * 6))

    def test_systemd_stops_the_service_during_a_test(self):
        """SIGTERM: the test ends, CO goes back to 0 and the service ends by itself, before systemd would kill it with the
        watchdog armed. Nothing is counted: the test is repeated at the next start."""
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            self.new_co_search()
            self.ctx.stop.requested = False

            def terminated(sig=sig):
                self.assertTrue(any(self.t.values.values()))         # the test ran with values in effect
                os.kill(os.getpid(), sig)
                if self.ctx.stop.requested:                          # as engine.Engine sees it
                    raise Stopped("stop requested")
            self.engine.outcomes = [terminated]
            self.engine.runs.clear()
            with fakes.kept_signals():
                self.assertEqual(self.main("service")[0], 0)
            self.assertEqual((len(self.engine.runs), set(self.t.values.values())), (1, {0}), sig)
            st = self.ctx.store.load("co")
            self.assertEqual((st["phase"], st["testing"], st["crashes"]), ("search", None, 0))
            self.assertIn("interrupted (stop requested)", self.ctx.log("co").tail(1)[0])

    def test_the_unit_is_on_disk_before_the_first_co_write(self):
        """launch: the unit is enabled and everything synced before the service starts; a crash at its first CO
        write must not lose the unit or its .wants link (btrfs holds new files for up to 30 s)."""
        self.new_co_search()
        events = []
        self.ctx.systemd = install.Systemd(self.ctx.paths, self.ctx.system)
        run = self.ctx.system.run

        def systemctl(cmd, timeout=60):
            if cmd[0] == "systemctl":
                events.append(" ".join(cmd[1:2]))
            if cmd[:2] == ["systemctl", "restart"]:
                self.app.series("co").service()            # systemd starts the service
            return run(cmd, timeout)

        def co_write(slot, v):
            events.append("CO write")
            return True                                     # the first write crashes the machine
        self.ctx.system.run = systemctl
        self.t.crash_on_write = co_write
        exe = os.path.join(tempfile.mkdtemp(), "gratwanderung")
        with open(exe, "w") as f:
            f.write("#!/bin/sh\n")
        with mock.patch.object(install, "find_binary", lambda name, p: exe if name == "gratwanderung" else None), \
                mock.patch.object(self.app, "python", lambda: "/usr/bin/python3"), \
                mock.patch("os.sync", lambda: events.append("sync")), \
                self.assertRaises(fakes.MachineReset):
            self.app.launch()
        self.assertEqual(events[events.index("enable"):], ["enable", "sync", "restart", "CO write"])
        self.assertTrue(os.path.exists(self.ctx.paths.unit))

    def test_service_without_series(self):
        with fakes.kept_signals():                  # `service` sets handlers: they must not stay in the test process
            self.assertEqual(self.main("service")[0], 0)
        self.assertIn("remove", self.ctx.systemd.calls)

    def test_stop_restores_the_kernel_settings(self):
        """Left by a killed service. (No sysctl in the saved copy: `stop` would write it to the real /proc/sys.)"""
        fakes.fake_machinecheck(os.path.dirname(self.ctx.paths.machinecheck), interval="2")
        state.write_json_atomic(self.ctx.paths.sysctl_saved, {"schema": state.SCHEMA, "kind": "sysctl", "values": {},
                                                              "check_interval": {f"machinecheck{c}": "300" for c in range(12)}})
        self.assertEqual(self.main("stop")[0], 0)
        self.assertEqual(set(fakes.check_intervals(self.ctx.paths.machinecheck).values()), {"300"})
        self.assertFalse(os.path.exists(self.ctx.paths.sysctl_saved))

    def test_uninstall_during_a_search(self):
        """It stops the search first: the service ends and the values under test go."""
        self.new_co_search()
        self.ctx.systemd.active = True
        self.t.values = {s: -5 for s in fakes.SLOTS_9600X}
        self.assertEqual(self.main("uninstall")[0], 0)
        self.assertEqual(set(self.t.values.values()), {0})
        self.assertEqual(self.ctx.systemd.calls[0], "stop")
        self.assertFalse(os.path.exists(self.ctx.paths.var))

    def test_uninstall(self):
        self.new_co_search()
        os.makedirs(self.ctx.paths.lib)
        os.makedirs(self.ctx.paths.logdir, exist_ok=True)
        self.assertEqual(self.main("uninstall")[0], 0)
        for d in (self.ctx.paths.lib, self.ctx.paths.var):
            self.assertFalse(os.path.exists(d))
        self.assertTrue(os.path.exists(self.ctx.paths.logdir))  # logs stay without --purge-logs
        self.main("uninstall", "--purge-logs")
        self.assertFalse(os.path.exists(self.ctx.paths.logdir))

    def test_a_closed_terminal_ends_curve_probe_cleanly(self):
        """SIGHUP (a dropped SSH session) while the windows are set: the limits come back, as on Ctrl-C."""
        caught, seen = [], []

        def hang_up(s):
            seen.append(fakes.read_window(self.sysfs, 0))
            os.kill(os.getpid(), signal.SIGHUP)

        def mine(*x):                       # in case the handler were missing: the test process lives on
            caught.append(1)
        guard = signal.signal(signal.SIGHUP, mine)
        try:
            self.app.probe_kw = {"sysfs": self.sysfs, "sleep": hang_up}
            code, _ = self.main("curve", "probe")
            self.assertIs(signal.getsignal(signal.SIGHUP), mine)            # the command's handler is gone again
        finally:
            signal.signal(signal.SIGHUP, guard)
        self.assertEqual((code, caught), (130, []))
        self.assertEqual(seen, [(615_790, 3_600_000)])
        self.assertEqual(fakes.read_window(self.sysfs, 0), (615_790, 5_678_948))

    def test_recovery_test_is_refused(self):
        """Without the flag, without root, and while a series runs: its service has the watchdog."""
        yes = "--yes-reset-this-machine"
        with mock.patch.object(cli.recovery, "recovery_test") as run:
            for argv, root, active, why in (((), True, False, yes), ((yes,), False, False, "needs root"),
                                            ((yes,), True, True, "a series is running; stop it first")):
                self.ctx.system.root, self.ctx.systemd.active = root, active
                code, err = self.main("recovery", "test", *argv)
                self.assertEqual(code, 1, why)
                self.assertIn(why, err)
            run.assert_not_called()
            self.ctx.systemd.active = False
            self.main("recovery", "test", yes)
            run.assert_called_once()

    def test_doctor_runs_without_root(self):
        self.ctx.system.root = False
        app = cli.App(fakes.make_ctx(), out=self.lines.append)
        app.ctx.system.root = False
        app.ctx.system.cpuinfo_text = fakes.CPUINFO_9600X
        code, _ = fakes.run_cli(app, "doctor")
        text = "\n".join(self.lines)
        self.assertEqual(code, 1 if "part(s) missing" in self.lines[-1] else 0)
        self.assertIn("Granite Ridge", text)
        self.assertIn("ryzen_smu", text)


if __name__ == "__main__":
    unittest.main()
