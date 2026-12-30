# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""engine.py: command lines, exit code + status file -> result, the run loop with a fake process."""

import errno
import json
import os
import re
import signal
import statistics
import tempfile
import unittest
from unittest import mock

import fakes
from fakes import FakeProc
from fakes import TimedKmsg as FakeKmsg
from gratwanderung_tune import engine as eng
from gratwanderung_tune import kernellog, runlog
from gratwanderung_tune import install, recovery
from gratwanderung_tune.context import StopFlag, Stopped
from gratwanderung_tune.state import Paths

STATUS = {"schema": 1, "version": "0.1.0", "test": "cpu", "state": "done", "exit_code": 1, "elapsed_s": 99,
          "duration_s": 108, "seed": "0x1", "cpus": [4, 10], "phase": "storm (3 short processes)", "mix": "heavy",
          "errors": {"total": 1, "compute": 0, "memory": 0, "child_crash": 1, "child_error": 0},
          "errors_by_cpu": {"10": 1}, "errors_without_cpu": 0,
          "first_error": {"at_s": 99.1, "kind": "child_crash", "cpu": 10, "phase": "storm", "text": "CHILD CRASHED signal 11"},
          "sensors": {"tctl": 71.2, "power_w": 88.4, "dimm": [39.5, 37.2]},
          "sensors_max": {"tctl": 94.2, "power_w": 142.0, "dimm": [41.0, 38.5]},
          "cpu": {"units_per_s": 77880, "processes": 92440, "processes_per_s": 31}}


EDAC_CE = "EDAC MC0: 1 CE on mc#0csrow#1channel#0 (csrow:1 channel:0 page:0x8d2f1 offset:0x0 grain:64 syndrome:0x3)"
ECC_BURST = ["mce: [Hardware Error]: Machine check events logged",
             "[Hardware Error]: Corrected error, no action required.",
             "[Hardware Error]: CPU:2 (1a:44:0) MC17_STATUS[-|CE|MiscV|AddrV|-|-|SyndV|CECC|-|-|-]: 0x9c2040000000011b",
             "[Hardware Error]: Unified Memory Controller Ext. Error Code: 0, DRAM ECC error.",
             EDAC_CE]


class Interpret(unittest.TestCase):
    def test_pass(self):
        self.assertTrue(eng.interpret(0, None, False).passed)

    def test_errors_name_the_cpu(self):
        r = eng.interpret(1, STATUS, False)
        self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, 10))
        self.assertIn("CHILD CRASHED signal 11", r.why)
        self.assertIn("child_crash", r.why)

    def test_a_hang_fails_the_cpu_it_names(self):
        # the engine's hang watch: a storm process or a worker that hangs is an error of the CPU it ran on
        for kind, text in (("child_hung", "CHILD HUNG #1 pid=99 cpu=7 kernel=fma elapsed=12.0s planned=8ms spinning"),
                           ("worker_stalled", "WORKER STALLED #1 cpu=7: no unit of work finished for 7.0 s")):
            errors = dict(STATUS["errors"], child_crash=0, **{kind: 1})
            st = dict(STATUS, errors=errors, errors_by_cpu={"7": 1},
                      first_error={"at_s": 50.0, "kind": kind, "cpu": 7, "phase": "storm", "text": text})
            r = eng.interpret(1, st, False)
            self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, 7), kind)
            self.assertIn(kind, r.why)
            self.assertIn(text, r.why)

    def test_errors_without_status(self):
        r = eng.interpret(1, None, False)
        self.assertEqual((r.outcome, r.cpu, r.why), (eng.Outcome.FAIL, None, "gratwanderung: errors reported"))

    def test_engine_crash(self):
        st = dict(STATUS, state="crashed", first_error=None, crash={"signal": 11, "cpu": 5})
        r = eng.interpret(-signal.SIGSEGV, st, False)
        self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, 5))
        self.assertIn("SIGSEGV", r.why)
        r = eng.interpret(-signal.SIGILL, None, False)
        self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, None))

    def test_sigkill_without_stop_is_not_tested(self):
        for rc in (-signal.SIGKILL, -signal.SIGTERM, 3):
            r = eng.interpret(rc, None, False)
            self.assertEqual(r.outcome, eng.Outcome.NOT_TESTED, rc)

    def test_stop_request(self):
        for rc in (-signal.SIGKILL, -signal.SIGTERM, 3):
            with self.assertRaises(Stopped):
                eng.interpret(rc, None, True)

    def test_a_hot_dimm_is_no_result(self):
        # the RAM test stopped itself at its temperature limit: not a pass, not a failure, and no repeat while it is hot
        st = dict(STATUS, test="ram", sensors_max={"dimm": [85.5, 79.0]})
        for stop_requested in (False, True):
            with self.assertRaises(eng.EngineError) as c:
                eng.interpret(4, st, stop_requested)
            self.assertIn("DIMM max 85.5 °C", str(c.exception))
            self.assertIn("more air", str(c.exception))
        with self.assertRaises(eng.EngineError) as c:
            eng.interpret(4, None, False)
        self.assertNotIn("DIMM max", str(c.exception))
        self.assertEqual(eng.EXIT_TOO_HOT, 4)
        # a DIMM whose sensor gave no reading in the whole run is null in the status file: the other one is the hottest
        with self.assertRaises(eng.EngineError) as c:
            eng.interpret(4, dict(st, sensors_max={"dimm": [None, 85.5]}), False)
        self.assertIn("DIMM max 85.5 °C", str(c.exception))

    def test_could_not_start(self):
        with self.assertRaises(eng.EngineError):
            eng.interpret(2, None, False)
        with self.assertRaises(eng.EngineError):
            eng.interpret(7, None, False)


class StatusFile(unittest.TestCase):
    def write(self, text):
        fd, path = tempfile.mkstemp()
        with os.fdopen(fd, "w") as f:
            f.write(text)
        return path

    def test_read(self):
        self.assertEqual(runlog.read_status(self.write(json.dumps(STATUS)))["test"], "cpu")

    def test_no_information(self):
        self.assertIsNone(runlog.read_status("/nonexistent/status.json"))
        self.assertIsNone(runlog.read_status(self.write("{not json")))
        self.assertIsNone(runlog.read_status(self.write(json.dumps(dict(STATUS, schema=2)))))
        self.assertIsNone(runlog.read_status(self.write("[1, 2]")))

    def test_rows_for_the_watch(self):
        rows = runlog.watch_rows(dict(STATUS, state="running"))
        text = "\n".join(r.text for r in rows)
        self.assertIn("storm", text)
        self.assertIn("Tctl 71 °C", text)
        self.assertIn("88 W (max 142)", text)
        self.assertIn("first error", text)
        self.assertIn("mix heavy", text)
        self.assertEqual(rows[0].bar, STATUS["elapsed_s"] / STATUS["duration_s"])        # the progress, drawn as the engine does
        self.assertEqual([r.bad for r in rows[-2:]], [True, True])                         # the errors and the first one: red
        self.assertIsNone(runlog.watch_rows(dict(STATUS, duration_s=0))[0].bar)           # until stopped: no share
        clean = runlog.watch_rows(dict(STATUS, errors={"total": 0}, first_error=None, cpu={"units_per_s": 77880, "processes": 5}))
        self.assertEqual((clean[-1].text, clean[-1].bad), ("units/s 77 880  processes 5  errors 0", False))
        text = "\n".join(r.text for r in runlog.watch_rows(dict(STATUS, phase="square period=5ms mix=heavy")))
        self.assertEqual(text.count("heavy"), 1)                      # the phase names its mix itself
        for low, want in ({"vsoc_mv": 1170}, "VSOC 1.189 V (min 1.170)"), ({}, "VSOC 1.189 V"):      # {}: an older engine
            text = "\n".join(r.text for r in runlog.watch_rows(dict(STATUS, sensors={"vsoc_mv": 1189}, sensors_min=low)))
            self.assertRegex(text, re.escape(want) + "$|" + re.escape(want) + "\n")
        self.assertEqual((runlog.vsoc_min({"sensors_min": {"vsoc_mv": 1170}}), runlog.vsoc_min(None)), (1170, None))
        self.assertEqual(runlog.dimm_max(STATUS), 41.0)
        self.assertIsNone(runlog.dimm_max({"sensors_max": {}}))

    def test_a_dimm_reading_that_failed(self):
        """The engine writes a sensor reading that failed as null inside the list (src/status.cpp). The watch shows `?` for it, as
        the engine's own display does, and the hottest DIMM is the hottest of the others."""
        failed = dict(STATUS, state="running", sensors=dict(STATUS["sensors"], dimm=[39.5, None]),
                      sensors_max=dict(STATUS["sensors_max"], dimm=[41.0, None]))
        self.assertIn("DIMM 40/? °C", "\n".join(r.text for r in runlog.watch_rows(failed)))
        self.assertEqual(runlog.dimm_max(failed), 41.0)
        for none in ({"sensors_max": {"dimm": [None, None]}}, {"sensors_max": None}, {"sensors_max": {"dimm": []}}, None):
            self.assertIsNone(runlog.dimm_max(none))

    def test_latest_status(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "a.status.json"), "w") as f:
            json.dump(dict(STATUS, phase="old"), f)
        os.utime(os.path.join(d, "a.status.json"), (1, 1))
        with open(os.path.join(d, "b.status.json"), "w") as f:
            json.dump(STATUS, f)
        written, st = runlog.latest_status(d)
        self.assertEqual((written, st), (os.path.getmtime(os.path.join(d, "b.status.json")), STATUS))
        self.assertEqual(runlog.latest_status(d + "/none"), (None, None))


class Args(unittest.TestCase):
    def test_cpu_args(self):
        self.assertEqual(eng.cpu_args(cpus=[4, 10], phases=("storm",), mem=1),
                         ["cpu", "--cpus", "4,10", "--phases", "storm", "--mem", "1"])
        self.assertEqual(eng.cpu_args(), ["cpu"])
        self.assertEqual(eng.cpu_args(phases=("full",), mix="mem", mem=19.5), ["cpu", "--phases", "full", "--mix", "mem",
                                                                              "--mem", "19.5"])
        with self.assertRaises(ValueError):
            eng.cpu_args(mix="fma512")
        with self.assertRaises(ValueError):
            eng.cpu_args(phases=("spawn",))
        self.assertEqual(eng.cpu_args(cpus=[0, 6], phases=("join",), anchor=[0, 6]),
                         ["cpu", "--cpus", "0,6", "--phases", "join", "--anchor", "0,6"])
        self.assertEqual(eng.PHASES, eng.PHASES_DEFAULT + ("steady", "join", "stormstart", "jump", "transition"))

    def test_storm_spec(self):
        """--storm fixes the storm: PROCESSES,BUSY[,KIND] and KEY=VALUE items, checked as the engine checks them."""
        for good in ("2,0", "2,1", "1000,1024", "2,0,short", "4,1,memory", "2,0,fma,mb=0", "2,0,fma,mb=8",
                     "2,0,fma,cycles=8", "2,0,fma,mb=16,ms=5-40", "1,0,fma", "1,1,memory", "2,0,mb=0-64",
                     "2,0,fma,ms=5-40,cycles=100,mb=1024", "2,0,compute,ms=0-10000", "2,0,memory,mb=4,cycles=1",
                     "2,0,gemm,mb=3-3", "2,0,cycles=2"):
            self.assertIsNone(eng.storm_problem(good), good)
            self.assertEqual(eng.cpu_args(cpus=[2, 8], phases=("stormstart",), fixed_storm=good),
                             ["cpu", "--cpus", "2,8", "--phases", "stormstart", "--storm", good])
        for bad in ("", "4", "0,1", "1001,0", "2,1025", "4,1,long", "4,x", "4,1;rm", "4,1,", "4,1,gemmx",
                    "2,0,fma,mb=", "2,0,fma,mb=2000", "2,0,fma,mb=9-3", "2,0,fma,cycles=0", "2,0,fma,mb=1,mb=2",
                    "2,0,short,ms=5", "2,0,avx512,cycles=2", "2,0,compute,mb=4", "2,0,memory,ms=3", "2,0,fma,x=1",
                    "2,0,mb=8,fma", "2,0,fma,mb=1.5", "2,0,fma,cycles=2-4", "2,0,fma,ms=10001", "2,0,fma,cycles=101",
                    "2,0,fma,mb=-1", "2,0,fma,mb=1,", "2,0,fma,,mb=1", "2,0,fma,MB=1", "2,0,fma,mb = 1",
                    # a leading zero: the engine would read the number as octal
                    "010,0", "2,00", "2,0,fma,mb=08", "2,0,fma,mb=010", "2,0,fma,ms=5-040", "2,0,fma,cycles=08"):
            self.assertIsNotNone(eng.storm_problem(bad), bad)
            with self.assertRaises(ValueError, msg=bad):
                eng.cpu_args(phases=("stormstart",), fixed_storm=bad)
        self.assertIn("mb given more than once", eng.storm_problem("2,0,fma,mb=1,mb=2"))
        self.assertIn("mb=9-3 starts above its end", eng.storm_problem("2,0,fma,mb=9-3"))
        self.assertIn("mb=2000 is outside 0 to 1024", eng.storm_problem("2,0,fma,mb=2000"))
        self.assertIn("cycles=0 is outside 1 to 100", eng.storm_problem("2,0,fma,cycles=0"))
        self.assertIn("the kind short takes no ms", eng.storm_problem("2,0,short,ms=5"))
        self.assertIn("the kind compute takes no mb", eng.storm_problem("2,0,compute,mb=4"))
        self.assertIn("the kind memory takes no ms", eng.storm_problem("2,0,memory,ms=3"))
        self.assertIn("outside 1 to 1000", eng.storm_problem("0,1"))
        self.assertIn("not PROCESSES,BUSY[,KIND][,KEY=VALUE...]", eng.storm_problem("2,0,fma,x=1"))

    def test_exit_2_with_a_storm_is_not_tested(self):
        """The engine ends with exit 2 when a storm phase could not start one process: no test, not a tool error."""
        st = dict(STATUS, state="done", exit_code=2, first_error=None,
                  cpu={"units_per_s": 100, "processes": 0, "processes_per_s": 0, "spawn_failures": 812})
        r = eng.interpret(2, st, False, storm=True)
        self.assertEqual(r.outcome, eng.Outcome.NOT_TESTED)
        self.assertIn("started no process (812 failed starts)", r.why)
        self.assertEqual(eng.interpret(2, None, False, storm=True).outcome, eng.Outcome.NOT_TESTED)
        with self.assertRaises(eng.EngineError):
            eng.interpret(2, st, False)                     # no storm phase: still a tool problem

    def test_processes(self):
        self.assertEqual(runlog.processes(STATUS), (92440, 0))
        self.assertEqual(runlog.processes(None), (None, 0))

    def test_corrected_memory(self):
        self.assertTrue(kernellog.corrected_memory(ECC_BURST))
        self.assertTrue(kernellog.corrected_memory([EDAC_CE]))
        self.assertFalse(kernellog.corrected_memory(["mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 5"]))
        self.assertFalse(kernellog.corrected_memory([EDAC_CE.replace(" CE ", " UE ")]))
        self.assertFalse(kernellog.corrected_memory(ECC_BURST + ["[Hardware Error]: Load Store Unit Ext. Error Code: 3"]))
        self.assertFalse(kernellog.corrected_memory([EDAC_CE, "watchdog: BUG: soft lockup - CPU#3 stuck for 22s!"]))
        late = ["mce: [Hardware Error]: Machine check events logged"]
        self.assertFalse(kernellog.corrected_memory(late))
        self.assertTrue(kernellog.corrected_memory(late, after_corrected=True))

    def test_kernel_cpu(self):
        self.assertEqual(kernellog.kernel_cpu("mce: [Hardware Error]: CPU 5: Machine Check: 0 Bank 1"), 5)
        self.assertEqual(kernellog.kernel_cpu("foo[123]: segfault at 0 ip 0 sp 0 error 4 likely on CPU 3 (core 3)"), 3)
        self.assertIsNone(kernellog.kernel_cpu("soft lockup"))


class MachineChecks(unittest.TestCase):
    """The machine check records of the kernel log, in the formats of drivers/edac/mce_amd.c (the AMD decoder) and
    arch/x86/kernel/cpu/mce/core.c (__print_mce, without the decoder)."""

    def test_decoder_core_banks(self):
        for unit in fakes.CORE_BANKS:
            mcs = kernellog.machine_checks(fakes.mce_lines(9, unit))
            self.assertEqual(len(mcs), 1, unit)
            mc = mcs[0]
            self.assertEqual((mc.cpu, mc.bank, mc.unit, mc.core_bank, mc.uncorrected),
                             (9, fakes.CORE_BANKS[unit][0], unit, True, False), unit)
            self.assertIn(f"corrected machine check in the {unit} of cpu 9", mc.what())

    def test_decoder_shared_banks(self):
        for unit in fakes.SHARED_BANKS:
            mc = kernellog.machine_checks(fakes.mce_lines(3, unit))[0]
            self.assertEqual((mc.cpu, mc.core_bank), (3, False), unit)

    def test_real_world_lines(self):
        """As journalctl shows them, with the older decoder's description after the error code."""
        lines = ["Dec 11 08:02:11 host kernel: mce: [Hardware Error]: Machine check events logged",
                 "Dec 11 08:02:11 host kernel: [Hardware Error]: Uncorrected, software restartable error.",
                 "Dec 11 08:02:11 host kernel: [Hardware Error]: CPU:5 (19:61:2) MC1_STATUS"
                 "[-|UE|MiscV|AddrV|-|TCC|SyndV|UECC|-|-|-]: 0xbd000000000c0135",
                 "Dec 11 08:02:11 host kernel: [Hardware Error]: Error Addr: 0x0000000001c5b5d0",
                 "Dec 11 08:02:11 host kernel: [Hardware Error]: IPID: 0x000100b000000000, Syndrome: 0x000000000a240203",
                 "Dec 11 08:02:11 host kernel: [Hardware Error]: Instruction Fetch Unit Ext. Error Code: 12, "
                 "L1 TLB multimatch.",
                 "Dec 11 08:02:11 host kernel: [Hardware Error]: cache level: L1, tx: INSN"]
        mc = kernellog.machine_checks(lines)[0]
        self.assertEqual((mc.cpu, mc.bank, mc.unit, mc.core_bank, mc.uncorrected),
                         (5, 1, "Instruction Fetch Unit", True, True))

    def test_core_print_without_the_decoder(self):
        mc = kernellog.machine_checks(fakes.generic_mce_lines(4))[0]                # L2: HWID 0xB0, McaType 2
        self.assertEqual((mc.cpu, mc.bank, mc.unit, mc.core_bank, mc.uncorrected), (4, 2, None, True, False))
        l3 = kernellog.machine_checks(fakes.generic_mce_lines(4, bank=7, mcatype=0x7))[0]    # L3: HWID 0xB0, McaType 7
        self.assertFalse(l3.core_bank)
        umc = kernellog.machine_checks(fakes.generic_mce_lines(4, bank=17, hwid=0x96, mcatype=0))[0]
        self.assertFalse(umc.core_bank)
        self.assertTrue(kernellog.machine_checks(fakes.generic_mce_lines(4, corrected=False))[0].uncorrected)
        bare = kernellog.machine_checks(["mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 5: bea0000000000108"])[0]
        self.assertEqual((bare.cpu, bare.core_bank, bare.uncorrected), (4, None, True))     # no IPID: not known

    def test_several_records(self):
        lines = fakes.mce_lines(2, "L3 Cache") + fakes.mce_lines(8, "Load Store Unit") + fakes.mce_lines(1)
        self.assertEqual([(m.cpu, m.core_bank) for m in kernellog.machine_checks(lines)], [(2, False), (8, True), (1, True)])
        self.assertEqual(kernellog.core_bank_cpus(lines), (8, 1))
        self.assertEqual(kernellog.core_bank_cpus(lines + fakes.mce_lines(8, "Execution Unit")), (8, 1))
        self.assertEqual(kernellog.machine_checks(["watchdog: BUG: soft lockup - CPU#3 stuck for 22s!"]), [])

    def test_kernel_result(self):
        r = eng.kernel_result(fakes.mce_lines(10, "Floating Point Unit"), None, "x.log")
        self.assertEqual((r.outcome, r.cpu, r.mce_cpus, r.from_status), (eng.Outcome.FAIL, 10, (10,), False))
        self.assertIn("corrected machine check in the Floating Point Unit of cpu 10", r.why)
        r = eng.kernel_result(fakes.mce_lines(10, "L3 Cache"), None, None)
        self.assertEqual((r.cpu, r.mce_cpus), (None, ()))                    # a shared bank names no core
        self.assertIn("names no core", r.why)
        r = eng.kernel_result(["foo[123]: segfault at 0 ip 0 sp 0 error 4 likely on CPU 3 (core 3)"], None, None)
        self.assertEqual((r.cpu, r.mce_cpus), (3, ()))                       # as before: the caller decides
        r = eng.kernel_result(["mce: [Hardware Error]: Machine check events logged",
                               "watchdog: BUG: soft lockup - CPU#3 stuck for 22s!"], None, None)
        self.assertIn("soft lockup", r.why)

    def test_a_status_line_cut_by_another_print(self):
        """The decoder prints the status flags with pr_cont: another CPU's print can cut the line (the rest is a
        record of its own, without the "[Hardware Error]" prefix, and is filtered out)."""
        lines = fakes.mce_lines(9)
        lines[2] = "[Hardware Error]: CPU:9 (1a:44:0) MC2_STATUS[-|CE|MiscV|AddrV|-"
        mc = kernellog.machine_checks(lines)[0]
        self.assertEqual((mc.cpu, mc.unit, mc.core_bank, mc.uncorrected), (9, "L2 Cache", True, False))

    def test_corrected_memory_rule_is_unchanged(self):
        self.assertTrue(kernellog.corrected_memory(fakes.mce_lines(2, "Unified Memory Controller")))
        self.assertFalse(kernellog.corrected_memory(fakes.mce_lines(2, "Unified Memory Controller") + fakes.mce_lines(2)))


class RunLog(unittest.TestCase):
    def test_clock_samples(self):
        """One reading per heartbeat line: the highest clock of the watched CPUs (a real line of 2026-12-15)."""
        hb = ("20:03:01.405 +00:07:58 HB act= 0/2 units/s=3330    wakeups/s=0      procs=11306 procs/s=15   err=0 mem_err=0 | "
              "Tctl=61.8 Tccd=35.5 DIMM=39.2/36.8 nvme=33 iGPU=48 VSOC=1189mV power=26W fmax=4.35GHz favg=3.98GHz | storm\n")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.log")
            with open(path, "w") as f:
                f.write("20:03:00.001 +00:07:57 PHASE storm on core 0\n" + hb.replace("4.35", "4.21") + hb
                        + "20:03:02.405 +00:07:59 HB act= 1/2 units/s=1 | Tctl=61.8\n")          # no clock in it
            self.assertEqual(runlog.clock_samples(path), [4.21, 4.35])
        self.assertEqual(runlog.clock_samples("/nonexistent/x.log"), [])
        self.assertEqual(runlog.clock_samples(None), [])

    LINES = ["14:09:20.000 +00:00:01 PHASE single cpu=2 +smt-sibling toggling period=90ms mix=heavy",
             "14:09:24.000 +00:00:05 HB act= 1/2",
             "14:09:25.000 +00:00:06 PHASE storm on core 0 (cpus 2,8): 2 short processes at a time, 0 pinned threads busy, "
             "mix=heavy, kernel=fma, mb=256"]

    def write(self, lines, mtime=1000):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "20270101-000000-rank-core2-storm-co-26.log")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        os.utime(path, (mtime, mtime))
        return d, path

    def test_the_last_phase_before_the_first_error(self):
        """Every log line is synced: after a freeze or a failure the last PHASE line names the parameters that ran. An
        error line may carry more key=value fields after cpu=N."""
        error = ("14:09:25.700 +00:00:06 !!! CHILD CRASHED #1 pid=4 signal=11 cpu=8 in=memory-check age=37ms "
                 "addr=0x7f3a12 ip=+0x1a2b3")
        later = "14:09:26.000 +00:00:07 PHASE square period=4.8ms duty=85% mix=heavy"
        d, path = self.write([*self.LINES, error, later])
        run = runlog.read_run_log(path)
        self.assertEqual((run["seconds"], run["cpu"]), (6, 8))
        self.assertEqual(run["phase"], "storm on core 0 (cpus 2,8): 2 short processes at a time, 0 pinned threads busy, "
                                       "mix=heavy, kernel=fma, mb=256")
        self.assertTrue(run["error"].endswith("ip=+0x1a2b3"))
        crashed = runlog.crashed_run(d, 1000)
        self.assertEqual((crashed["tag"], crashed["cpu"], crashed["phase"]), ("rank-core2-storm-co-26", 8, run["phase"]))

    def test_the_cpus_that_stopped_first(self):
        """Before a freeze the engine names the CPUs whose time counters stand still. The first ones count: the others may only
        wait for an answer of the dead core. A CPU that moves again was not dead."""
        first = "14:09:26.100 +00:00:07 SILENT cpus=5,11 for 0.31 s: their time counters stand still while the other CPUs go on"
        second = "14:09:26.900 +00:00:08 SILENT cpus=2 for 0.27 s: their time counters stand still while the other CPUs go on"
        back = "14:09:26.500 +00:00:07 BACK cpus=5,11: their time counters move again"
        for lines, want in (([], []), ([first], [5, 11]), ([first, first, second], [5, 11]), ([first, back], []),
                            ([first, back, second], [2])):
            run = runlog.read_run_log(self.write([*self.LINES, *lines])[1])
            self.assertEqual((run["silent"], run["error"]), (want, None))

    @staticmethod
    def join(second, anchor, period):
        return (f"19:16:{second:02d}.035 +00:00:{second:02d} PHASE join anchor cpus={anchor} busy, 10 other threads on and off "
                f"together period={period}ms duty=74% mix=fft")

    @staticmethod
    def hb(second, ghz):
        return (f"19:16:{second:02d}.043 +00:00:{second:02d} HB act= 2/12 units/s=133556  wakeups/s=810    procs=0 procs/s=0    "
                f"err=0 mem_err=0 | Tctl=96.9 Tccd=92.8 VSOC=1209mV power=122W fmax={ghz:.2f}GHz favg=4.83GHz | join anchor")

    SILENT_4 = "19:16:13.934 +00:00:13 SILENT cpus=4 for 0.40 s: their time counters stand still while the other CPUs go on"

    def freeze(self, *more, silent=SILENT_4):
        """The log of 2026-12-29 19:16, shortened: core 4 is the busy core of the join phase and stops; the engine goes on to
        the next busy core, and one second later the PC stands still."""
        return [self.join(0, "5,11", 9.0), self.hb(1, 5.13), self.hb(2, 5.25), self.join(8, "4,10", 12.4), self.hb(9, 5.08),
                self.hb(10, 5.17), self.hb(11, 5.06), self.hb(12, 5.31), *([silent] if silent else []),
                self.join(14, "1,7", 3.9), self.hb(14, 5.31), self.hb(15, 5.17), *more]

    def test_the_phase_in_which_a_cpu_stopped_is_not_the_one_that_began_after_it(self):
        """From the field (2026-12-29): CPU 4 stood still as the busy core, and 0.1 s later the engine named the next busy core.
        The crash was laid to that phase."""
        run = runlog.read_run_log(self.write(self.freeze())[1])
        self.assertEqual((run["silent"], run["seconds"]), ([4], 15))
        self.assertTrue(run["phase"].startswith("join anchor cpus=4,10 busy"), run["phase"])
        back = "19:16:14.500 +00:00:14 BACK cpus=4: their time counters move again"
        run = runlog.read_run_log(self.write(self.freeze(back))[1])             # it was not dead: the phase that runs now
        self.assertEqual(run["silent"], [])
        self.assertTrue(run["phase"].startswith("join anchor cpus=1,7 busy"), run["phase"])

    def test_the_lowest_clock_of_a_busy_core(self):
        """The busy core of a join phase never idles: the lowest reading of the run is a clock it did not go below. Every other
        core idles in between, and so does every core in another phase: no clock is known for them."""
        d, path = self.write(self.freeze())
        self.assertEqual(runlog.busy_clock_khz(path, [4, 10]), 5_060_000)
        self.assertEqual(runlog.busy_clock_khz(path, (10, 4)), 5_060_000)
        self.assertEqual(runlog.crashed_run(d, 1000)["log"], path)
        for cpus in ([1, 7], [5, 11], [4], [4, 10, 5], [], None):                 # not the busy core then, or not one core
            self.assertIsNone(runlog.busy_clock_khz(path, cpus), cpus)
        self.assertIsNone(runlog.busy_clock_khz(None, [4, 10]))
        self.assertIsNone(runlog.busy_clock_khz(os.path.join(d, "none.log"), [4, 10]))
        other = self.SILENT_4.replace("cpus=4 ", "cpus=2 ")                       # a core that switched on and off stopped first
        _, path = self.write(self.freeze(silent=other))
        self.assertEqual([runlog.busy_clock_khz(path, c) for c in ([4, 10], [2, 8])], [None, None])
        error = "19:16:13.900 +00:00:13 !!! COMPUTE ERROR #1 cpu=10 kernel=fft"     # no freeze: an error names the busy core
        _, path = self.write(self.freeze(silent=error))
        self.assertEqual([runlog.busy_clock_khz(path, c) for c in ([4, 10], [1, 7])], [5_060_000, None])
        _, path = self.write(self.freeze(silent=None)[:8])                         # nothing named: a machine check did (caller)
        self.assertEqual([runlog.busy_clock_khz(path, c) for c in ([4, 10], [1, 7])], [5_060_000, None])
        _, path = self.write([x for x in self.freeze() if " HB " not in x])       # no reading
        self.assertIsNone(runlog.busy_clock_khz(path, [4, 10]))
        storm = self.join(8, "4,10", 12.4).replace("PHASE join anchor cpus=4,10 busy", "PHASE storm on core 4 (cpus 4,10):")
        _, path = self.write([storm if x.startswith("19:16:08.035") else x for x in self.freeze()])
        self.assertIsNone(runlog.busy_clock_khz(path, [4, 10]))

    def test_without_an_error_the_last_phase_of_the_log(self):
        _, path = self.write([*self.LINES[:2], "14:09:24.500 +00:00:05 PHASE square period=4.8ms duty=85% mix=heavy", "14:09:2"])
        run = runlog.read_run_log(path)
        self.assertEqual((run["phase"], run["error"], run["seconds"]), ("square period=4.8ms duty=85% mix=heavy", None, 5))
        _, path = self.write(["14:09:24.000 +00:00:05 HB act= 1/2"])
        self.assertIsNone(runlog.read_run_log(path)["phase"])
        self.assertIsNone(runlog.read_run_log(os.path.join(tempfile.mkdtemp(), "none.log")))


class KernelLog(unittest.TestCase):
    """The real reader, on a file: a read of /dev/kmsg gives one record, `priority,sequence,time,flags;text`."""

    def read(self, lines, gpu=False):
        path = os.path.join(tempfile.mkdtemp(), "kmsg")
        with open(path, "w") as f:
            f.write("3,1,1,-;mce: [Hardware Error]: before the test\n")
        km = kernellog.Kmsg(path)
        records = [f"3,{i},{i},-;{line}\n".encode() for i, line in enumerate(lines)]
        self.assertEqual(km.errors(), [])                           # it begins at the end of the log
        with mock.patch.object(kernellog.os, "read", side_effect=[*records, BlockingIOError]):
            hits = km.errors(gpu=gpu)
        km.close()
        with self.assertRaises(OSError):
            os.fstat(km.fd)
        return hits

    def test_what_points_to_a_fault(self):
        mce = "mce: [Hardware Error]: Machine check events logged"
        ring = "amdgpu 0000:0e:00.0: ring gfx_0.0.0 timeout, signaled seq=1"
        lines = ["usb 1-2: new high-speed USB device", mce, ring, "gratwanderung[4242]: segfault at 0 ip 0000 sp 0000 error 4"]
        self.assertEqual(self.read(lines), [mce])                   # the engine reports its own crashes itself
        self.assertEqual(self.read(lines, gpu=True), [mce, ring])

    def test_overwritten_records(self):
        """The kernel wrote faster than we read: the next record is read, and nothing is lost behind it."""
        km = kernellog.Kmsg(os.devnull)
        records = [OSError(errno.EPIPE, "gone"), b"3,2,2,-;watchdog: BUG: soft lockup - CPU#3\n", BlockingIOError]
        with mock.patch.object(kernellog.os, "read", side_effect=records):
            self.assertEqual(km.errors(), ["watchdog: BUG: soft lockup - CPU#3"])
        km.close()


class Readings(unittest.TestCase):
    """What the series read from a run's log: the temperature it began at, and the wrong word of a memory error."""

    def log(self, lines):
        path = os.path.join(tempfile.mkdtemp(), "x.log")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return path

    def hb(self, second, tctl):
        return (f"13:01:{second:02d}.471 +00:00:{second:02d} HB act= 2/2  units/s=7000    wakeups/s=0      procs=10 "
                f"procs/s=26   err=0 mem_err=0 | Tctl={tctl} Tccd=88.1 DIMM=36.0/33.8 nvme=31 iGPU=50 VSOC=1209mV "
                f"fmax=5.45GHz favg=5.45GHz | storm")

    def test_the_temperature_a_run_began_at(self):
        head = "13:01:39.016 +00:00:00 gratwanderung 0.1.0  test=cpu duration=120s cpus=4,10 (2 threads)"
        temps = [95.0, 94.0, 93.0] + [91.0] * 20 + [90.0] * 8 + [80.0] * 20           # 51 seconds
        path = self.log([head] + [self.hb(i + 1, t) for i, t in enumerate(temps)])
        self.assertEqual(runlog.early_temp(path, 30), 91.0)                           # the median of the first 30 s
        self.assertEqual(runlog.early_temp(path, 60), statistics.median(temps))
        short = self.log([head] + [self.hb(i + 1, 90.0) for i in range(runlog.EARLY_TEMP_MIN - 1)])
        self.assertIsNone(runlog.early_temp(short, 30))                               # it ended too early to say
        self.assertIsNone(runlog.early_temp(self.log([head, "13:01:40.016 +00:00:01 HB act= 2/2 | fmax=5.45GHz"]), 30))
        self.assertIsNone(runlog.early_temp(None, 30))
        self.assertIsNone(runlog.early_temp("/nonexistent/x.log", 30))

    def test_the_wrong_word_of_a_memory_error(self):
        child = "gratwanderung: child_error: CHILD MEMORY ERROR #1 pid=145240 cpu=11 (the process wrote the details to the log)"
        path = self.log(["10:57:30.529 +00:21:41 HB act= 1/2 | Tctl=60.0",
                         "10:57:34.455 +00:21:45 storm process pid=145240 cpu=11: MEMORY ERROR at word 20574781 of its own 171 "
                         "MiB: got=ba473318ec6ebe77 want=ba473118ec6ebe77",
                         "10:57:34.457 +00:21:45 !!! CHILD MEMORY ERROR #1 pid=145240 cpu=11 (the process wrote the details to "
                         "the log)"])
        self.assertEqual(runlog.memory_error(child + " (load storm)", path), {"bits": 1, "bit": 41, "lane": 9})
        self.assertIsNone(runlog.memory_error(child, None))                           # no log: it stays what it was
        self.assertIsNone(runlog.memory_error(child.replace("145240", "7"), path))    # another process
        own = ("gratwanderung: memory: RAM ERROR #1 cpu=9 test=retention pattern=random age=0.7s vaddr=0x7fbaff9f8e58 "
               "phys=0x1999f8e58 want=ab9858918489f38c got=ab9858008489f38c xor=0000009100000000 bits=3 DQ=0,4,7 PERSISTENT")
        self.assertEqual(runlog.memory_error(own), {"bits": 3, "bit": None, "lane": None})     # a core that lost a byte
        self.assertEqual(runlog.memory_error("memory: RAM ERROR #1 cpu=3 want=88283d5241dcca0d got=88283d5241dcc80d bits=1"),
                         {"bits": 1, "bit": 9, "lane": 9})
        for other in (None, "", "gratwanderung: child_crash: CHILD CRASHED #1 pid=1 signal=11 (Segmentation fault) cpu=11",
                      "child_error: CHILD COMPUTE ERROR #1 pid=5 cpu=11 kernel=avx2 got=a6f92704af2b5913 want=678ecbe6932e3719",
                      "child_error: CHILD COMPUTE OR MEMORY ERROR #1 pid=145240 cpu=11",
                      "crashed: signal 11 (SIGSEGV) on cpu 0"):
            self.assertIsNone(runlog.memory_error(other, path), other)


class Run(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.procs = []
        self.specs = []
        self.oom = []
        self.now = [0.0]
        self.stop = StopFlag()
        FakeKmsg.lines, FakeKmsg.timed, FakeKmsg.opened = [], [], 0
        FakeKmsg.clock = lambda: self.now[0]

    def popen(self, cmd, **kw):
        p = FakeProc(self.specs.pop(0), cmd)
        self.procs.append(p)
        return p

    def engine(self, gpu_exe="/opt/gratwanderung-gpu", **kw):
        def sleep(s):
            self.now[0] += s
        return eng.Engine("/opt/gratwanderung", gpu_exe, self.dir, self.stop, popen=self.popen, kmsg=FakeKmsg,
                          clock=lambda: self.now[0], sleep=sleep, poll_s=0.5,
                          oom_adj=lambda pid, v: self.oom.append((pid, v)), stamp=lambda: "20261206-120000", **kw)

    def test_command_line(self):
        self.specs = [{"rc": 0, "status": dict(STATUS, state="done", exit_code=0, first_error=None)}]
        r = self.engine().cpu(108, "core4-storm", cpus=[4, 10], phases=("storm",), mem=1)
        self.assertTrue(r.passed)
        cmd = self.procs[0].cmd
        self.assertEqual(cmd[:7], ["/opt/gratwanderung", "cpu", "--cpus", "4,10", "--phases", "storm", "--mem"])
        for opt in ("--duration", "--plain", "--log", "--status"):
            self.assertIn(opt, cmd)
        self.assertEqual(cmd[cmd.index("--duration") + 1], "108s")
        self.assertNotIn("taskset", cmd)
        self.assertNotIn("--quiet", cmd)
        self.assertEqual(self.oom, [(4242, 500)])
        self.assertTrue(r.log.endswith("20261206-120000-core4-storm.log"))

    def test_failure_from_status(self):
        self.specs = [{"rc": 1, "status": STATUS}]
        r = self.engine().cpu(60, "t")
        self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, 10))

    def test_a_crash_that_the_status_file_lost_takes_its_cpu_from_the_log(self):
        """The crash handler renames its status file into place, and the thread that writes the status every second can
        rename its own over it before the process has ended: seen once in 33 crashes of the engine (2026-12-19, state
        "running" after a SIGSEGV on cpu 8). The crash line of the log is synced before that. Its CPU is the engine's own
        evidence, as the status file's is; in a test of all cores it names the core that moves, instead of every core."""
        crash = ("22:00:19.764 +00:01:41 !!! ENGINE CRASHED pid=11233 signal=11 (SIGSEGV) cpu=8 in=fma addr=0xf25fd980 "
                 "ip=+0x49a6a")
        running = dict(STATUS, state="running", exit_code=None, first_error=None, errors=dict(STATUS["errors"], total=0))
        log = ["22:00:18.777 +00:01:40 HB act= 1/2 units/s=5665", "22:00:19.777 +00:01:41 HB act= 1/2 units/s=5961", crash]
        self.specs = [{"rc": -signal.SIGSEGV, "status": running, "log": log}]
        r = self.engine().cpu(120, "core2-storm", cpus=[2, 8])
        self.assertEqual((r.outcome, r.cpu, r.from_status, r.from_kernel), (eng.Outcome.FAIL, 8, True, False))
        self.assertEqual(r.why, "gratwanderung crashed: signal 11 (SIGSEGV) on cpu 8")
        # nothing is guessed: no crash line, a crash line without a CPU, or another error before it
        other = "22:00:19.700 +00:01:41 !!! COMPUTE ERROR #1 cpu=2 kernel=fma"
        for lines in (log[:2], [crash.replace(" cpu=8", "")], [other, crash], None):
            self.specs = [{"rc": -signal.SIGSEGV, "status": running, "log": lines}]
            r = self.engine().cpu(120, "core2-storm", cpus=[2, 8])
            self.assertEqual((r.outcome, r.cpu, r.from_status), (eng.Outcome.FAIL, None, False), lines)
            self.assertEqual(r.why, "gratwanderung crashed: signal 11 (SIGSEGV)")
        # a status file that has the crash is taken as it is
        crashed = dict(running, state="crashed", crash={"signal": 11, "cpu": 2})
        self.specs = [{"rc": -signal.SIGSEGV, "status": crashed, "log": log}]
        self.assertEqual(self.engine().cpu(120, "core2-storm", cpus=[2, 8]).cpu, 2)

    def test_kernel_error_kills_the_engine(self):
        self.specs = [{"rc": 0, "polls": 100, "status": None}]
        FakeKmsg.lines = ["mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 5: bea0000000000108"]
        r = self.engine().cpu(60, "t")
        self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, 4))
        self.assertTrue(self.procs[0].terminated)

    def test_a_core_bank_machine_check_names_its_cpu(self):
        self.specs = [{"rc": 0, "polls": 100, "status": None}]
        FakeKmsg.lines = fakes.mce_lines(8, "L2 Cache")
        r = self.engine().cpu(60, "core0-storm", cpus=[0, 6])
        self.assertEqual((r.outcome, r.cpu, r.mce_cpus, r.from_status), (eng.Outcome.FAIL, 8, (8,), False))
        self.assertTrue(self.procs[0].terminated)

    def test_a_late_machine_check_fails_the_run_that_caused_it(self):
        """The kernel reports a corrected error at its next poll of the banks: a run that passed waits for it."""
        self.assertGreater(eng.KMSG_SETTLE_S, recovery.MCE_CHECK_INTERVAL_S)
        self.specs = [{"rc": 0, "polls": 3, "status": None}, {"rc": 0, "polls": 3, "status": None}]
        e = self.engine()
        FakeKmsg.timed = [(1.5 + recovery.MCE_CHECK_INTERVAL_S, line) for line in fakes.mce_lines(3)]
        r = e.cpu(60, "core3-alone", cpus=[3, 9])
        self.assertEqual((r.outcome, r.mce_cpus), (eng.Outcome.FAIL, (3,)))
        self.assertTrue(e.cpu(60, "core3-allcores").passed)                  # not the next run's failure
        self.assertEqual(FakeKmsg.opened, 1)                                 # one reader for both runs

    def test_every_run_waits_for_late_reports(self):
        """The wait follows every run, passed or failed (a failure's machine check comes late too): settle_s each."""
        for spec in ({"rc": 0, "polls": 3, "status": None}, {"rc": 1, "polls": 3, "status": STATUS},
                     {"rc": -signal.SIGSEGV, "polls": 3, "status": None}):
            self.now[0] = 0
            self.specs = [spec]
            self.engine().cpu(60, "t")
            self.assertEqual(self.now[0], 3 * 0.5 + eng.KMSG_SETTLE_S, spec)
        self.now[0] = 0
        self.specs = [{"rc": 1, "polls": 3, "status": STATUS}]
        self.engine(settle_s=0).cpu(60, "t")
        self.assertEqual(self.now[0], 3 * 0.5)

    def test_a_run_can_wait_less_and_the_next_result_says_so(self):
        """The load on all cores before a storm on a hot CPU waits 1 s, so that the storm follows it at once. A machine
        check that the kernel reports after that wait fails the storm, though it may be the load's: the result is marked
        (doubt). Once the rest of the whole wait has passed, a kernel line is the running test's own."""
        for at, doubt in ((3.5, True), (2.5 + eng.KMSG_SETTLE_S - 1 + 0.5, True), (2.5 + eng.KMSG_SETTLE_S, False)):
            self.now[0] = 0
            self.specs = [{"rc": 0, "polls": 3, "status": None}, {"rc": 0, "polls": 100, "status": None}]
            e = self.engine()
            FakeKmsg.timed = [(at, line) for line in fakes.mce_lines(3)]
            heat = e.cpu(20, "heat", phases=("full",), settle_s=1)
            self.assertEqual((heat.passed, heat.doubt, self.now[0]), (True, False, 3 * 0.5 + 1))      # ended at 2.5 s
            r = e.cpu(120, "core3-storm-full-gemm", cpus=[3, 9], phases=("storm",))
            self.assertEqual((r.outcome, r.mce_cpus, r.doubt), (eng.Outcome.FAIL, (3,), doubt), at)
            self.assertTrue(self.procs[-1].terminated)
        # the run after a run with the whole wait is never marked, nor is one that fails by itself
        self.now[0] = 0
        self.specs = [{"rc": 0, "polls": 3, "status": None}, {"rc": 0, "polls": 100, "status": None}]
        e = self.engine()
        FakeKmsg.timed = [(1.5 + eng.KMSG_SETTLE_S + 0.5, line) for line in fakes.mce_lines(3)]
        self.assertTrue(e.cpu(20, "heat", phases=("full",)).passed)
        r = e.cpu(120, "core3-storm-full-gemm", cpus=[3, 9], phases=("storm",))
        self.assertEqual((r.outcome, r.doubt), (eng.Outcome.FAIL, False))
        self.now[0] = 0
        self.specs = [{"rc": 0, "polls": 3, "status": None}, {"rc": 1, "polls": 1, "status": STATUS}]
        e = self.engine()
        FakeKmsg.timed = []
        e.cpu(20, "heat", phases=("full",), settle_s=1)
        r = e.cpu(120, "t")
        self.assertEqual((r.outcome, r.doubt), (eng.Outcome.FAIL, False))
        # a longer wait than the whole one is not asked for; a late line during the short wait is the load's own
        self.now[0] = 0
        self.specs = [{"rc": 0, "polls": 3, "status": None}]
        self.engine().cpu(20, "heat", settle_s=60)
        self.assertEqual(self.now[0], 3 * 0.5 + eng.KMSG_SETTLE_S)
        self.now[0] = 0
        self.specs = [{"rc": 0, "polls": 3, "status": None}]
        FakeKmsg.timed = [(2.0, line) for line in fakes.mce_lines(3)]
        heat = self.engine().cpu(20, "heat", phases=("full",), settle_s=1)
        self.assertEqual((heat.outcome, heat.mce_cpus, heat.doubt), (eng.Outcome.FAIL, (3,), False))

    def test_a_late_machine_check_of_a_failed_run_is_its_own(self):
        """The engine crashes on core 5; the kernel reports the machine check that caused it at its next poll, after the
        run ended. It belongs to that run (mce_cpus, and the CPU its failure did not name), not to the run that
        starts at once after it."""
        self.specs = [{"rc": -signal.SIGSEGV, "polls": 3, "status": None}, {"rc": 0, "polls": 20, "status": None}]
        e = self.engine()
        notes = []
        e.note = notes.append
        FakeKmsg.timed = [(1.5 + recovery.MCE_CHECK_INTERVAL_S, line) for line in fakes.mce_lines(5)]
        a = e.cpu(60, "core5-storm", cpus=[5, 11], phases=("storm",))
        self.assertEqual((a.outcome, a.mce_cpus, a.cpu, a.from_status), (eng.Outcome.FAIL, (5,), 5, False))
        self.assertIn("crashed", a.why)                                       # its own failure stays first
        self.assertIn("L2 Cache of cpu 5", a.why)
        self.assertIn("came in the wait after the run had failed", notes[0])
        b = e.cpu(60, "core5-storm", cpus=[5, 11], phases=("storm",))
        self.assertTrue(b.passed)
        self.assertEqual(b.mce_cpus, ())

    def test_a_late_machine_check_adds_to_a_failure_that_named_a_cpu(self):
        """An error the engine found on cpu 0 (--stop-on-error), then its machine check from core 0's bank: the failure
        keeps the engine's CPU (from its status file) and gains the machine check."""
        status = dict(STATUS, cpus=[0, 6], first_error={"at_s": 1.0, "kind": "compute", "cpu": 0, "text": "mismatch"})
        self.specs = [{"rc": 1, "polls": 3, "status": status}, {"rc": 0, "polls": 20, "status": None}]
        e = self.engine()
        FakeKmsg.timed = [(1.5 + recovery.MCE_CHECK_INTERVAL_S, line) for line in fakes.mce_lines(6)]
        a = e.cpu(180, "rank-core0-a", cpus=[0, 6], stop_on_error=True)
        self.assertEqual((a.cpu, a.from_status, a.mce_cpus), (0, True, (6,)))
        self.assertTrue(e.cpu(180, "rank-core0-b", cpus=[0, 6], stop_on_error=True).passed)

    def test_a_late_line_of_a_kernel_failure_adds_its_core(self):
        """A run failed by a kernel line during it: the machine checks that follow in the wait add their CPUs."""
        self.specs = [{"rc": 0, "polls": 100, "status": None}, {"rc": 0, "polls": 20, "status": None}]
        e = self.engine()
        FakeKmsg.lines = fakes.mce_lines(2)
        FakeKmsg.timed = [(3.0, line) for line in fakes.mce_lines(8)]
        r = e.cpu(60, "t")
        self.assertEqual((r.cpu, r.mce_cpus), (2, (2, 8)))
        self.assertTrue(e.cpu(60, "u").passed)

    def test_corrected_memory_during_the_wait_is_not_a_failure(self):
        self.specs = [{"rc": 0, "polls": 1, "status": None}]
        FakeKmsg.timed = [(2.0, line) for line in ECC_BURST]
        r = self.engine().cpu(60, "t")
        self.assertTrue(r.passed)
        self.assertEqual(len(r.corrected), len(ECC_BURST))

    def test_a_line_between_two_runs_is_charged_to_neither(self):
        self.specs = [{"rc": 0, "polls": 2, "status": None}, {"rc": 0, "polls": 2, "status": None}]
        notes = []
        e = self.engine()
        e.note = notes.append
        self.assertTrue(e.cpu(60, "core1-storm", cpus=[1, 7]).passed)
        FakeKmsg.lines = fakes.mce_lines(1)                     # after the run and its wait, before the next run
        self.assertTrue(e.cpu(60, "core1-alone", cpus=[1, 7]).passed)
        self.assertEqual(len(notes), 1)
        self.assertIn("between two tests (after core1-storm, before core1-alone): not charged", notes[0])
        self.assertIn("L2 Cache of cpu 1", notes[0])

    def test_a_stop_request_ends_the_wait(self):
        """The engine ended by itself; a stop that comes during the wait ends it, and the run does not count (a late
        machine check could still come): it is repeated at the next start."""
        self.specs = [{"rc": 0, "polls": 0, "status": None}]
        e = self.engine()
        e.heartbeat = self.stop.request
        with self.assertRaises(Stopped):
            e.cpu(60, "t")
        self.assertEqual(self.now[0], 0.5)                     # one poll of the wait, not KMSG_SETTLE_S
        self.now[0] = 0
        self.specs = [{"rc": 1, "polls": 0, "status": STATUS}]   # the same after a run that failed
        with self.assertRaises(Stopped):
            e.cpu(60, "t")
        self.assertEqual(self.now[0], 0.5)

    def test_a_corrected_machine_check_with_a_slow_poll_names_no_core(self):
        """When the kernel still polls every few minutes (recovery could not set it), a corrected error may come from
        an earlier test: it fails this run but names no core. An uncorrected one is reported at once and does."""
        for interval, lines, cpus in ((300, fakes.mce_lines(8), ()), (2, fakes.mce_lines(8), (8,)),
                                      (None, fakes.mce_lines(8), (8,)),
                                      (300, fakes.mce_lines(8, corrected=False), (8,))):
            self.specs = [{"rc": 0, "polls": 100, "status": None}]
            FakeKmsg.lines = list(lines)
            r = self.engine(mce_interval=lambda interval=interval: interval).cpu(60, "t")
            self.assertEqual((r.outcome, r.mce_cpus), (eng.Outcome.FAIL, cpus), interval)
            if not cpus:
                self.assertIsNone(r.cpu)
                self.assertIn("the poll may be minutes late", r.why)

    def test_stop_request_kills_the_engine(self):
        self.specs = [{"rc": 0, "polls": 100, "status": None}]
        self.stop.request()
        with self.assertRaises(Stopped):
            self.engine().cpu(60, "t")
        self.assertTrue(self.procs[0].terminated)

    def test_hung_engine(self):
        self.specs = [{"rc": 0, "polls": 10 ** 9, "status": None}]
        r = self.engine().cpu(10, "t")
        self.assertEqual(r.outcome, eng.Outcome.FAIL)
        self.assertIn("hung", r.why)
        self.assertTrue(self.procs[0].terminated)
        self.assertGreaterEqual(self.now[0], 10 + 60)              # an engine that is slow to end is not hung

    def test_engine_stuck_in_the_kernel(self):
        """Not even SIGKILL ends it: the run ends anyway (no unbounded wait), and the kernel's line fails it."""
        self.specs = [{"rc": 0, "polls": 10 ** 9, "status": None, "stuck": True}]
        FakeKmsg.lines = ["watchdog: BUG: soft lockup - CPU#3 stuck for 22s!"]
        r = self.engine().cpu(60, "t")
        self.assertEqual(r.outcome, eng.Outcome.FAIL)
        self.assertTrue(self.procs[0].killed)

    def test_engine_ignoring_sigterm_is_killed(self):
        self.specs = [{"rc": 0, "polls": 10 ** 9, "status": None, "ignore_term": True}]
        r = self.engine().cpu(10, "t")
        self.assertIn("hung", r.why)
        self.assertTrue(self.procs[0].killed)

    def test_gpu_stuck(self):
        self.specs = [{"rc": 0, "polls": 10 ** 9, "status": None, "stuck": True}, {"rc": 0, "status": None}]
        r = self.engine().cpu(60, "soc-max", gpu=eng.GpuLoad("steady", 1024))
        self.assertEqual(r.outcome, eng.Outcome.FAIL)
        self.assertIn("iGPU load hung", r.why)

    def test_stop_waits_fit_the_unit(self):
        """While the service stops, an engine and an iGPU load that ignore every signal are waited for at most
        half of the unit's TimeoutStopSec, so the tuner always gets to close the watchdog."""
        self.specs = [{"rc": 0, "polls": 10 ** 9, "status": None, "stuck": True},
                      {"rc": 0, "polls": 10 ** 9, "status": None, "stuck": True}]
        e = self.engine()
        e.heartbeat = self.stop.request
        with self.assertRaises(Stopped):
            e.cpu(60, "soc-max", gpu=eng.GpuLoad("steady", 1024))
        waited = sum(w for p in self.procs for w in p.waits)
        limit = int(next(line for line in install.unit_text(Paths(), "/usr/bin/python3").splitlines()
                         if line.startswith("TimeoutStopSec=")).split("=")[1])
        self.assertEqual(waited, 2 * (eng.STOP_WAIT_S + eng.STOP_KILL_WAIT_S))
        self.assertLessEqual(waited, limit / 2)

    def test_durations_are_whole_seconds_of_at_least_1(self):
        self.assertEqual([eng.duration_arg(s) for s in (0, 0.3, 0.6, 1.4, 1.6, 59.9)], ["1s", "1s", "1s", "1s", "2s", "60s"])
        self.specs = [{"rc": 0, "status": None}]
        self.engine().cpu(0.4, "t")
        cmd = self.procs[0].cmd
        self.assertEqual(cmd[cmd.index("--duration") + 1], "1s")

    def test_a_storm_without_processes_is_not_tested(self):
        no_procs = dict(STATUS, state="done", exit_code=0, first_error=None,
                        cpu={"units_per_s": 100, "processes": 0, "processes_per_s": 0})
        self.specs = [{"rc": 0, "status": no_procs}]
        r = self.engine().cpu(90, "core0-storm", cpus=[0, 6], phases=("storm",))
        self.assertEqual(r.outcome, eng.Outcome.NOT_TESTED)
        self.assertIn("started no process", r.why)
        self.specs = [{"rc": 0, "status": no_procs}]            # too short for every phase: not judged by the count
        self.assertTrue(self.engine().cpu(60, "allcores").passed)
        self.specs = [{"rc": 0, "status": no_procs}]            # no storm phase
        self.assertTrue(self.engine().cpu(90, "steady", phases=("steady",)).passed)
        self.specs = [{"rc": 2, "status": no_procs}]            # the engine's own verdict
        self.assertEqual(self.engine().cpu(20, "core0-storm", phases=("storm",)).outcome, eng.Outcome.NOT_TESTED)

    def test_failed_starts_are_reported(self):
        some = dict(STATUS, state="done", exit_code=0, first_error=None,
                    cpu={"units_per_s": 100, "processes": 500, "processes_per_s": 9, "spawn_failures": 3})
        self.specs = [{"rc": 0, "status": some}]
        notes = []
        e = self.engine()
        e.note = notes.append
        self.assertTrue(e.cpu(90, "core0-storm", phases=("storm",)).passed)
        self.assertEqual(notes, ["note (core0-storm): 3 process start(s) of the storm failed"])

    def test_corrected_ecc_does_not_fail_a_cpu_test(self):
        notes = []
        self.specs = [{"rc": 0, "polls": 3, "status": None}]
        FakeKmsg.lines = list(ECC_BURST)
        e = self.engine()
        e.note = notes.append
        r = e.cpu(60, "t")
        self.assertTrue(r.passed)
        self.assertEqual(len(r.corrected), len(ECC_BURST))
        self.assertIn("corrected memory (ECC)", notes[0])
        self.assertFalse(self.procs[0].terminated)              # the test ran to its end
        for run in (lambda e: e.ram(60, "dram-1300"), lambda e: e.cpu(60, "soc-max", ecc_fails=True)):
            self.specs = [{"rc": 0, "polls": 3, "status": None}]
            FakeKmsg.lines = list(ECC_BURST)
            self.assertEqual(run(self.engine()).outcome, eng.Outcome.FAIL)

    def test_status_cpu_is_marked(self):
        self.specs = [{"rc": 1, "status": STATUS}]
        self.assertTrue(self.engine().cpu(60, "t").from_status)
        self.specs = [{"rc": 0, "polls": 100, "status": None}]
        FakeKmsg.lines = ["mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 5"]
        self.assertFalse(self.engine().cpu(60, "t").from_status)

    def test_heartbeat(self):
        beats = []
        self.specs = [{"rc": 0, "polls": 5, "status": None}]
        e = self.engine()
        e.heartbeat = lambda: beats.append(1)
        e.cpu(60, "t")
        self.assertGreaterEqual(len(beats), 4)

    def test_oom_kill_is_not_tested(self):
        self.specs = [{"rc": -signal.SIGKILL, "status": None}]
        self.assertEqual(self.engine().ram(60, "dram-1300").outcome, eng.Outcome.NOT_TESTED)
        self.assertEqual(self.procs[0].cmd[1:3], ["ram", "--stop-on-error"])

    def test_gpu_failure(self):
        gpu_status = {"schema": 1, "test": "gpu", "state": "done", "exit_code": 1, "errors": {"total": 1},
                      "first_error": {"kind": "memory", "text": "GPU MEMORY ERROR xor 0x200", "cpu": None}}
        self.specs = [{"rc": 1, "polls": 10 ** 9, "status": gpu_status}, {"rc": 0, "status": None}]
        r = self.engine().cpu(60, "soc-mixed", gpu=eng.GpuLoad("mixed", 1024))
        self.assertEqual(r.outcome, eng.Outcome.FAIL)
        self.assertIn("GPU MEMORY ERROR", r.why)
        gcmd = self.procs[0].cmd
        self.assertEqual(gcmd[:5], ["/opt/gratwanderung-gpu", "--mode", "mixed", "--duration", "120s"])
        self.assertTrue(self.procs[0].terminated)

    def test_gpu_stopped_normally(self):
        self.specs = [{"rc": 0, "polls": 10 ** 9, "status": None}, {"rc": 0, "status": None}]
        r = self.engine().cpu(60, "soc-max", gpu=eng.GpuLoad("steady", 1024))
        self.assertTrue(r.passed)

    def test_an_igpu_load_that_did_not_run(self):
        """The CPU test passed, but without its load beside it that is no pass: crashed, not started, ended with an error."""
        for rc, why in ((-signal.SIGSEGV, r"gratwanderung-gpu crashed \(exit -11\)"), (2, "iGPU load could not start"),
                        (1, "gratwanderung-gpu: errors reported")):
            self.specs = [{"rc": rc, "polls": 0, "status": None}, {"rc": 0, "status": None}]
            r = self.engine().cpu(60, "soc-max", gpu=eng.GpuLoad("steady", 1024))
            self.assertEqual((r.outcome, r.cpu), (eng.Outcome.FAIL, None), rc)
            self.assertRegex(r.why, why)

    def test_missing_engine(self):
        e = eng.Engine(None, None, self.dir, self.stop)
        with self.assertRaises(eng.EngineError):
            e.cpu(10, "t")


if __name__ == "__main__":
    unittest.main()
