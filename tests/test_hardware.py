# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""hardware.py: which machines get CO writes: every supported CPU, but no notebook. A configuration that nobody has reported yet
gets a note in the log. The read-only commands work everywhere."""

import contextlib
import io
import os
import tempfile
import unittest

import fakes
from fakes import MachineReset
from gratwanderung_tune import bios_series, cli, freqwin, hardware, smu
from gratwanderung_tune.smu import GRANITE_RIDGE, RAPHAEL, CpuId, SmuError

NAME_9600X = "AMD Ryzen 5 9600X 6-Core Processor"
NAME_9950X = "AMD Ryzen 9 9950X 16-Core Processor"
NAME_7600X = "AMD Ryzen 5 7600X 6-Core Processor"
NAME_7950X = "AMD Ryzen 9 7950X 16-Core Processor"
NAME_EPYC_4005 = "AMD EPYC 4245P 6-Core Processor"
NAME_EPYC_4004 = "AMD EPYC 4564P 16-Core Processor"
NAME_7945HX = "AMD Ryzen 9 7945HX with Radeon Graphics"
NAME_9955HX3D = "AMD Ryzen 9 9955HX3D 16-Core Processor"
CCD0, CCD1 = list(range(8)), list(range(8, 16))


def tree(root):
    """Every folder and file below root, with the file contents."""
    out = {}
    for d, _, files in os.walk(root):
        out[d] = None
        for n in files:
            with open(os.path.join(d, n), "rb") as f:
                out[os.path.join(d, n)] = f.read()
    return out


class Box:
    """A fake machine behind the App: the CPU's name and CPUID, its enabled SMU slots per CCD, the DMI chassis."""

    def __init__(self, name=NAME_9600X, family=26, model=68, ccds=(fakes.SLOTS_9600X,), chassis=3):
        self.root = tempfile.mkdtemp(prefix="gw-hw-")
        self.ctx = fakes.make_ctx(os.path.join(self.root, "machine"))
        self.ctx.system.cpuinfo_text = fakes.cpuinfo(name, family, model)
        self.ctx.system.chassis = chassis
        self.slots = [s for c in ccds for s in c]
        self.cores = fakes.smt_cores(len(self.slots))
        ccd_of = [g for g, c in enumerate(ccds) for _ in c]
        sys_root = os.path.join(self.root, "sys")
        self.sysfs = fakes.fake_sysfs_cpus(sys_root, self.cores, l3=lambda k: ccd_of[k])
        fakes.fake_sysfs_cpufreq(sys_root, cpus=2 * len(self.slots))
        self.t = fakes.FakeTransport(lock=self.ctx.lock, slots=self.slots, codename=20 if family == 25 else 23)
        self.engine = fakes.FakeEngine(self.t, [-20] * len(self.slots), cpus=self.cores, slots=self.slots,
                                       cpufreq=self.sysfs)
        self.lines = []
        self.launched = []
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=self.engine,
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None,
                           windows=freqwin.FreqWindows(self.ctx.paths.cpufreq_saved, sysfs=self.sysfs),
                           probe_kw={"sysfs": self.sysfs, "sleep": lambda s: None})
        self.app.launch = lambda: self.launched.append(1)

    def main(self, *argv):
        """(exit code, stderr) of a command."""
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            try:
                cli.main(list(argv), app=self.app)
            except SystemExit as e:
                return e.code, err.getvalue()
        raise AssertionError("main() did not exit")

    def disk(self):
        return tree(os.path.join(self.root, "machine"))


WRITERS = (("co", "start"), ("co", "set", "-1,-1,-1,-1,-1,-1"), ("curve", "start"),
           ("soc", "start", "--volts", "1.2", "--with-co"))


class Names(unittest.TestCase):
    def test_a_name_without_the_words_every_model_has(self):
        for name, want in (("AMD Ryzen 9 9950X 16-Core Processor", "AMD Ryzen 9 9950X"),
                           ("AMD Ryzen 7 9800X3D 8-Core Processor", "AMD Ryzen 7 9800X3D"),
                           ("AMD Ryzen 9 9950X3D2 16-Core Processor ", "AMD Ryzen 9 9950X3D2"),
                           ("AMD EPYC 4585PX 16-Core Processor", "AMD EPYC 4585PX"),
                           ("AMD Ryzen 5 8600G w/ Radeon 760M Graphics", "AMD Ryzen 5 8600G w/ Radeon 760M Graphics"),
                           ("AMD Ryzen 9 7945HX with Radeon Graphics", "AMD Ryzen 9 7945HX with Radeon Graphics"),
                           ("?", "")):
            self.assertEqual(hardware.short_name(name), want)


class Chassis(unittest.TestCase):
    def test_a_sensor_by_its_label(self):
        """The iGPU's driver has one folder for each GPU: only the channel labelled vddnb is the SoC rail."""
        root = tempfile.mkdtemp()
        self.assertIsNone(hardware.hwmon_input(*hardware.VSOC_SENSOR, root))
        for n, (name, label) in enumerate((("spd5118", None), ("amdgpu", "vddgfx"), ("amdgpu", "vddnb"))):
            os.makedirs(f"{root}/hwmon{n}")
            for item, text in (("name", name), ("in1_label", label), ("in1_input", str(1200 + n))):
                if text is not None:
                    with open(f"{root}/hwmon{n}/{item}", "w") as f:
                        f.write(text + "\n")
        self.assertEqual(hardware.hwmon_folders("amdgpu", root), [f"{root}/hwmon1", f"{root}/hwmon2"])
        self.assertEqual(hardware.hwmon_input(*hardware.VSOC_SENSOR, root), f"{root}/hwmon2/in1_input")
        self.assertEqual(bios_series.read_vsoc(root, sleep=lambda s: None), 1202)

    def test_read_chassis_type(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "chassis_type")
        self.assertIsNone(hardware.read_chassis_type(path))              # no DMI
        for text, want in (("3\n", 3), ("10\n", 10), ("\n", None), ("x\n", None)):
            with open(path, "w") as f:
                f.write(text)
            self.assertEqual(hardware.read_chassis_type(path), want, text)

    def test_notebook_reason(self):
        desktop = CpuId("AuthenticAMD", 26, 68, NAME_9600X)
        for chassis in (8, 9, 10, 11, 14, 30, 31, 32):
            self.assertIn(f"chassis type is {chassis}", hardware.notebook_reason(desktop, chassis))
        for chassis in (None, 1, 2, 3, 4, 6, 7, 13, 35):              # unknown, desktop, tower, all in one, mini PC
            self.assertIsNone(hardware.notebook_reason(desktop, chassis), chassis)
        for name in (NAME_7945HX, NAME_9955HX3D, "AMD Ryzen 9 9955HX 16-Core Processor"):
            self.assertIn("notebook CPU", hardware.notebook_reason(CpuId("AuthenticAMD", 26, 68, name), 3))
        self.assertIsNone(hardware.notebook_reason(CpuId("AuthenticAMD", 26, 68, "AMD Ryzen 9 9950X3D"), None))


class Notebooks(unittest.TestCase):
    """No SMU write at all on a notebook; the read-only commands still work."""

    def check_refused(self, box):
        before = box.disk()
        for argv in WRITERS:
            code, err = box.main(*argv)
            self.assertEqual(code, 1, argv)
            self.assertIn("no Curve Optimizer writes on a notebook", err, argv)
            self.assertIn("co get, co probe, memory, doctor and status", err)
            self.assertIn("Nothing was changed", err)
        self.assertEqual(box.disk(), before)
        self.assertEqual((box.t.calls, box.t.values, box.ctx.systemd.calls, box.ctx.system.runs, box.launched),
                         ([], {}, [], [], []))

    def test_by_chassis_type(self):
        for chassis in (9, 10, 31):
            self.check_refused(Box(chassis=chassis))

    def test_by_hx_name(self):
        """Dragon Range and Fire Range have the CPUID of Raphael and Granite Ridge; a desktop chassis type does
        not make them desktop parts."""
        self.check_refused(Box(NAME_7945HX, 25, 97, ccds=(CCD0, CCD1)))
        self.check_refused(Box(NAME_9955HX3D, ccds=(CCD0, CCD1), chassis=None))

    def test_read_only_commands_work(self):
        box = Box(chassis=10)
        for argv in (("co", "get"), ("co", "probe"), ("status",), ("memory",)):
            self.assertEqual(box.main(*argv)[0], 0, argv)
        self.assertEqual(box.t.values, {})
        self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in box.t.calls))
        box.app.cmd_doctor(None)
        self.assertTrue(any("a notebook (the DMI chassis type is 10" in line for line in box.lines))

    def test_the_smu_refuses_writes_on_a_notebook(self):
        """A backstop under the commands: the SMU the App opens on a notebook writes nothing, whoever calls it."""
        s = Box(chassis=10).app.open_smu(lambda msg: None)
        with self.assertRaisesRegex(SmuError, "no CO write on this machine"):
            s.co_set(0, -1)
        self.assertIsNone(Box().app.open_smu(lambda msg: None).read_only)

    def test_curve_needs_granite_ridge(self):
        box = Box("AMD Ryzen 5 7600X 6-Core Processor", 25, 97)
        before = box.disk()
        code, err = box.main("curve", "start")
        self.assertEqual(code, 1)
        self.assertIn("the Curve Shaper exists on Ryzen 9000 only", err)
        self.assertIn("The CO search is the whole method here: sudo gratwanderung-tune co start", err)
        self.assertEqual(box.disk(), before)
        self.assertIs(hardware.machine(box.ctx.system, box.sysfs).platform, RAPHAEL)
        self.assertIs(hardware.machine(Box().ctx.system, box.sysfs).platform, GRANITE_RIDGE)


def gr2():
    return Box(NAME_9950X, ccds=(CCD0, CCD1))


def ra1():
    return Box(NAME_7600X, 25, 97)


def ra2():
    return Box(NAME_7950X, 25, 97, ccds=(CCD0, CCD1))


def machine(name, plat, ccds):
    return hardware.Machine(CpuId("AuthenticAMD", plat.family, plat.model, name), plat, ccds, 3)


class Table(unittest.TestCase):
    def test_only_granite_ridge_with_one_ccd_is_confirmed(self):
        self.assertEqual(list(hardware.CONFIRMED), [(GRANITE_RIDGE, 1)])

    def test_what_is_unconfirmed(self):
        self.assertEqual(machine(NAME_9600X, GRANITE_RIDGE, 1).unconfirmed(), [])
        for name, plat, ccds, want in ((NAME_9950X, GRANITE_RIDGE, 2, ["2 CCDs: no search has run to its end"]),
                                       (NAME_7600X, RAPHAEL, 1, ["Ryzen 7000 (Raphael): the fuse addresses"]),
                                       (NAME_7950X, RAPHAEL, 2, ["Raphael", "2 CCDs"]),
                                       (NAME_EPYC_4005, GRANITE_RIDGE, 1, ["EPYC: the EPYC 4004 and 4005"]),
                                       (NAME_EPYC_4004, RAPHAEL, 2, ["Raphael", "2 CCDs", "EPYC"])):
            got = machine(name, plat, ccds).unconfirmed()
            self.assertEqual(len(got), len(want), (name, got))
            for g, w in zip(got, want, strict=True):
                self.assertIn(w, g)


class Unconfirmed(unittest.TestCase):
    """Ryzen 7000, two CCDs and EPYC: everything runs as on a confirmed CPU, after the same checks before the first write."""
    NOTE = "note: nobody has reported this tool on hardware like this yet ("

    def started(self, box, *argv):
        code, err = box.main(*argv)
        self.assertEqual(code, 0, err)
        return box.ctx.store.load("co")

    def test_doctor_says_so(self):
        for box, said in ((gr2(), True), (Box(), False)):
            box.app.cmd_doctor(None)
            self.assertEqual(any("Granite Ridge (Zen 5, Ryzen 9000) with 2 CCD(s): nobody has reported this tool on hardware "
                                 "like this yet" in line for line in box.lines), said, box.lines)

    def test_no_note_on_a_confirmed_cpu(self):
        box = Box()
        self.started(box, "co", "start")
        self.assertNotIn("nobody has reported", "\n".join(box.ctx.log("co").tail(300)))

    def test_co_start_and_its_resume(self):
        for box, what in ((gr2(), "2 CCDs"), (ra1(), "Ryzen 7000 (Raphael)"), (ra2(), "Ryzen 7000 (Raphael)"),
                          (Box(NAME_EPYC_4005), "EPYC")):
            launched = len(box.launched)
            st = self.started(box, "co", "start")
            self.assertEqual(st["slots"], box.slots)
            log = "\n".join(box.ctx.log("co").tail(300))
            self.assertIn(self.NOTE + what, log)
            self.assertIn(smu.HARDWARE_REPORT_URL, log)
            self.assertIn("PM-table calibration agrees with the fuses", log)
            self.assertIn("write test passed", log)
            self.assertEqual(box.main("stop")[0], 0)
            self.assertEqual(box.main("co", "start")[0], 0)
            self.assertEqual(len(box.launched), launched + 2)

    def test_an_inconclusive_cross_check(self):
        """Nothing is written on any CPU, a confirmed one included; the message asks for the readings."""
        for box in (Box(), gr2(), ra1(), ra2()):
            box.t.pm_blocks = ()
            for argv in (("co", "start"), ("curve", "start"), ("co", "set", ",".join(["-1"] * len(box.slots)))):
                if argv[0] == "curve" and box.t.code == 20:
                    continue                                    # no curve on Raphael
                code, err = box.main(*argv)
                self.assertEqual(code, 1, argv)
                self.assertIn("inconclusive on this CPU", err)
                self.assertIn("an unchecked map is never used: nothing was written", err)
                self.assertIn(smu.NEW_CPU_COMMAND, err)
                self.assertIn(smu.HARDWARE_REPORT_URL, err)
            self.assertIsNone(box.ctx.store.load("co"))
            self.assertEqual((box.t.values, box.launched), ({}, []))
            self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in box.t.calls))

    def test_a_crash_and_a_reboot(self):
        """The service carries on to the end, as it does everywhere."""
        box = gr2()
        self.started(box, "co", "start")
        box.engine.crash_depth = 100
        box.engine.outcomes = [MachineReset()]
        with self.assertRaises(MachineReset):
            box.app.series("co").service()
        box.t.reset()
        box.ctx.system.new_boot()
        box.app.series("co").service()
        st = box.ctx.store.load("co")
        self.assertEqual((st["phase"], st["crashes"], st["result"]), ("done", 1, [-20] * 16))

    def test_curve(self):
        """`curve start` without a CO search: the search runs first and hands over to the stage, which can be resumed."""
        box = gr2()
        st = self.started(box, "curve", "start")
        self.assertTrue(st["params"]["chain"])
        with fakes.changed_state(box.ctx, "co") as st:          # the search finished, the service hands over
            st.update(phase="done", result=[-10] * 16)
        box.app.series("co").service()
        self.assertEqual(box.ctx.store.load("shaper")["phase"], "search")
        self.assertEqual(box.main("stop")[0], 0)
        launched = len(box.launched)
        self.assertEqual(box.main("curve", "start")[0], 0)      # resumes the stage
        self.assertEqual(len(box.launched), launched + 1)

    def test_curve_start_after_a_co_search(self):
        box = gr2()
        self.started(box, "co", "start")
        with fakes.changed_state(box.ctx, "co") as st:
            st.update(phase="done", result=[-10] * 16)
        self.assertEqual(box.main("curve", "start")[0], 0)
        self.assertEqual(box.ctx.store.load("shaper")["phase"], "search")
        self.assertIn(self.NOTE + "2 CCDs", "\n".join(box.ctx.log("shaper").tail(100)))

    def test_co_set(self):
        box = gr2()
        self.assertEqual(box.main("co", "set", ",".join(["-1"] * 16))[0], 0)
        self.assertEqual([box.t.values[s] for s in box.slots], [-1] * 16)

    def test_soc_with_co(self):
        box = gr2()
        self.assertEqual(box.main("soc", "start", "--volts", "1.2", "--with-co", "--no-gpu")[0], 0)
        self.assertTrue(box.ctx.store.load("soc")["with_co"])
        self.assertEqual(box.main("soc", "start")[0], 0)                 # continues


if __name__ == "__main__":
    unittest.main()
