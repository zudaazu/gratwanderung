# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""smu.py: the platform table, the core mask, CO get/set with read-back, the fuse map, the write
test and the PM-table cross-check, against a fake ryzen_smu."""

import os
import random
import struct
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import smu
from gratwanderung_tune.state import Lock
from gratwanderung_tune.smu import GRANITE_RIDGE, RAPHAEL, CpuId, Smu


def cpuinfo(family, model, vendor="AuthenticAMD"):
    return f"vendor_id\t: {vendor}\ncpu family\t: {family}\nmodel\t\t: {model}\nmodel name\t: test cpu\n\n"


class Constants(unittest.TestCase):
    def test_verified_values_unchanged(self):
        """The command numbers and fuse addresses verified on the 9600X by read-back."""
        self.assertEqual(smu.MSG_MP1_SET_CO, 0x35)
        self.assertEqual((RAPHAEL.co_min, RAPHAEL.get_co, RAPHAEL.ccd_fuse, RAPHAEL.core_fuse),
                         (-50, 0xD5, 0x5D3BC, 0x30081CD0))
        self.assertEqual((GRANITE_RIDGE.co_min, GRANITE_RIDGE.get_co, GRANITE_RIDGE.ccd_fuse, GRANITE_RIDGE.core_fuse),
                         (-50, 0xD5, 0x5D3BC, 0x304A03DC))
        self.assertEqual(smu.CCD_CORE_FUSE_STRIDE, 1 << 25)
        # CCD 1's core fuses, by ZenStates-Core's stride (not yet read on hardware)
        self.assertEqual(RAPHAEL.core_fuse + smu.CCD_CORE_FUSE_STRIDE, 0x32081CD0)
        self.assertEqual(GRANITE_RIDGE.core_fuse + smu.CCD_CORE_FUSE_STRIDE, 0x324A03DC)
        self.assertEqual(smu.SLOTS_PER_CCD, 8)
        self.assertEqual(len(smu.PLATFORMS), 2)                  # no Vermeer

    def test_core_mask(self):
        self.assertEqual(smu.core_mask(0), 0)
        self.assertEqual(smu.core_mask(5), 5 << 20)
        self.assertEqual(smu.core_mask(7), 7 << 20)
        self.assertEqual(smu.core_mask(8), 1 << 28)
        self.assertEqual(smu.core_mask(13), (1 << 28) | (5 << 20))
        # the margin goes into the low 16 bits as two's complement
        self.assertEqual(smu.core_mask(13) | (-25 & 0xFFFF), 0x1050FFE7)


class PlatformFromCpuid(unittest.TestCase):
    def test_supported(self):
        """Exactly family 19h model 61h (Raphael) and family 1Ah model 44h (Granite Ridge)."""
        self.assertIs(smu.platform_for(CpuId("AuthenticAMD", 25, 97, "7950X")), RAPHAEL)
        self.assertIs(smu.platform_for(CpuId("AuthenticAMD", 26, 68, "9600X")), GRANITE_RIDGE)
        self.assertEqual((RAPHAEL.family, RAPHAEL.model, GRANITE_RIDGE.family, GRANITE_RIDGE.model),
                         (0x19, 0x61, 0x1A, 0x44))

    def test_unsupported(self):
        for fam, model, vendor in ((25, 33, "AuthenticAMD"),     # Vermeer (Zen 3): removed
                                   (25, 96, "AuthenticAMD"),     # the rest of the old model ranges
                                   (25, 111, "AuthenticAMD"),
                                   (25, 112, "AuthenticAMD"),    # Phoenix
                                   (26, 36, "AuthenticAMD"),     # Strix Point
                                   (26, 64, "AuthenticAMD"),
                                   (26, 79, "AuthenticAMD"),
                                   (26, 80, "AuthenticAMD"),
                                   (6, 183, "GenuineIntel")):
            with self.assertRaises(smu.UnsupportedCpu):
                smu.platform_for(CpuId(vendor, fam, model, "x"))
        with self.assertRaisesRegex(smu.UnsupportedCpu, r"family 26 \(1Ah\), model 68 \(44h\)"):
            smu.platform_for(CpuId("AuthenticAMD", 26, 79, "x"))

    def test_parse_cpuinfo(self):
        c = smu.parse_cpuinfo(fakes.CPUINFO_9600X)
        self.assertEqual((c.vendor, c.family, c.model), ("AuthenticAMD", 26, 68))
        with self.assertRaises(smu.UnsupportedCpu):
            smu.parse_cpuinfo("processor : 0\n")

    def test_open_checks_the_driver(self):
        lock = Lock(tempfile.mkdtemp() + "/lock")
        t = fakes.FakeTransport()
        s = Smu.open(t, fakes.CPUINFO_9600X, lock)
        self.assertIs(s.platform, GRANITE_RIDGE)
        t.code = 20                                              # the driver thinks it is a Raphael
        with self.assertRaises(smu.SmuError):
            Smu.open(t, fakes.CPUINFO_9600X, lock)
        with self.assertRaises(smu.UnsupportedCpu):
            Smu.open(fakes.FakeTransport(), cpuinfo(25, 33), lock)

        class Absent(fakes.FakeTransport):
            def present(self):
                return False
        with self.assertRaises(smu.SmuError):
            Smu.open(Absent(), fakes.CPUINFO_9600X, lock)


class SmuTest(unittest.TestCase):
    """An Smu on the fake driver."""

    def setUp(self):
        self.lock = Lock(tempfile.mkdtemp() + "/lock")
        self.t = fakes.FakeTransport(lock=self.lock)
        self.smu = Smu(self.t, GRANITE_RIDGE, self.lock)


class Driver(unittest.TestCase):
    """SysfsTransport: the bytes and their order in the files of ryzen_smu, here in a temporary folder."""

    def setUp(self):
        self.drv = tempfile.mkdtemp()
        self.t = smu.SysfsTransport(self.drv)
        self.written = []

    def files(self, **data):
        for name, value in data.items():
            with open(os.path.join(self.drv, name), "wb") as f:
                f.write(value)

    def recorded(self, answer):
        """Every write to the driver is recorded; answer(name): what the driver does then."""
        real = smu._write

        def write(path, data):
            real(path, data)
            self.written.append((os.path.basename(path), data))
            answer(os.path.basename(path))
        return mock.patch.object(smu, "_write", write)

    def test_a_command(self):
        """The arguments first, then the message, which starts it; the status is read where the message was written."""
        self.files(smu_args=bytes(24), mp1_smu_cmd=bytes(4))

        def answer(name):
            if name == "mp1_smu_cmd":
                self.files(mp1_smu_cmd=struct.pack("<I", 0xFC), smu_args=struct.pack("<6I", 1, 2, 3, 4, 5, 0xFFFFFFFE))
        with self.recorded(answer):
            self.assertEqual(self.t.command("mp1_smu_cmd", 0x35, -1), (0xFC, (1, 2, 3, 4, 5, 0xFFFFFFFE)))
        self.assertEqual(self.written, [("smu_args", b"\xff" * 4 + bytes(20)), ("mp1_smu_cmd", b"\x35\0\0\0")])

    def test_a_register(self):
        self.files(smn=bytes(4))
        with self.recorded(lambda name: self.files(smn=struct.pack("<I", 0x12345678))):
            self.assertEqual(self.t.smn_read(0x03B10570), 0x12345678)
        self.assertEqual(self.written, [("smn", b"\x70\x05\xb1\x03")])

    def test_what_the_driver_says_of_itself(self):
        self.files(codename=b"23\n", drv_version=b"0.1.7\n", version=b"SMU v98.84.0\n", pm_table=b"\1" * 100000,
                   pm_table_version=struct.pack("<I", 0x620105))
        self.assertTrue(self.t.present())
        self.assertEqual((self.t.codename(), self.t.version(), self.t.firmware()), (23, "0.1.7", "98.84.0"))
        self.assertEqual((len(self.t.pm_table()), self.t.pm_table_version()), (1 << 16, 0x620105))
        self.files(pm_table_version=b"0x620205\n")                    # another version of the driver writes it as text
        self.assertEqual(self.t.pm_table_version(), 0x620205)
        self.files(codename=b"?\n", pm_table_version=b"unknown\n")
        for read in (self.t.codename, self.t.pm_table_version):
            with self.assertRaisesRegex(smu.SmuError, "unreadable"):
                read()
        self.assertFalse(smu.SysfsTransport(self.drv + "/none").present())


class CoGetSet(SmuTest):
    def test_set_and_read_back(self):
        self.smu.co_set(4, -25)
        self.assertEqual(self.smu.co_get(4), -25)
        self.assertEqual(self.t.calls[:3], [("rsmu_cmd", 0xD5, 4 << 20),            # the value before the write
                                            ("mp1_smu_cmd", 0x35, (4 << 20) | 0xFFE7),
                                            ("rsmu_cmd", 0xD5, 4 << 20)])
        self.assertEqual(self.t.unlocked_calls, 0)

    def test_range(self):
        for v in (smu.CO_MAX + 1, -51, 50):
            with self.assertRaises(ValueError):
                self.smu.co_set(0, v)
        self.assertEqual(self.t.calls, [])

    def test_positive_values(self):
        """A positive margin goes to the SMU as it is (the low 16 bits), a negative one as two's complement; both read
        back the same way. Up to CO_MAX (+10): only a core unstable at stock gets one."""
        for v in (1, 2, smu.CO_MAX):
            self.t.calls = []
            self.smu.co_set(4, v)
            writes = [c for c in self.t.calls if c[0] == "mp1_smu_cmd"]     # the old value is read first (retries)
            self.assertEqual(writes[0], ("mp1_smu_cmd", 0x35, (4 << 20) | v))
            self.assertEqual(self.smu.co_get(4), v)
        self.smu.apply_values([0, 1, 4], [-50, 0, smu.CO_MAX])
        self.assertEqual(self.smu.co_get_all([0, 1, 4]), [-50, 0, smu.CO_MAX])
        self.assertEqual(smu.CO_MAX, 10)

    def test_read_back_mismatch(self):
        class Stuck(fakes.FakeTransport):
            def command(self, mailbox, msg, arg0):
                if mailbox == "mp1_smu_cmd":
                    return 1, (0,) * 6                           # accepted, but nothing changes
                return super().command(mailbox, msg, arg0)
        s = Smu(Stuck(), GRANITE_RIDGE, self.lock)
        with self.assertRaises(smu.SmuError):
            s.co_set(0, -10)

    def test_smu_status_names(self):
        self.t.statuses["rsmu_cmd"] = [0xFD]
        with self.assertRaisesRegex(smu.SmuError, r"GetDldoPsmMargin slot 0: SMU status 0xfd \(rejected"):
            self.smu.co_get(0)

    def test_apply_values(self):
        self.smu.apply_values(fakes.SLOTS_9600X, [-1, -2, -3, -4, -5, -6], quiet=True)
        self.assertEqual(self.smu.co_get_all(fakes.SLOTS_9600X), [-1, -2, -3, -4, -5, -6])

    def test_a_write_that_reaches_another_core_too(self):
        """Every write read back right; only the look at all cores together finds that core 6's write changed core 5."""
        self.t.crosstalk = (6, 5)
        with self.assertRaisesRegex(smu.SmuError, r"read back \[-3 -7\]|read back \[-7, -7\]"):
            self.smu.apply_values([5, 6], [-3, -7])

    def test_read_only_machine(self):
        """A notebook: no CO write reaches the SMU, whatever calls it; reading still works."""
        self.smu.read_only = "a notebook"
        with self.assertRaisesRegex(smu.SmuError, "no CO write on this machine: a notebook"):
            self.smu.co_set(0, 0)
        with self.assertRaises(smu.SmuError):
            self.smu.apply_values(fakes.SLOTS_9600X, [0] * 6)
        self.assertEqual(self.t.calls, [])
        self.assertEqual(self.smu.co_get(0), 0)


class DriverStatus(SmuTest):
    """ryzen_smu 0.1.7 reports a command that the SMU rejected as OK; the SMU's response register has the truth. A driver
    without that bug reports the same as the register."""

    def setUp(self):
        super().setUp()
        self.smu.sleep = lambda s: None
        self.t.values = {4: -5}

    def test_the_registers_are_the_ones_the_driver_polls(self):
        self.assertEqual(smu.SMU_RESPONSE, {"rsmu_cmd": 0x03B10570, "mp1_smu_cmd": 0x03B1057C})

    def test_a_rejected_read_is_no_zero(self):
        for hides in (True, False):
            self.t.hides_status = hides
            self.t.statuses["rsmu_cmd"] = [0xFD]
            with self.subTest(hides=hides), self.assertRaisesRegex(smu.SmuError, "0xfd .rejected"):
                self.smu.co_get(4)

    def test_a_rejected_write_of_0_is_seen(self):
        for hides in (True, False):
            self.t.hides_status = hides
            self.t.statuses["mp1_smu_cmd"] = [0xFD]
            with self.subTest(hides=hides), self.assertRaisesRegex(smu.SmuError, "slot 4 = 0: SMU status 0xfd"):
                self.smu.co_set(4, 0)

    def test_busy_behind_an_ok_is_tried_again(self):
        self.t.statuses["rsmu_cmd"] = [0xFC, 0xFC]
        self.assertEqual(self.smu.co_get(4), -5)

    def test_a_register_without_a_status(self):
        """0 while another program's command runs, or what a failed read repeats: read again, then the command is."""
        real, seen = self.t.smn_read, [0, 0, 0x0257BF3A]

        def smn_read(addr):
            return seen.pop(0) if seen and addr in smu.SMU_RESPONSE.values() else real(addr)
        self.t.smn_read = smn_read
        self.assertEqual(self.smu.co_get(4), -5)
        self.assertEqual(len(self.t.calls), 2)              # 0, 0: again; then the stray value, and the status
        self.t.smn_read = lambda addr: 0
        with self.assertRaisesRegex(smu.SmuError, "no answer.*after 5 retries"):
            self.smu.co_get(4)

    def test_every_read_of_the_register_holds_the_lock(self):
        self.smu.co_set(4, -9)
        self.assertEqual(self.t.unlocked_calls, 0)


class ChangedSlots(SmuTest):
    """changed_slots(): the core fuses against the map a series started with."""

    def setUp(self):
        super().setUp()
        self.slept = []
        self.smu.sleep = self.slept.append
        self.groups = [[list(c) for c in fakes.CORES_9600X]]

    def why(self):
        return smu.changed_slots(self.smu, self.groups, fakes.SLOTS_9600X)

    def test_the_same_and_another_cpu(self):
        self.assertIsNone(self.why())
        self.t.smn[fakes.CORE_FUSE[23]] = 0b00110000
        self.assertIn("[0, 1, 2, 3, 6, 7]", self.why())
        self.assertEqual((self.slept, self.t.calls), ([], []))

    def test_a_disturbed_read_is_tried_again(self):
        self.t.smn_fail = {fakes.CORE_FUSE[23]: {2}}
        self.assertIsNone(self.why())
        self.assertEqual(len(self.slept), 1)

    def test_unreadable_fuses_are_no_match(self):
        self.t.smn_fail = {fakes.CORE_FUSE[23]: {2, 4, 6}}
        with self.assertRaisesRegex(smu.SmuError, "cannot be read"):
            self.why()
        self.assertEqual(len(self.slept), 2)


class CurveShaper(SmuTest):
    def test_the_argument(self):
        self.assertEqual(smu.shaper_arg(0, [0, 0, 0]), 0x80)
        self.assertEqual(smu.shaper_arg(3, [-1, -2, 3]), 0x03FEFF83)      # high, med, low, then the tier with bit 7
        for tier, values in ((5, [0] * 3), (-1, [0] * 3), (0, [0, 0]), (0, [0, 0, 31]), (0, [-51, 0, 0])):
            with self.subTest(tier=tier, values=values), self.assertRaises(ValueError):
                smu.shaper_arg(tier, values)

    def test_write_and_read(self):
        wrote = []
        self.smu.wrote = lambda: wrote.append(1)
        self.assertEqual(self.smu.shaper_set(1, [-1, -2, 3]), smu.SMU_OK)
        self.assertEqual(wrote, [1])                                      # `curve verify` must not run in this boot
        status, words = self.smu.shaper_get()
        self.assertEqual((status, smu.shaper_table(words)[1]), (smu.SMU_OK, [-1, -2, 3]))

    def test_an_answer_of_zeros_is_no_table(self):
        """A table of zeros has the numbers of its tiers; one firmware answers with zeros only."""
        self.assertEqual(self.smu.shaper_read(), [[0, 0, 0]] * 5)
        self.assertEqual(self.smu.shaper_get()[1], (0, 1, 2, 3, 4, 0))
        self.t._run = lambda *a: (1, (0,) * 6)
        with self.assertRaisesRegex(smu.SmuError, "no Curve Shaper table: 00000000 00000000"):
            self.smu.shaper_read()

    def test_apply_writes_what_differs_and_reads_back(self):
        table = smu.shaper_rows([0, -5, 0, 3, 0])
        self.smu.shaper_apply(table)
        self.assertEqual(self.t.shaper, table)
        self.assertEqual([c[2] & 0x7F for c in self.t.calls if c[1] == 0xA6], [1, 3])
        self.t.calls.clear()
        self.smu.shaper_apply(table)
        self.assertEqual([c for c in self.t.calls if c[1] == 0xA6], [])
        self.assertEqual(smu.shaper_text([[0] * 3, [-5] * 3, [0] * 3, [3] * 3, [-1, -2, 3]]),
                         "Min 0, Low -5, Med 0, High +3, Max [-1 -2 +3]")

    def test_a_write_that_changes_nothing_or_something_else_stops(self):
        real = self.t._run

        def other(box, msg, arg, slot):
            return real(box, msg, arg ^ (0xFF << 8) if msg == 0xA6 else arg, slot)       # another low column
        for run in (lambda box, msg, arg, slot: (1, (0,) * 6) if msg == 0xA6 else real(box, msg, arg, slot), other):
            self.t._run = run
            with self.assertRaisesRegex(smu.SmuError, "Low = .-5 -5 -5.: read back .*wanted"):
                self.smu.shaper_apply(smu.shaper_rows([0, -5, 0, 0, 0]))
            self.assertEqual(sum(c[1] == 0xA6 for c in self.t.calls), 1)                 # not sent again
            self.t.calls.clear()

    def test_a_busy_write_is_sent_again_a_rejected_one_is_not(self):
        self.smu.sleep = lambda s: None
        table = smu.shaper_rows([0, -5, 0, 0, 0])
        for hides in (True, False):
            for ran in (False, True):                                      # the SMU took it, or not
                self.t.shaper, self.t.hides_status = [[0] * 3 for _ in range(5)], hides
                self.t.calls.clear()
                self.t.statuses["rsmu_cmd"] = [(1, True), (0xFC, True) if ran else 0xFC]           # the read, then the write
                self.smu.shaper_apply(table)
                self.assertEqual((self.t.shaper, sum(c[1] == 0xA6 for c in self.t.calls)), (table, 1 if ran else 2))
        self.t.shaper, self.t.shaper_writes = [[0] * 3 for _ in range(5)], False
        with self.assertRaisesRegex(smu.SmuError, "Low = .*unknown command"):
            self.smu.shaper_apply(table)

    def test_no_step_on_the_way_is_lower_than_both_ends(self):
        """CO and table together, up, down and mixed: at every write each core has at each point at least the lower one of the
        sums before and after."""
        rng, slots = random.Random(1), fakes.SLOTS_9600X
        co, table = [0] * 6, [0] * 5
        for n in range(200):
            new_co = [0] * 6 if n % 5 == 4 else [rng.randint(-40, 0) for _ in slots]
            new = [0] * 5 if n % 5 == 4 else [rng.randint(-10, 5) for _ in range(5)]
            self.t.history.clear()
            if n % 5 == 4:
                self.smu.reset_with_shaper(slots)
            else:
                self.smu.apply_with_shaper(slots, new_co, smu.shaper_rows(new))
            self.assertEqual(([self.t.values[s] for s in slots], self.t.shaper), (new_co, smu.shaper_rows(new)))
            for values, tiers in self.t.history:
                for k, s in enumerate(slots):
                    for b in range(5):
                        self.assertGreaterEqual(values.get(s, 0) + tiers[b], min(co[k] + table[b], new_co[k] + new[b]))
            co, table = new_co, new

    def test_the_co_goes_back_also_when_the_table_does_not(self):
        slots = fakes.SLOTS_9600X
        self.smu.apply_with_shaper(slots, [-20] * 6, smu.shaper_rows([0, -5, 0, 0, 0]))
        self.t.shaper_writes = False
        with self.assertRaises(smu.SmuError):
            self.smu.reset_with_shaper(slots)
        self.assertEqual([self.t.values[s] for s in slots], [0] * 6)

    def test_refused(self):
        self.smu.read_only = "a notebook"
        with self.assertRaises(smu.SmuError):
            self.smu.shaper_set(1, [1, 1, 1])
        with self.assertRaisesRegex(smu.SmuError, "Ryzen 9000 only"):
            Smu(self.t, RAPHAEL, self.lock).shaper_set(1, [1, 1, 1])
        self.assertEqual(self.t.calls, [])


class Retries(SmuTest):
    """A busy or timed-out SMU command is tried again; a write only while the slot still shows the old value."""

    def setUp(self):
        self.lock = Lock(tempfile.mkdtemp() + "/lock")
        self.t = fakes.FakeTransport(lock=self.lock)
        self.lines, self.slept = [], []
        self.smu = Smu(self.t, GRANITE_RIDGE, self.lock, log=self.lines.append)
        self.smu.sleep = self.slept.append
        self.t.values = {4: -5}

    def writes(self):
        return [c for c in self.t.calls if c[0] == "mp1_smu_cmd"]

    def test_a_busy_read_is_read_again(self):
        self.t.statuses["rsmu_cmd"] = [0xFC, 0xFB]
        self.assertEqual(self.smu.co_get(4), -5)
        self.assertEqual(len(self.t.calls), 3)
        self.assertEqual(self.slept, [smu.SMU_RETRY_GAP_S] * 2)
        self.assertEqual(len(self.lines), 2)                    # one line per retry
        self.assertIn("SMU status 0xfc (busy); reading again in 0.5 s (retry 1 of 5)", self.lines[0])
        self.assertIn("0xfb (timed out)", self.lines[1])

    def test_a_read_gives_up_after_the_retries(self):
        self.t.statuses["rsmu_cmd"] = [0xFC] * (smu.SMU_RETRIES + 1)
        with self.assertRaisesRegex(smu.SmuError, "busy.*after 5 retries"):
            self.smu.co_get(4)
        self.assertEqual(len(self.t.calls), smu.SMU_RETRIES + 1)
        self.assertEqual(len(self.lines), smu.SMU_RETRIES)

    def test_other_statuses_are_not_retried(self):
        for status in (0xFF, 0xFE, 0xFD, 0xFA, 0xF9, 0xF6, 0x00):
            self.t.calls.clear()
            self.t.statuses["rsmu_cmd"] = [status]
            with self.assertRaises(smu.SmuError):
                self.smu.co_get(4)
            self.assertEqual(len(self.t.calls), 1, hex(status))
            self.t.statuses["rsmu_cmd"] = []
            self.t.statuses["mp1_smu_cmd"] = [status]
            with self.assertRaises(smu.SmuError):
                self.smu.co_set(4, -10)
            self.assertEqual(len(self.writes()), 1, hex(status))
            self.assertEqual(self.t.values[4], -5)
        self.assertEqual((self.lines, self.slept), ([], []))

    def test_a_busy_write_is_sent_again_while_the_old_value_holds(self):
        self.t.statuses["mp1_smu_cmd"] = [0xFC, 0xFB]          # not run, twice
        self.smu.co_set(4, -10)
        self.assertEqual(self.t.values[4], -10)
        self.assertEqual(len(self.writes()), 3)
        self.assertEqual(len(self.lines), 2)
        self.assertIn("SetDldoPsmMargin slot 4 = -10: SMU status 0xfc (busy); the slot still reads -5, sending "
                      "again in 0.5 s (retry 1 of 5)", self.lines[0])
        # each re-send follows a read that showed the old value
        kinds = [c[0] for c in self.t.calls]
        self.assertEqual(kinds, ["rsmu_cmd", "mp1_smu_cmd", "rsmu_cmd", "mp1_smu_cmd", "rsmu_cmd", "mp1_smu_cmd",
                                 "rsmu_cmd"])

    def test_a_timed_out_write_that_took_effect_is_not_sent_again(self):
        self.t.statuses["mp1_smu_cmd"] = [(0xFB, True)]
        self.smu.co_set(4, -10)
        self.assertEqual((self.t.values[4], len(self.writes()), self.slept), (-10, 1, []))
        self.assertIn("but the slot reads the new value", self.lines[0])

    def test_a_write_that_left_another_value_stops(self):
        t = self.t
        real = t.command

        def command(mailbox, msg, arg0):
            if mailbox == "mp1_smu_cmd":
                t.calls.append((mailbox, msg, arg0))
                t.values[4] = -3                                # neither -5 nor -10
                return 0xFB, (0,) * 6
            return real(mailbox, msg, arg0)
        t.command = command
        with self.assertRaisesRegex(smu.SmuError, r"the slot reads -3, neither the value before \(-5\) nor the new"):
            self.smu.co_set(4, -10)
        self.assertEqual((len(self.writes()), self.slept), (1, []))

    def test_a_write_gives_up_after_the_retries(self):
        self.t.statuses["mp1_smu_cmd"] = [0xFC] * (smu.SMU_RETRIES + 1)
        with self.assertRaisesRegex(smu.SmuError, "busy.*after 5 retries; the slot still reads -5"):
            self.smu.co_set(4, -10)
        self.assertEqual((len(self.writes()), self.t.values[4]), (smu.SMU_RETRIES + 1, -5))
        self.assertEqual(len(self.lines), smu.SMU_RETRIES)

    def test_the_read_back_of_a_busy_write_is_retried_too(self):
        self.t.statuses["mp1_smu_cmd"] = [0xFC]
        calls = []
        real = self.t.command

        def command(mailbox, msg, arg0):
            calls.append(mailbox)
            if calls == ["rsmu_cmd", "mp1_smu_cmd"]:            # the write came back busy: its read is busy too
                self.t.statuses["rsmu_cmd"] = [0xFC]
            return real(mailbox, msg, arg0)
        self.t.command = command
        self.smu.co_set(4, -20)
        self.assertEqual(self.t.values[4], -20)
        self.assertEqual(calls, ["rsmu_cmd", "mp1_smu_cmd", "rsmu_cmd", "rsmu_cmd", "mp1_smu_cmd", "rsmu_cmd"])


class Topology(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.sysfs = fakes.fake_sysfs_cpus(self.root)
        self.lock = Lock(self.root + "/lock")
        self.t = fakes.FakeTransport(lock=self.lock)
        self.smu = Smu(self.t, GRANITE_RIDGE, self.lock, cpu=CpuId("AuthenticAMD", 26, 68, "9600X"))
        self.engine = fakes.FakeEngine(self.t, [0] * 6)
        self.lines = []

    def log(self, msg):
        self.lines.append(msg)

    def test_linux_cores(self):
        self.assertEqual(smu.linux_cores(self.sysfs), fakes.CORES_9600X)
        self.assertEqual(smu.ccd_groups(self.sysfs), [fakes.CORES_9600X])

    def test_fuse_map(self):
        slots, disabled = smu.fuse_slots(self.smu, [fakes.CORES_9600X], self.log)
        self.assertEqual((slots, disabled), (fakes.SLOTS_9600X, [[2, 3]]))

    def test_fuse_map_mismatch(self):
        self.t.smn[GRANITE_RIDGE.core_fuse] = 0b1                 # 7 enabled cores, Linux sees 6
        with self.assertRaises(smu.ProbeError):
            smu.probe(self.smu, self.log, self.engine.load_cpu, sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(self.t.values, {})

    def test_probe_with_calibration_and_write_test(self):
        cores, slots = smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), write_test=True,
                                 sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual((cores, slots), (fakes.CORES_9600X, fakes.SLOTS_9600X))
        text = "\n".join(self.lines)
        self.assertIn("PM-table calibration agrees with the fuses", text)
        self.assertIn("write test passed", text)
        self.assertEqual(self.smu.co_get_all(slots), [0] * 6)
        self.assertEqual(self.t.unlocked_calls, 0)

    def test_calibration_disagrees(self):
        self.t.pm_map = {0: 1, 1: 0, 4: 4, 5: 5, 6: 6, 7: 7}       # the PM table says cores 0 and 1 are swapped
        with self.assertRaisesRegex(smu.ProbeError, "disagree"):
            smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), write_test=True,
                      sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(self.t.values, {})                       # nothing was written

    def test_calibration_inconclusive(self):
        """Read-only (co probe): it says so. A caller that writes stops: the fuse map never stands alone."""
        self.t.pm_blocks = ()
        _, slots = smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), sysfs=self.sysfs,
                             sleep=lambda s: None)
        self.assertEqual(slots, fakes.SLOTS_9600X)
        self.assertIn("inconclusive on this CPU (no block of 8 values", "\n".join(self.lines))
        self.assertIn("a search or `co set` would stop here", "\n".join(self.lines))
        for kw in ({"write_test": True}, {"writes": True}):
            with self.assertRaisesRegex(smu.ProbeError, "inconclusive.*an unchecked map is never used: nothing was written"):
                smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), sysfs=self.sysfs,
                          sleep=lambda s: None, **kw)
        self.assertEqual(self.t.values, {})

    def test_no_power_table(self):
        """ryzen_smu makes its pm_table file only for the table versions it knows. Without it the cross-check has no answer,
        said in words: no traceback, and no write."""
        def pm_table():
            raise FileNotFoundError(2, "No such file or directory", "/sys/kernel/ryzen_smu_drv/pm_table")
        self.t.pm_table = pm_table
        with self.assertRaisesRegex(smu.ProbeError, "inconclusive on this CPU \\(the ryzen_smu driver gives no power table"):
            smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), write_test=True, sysfs=self.sysfs,
                      sleep=lambda s: None)
        self.assertEqual(self.t.values, {})
        _, slots = smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(slots, fakes.SLOTS_9600X)                 # `co probe` says so and goes on, read-only

    def test_write_test_finds_crosstalk(self):
        self.t.crosstalk = (5, 6)
        with self.assertRaisesRegex(smu.ProbeError, "write test"):
            smu.probe(self.smu, self.log, None, write_test=True, calibrate=False, sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(self.smu.co_get_all(fakes.SLOTS_9600X), [0] * 6)   # everything back to 0

    def test_an_interrupt_in_the_write_test_sets_the_core_back_to_0(self):
        real, calls = self.smu.co_get_all, []

        def co_get_all(slots):
            calls.append(1)
            if len(calls) == 2:                 # the first is the check that every core is at 0
                raise KeyboardInterrupt
            return real(slots)
        self.smu.co_get_all = co_get_all
        with self.assertRaises(KeyboardInterrupt):
            smu.probe(self.smu, self.log, None, write_test=True, calibrate=False, sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(real(fakes.SLOTS_9600X), [0] * 6)

    def test_a_failed_fuse_read_is_caught(self):
        """The driver returns the previous value when a read fails: each fuse is read twice around another read."""
        for addr in (GRANITE_RIDGE.ccd_fuse, GRANITE_RIDGE.core_fuse):
            for n in (1, 2):
                self.t.smn_fail, self.t.smn_reads = {addr: {n}}, {}
                with self.assertRaisesRegex(smu.ProbeError, "not reliable"):
                    smu.probe(self.smu, self.log, None, calibrate=False, sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(self.t.values, {})

    def test_calibration_that_hangs_is_inconclusive(self):
        self.engine.calibration_hangs = True
        _, slots = smu.probe(self.smu, self.log, lambda cpu: self.engine.load_cpu(cpu, 7), sysfs=self.sysfs,
                             sleep=lambda s: None)
        self.assertEqual(slots, fakes.SLOTS_9600X)
        self.assertIn("did not end within 30 s", "\n".join(self.lines))

    def test_other_users_of_the_driver(self):
        proc = os.path.join(self.root, "proc")
        drv = "/sys/kernel/ryzen_smu_drv"
        for pid, name, target in ((123, "zenmonitor", drv + "/pm_table"), (456, "bash", "/dev/null"),
                                  (999, "gratwanderung-t", drv + "/smu_args")):
            os.makedirs(os.path.join(proc, str(pid), "fd"))
            os.symlink(target, os.path.join(proc, str(pid), "fd", "3"))
            with open(os.path.join(proc, str(pid), "comm"), "w") as f:
                f.write(name + "\n")
        self.assertEqual(smu.other_users(drv, proc, own=999), [(123, "zenmonitor")])
        self.assertEqual(smu.users_text([(123, "zenmonitor")]), "zenmonitor (pid 123)")

    def test_write_test_needs_co_zero(self):
        self.t.values[0] = -5
        with self.assertRaisesRegex(smu.ProbeError, "not all 0"):
            smu.probe(self.smu, self.log, None, write_test=True, calibrate=False, sysfs=self.sysfs, sleep=lambda s: None)
        self.assertEqual(self.t.values, {0: -5})


def pm_samples(size, cells, cores):
    """[idle, core 0 loaded, core 1 loaded, ...], each a power table of `size` values that are 0 where `cells` says nothing.
    cells: {position: (the value at idle, {core: the value while that core is loaded})}."""
    raw = [[0.0] * size for _ in range(cores + 1)]
    for pos, (idle, loaded) in cells.items():
        for sample in raw:
            sample[pos] = idle
        for k, v in loaded.items():
            raw[k + 1][pos] = v
    return raw


def pm_deltas(raw):
    return [[a - b for a, b in zip(s, raw[0], strict=True)] for s in raw[1:]]


def pm_block(at, positions, idle=1.0, loaded=6.0):
    """The cells of one block that begins at `at`: core k moves the value at positions[k]."""
    return {at + pos: (idle, {k: loaded}) for k, pos in enumerate(positions)}


class BlockMap(unittest.TestCase):
    """The rules that read one window of the power table (_block_map), on tables written by hand: the fake machine's table is
    too regular to reach them. Three cores in a window of 4 values at 4, in the positions 2, 0, 1; position 3 is unused."""
    MAP = [2, 0, 1]

    def window(self, more=None, cores=3, others=()):
        cells = pm_block(4, self.MAP)
        cells.update(more or {})
        raw = pm_samples(12, cells, cores)
        return smu._block_map(pm_deltas(raw), raw, [0, 1, 2], list(others), 4, 4)

    def test_a_clean_block(self):
        self.assertEqual(self.window(), self.MAP)
        raw = pm_samples(12, pm_block(4, self.MAP), 3)
        for i, want in ((1, None), (5, None),               # a window that begins elsewhere misses a core,
                        (3, [3, 1, 2])):                    # or shows each one position later: _agreed_map tells them apart
            self.assertEqual(smu._block_map(pm_deltas(raw), raw, [0, 1, 2], [], i, 4), want, i)

    def test_a_core_must_move_one_value_by_more_than_3_times_any_other(self):
        """Core 0 moves its own value by 5 and core 1's too: by a third of that it is no block, by a quarter it is one."""
        for second, want in ((1.0 + 5.0 / 3 + 0.01, None), (1.0 + 5.0 / 3 - 0.01, self.MAP), (2.25, self.MAP)):
            self.assertEqual(self.window({4: (1.0, {1: 6.0, 0: second})}), want, second)

    def test_a_value_that_falls_under_load(self):
        """The reaction of a core is the value that rises most. One that falls counts like any other second reaction."""
        for second, want in ((0.0, self.MAP), (-1.0, None), (-9.0, None)):
            self.assertEqual(self.window({4: (1.0, {1: 6.0, 0: second})}), want, second)

    def test_a_reaction_that_is_too_small(self):
        self.assertIsNone(self.window({6: (1.0, {0: 1.0005})}))
        self.assertEqual(self.window({6: (1.0, {0: 1.01})}), self.MAP)

    def test_a_value_that_is_no_number(self):
        """In the value of another core, where no other rule sees it: a comparison with "not a number" is false, so the
        search for the largest second reaction passes over it."""
        for bad in (float("nan"), float("inf")):
            self.assertIsNone(self.window({5: (1.0, {2: 6.0, 0: bad})}), bad)                       # core 0 moves core 2's
            self.assertIsNone(self.window({5: (1.0, {2: 6.0, 3: bad})}, cores=4, others=[3]), bad)  # a core of another CCD
        self.assertIsNone(self.window({5: (1.0, {2: float("inf")})}))                               # the reaction itself

    def test_two_cores_on_one_value(self):
        """Cores 0 and 1 both move the value at position 2, and nothing is at position 0."""
        self.assertIsNone(self.window({6: (1.0, {0: 6.0, 1: 6.0}), 4: (0.0, {})}))

    def test_an_unused_position_must_read_0_in_every_sample(self):
        """Position 3 belongs to no core: a fused slot reads exactly 0, whatever is loaded. Any other value there, and the
        window is not a block of per-core values."""
        self.assertIsNone(self.window({7: (0.5, {})}))                  # the same in every sample: no core moves it
        self.assertIsNone(self.window({7: (0.0, {1: 0.25})}))           # in one sample only
        self.assertEqual(self.window({8: (0.5, {})}), self.MAP)         # outside the window: nothing to it

    def test_the_cores_of_another_ccd_must_leave_the_block_alone(self):
        """Core 3 is of another CCD. A value in the window that it moves by a third of the weakest reaction, and it is not
        the block of this CCD alone."""
        for moved, want in ((1.0 + 5.0 / 3 + 0.01, None), (1.0 + 5.0 / 3 - 0.01, self.MAP), (1.0, self.MAP)):
            self.assertEqual(self.window({5: (1.0, {2: 6.0, 3: moved})}, cores=4, others=[3]), want, moved)
        # the weakest reaction sets the limit, not the strongest
        cells = {4: (1.0, {1: 6.0}), 5: (1.0, {2: 2.0, 3: 1.5})}
        self.assertIsNone(self.window(cells, cores=4, others=[3]))


class AgreedMap(unittest.TestCase):
    """Which map the windows of a whole table agree on (_agreed_map), on tables written by hand."""
    SLOTS_9600X = [0, 1, 4, 5, 6, 7]

    def agreed(self, cells, cores, width=8, zeros=(), size=64):
        raw = pm_samples(size, cells, cores)
        self.lines = []
        return smu._agreed_map(pm_deltas(raw), raw, list(range(cores)), [], width, list(zeros), self.lines.append)

    def blocks(self, positions, *at):
        return {pos: cell for a in at for pos, cell in pm_block(a, positions).items()}

    def test_one_block_is_not_enough(self):
        with self.assertRaisesRegex(smu.CalibrationError, "only one PM-table block supports the slot map"):
            self.agreed(self.blocks(self.SLOTS_9600X, 16), 6, zeros=[2, 3])
        self.assertEqual(self.agreed(self.blocks(self.SLOTS_9600X, 16, 40), 6, zeros=[2, 3]), (self.SLOTS_9600X, [16, 40]))

    def test_no_block(self):
        with self.assertRaisesRegex(smu.CalibrationError, "no block of 8 values in the PM table reacted cleanly"):
            self.agreed({20: (1.0, {0: 6.0})}, 6, zeros=[2, 3])

    def test_blocks_that_the_fuses_do_not_know(self):
        """Two clean blocks whose unused positions are not the disabled slots of the fuses."""
        with self.assertRaisesRegex(smu.CalibrationError, r"no PM-table block matches the fuse registers \(disabled \[2, 3\]\)"):
            self.agreed(self.blocks([0, 1, 2, 3, 6, 7], 16, 40), 6, zeros=[2, 3])

    def test_two_blocks_in_a_row_on_the_9600x(self):
        """As in the real table (301 and 309): each of the 7 windows across the two blocks shows every core once, some
        positions earlier. Their unused positions are not where the fuses have the disabled slots, so they do not count."""
        got = self.agreed(self.blocks(self.SLOTS_9600X, 16, 24), 6, zeros=[2, 3])
        self.assertEqual(got, (self.SLOTS_9600X, [16, 24]))
        self.assertIn("ignoring 7 shifted PM-table window(s) whose zero slots do not match the fuse registers", self.lines[0])

    def test_blocks_in_a_row_without_a_disabled_slot(self):
        """8 cores: the fuses rule out no window. Two blocks in a row give 7 other maps with one window each; three give them
        two windows each, one less than the blocks, each right after a block of the real map."""
        real = list(range(8))
        self.assertEqual(self.agreed(self.blocks(real, 16, 24), 8), (real, [16, 24]))
        self.assertIn("7 map(s) backed by one block only ignored", "\n".join(self.lines))
        self.assertEqual(self.agreed(self.blocks(real, 16, 24, 32), 8), (real, [16, 24, 32]))
        self.assertIn("7 map(s) ignored that are the map below seen through windows across neighbouring blocks",
                      "\n".join(self.lines))

    def test_two_maps_that_are_not_one_seen_later(self):
        """Two pairs of blocks with two orders of the cores: no window across neighbours explains that."""
        cells = self.blocks(list(range(8)), 8, 24)
        cells.update(self.blocks([1, 0, 2, 3, 4, 5, 6, 7], 40, 56))
        with self.assertRaisesRegex(smu.CalibrationError, "PM-table blocks disagree on the slot map"):
            self.agreed(cells, 8, size=72)

    def test_a_second_map_with_fewer_blocks_that_is_no_window_across(self):
        """Three blocks show one order and two blocks another, far from them. Fewer blocks alone are no reason to ignore a map:
        only its place right after a block of the other one is."""
        cells = self.blocks(list(range(8)), 8, 24, 40)
        cells.update(self.blocks([1, 0, 2, 3, 4, 5, 6, 7], 56, 72))
        with self.assertRaisesRegex(smu.CalibrationError, "PM-table blocks disagree on the slot map"):
            self.agreed(cells, 8, size=88)

    def test_seen_later(self):
        real = tuple(range(8))
        three_earlier = tuple((r - 3) % 8 for r in real)
        self.assertTrue(smu._seen_later(real, 16, three_earlier, 19, 8))
        self.assertTrue(smu._seen_later(real, 16, three_earlier, 27, 8))        # also after the next block of the row
        self.assertFalse(smu._seen_later(real, 16, three_earlier, 20, 8))       # this window would show them 4 earlier
        self.assertFalse(smu._seen_later(real, 16, real, 24, 8))                # the next block is no window across two
        self.assertFalse(smu._seen_later(real, 16, (1, 0, 2, 3, 4, 5, 6, 7), 19, 8))


class EightCores(unittest.TestCase):
    """One CCD with all 8 cores (a 9700X, a 9800X3D): no slot is disabled, so the fuses rule out no window across two blocks."""

    def setUp(self):
        root = tempfile.mkdtemp()
        self.cores = fakes.smt_cores(8)
        self.sysfs = fakes.fake_sysfs_cpus(root, self.cores)
        self.lock = Lock(root + "/lock")
        self.t = fakes.FakeTransport(lock=self.lock, slots=list(range(8)))
        self.smu = Smu(self.t, GRANITE_RIDGE, self.lock, cpu=CpuId("AuthenticAMD", 26, 68, "9700X"))
        self.engine = fakes.FakeEngine(self.t, [0] * 8, cpus=self.cores, slots=list(range(8)))
        self.lines = []

    def probe(self):
        return smu.probe(self.smu, self.lines.append, lambda cpu: self.engine.load_cpu(cpu, 7), write_test=True,
                         sysfs=self.sysfs, sleep=lambda s: None)

    def test_blocks_in_a_row_as_in_a_real_table(self):
        """The blocks of a 9600X's table: three in a row, two in a row, and two alone. Every window across two neighbours shows
        all 8 cores, each some positions earlier, and the rows back each such map once or twice."""
        for blocks in ((301, 333), (301, 309), (301, 309, 317), (301, 309, 325, 333, 341, 397, 413)):
            self.t.pm_blocks = blocks
            self.lines.clear()
            cores, slots = self.probe()
            self.assertEqual((cores, slots), (self.cores, list(range(8))), blocks)
            text = "\n".join(self.lines)
            self.assertIn(f"slot map {list(range(8))} (agreed by {len(blocks)} PM-table blocks", text)
            self.assertIn("PM-table calibration agrees with the fuses", text)
            self.assertIn("write test passed", text)

    def test_cores_in_another_order_than_the_fuses_say(self):
        """The table has every core one slot later than the fuses: with blocks in a row a window across two of them shows the
        map of the fuses, but fewer blocks back it. Nothing is written."""
        self.t.pm_blocks = (301, 309, 317)
        self.t.pm_map = {s: (s + 1) % 8 for s in range(8)}
        with self.assertRaisesRegex(smu.ProbeError, "disagree: stopping, nothing was written"):
            self.probe()
        self.assertEqual(self.t.values, {})
        self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in self.t.calls))


SIX_A, SIX_B = [0, 1, 4, 5, 6, 7], [9, 10, 11, 12, 13, 14]          # 6 of 8 slots: CCD 0, CCD 1
EIGHT_A, EIGHT_B = list(range(8)), list(range(8, 16))
SIX_B6, SIX_B6_1 = [0, 1, 4, 5, 6, 7], [8, 9, 12, 13, 14, 15]   # the same gaps on both CCDs


class TwoCcds(unittest.TestCase):
    """The cross-check of the core map on two CCDs: one block of 16 values (8 per CCD), else one block of 8 per CCD;
    without an answer a caller that writes stops."""

    def machine(self, *ccds, platform=GRANITE_RIDGE):
        root = tempfile.mkdtemp()
        self.slots = [s for c in ccds for s in c]
        self.cores = fakes.smt_cores(len(self.slots))
        ccd_of = [g for g, c in enumerate(ccds) for _ in c]
        self.sysfs = fakes.fake_sysfs_cpus(root, self.cores, l3=lambda k: ccd_of[k])
        self.lock = Lock(root + "/lock")
        self.t = fakes.FakeTransport(lock=self.lock, slots=self.slots, codename=platform.codename)
        self.smu = Smu(self.t, platform, self.lock, cpu=CpuId("AuthenticAMD", platform.family, platform.model, "x"))
        self.engine = fakes.FakeEngine(self.t, [0] * len(self.slots), cpus=self.cores, slots=self.slots)
        self.lines = []

    def probe(self, **kw):
        return smu.probe(self.smu, self.lines.append, lambda cpu: self.engine.load_cpu(cpu, 7), sysfs=self.sysfs,
                         sleep=lambda s: None, **kw)

    def text(self):
        return "\n".join(self.lines)

    def check_agrees(self, platform=GRANITE_RIDGE):
        cores, slots = self.probe(write_test=True)
        self.assertEqual((cores, slots), (self.cores, self.slots))
        self.assertIn("PM-table calibration agrees with the fuses", self.text())
        self.assertIn("write test passed", self.text())
        self.assertEqual(self.smu.co_get_all(slots), [0] * len(slots))
        self.assertEqual(self.t.unlocked_calls, 0)
        self.assertIn(platform.core_fuse + smu.CCD_CORE_FUSE_STRIDE, self.t.smn_reads)     # CCD 1's fuse was read

    def test_two_ccds_of_8(self):
        for platform in (GRANITE_RIDGE, RAPHAEL):
            self.machine(EIGHT_A, EIGHT_B, platform=platform)
            self.check_agrees(platform)
            self.assertIn(f"slot map {list(range(16))} (agreed by 2 PM-table blocks", self.text())

    def test_two_ccds_of_6(self):
        """Each CCD's unused slots are the ones its own fuse calls disabled (2, 3 on CCD 0; 0, 7 on CCD 1)."""
        self.machine(SIX_A, SIX_B)
        self.check_agrees()
        self.assertIn("core fuse 0x324a03dc (CCD 1): disabled slots [0, 7]", self.text())

    def test_6_and_8_cores(self):
        self.machine(SIX_A, EIGHT_B)
        self.check_agrees()

    def test_one_block_of_8_per_ccd(self):
        """The CCDs' values lie apart in the table: no block of 16 reacts, one block of 8 per CCD does."""
        self.machine(SIX_A, SIX_B)
        self.t.pm_map = {s: (s if s < 8 else 12 + s) for s in self.slots}
        self.check_agrees()
        self.assertIn("trying one block of 8 per CCD", self.text())

    def test_per_core_blocks_back_to_back(self):
        """Two blocks of 16 right after each other: the window across them reads as a map with the CCDs swapped,
        backed by one block only. The map two blocks agree on wins, and it is checked against the fuses."""
        for ccds, shifted in (((EIGHT_A, EIGHT_B), True), ((SIX_B6, SIX_B6_1), True), ((SIX_A, SIX_B), False)):
            self.machine(*ccds)
            self.t.pm_blocks = (301, 317)
            self.check_agrees()
            self.assertIn("(agreed by 2 PM-table blocks at [301, 317])", self.text())
            self.assertNotIn("one block of 8 per CCD", self.text())
            # 6 + 6 with other gaps on each CCD: the fuses' zero slots already rule the shifted windows out
            self.assertEqual("backed by one block only ignored" in self.text(), shifted)

    def test_a_ccd_swap_with_blocks_back_to_back_is_refused(self):
        """The PM table has CCD 1's cores where the fuses put CCD 0's: the per-CCD pass would not see it, the wide
        pass does. Nothing is written."""
        for ccds in ((EIGHT_A, EIGHT_B), (SIX_B6, SIX_B6_1)):
            self.machine(*ccds)
            self.t.pm_blocks = (301, 317)
            self.t.pm_map = {s: (s + 8) % 16 for s in self.slots}
            with self.assertRaisesRegex(smu.ProbeError, "disagree: stopping, nothing was written"):
                self.probe(write_test=True)
            self.assertEqual(self.t.values, {})
            self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in self.t.calls))

    def test_three_blocks_in_a_row(self):
        """As in a real table (a 9600X: 301, 309 ... 341). The window across two of them is then backed twice, by both pairs:
        still fewer blocks than show the real map, and each of its windows lies right after one of those. The wide blocks
        decide, so the order of the CCDs is checked: the pass of one block per CCD could not see it."""
        for ccds in ((EIGHT_A, EIGHT_B), (SIX_B6, SIX_B6_1), (SIX_A, SIX_B)):
            self.machine(*ccds)
            self.t.pm_blocks = (301, 317, 333)
            self.check_agrees()
            self.assertIn("(agreed by 3 PM-table blocks at [301, 317, 333])", self.text())
            self.assertNotIn("one block of 8 per CCD", self.text())
        self.assertNotIn("seen through windows across neighbouring blocks", self.text())      # other gaps: ruled out by the fuses
        self.machine(EIGHT_A, EIGHT_B)
        self.t.pm_blocks = (301, 317, 333, 397)                    # and a block that stands alone
        self.check_agrees()
        self.assertIn("(agreed by 4 PM-table blocks at [301, 317, 333, 397])", self.text())
        self.assertIn("15 map(s) ignored that are the map below seen through windows across neighbouring blocks", self.text())

    def test_a_ccd_swap_with_three_blocks_in_a_row_is_refused(self):
        """The same table with CCD 1's cores where the fuses put CCD 0's. The map of the three blocks is the swapped one, and
        the two windows across them, which show the map of the fuses, do not outvote it. Nothing is written."""
        for ccds in ((EIGHT_A, EIGHT_B), (SIX_B6, SIX_B6_1)):
            self.machine(*ccds)
            self.t.pm_blocks = (301, 317, 333)
            self.t.pm_map = {s: (s + 8) % 16 for s in self.slots}
            with self.assertRaisesRegex(smu.ProbeError, "disagree: stopping, nothing was written"):
                self.probe(write_test=True)
            self.assertNotIn("one block of 8 per CCD", self.text())
            self.assertEqual(self.t.values, {})
            self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in self.t.calls))

    def test_two_maps_with_as_many_blocks_each_are_no_answer(self):
        """Three blocks in a row, and the first value of the first one does not react: two blocks show the real map, and two
        windows across the blocks show each other one. Nothing says which is real. The pass of one block per CCD would call the
        fuses right either way, since it does not see the order of the CCDs: it must not be asked."""
        self.machine(EIGHT_A, EIGHT_B)
        self.t.pm_blocks = (301, 317, 333)
        self.t.pm_values = {301 * 4: 1.0}
        with self.assertRaisesRegex(smu.ProbeError, "inconclusive on this CPU \\(PM-table blocks disagree"):
            self.probe(write_test=True)
        self.assertNotIn("one block of 8 per CCD", self.text())
        self.assertEqual(self.t.values, {})

    def test_blocks_of_8_per_ccd_in_the_other_order(self):
        """The CCDs' values lie apart, CCD 1's first: the pass of one block per CCD sees each CCD's slots, not which CCD is
        which, so it takes only blocks that follow in the order of the CCDs."""
        self.machine(SIX_B6, SIX_B6_1)
        self.t.pm_map = {s: (20 + s if s < 8 else s - 8) for s in self.slots}
        with self.assertRaisesRegex(smu.ProbeError, "inconclusive on this CPU .*do not follow in the order of the CCDs"):
            self.probe(write_test=True)
        self.assertIn("trying one block of 8 per CCD", self.text())
        self.assertEqual(self.t.values, {})

    def test_a_block_where_the_other_ccd_reacts_too(self):
        """Core j of both CCDs moves the same value: neither a block of 16 nor one of 8 tells them apart."""
        self.machine(EIGHT_A, EIGHT_B)
        self.t.pm_map = {s: s % 8 for s in self.slots}
        with self.assertRaisesRegex(smu.ProbeError, "inconclusive on this CPU \\("):
            self.probe(write_test=True)
        self.assertEqual(self.t.values, {})

    def test_blocks_disagree_with_the_fuses(self):
        """The PM table says core 0 is CCD 1's first slot and core 8 is CCD 0's: stop before anything is written."""
        self.machine(EIGHT_A, EIGHT_B)
        self.t.pm_map = {**self.t.pm_map, 0: 8, 8: 0}
        with self.assertRaisesRegex(smu.ProbeError, "disagree: stopping, nothing was written"):
            self.probe(write_test=True)
        self.assertEqual(self.t.values, {})
        self.assertFalse(any(c[0] == "mp1_smu_cmd" for c in self.t.calls))

    def test_zero_slots_disagree_with_the_fuses(self):
        """CCD 1's fuse says slots 0 and 7 are disabled; the table's zero values are at 6 and 7."""
        self.machine(SIX_A, SIX_B)
        self.t.pm_map = {s: (s if s < 8 else s - 1) for s in self.slots}
        with self.assertRaisesRegex(smu.ProbeError, "inconclusive on this CPU .*report --new-cpu.*issues/new") as cm:
            self.probe(write_test=True)
        self.assertIn(smu.HARDWARE_REPORT_URL, str(cm.exception))
        self.assertIn("do not match the fuse registers", self.text())
        self.assertEqual(self.t.values, {})

    def test_no_clean_block(self):
        """Two CCDs without an answer: a refusal for every caller that writes; `co probe` (read-only) says so. Both ask for the
        readings."""
        self.machine(SIX_A, EIGHT_B)
        self.t.pm_blocks = ()
        for kw in ({"write_test": True}, {"writes": True}):
            with self.assertRaisesRegex(smu.ProbeError, "never used: nothing was written.*please run `sudo "
                                                        "gratwanderung-tune report --new-cpu`"):
                self.probe(**kw)
        self.assertEqual(self.t.values, {})
        _, slots = self.probe()
        self.assertEqual(slots, self.slots)
        self.assertIn("a search or `co set` would stop here", self.text())
        self.assertIn(f"please run `{smu.NEW_CPU_COMMAND}` and send the file it writes: {smu.HARDWARE_REPORT_URL}", self.text())


if __name__ == "__main__":
    unittest.main()
