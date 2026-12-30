# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""memory.py: timings from the memory controller, the SMU power table, the DIMM power chips (read-only),
and what a BIOS series does with them. Everything against fakes: no root, no hardware."""

import contextlib
import os
import struct
import tempfile
import unittest
from unittest import mock

import fakes
from gratwanderung_tune import bios_series as bs
from gratwanderung_tune import cli
from gratwanderung_tune import memory as mem
from gratwanderung_tune.bios_series import DRAM, SOC

# A DDR5-5600 46-45-45-90 kit, the values ZenTimings shows for it.
TIMINGS = {"CL": 46, "RCDRD": 45, "RCDWR": 45, "RP": 45, "RAS": 90, "RC": 135, "WR": 84, "REFI": 10914,
           "RRDS": 8, "RRDL": 14, "FAW": 32, "WTRS": 7, "WTRL": 28, "CWL": 44, "RTP": 21,
           "RDRDSCL": 8, "RDRDSC": 1, "RDRDSD": 8, "RDRDDD": 8, "WRWRSCL": 23, "WRWRSC": 1, "WRWRSD": 15, "WRWRDD": 15,
           "RDWR": 20, "WRRD": 6, "Cmd2T": 0, "GDM": 1, "PowerDown": 0}


def umc(channel=0, speed=5600, rfc=(884, 480), rfcsb=390, dimm0=0, dimm1=1, disabled=0, **changes):
    """The SMN registers of one channel, built from the field table."""
    t = dict(TIMINGS, **changes)
    base = mem.UMC_BASE + channel * mem.UMC_CHANNEL_STRIDE
    regs = {off: 0 for off in (*mem.UMC_FIELDS, *mem.REG_RFC, *mem.REG_RFCSB)}
    for off, defs in mem.UMC_FIELDS.items():
        for name, hi, lo in defs:
            assert t[name] < 1 << (hi - lo + 1), name
            regs[off] |= t[name] << lo
    regs[mem.REG_RATIO] |= speed // 2
    regs[mem.REG_RFC[0]] = mem.RFC_UNUSED
    regs[mem.REG_RFC[1]] = rfc[0] | rfc[1] << 16
    regs[mem.REG_RFCSB[1]] = rfcsb | 0x30 << 16
    regs[mem.REG_CHANNEL] = disabled << 19 | 0x55
    regs[mem.REG_DIMM0] = dimm0
    regs[mem.REG_DIMM1] = dimm1
    return {base + off: v for off, v in regs.items()}


def smn_of(*register_sets):
    regs = {}
    for r in register_sets:
        regs.update(r)
    return lambda addr: regs.get(addr, 0xFFFFFFFF)


def spd(vendor=(0x80, 0xB3), kind=0x82, ddr=0x12, part="MTC8C1084S1SC56BD1"):
    b = bytearray(1024)
    b[2] = ddr
    b[198:202] = bytes((*vendor, kind, 0x20))
    b[521:551] = part.ljust(30).encode()
    return bytes(b)


def pmic(vdd=0x78, vddq=0x78, vpp=0x78, ldo=0, adc_select=0, adc=0, vendor=(0x80, 0xB3)):
    return {0x21: vdd, 0x25: vddq, 0x27: vpp, 0x2B: ldo, 0x30: adc_select, 0x31: adc, 0x3C: vendor[0], 0x3D: vendor[1]}


class FakeBus:
    def __init__(self, chips, fail=None):
        self.chips = chips          # address -> {register: byte}
        self.fail = fail
        self.reads = []
        self.closed = False

    def read_byte(self, address, register):
        self.reads.append((address, register))
        if self.fail:
            raise self.fail
        return self.chips[address][register]

    def close(self):
        self.closed = True


class Timings(unittest.TestCase):
    def test_decodes_both_channels(self):
        chans = mem.read_channels(smn_of(umc(0), umc(1)))
        self.assertEqual([c.name for c in chans], ["A", "B"])
        for c in chans:
            self.assertEqual(c.problem, "")
            self.assertEqual(c.dimms, 1)
            self.assertEqual(c.t["speed"], 5600)
            for name, value in TIMINGS.items():
                self.assertEqual(c.t[name], value, name)
            self.assertEqual((c.t["RFC"], c.t["RFC2"], c.t["RFCsb"]), (884, 480, 390))

    def test_text(self):
        text = mem.timing_text(mem.read_channels(smn_of(umc(0)))[0])
        self.assertIn("DDR5-5600 46-45-45-90  tRC 135  tWR 84  tRFC 884  tRFC2 480  tRFCsb 390  tREFI 10914", text)
        self.assertIn("1T  GDM on  power down off", text)
        text = mem.timing_text(mem.read_channels(smn_of(umc(0, RCDWR=40, Cmd2T=1)))[0])
        self.assertIn("46-45/40-45-90", text)
        self.assertIn("2T", text)

    def test_fixed_register_values(self):
        """Register values worked out by hand from the bit positions, not built from the module's own table."""
        regs = {0x50000: 0, 0x50008: 1, 0x50DF0: 0,
                0x50200: 0x00040AF0,        # GDM (bit 18), ratio 28.00
                0x50204: 0x2D2D5A2E,        # RCDWR 45, RCDRD 45, RAS 90, CL 46
                0x50208: 0x002D0087,        # RP 45, RC 135
                0x5020C: 0x15000E08,        # RTP 21, RRDL 14, RRDS 8
                0x50210: 0x00000020,        # FAW 32
                0x50214: 0x001C072C,        # WTRL 28, WTRS 7, CWL 44
                0x50218: 0x00000054,        # WR 84
                0x50220: 0x08010808, 0x50224: 0x17010F0F, 0x50228: 0x00001406,
                0x50230: 0x00002AA2,        # REFI 10914
                0x5012C: 0x10000000,        # power down on (bit 28)
                0x50260: 0x00C00138, 0x50264: 0x01E00374, 0x50268: 0, 0x5026C: 0,       # RFC2 480, RFC 884
                0x502C0: 0, 0x502C4: 0x00300186, 0x502C8: 0, 0x502CC: 0}                # RFCsb 390
        ch = mem.read_channels(lambda a: regs.get(a, 0xFFFFFFFF))[0]
        self.assertEqual(ch.problem, "")
        self.assertEqual({k: ch.t[k] for k in TIMINGS}, dict(TIMINGS, PowerDown=1))
        self.assertEqual((ch.t["speed"], ch.t["RFC"], ch.t["RFC2"], ch.t["RFCsb"]), (5600, 884, 480, 390))

    def test_unusual_but_valid_settings_are_accepted(self):
        for ok in (umc(0, CL=30, RAS=28, RC=76), umc(0, speed=8400, CL=40, RAS=127, RC=255), umc(0, speed=4800, CL=40),
                   umc(0, RC=60, RAS=90)):
            self.assertEqual(mem.read_channels(smn_of(ok))[0].problem, "")
        ch = mem.read_channels(smn_of(umc(0, rfc=(0, 0), rfcsb=0)))[0]      # no tRFC register in use: no number
        self.assertIn("tRFC ?  tRFC2 ?  tRFCsb ?", mem.timing_text(ch))

    def test_empty_disabled_and_absent_channels_are_skipped(self):
        self.assertEqual(mem.read_channels(smn_of(umc(0, dimm1=0))), [])
        self.assertEqual(mem.read_channels(smn_of(umc(0, disabled=1))), [])
        self.assertEqual(mem.read_channels(smn_of()), [])
        self.assertEqual([c.name for c in mem.read_channels(smn_of(umc(1)))], ["B"])
        self.assertEqual(mem.read_channels(smn_of(umc(0, dimm0=1)))[0].dimms, 2)

    def test_implausible_registers_are_not_reported_as_numbers(self):
        for bad in (umc(0, speed=0), umc(0, speed=40000), umc(0, CL=2), umc(0, RAS=4), umc(0, RP=0)):
            ch = mem.read_channels(smn_of(bad))[0]
            self.assertTrue(ch.problem)
            rep = mem.Report(channels=[ch])
            self.assertIsNone(rep.timings)
            self.assertIsNone(mem.fingerprint(rep))
            self.assertIn("unreadable", mem.report_lines(rep)[0])
            self.assertEqual(mem.summary(rep), "")

    def test_fingerprint(self):
        a = mem.fingerprint(mem.Report(channels=mem.read_channels(smn_of(umc(0), umc(1)))))
        self.assertEqual(sorted(a), ["A", "B"])
        self.assertEqual(mem.fingerprint_changes(a, a), [])
        self.assertEqual(mem.fingerprint_changes(None, a), [])
        b = mem.fingerprint(mem.Report(channels=mem.read_channels(smn_of(umc(0, CL=40, speed=6000), umc(1)))))
        self.assertEqual(mem.fingerprint_changes(a, b), ["channel A speed 5600 -> 6000", "channel A tCL 46 -> 40"])
        # RDWR and WRRD may differ between boots when they are on Auto: not part of the fingerprint
        c = mem.fingerprint(mem.Report(channels=mem.read_channels(smn_of(umc(0, RDWR=22, WRRD=5), umc(1)))))
        self.assertEqual(mem.fingerprint_changes(a, c), [])


class PowerTableTest(unittest.TestCase):
    def table(self, values, size=0x724):
        raw = bytearray(size)
        for off, v in values.items():
            struct.pack_into("<f", raw, off, v)
        return bytes(raw)

    GR = {0x11C: 2000.0, 0x12C: 2800.0, 0x13C: 2800.0, 0xD8: 1.1992, 0xEC: 1.1, 0x434: 1.05}

    def test_granite_ridge(self):
        pt = mem.read_power_table(0x620105, self.table(self.GR))
        self.assertEqual((pt.problem, pt.trusted), ("", True))
        self.assertEqual((pt.fclk, pt.uclk, pt.mclk), (2000.0, 2800.0, 2800.0))
        self.assertEqual((pt.vsoc_mv, pt.vmisc_mv, pt.vddp_mv), (1199, 1100, 1050))

    def test_core_rail(self):
        core = {0xC0: 1.25, 0xC4: 1.215, 0xC8: 42.5, 0xCC: 9.0, 0xD0: 47.0}
        pt = mem.read_power_table(0x620105, self.table({**self.GR, **core}))
        self.assertEqual((pt.vdd_vid_mv, pt.vdd_mv, pt.vdd_a, pt.vrm_c), (1250, 1215, 42.5, 47.0))
        # the block's start in every layout, as ZenStates-Core lists it
        self.assertEqual([lay.core_rail for lay in (mem.GRANITE_RIDGE_PM, mem.RAPHAEL_PM, mem.RAPHAEL_PM_0208)],
                         [0xC0, 0xB8, 0xBC])
        pt = mem.read_power_table(0x620105, self.table({**self.GR, 0xC4: 12.0, 0xC8: -3.0}))
        self.assertEqual((pt.problem, pt.vdd_vid_mv, pt.vdd_mv, pt.vdd_a, pt.vrm_c), ("", None, None, None, None))

    def test_unlisted_version_of_a_known_family_is_shown_but_not_trusted(self):
        pt = mem.read_power_table(0x620999, self.table(self.GR))
        self.assertEqual(pt.vsoc_mv, 1199)
        self.assertFalse(pt.trusted)
        self.assertIn("not confirmed", "\n".join(mem.report_lines(mem.Report(power=pt))))

    def test_versions_the_reference_calls_unverified_are_not_trusted(self):
        for version in (0x621101, 0x621201):
            pt = mem.read_power_table(version, self.table(self.GR))
            self.assertEqual((pt.vsoc_mv, pt.trusted), (1199, False))
            self.assertEqual(mem.summary(mem.Report(power=pt)), "VSOC 1.199 V (SMU, layout not confirmed)")
        for version in (0x620105, 0x620205, 0x621102, 0x621202):
            self.assertTrue(mem.read_power_table(version, self.table(self.GR)).trusted)

    def test_raphael_layout_is_not_trusted(self):
        pt = mem.read_power_table(0x540104, self.table({0x118: 2000.0, 0x128: 3000.0, 0x138: 3000.0, 0xD0: 1.25}))
        self.assertEqual((pt.vsoc_mv, pt.mclk, pt.trusted), (1250, 3000.0, False))
        pt = mem.read_power_table(0x540208, self.table({0x13C: 3000.0, 0xD4: 1.25}))
        self.assertEqual((pt.vsoc_mv, pt.mclk), (1250, 3000.0))

    def test_unknown_or_implausible(self):
        self.assertIn("no known layout", mem.read_power_table(0x4C0008, self.table(self.GR)).problem)
        for bad in ({**self.GR, 0xD8: 12.0}, {**self.GR, 0xD8: float("nan")}, {**self.GR, 0x13C: 0.0}):
            pt = mem.read_power_table(0x620105, self.table(bad))
            self.assertTrue(pt.problem)
            self.assertFalse(pt.trusted)
        self.assertTrue(mem.read_power_table(0x620105, b"\0" * 64).problem)        # too short
        self.assertEqual(mem.read_power_table(0x620105, b"").problem, "the ryzen_smu driver returned no power table")

    def test_clock_disagreement_is_noted(self):
        rep = mem.Report(channels=mem.read_channels(smn_of(umc(0))),
                         power=mem.read_power_table(0x620105, self.table({**self.GR, 0x13C: 3000.0})))
        self.assertIn("DDR5-6000", "\n".join(mem.report_lines(rep)))
        rep.power = mem.read_power_table(0x620105, self.table(self.GR))
        self.assertNotIn("note:", "\n".join(mem.report_lines(rep)))


class PowerChip(unittest.TestCase):
    def dimm(self, registers, spd_bytes=None, hub=0x51):
        bus = FakeBus({0x48 | hub & 7: registers})
        return mem.read_dimm(bus, 4, hub, spd_bytes or spd()), bus

    def test_standard_coding(self):
        d, bus = self.dimm(pmic())                   # 0x78 >> 1 = 60 steps of 5 mV
        self.assertTrue(d.ok)
        self.assertEqual((d.slot, d.address, d.part), ("A2", 0x49, "MTC8C1084S1SC56BD1"))
        self.assertEqual((d.vdd_mv, d.vddq_mv, d.vpp_mv), (1100, 1100, 1800))
        self.assertEqual((d.mode, d.alt_vdd_mv, d.alt_vddq_mv, d.vendor), ("standard", None, None, "Renesas"))
        self.assertEqual([r for _, r in bus.reads], [*mem.PMIC_VENDOR, *mem.PMIC_REGISTERS])
        self.assertEqual({a for a, _ in bus.reads}, {0x49})
        d, _ = self.dimm(pmic(vdd=0xDC, vddq=0xD4), hub=0x53)       # 1.350 / 1.330 V
        self.assertEqual((d.slot, d.address, d.vdd_mv, d.vddq_mv), ("B2", 0x4B, 1350, 1330))
        self.assertEqual((d.mode, d.alt_vdd_mv, d.alt_vddq_mv), ("standard (assumed)", 1900, 1860))

    def test_one_rail_alone_can_have_two_meanings(self):
        """VDD at 1.125 V and VDDQ at 1.100 V: only the byte of VDD (0x80 or more) can be read in two codings. The text
        names both rails as the high-voltage coding would give them, and the readout does not end in a traceback."""
        d, _ = self.dimm(pmic(vdd=0x82, vddq=0x78))
        self.assertEqual((d.vdd_mv, d.vddq_mv, d.alt_vdd_mv, d.alt_vddq_mv), (1125, 1100, 1450, None))
        self.assertIn("in high-voltage coding the same bytes mean 1.450 / 1.100 V", mem.dimm_text(d))
        d, _ = self.dimm(pmic(vdd=0x78, vddq=0x82))
        self.assertIn("in high-voltage coding the same bytes mean 1.100 / 1.450 V", mem.dimm_text(d))
        d, _ = self.dimm(pmic())                                    # no byte with two meanings: nothing to add
        self.assertNotIn("high-voltage coding the same bytes", mem.dimm_text(d))

    def test_richtek_flag_tells_the_coding(self):
        rt = mem.RICHTEK
        d, _ = self.dimm(pmic(vdd=0x82, vddq=0x82, ldo=0x30, vendor=rt), spd(vendor=rt))
        self.assertEqual((d.mode, d.vdd_mv, d.vddq_mv, d.alt_vdd_mv), ("high-voltage", 1450, 1450, None))
        d, _ = self.dimm(pmic(vdd=0xFC, vddq=0xFC, ldo=0x00, vendor=rt), spd(vendor=rt))
        self.assertEqual((d.mode, d.vdd_mv), ("standard", 1430))

    def test_a_measurement_the_bios_left_on_tells_the_coding(self):
        d, _ = self.dimm(pmic(vdd=0x6E, vddq=0x6E, adc_select=0x80 | 0 << 3, adc=90))      # VDD measured 1.350 V
        self.assertEqual((d.mode, d.vdd_mv, d.adc), ("high-voltage", 1350, ("VDD", 1350)))
        d, _ = self.dimm(pmic(vdd=0xDC, vddq=0xDC, adc_select=0x80 | 2 << 3, adc=90))      # VDDQ measured 1.350 V
        self.assertEqual((d.mode, d.vddq_mv), ("standard", 1350))
        d, _ = self.dimm(pmic(adc_select=0x80 | 5 << 3, adc=72))                           # the 5 V input: no help
        self.assertEqual((d.mode, d.adc), ("standard", ("5 V input", 5040)))
        d, _ = self.dimm(pmic(vdd=0x82, vddq=0x82, adc_select=0x80, adc=100))               # 1.500 V: above the
        self.assertEqual((d.mode, d.vdd_mv), ("high-voltage", 1450))                        # standard coding's range
        d, _ = self.dimm(pmic(adc_select=0 << 3, adc=90))                                  # ADC off
        self.assertIsNone(d.adc)

    def test_vendor_must_match_the_spd(self):
        d, bus = self.dimm(pmic(vendor=(0x8A, 0x8C)))
        self.assertFalse(d.ok)
        self.assertIn("not used", d.problem)
        self.assertIsNone(d.vdd_mv)
        self.assertEqual([r for _, r in bus.reads], list(mem.PMIC_VENDOR))      # nothing else was read from it
        for nothing in ((0xFF, 0xFF), (0x80, 0x00)):                             # an empty address answers like this
            d, _ = self.dimm(pmic(vendor=nothing), spd(vendor=nothing))
            self.assertFalse(d.ok)
        d, _ = self.dimm(pmic(vendor=(0x00, 0x33)))         # the same ID without the parity bits
        self.assertTrue(d.ok)

    def test_a_chip_the_spd_does_not_list_is_never_read(self):
        for bad in (spd(kind=0x02), spd(kind=0x80), spd(kind=0x84), spd(ddr=0x0C), b"\0" * 64):
            d, bus = self.dimm(pmic(), bad)
            self.assertFalse(d.ok)
            self.assertEqual(bus.reads, [])

    def test_read_error(self):
        bus = FakeBus({}, fail=OSError(6, "No such device or address"))
        d = mem.read_dimm(bus, 4, 0x51, spd())
        self.assertIn("cannot be read", d.problem)
        self.assertIn("DIMM A2: ", mem.dimm_text(d))

    def test_text(self):
        d, _ = self.dimm(pmic(vdd=0xDC, vddq=0xDC))
        self.assertIn("DIMM A2 (MTC8C1084S1SC56BD1): VDD 1.350 V  VDDQ 1.350 V  VPP 1.800 V", mem.dimm_text(d))
        self.assertIn("1.900 / 1.900 V", mem.dimm_text(d))

    def test_mismatch_with_the_entered_value(self):
        d, _ = self.dimm(pmic(vdd=0xDC, vddq=0xD4))          # 1.350 / 1.330 V
        rep = mem.Report(dimms=[d])
        self.assertEqual(mem.dram_mismatch(rep, "vdd", 1350), [])
        self.assertEqual(mem.dram_mismatch(rep, "vddq", 1330), [])
        self.assertEqual(mem.dram_mismatch(rep, "vdd+vddq", 1350), ["DIMM A2 VDDQ is set to 1.330 V, not 1.350 V"])
        self.assertEqual(len(mem.dram_mismatch(rep, "vdd+vddq", 1300)), 2)
        hv, _ = self.dimm(pmic(vdd=0x82, vddq=0x82))         # 1.125 V standard, 1.450 V high-voltage: either fits
        self.assertEqual(mem.dram_mismatch(mem.Report(dimms=[hv]), "vdd+vddq", 1450), [])
        self.assertEqual(mem.dram_mismatch(mem.Report(dimms=[hv]), "vdd+vddq", 1125), [])
        self.assertEqual(len(mem.dram_mismatch(mem.Report(dimms=[hv]), "vdd+vddq", 1200)), 2)
        # A DIMM that fell back to 1.100 V (byte 0x78) must not pass as 1.400 V: below 0x80 a byte has one meaning
        fallback, _ = self.dimm(pmic())
        self.assertEqual(len(mem.dram_mismatch(mem.Report(dimms=[fallback]), "vdd+vddq", 1400)), 2)
        self.assertEqual(mem.dram_mismatch(mem.Report(dimms=[fallback]), "vdd+vddq", 1100), [])
        bad, _ = self.dimm(pmic(vendor=(1, 2)))
        self.assertEqual(mem.dram_mismatch(mem.Report(dimms=[bad]), "vdd+vddq", 1350), [])


class Bus(unittest.TestCase):
    def test_the_only_transfer_is_read_byte_data(self):
        calls = []

        def ioctl(fd, request, arg):
            if request == mem.I2C_SMBUS:
                calls.append((request, arg.read_write, arg.command, arg.size))
                arg.data.contents.byte = 0xDC
            else:
                calls.append((request, arg))
            return 0
        with mock.patch.object(mem.os, "open", return_value=77) as op, mock.patch.object(mem.os, "close") as cl, \
                mock.patch.object(mem.fcntl, "ioctl", side_effect=ioctl):
            with mem.I2cBus(4) as bus:
                self.assertEqual(bus.read_byte(0x49, 0x21), 0xDC)
            self.assertEqual(op.call_args[0][0], "/dev/i2c-4")
            cl.assert_called_once_with(77)
        self.assertEqual(calls, [(mem.I2C_SLAVE, 0x49), (mem.I2C_SMBUS, mem.I2C_SMBUS_READ, 0x21, mem.I2C_SMBUS_BYTE_DATA)])
        self.assertEqual((mem.I2C_SLAVE, mem.I2C_SMBUS, mem.I2C_SMBUS_READ, mem.I2C_SMBUS_BYTE_DATA), (0x0703, 0x0720, 1, 2))
        self.assertEqual((mem._SmbusIoctl.command.offset, mem._SmbusIoctl.size.offset, mem._SmbusIoctl.data.offset), (1, 4, 8))

    def test_nothing_in_the_module_can_write_to_a_dimm(self):
        self.assertEqual([n for n in dir(mem.I2cBus) if not n.startswith("_")], ["close", "read_byte"])
        with open(mem.__file__) as f:
            code = "\n".join(line.split("#")[0] for line in f.read().split('"""')[2::2] for line in line.splitlines())
        for word in ("I2C_SMBUS_WRITE", "I2C_SLAVE_FORCE", "I2C_RDWR", "write_byte", "os.write", ".write("):
            self.assertNotIn(word, code)

    def fake_sysfs(self, root, devices):
        for name, driver, content in devices:
            d = os.path.join(root, name)
            os.makedirs(d)
            with open(os.path.join(d, "name"), "w") as f:
                f.write(driver + "\n")
            if content is not None:
                with open(os.path.join(d, "eeprom"), "wb") as f:
                    f.write(content)

    def test_find_and_read_dimms(self):
        with tempfile.TemporaryDirectory() as root:
            self.fake_sysfs(root, [("4-0051", "spd5118", spd()), ("4-0053", "spd5118", spd()),
                                   ("4-0050", "ee1004", spd()), ("1-0037", "spd5118", spd()), ("i2c-4", "x", b"")])
            self.assertEqual([(b, h) for b, h, _ in mem.find_dimms(root)], [(4, 0x51), (4, 0x53)])
            buses = []

            def open_bus(n):
                buses.append(FakeBus({0x49: pmic(), 0x4B: pmic(vdd=0xDC)}))
                return buses[-1]
            dimms, notes = mem.read_dimms(root, open_bus)
            self.assertEqual(([d.slot for d in dimms], [d.vdd_mv for d in dimms], notes), (["A2", "B2"], [1100, 1350], []))
            self.assertEqual((len(buses), buses[0].closed), (1, True))

            def no_bus(n):
                raise FileNotFoundError(2, "No such file or directory")
            dimms, notes = mem.read_dimms(root, no_bus)
            self.assertEqual(dimms, [])
            self.assertEqual(len(notes), 1)
            self.assertIn("modprobe i2c-dev", notes[0])
        self.assertEqual(mem.read_dimms("/nonexistent", no_bus), ([], []))

    def test_a_dimm_without_its_spd_is_named_and_not_read(self):
        with tempfile.TemporaryDirectory() as root:
            self.fake_sysfs(root, [("4-0051", "spd5118", None)])
            self.assertEqual(mem.dimm_devices(root), [(4, 0x51, os.path.join(root, "4-0051"))])
            opened = []
            dimms, notes = mem.read_dimms(root, opened.append)
            self.assertEqual((len(dimms), opened, notes), (1, [], []))
            self.assertIn("DIMM A2: its SPD cannot be read", mem.dimm_text(dimms[0]))


class Collect(unittest.TestCase):
    def test_every_source(self):
        table = bytearray(0x724)
        for off, v in PowerTableTest.GR.items():
            struct.pack_into("<f", table, off, v)
        d = mem.read_dimm(FakeBus({0x49: pmic(vdd=0xDC, vddq=0xDC)}), 4, 0x51, spd())
        rep = mem.collect(smn_of(umc(0), umc(1)), lambda: (0x620105, bytes(table)), lambda: ([d], []), lambda: 1199)
        lines = mem.report_lines(rep, raw=True)
        self.assertIn("channel A (1 DIMM): DDR5-5600 46-45-45-90", lines[0])
        self.assertEqual(lines[1], "channel B (1 DIMM): the same")
        self.assertIn("SMU power table 0x620105: FCLK 2000  UCLK 2800  MCLK 2800 MHz  VSOC 1.199 V", lines[2])
        self.assertEqual(lines[3], "VSOC sensor (iGPU): 1.199 V")
        self.assertIn("DIMM A2", lines[4])
        self.assertIn("raw channel A: 00050000=00000000", lines[5])
        self.assertIn("raw DIMM A2 i2c-4 0x49: 21=dc", lines[7])
        self.assertEqual(mem.summary(rep), "DDR5-5600 46-45-45-90 1T, A2 VDD 1.350 VDDQ 1.350 VPP 1.800 V, VSOC 1.199 V (SMU)")

    def test_failing_sources_become_notes(self):
        def boom(*a):
            raise OSError("gone")
        rep = mem.collect(boom, boom, boom, boom)
        self.assertEqual(len(rep.notes), 3)
        self.assertEqual((rep.channels, rep.dimms, rep.power, rep.vsoc_sensor_mv), ([], [], None, None))
        rep = mem.collect()
        self.assertEqual(rep.notes, ["timings not read: the ryzen_smu driver is not loaded"])
        self.assertEqual(mem.report_lines(mem.Report()), ["nothing could be read"])


class Series(unittest.TestCase):
    """What a BIOS series does with the readings: record, warn, and never depend on them."""

    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.engine = fakes.FakeEngine(fakes.FakeTransport(), [0] * 6)
        self.report = self.make_report()

    def make_report(self, vdd=0xDC, vddq=0xDC, vsoc=1.2, **timing):
        table = bytearray(0x724)
        for off, v in {**PowerTableTest.GR, 0xD8: vsoc}.items():
            struct.pack_into("<f", table, off, v)
        d = mem.read_dimm(FakeBus({0x49: pmic(vdd=vdd, vddq=vddq)}), 4, 0x51, spd())
        return mem.collect(smn_of(umc(0, **timing)), lambda: (0x620105, bytes(table)), lambda: ([d], []))

    def run_step(self, cfg=DRAM, volts=1.35, **kw):
        bs.start(self.ctx, cfg, fakes.bios_args(volts=volts, **kw), lambda: None)
        bs.BiosSeries(cfg, self.ctx, self.engine, memory=lambda: self.report).service()
        return self.ctx.store.load(cfg.kind)

    def log(self, kind="dram"):
        return "\n".join(self.ctx.log(kind).tail(50))

    def test_matching_values_are_recorded_without_warning(self):
        st = self.run_step()
        step = st["steps"][0]
        self.assertTrue(step["ok"])
        self.assertEqual(step["memory"], mem.summary(self.report))
        self.assertNotIn("warnings", step)
        self.assertEqual(st["memory"]["A"]["CL"], 46)
        self.assertIn("memory: DDR5-5600 46-45-45-90 1T, A2 VDD 1.350", self.log())
        self.assertNotIn("WARNING", self.log())

    def test_a_dimm_voltage_other_than_entered_warns_and_the_step_still_counts(self):
        self.report = self.make_report(vdd=0xC8, vddq=0xC8)      # the DIMMs are at 1.300 V, entered is 1.35
        st = self.run_step()
        step = st["steps"][0]
        self.assertEqual((step["mv"], step["ok"], len(step["warnings"])), (1350, True, 2))
        self.assertIn("WARNING: DIMM A2 VDD is set to 1.300 V, not 1.350 V: check the BIOS", self.log())
        self.assertIn("WARNING: DIMM A2 VDD is set to 1.300 V", "\n".join(bs.status_lines(st, DRAM, "boot-0")))

    def test_only_the_rail_of_the_series_is_compared(self):
        self.report = self.make_report(vdd=0xDC, vddq=0xC8)
        st = self.run_step(rail="vdd")
        self.assertNotIn("warnings", st["steps"][0])

    def test_changed_timings_warn(self):
        self.run_step()
        self.report = self.make_report(vdd=0xD4, vddq=0xD4, CL=40)
        bs.enter_volts(self.ctx, DRAM, 1.33, lambda: None)
        bs.BiosSeries(DRAM, self.ctx, self.engine, memory=lambda: self.report).service()
        st = self.ctx.store.load("dram")
        self.assertEqual(len(st["steps"]), 2)
        self.assertEqual(len(st["steps"][1]["warnings"]), 1)
        self.assertIn("channel A tCL 46 -> 40", st["steps"][1]["warnings"][0])
        self.assertEqual(st["memory"]["A"]["CL"], 46)            # the series keeps what it started with

    def test_a_failing_reading_never_stops_a_series(self):
        def broken():
            raise RuntimeError("sensor fell off")
        bs.start(self.ctx, DRAM, fakes.bios_args(volts=1.35), lambda: None)
        bs.BiosSeries(DRAM, self.ctx, self.engine, memory=broken).service()
        st = self.ctx.store.load("dram")
        self.assertTrue(st["steps"][0]["ok"])
        self.assertIn("memory settings not read: sensor fell off", self.log())
        self.setUp()
        self.report = mem.Report(notes=["nothing"])              # nothing readable: no warning, no record
        st = self.run_step()
        self.assertNotIn("memory", st["steps"][0])
        self.assertNotIn("memory", st)

    def test_entered_vsoc_is_compared_with_the_power_table(self):
        self.report = self.make_report(vsoc=1.10)
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.20), lambda: None)
        bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: None, memory=lambda: self.report).service()
        st = self.ctx.store.load("soc")
        self.assertIn("the SMU power table reads VSOC 1.100 V, entered was 1.200 V", st["steps"][0]["warnings"][0])
        self.assertIn("memory: DDR5-5600", self.log("soc"))

    def test_vsoc_within_tolerance_or_from_the_sensor_does_not_warn(self):
        self.report = self.make_report(vsoc=1.17)
        bs.start(self.ctx, SOC, fakes.bios_args(volts=1.20), lambda: None)
        bs.BiosSeries(SOC, self.ctx, self.engine, sensor=lambda: None, memory=lambda: self.report).service()
        self.assertNotIn("warnings", self.ctx.store.load("soc")["steps"][0])


class Command(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.lines = []
        d = mem.read_dimm(FakeBus({0x49: pmic(vdd=0xDC, vddq=0xDC)}), 4, 0x51, spd())
        self.app = cli.App(self.ctx, self.t, out=self.lines.append, engine=fakes.FakeEngine(self.t, [0] * 6),
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([d], []), vsoc=lambda: 1199)

    def main(self, *argv):
        return fakes.run_cli(self.app, *argv)

    def test_needs_root(self):
        self.ctx.system.root = False
        code, err = self.main("memory")
        self.assertEqual(code, 1)
        self.assertIn("root", err)

    def test_prints_every_source_and_holds_the_lock_for_the_smu(self):
        self.t.smn.update(umc(0))
        self.t.smn.update(umc(1))
        self.t.pm_values = dict(PowerTableTest.GR)
        code, _ = self.main("memory", "--raw")
        text = "\n".join(self.lines)
        self.assertEqual(code, 0)
        self.assertIn("channel A (1 DIMM): DDR5-5600 46-45-45-90", text)
        self.assertIn("SMU power table 0x620105", text)
        self.assertIn("VSOC 1.199 V", text)
        self.assertIn("DIMM A2 (MTC8C1084S1SC56BD1): VDD 1.350 V", text)
        self.assertIn("raw channel B", text)
        self.assertEqual(self.t.unlocked_calls, 0)

    def test_without_the_driver_or_on_another_cpu(self):
        self.t.present = lambda: False
        self.main("memory")
        self.assertIn("note: timings not read: the ryzen_smu driver is not loaded", self.lines)
        self.assertTrue(any(line.startswith("DIMM A2") for line in self.lines))
        self.lines.clear()
        self.t.present = lambda: True
        self.ctx.system.cpuinfo_text = self.ctx.system.cpuinfo_text.replace("cpu family\t: 26", "cpu family\t: 23")
        self.main("memory")
        self.assertTrue(any(line.startswith("note: ryzen_smu not used: this CPU") for line in self.lines))
        self.assertFalse(any("channel" in line for line in self.lines))

    def test_the_service_gets_the_reader(self):
        self.assertEqual(self.app.series("dram").memory, self.app.memory_report)
        self.assertIsInstance(self.app.memory_report(), mem.Report)


if __name__ == "__main__":
    unittest.main()
