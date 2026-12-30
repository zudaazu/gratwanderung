# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""What the memory runs at: speed and timings, the voltages set on the DIMMs, the SoC voltage. Read-only: a BIOS-driven
series uses it for the record and to notice a setting that is not what was entered, never to decide a result.

The registers and offsets follow ZenStates-Core, the library behind ZenTimings (DDR5Dictionary.cs, MemoryConfig.cs,
PowerTable.cs, Pmic5100.cs):
  * Speed and timings: the memory controller's registers (UMC, one block per channel), over SMN through the ryzen_smu driver.
  * FCLK, UCLK, MCLK, VSOC, VDD_MISC, VDDP: the SMU power table, for the table versions whose layout is known.
  * DIMM VDD, VDDQ, VPP: the set points in the power chip (PMIC) on each DIMM, over the SMBus (/dev/i2c-N). The chip's vendor
    ID must match the one the DIMM's SPD lists, or the values are not used.

Safety rules (they hold for every change to this file):
  * This code writes nothing to a DIMM, ever: its one SMBus transfer is "read byte data" (I2cBus). ZenTimings measures the
    rails by writing the PMIC's ADC selection register; here a measurement is shown only where the BIOS left the ADC on a
    rail. The kernel's own part in these reads: spd5118 selects the SPD page, ryzen_smu asks the SMU to copy the power table.
  * No AOD table (the BIOS's voltages): finding it in /dev/mem is a guess, with offsets that vary with CPU, microcode and BIOS.
  * A value that fails its plausibility check is reported as unreadable, never as a number.
"""

import ctypes
import fcntl
import glob
import os
import re
import struct
from dataclasses import dataclass, field

from .state import TuneError

# ------------------------------------------------------------------ memory controller (UMC)

UMC_BASE = 0x50000
UMC_CHANNEL_STRIDE = 1 << 20
AM5_CHANNELS = 2

REG_DIMM0 = 0x000            # bit 0: a DIMM answers on the channel's first chip-select pair
REG_DIMM1 = 0x008            # bit 0: the second
REG_CHANNEL = 0xDF0          # bit 19: channel disabled
REG_RATIO = 0x200            # bits 15:0 memory clock ratio x 100
REG_RFC = (0x260, 0x264, 0x268, 0x26C)       # one per DIMM/rank; an unused one holds RFC_UNUSED
REG_RFCSB = (0x2C0, 0x2C4, 0x2C8, 0x2CC)
RFC_UNUSED = 0x00C00138

# register offset -> (name, high bit, low bit), DDR5
UMC_FIELDS = {
    0x12C: (("PowerDown", 28, 28),),
    REG_RATIO: (("GDM", 18, 18), ("Cmd2T", 17, 17)),
    0x204: (("RCDWR", 29, 24), ("RCDRD", 21, 16), ("RAS", 14, 8), ("CL", 5, 0)),
    0x208: (("RP", 21, 16), ("RC", 7, 0)),
    0x20C: (("RTP", 28, 24), ("RRDL", 12, 8), ("RRDS", 4, 0)),
    0x210: (("FAW", 7, 0),),
    0x214: (("WTRL", 22, 16), ("WTRS", 12, 8), ("CWL", 5, 0)),
    0x218: (("WR", 7, 0),),
    0x220: (("RDRDSCL", 29, 24), ("RDRDSC", 19, 16), ("RDRDSD", 11, 8), ("RDRDDD", 3, 0)),
    0x224: (("WRWRSCL", 29, 24), ("WRWRSC", 19, 16), ("WRWRSD", 11, 8), ("WRWRDD", 3, 0)),
    0x228: (("RDWR", 13, 8), ("WRRD", 3, 0)),
    0x230: (("REFI", 15, 0),),
}

# A change of one of these between two steps of a series means the results do not belong together. RDWR and WRRD are left
# out: with "Auto" they can differ between boots.
FINGERPRINT = ("speed", "CL", "RCDRD", "RCDWR", "RP", "RAS", "RC", "WR", "RFC", "RFC2", "RFCsb", "REFI",
               "RRDS", "RRDL", "FAW", "WTRS", "WTRL", "CWL", "RTP", "RDRDSCL", "RDRDSC", "RDRDSD", "RDRDDD",
               "WRWRSCL", "WRWRSC", "WRWRSD", "WRWRDD", "Cmd2T", "GDM", "PowerDown")


def bits(value, hi, lo):
    return (value >> lo) & ((1 << (hi - lo + 1)) - 1)


@dataclass
class Channel:
    index: int
    dimms: int                      # DIMMs that answer on the channel
    t: dict = field(default_factory=dict)       # name -> value; "speed" in MT/s
    raw: dict = field(default_factory=dict)     # register offset -> value
    problem: str = ""               # set when the registers do not look like a running DDR5 channel

    @property
    def name(self):
        return chr(ord("A") + self.index)


def read_channel(smn, index):
    """One channel's timings, or None when the channel is disabled or empty. smn: address -> 32-bit value."""
    base = UMC_BASE + index * UMC_CHANNEL_STRIDE

    def reg(off):
        return smn(base + off)

    state = reg(REG_CHANNEL)
    d0, d1 = reg(REG_DIMM0), reg(REG_DIMM1)
    if 0xFFFFFFFF in (state, d0, d1):
        return None                 # no such controller
    dimms = (d0 & 1) + (d1 & 1)
    if bits(state, 19, 19) or not dimms:
        return None
    ch = Channel(index, dimms)
    ch.raw.update({REG_DIMM0: d0, REG_DIMM1: d1, REG_CHANNEL: state})
    for off in sorted(set(UMC_FIELDS) | set(REG_RFC) | set(REG_RFCSB)):
        ch.raw[off] = reg(off)
    for off, defs in UMC_FIELDS.items():
        for name, hi, lo in defs:
            ch.t[name] = bits(ch.raw[off], hi, lo)
    # in units of the base clock (100 MHz unless BCLK is changed); DDR5 transfers on both edges
    ch.t["speed"] = bits(ch.raw[REG_RATIO], 15, 0) * 2
    rfc = next((ch.raw[r] for r in REG_RFC if ch.raw[r] not in (0, RFC_UNUSED, 0xFFFFFFFF)), 0)
    ch.t["RFC"], ch.t["RFC2"] = bits(rfc, 15, 0), bits(rfc, 31, 16)
    ch.t["RFCsb"] = next((bits(ch.raw[r], 10, 0) for r in REG_RFCSB
                          if ch.raw[r] != 0xFFFFFFFF and bits(ch.raw[r], 10, 0)), 0)
    t = ch.t
    if ch.raw[REG_RATIO] in (0, 0xFFFFFFFF) or not 1600 <= t["speed"] <= 12000:
        ch.problem = f"memory clock register reads 0x{ch.raw[REG_RATIO]:08x}"
    elif not (8 <= t["CL"] <= 62 and min(t["RCDRD"], t["RCDWR"], t["RP"], t["RAS"], t["RC"]) >= 8):
        ch.problem = (f"timings do not look like DDR5 (CL {t['CL']}, RCD {t['RCDRD']}, RP {t['RP']}, RAS {t['RAS']}, "
                      f"RC {t['RC']})")
    return ch


def read_channels(smn, count=AM5_CHANNELS):
    return [ch for ch in (read_channel(smn, i) for i in range(count)) if ch is not None]


def timing_text(ch):
    t = ch.t
    rcd = str(t["RCDRD"]) if t["RCDRD"] == t["RCDWR"] else f"{t['RCDRD']}/{t['RCDWR']}"
    return (f"DDR5-{t['speed']} {t['CL']}-{rcd}-{t['RP']}-{t['RAS']}  tRC {t['RC']}  tWR {t['WR']}  "
            f"tRFC {t['RFC'] or '?'}  tRFC2 {t['RFC2'] or '?'}  tRFCsb {t['RFCsb'] or '?'}  tREFI {t['REFI']}  "
            f"tRRD {t['RRDS']}/{t['RRDL']}  tFAW {t['FAW']}  tWTR {t['WTRS']}/{t['WTRL']}  tRTP {t['RTP']}  "
            f"tCWL {t['CWL']}  SCL {t['RDRDSCL']}/{t['WRWRSCL']}  tRDWR {t['RDWR']}  tWRRD {t['WRRD']}  "
            f"{'2T' if t['Cmd2T'] else '1T'}  GDM {'on' if t['GDM'] else 'off'}  "
            f"power down {'on' if t['PowerDown'] else 'off'}")


# ------------------------------------------------------------------ SMU power table


# One group of five floats per voltage rail that the SMU controls (core, SoC, misc, one after the other): volts asked for,
# volts measured, amps, a second current, temperature of the voltage regulator.
PM_RAIL = 0x14


@dataclass(frozen=True)
class PmLayout:
    name: str
    fclk: int
    uclk: int
    mclk: int
    vsoc: int
    vmisc: int
    vddp: int

    @property
    def core_rail(self):
        """The core rail's group: the one before the SoC rail's, whose measured volts `vsoc` are."""
        return self.vsoc - 4 - PM_RAIL


GRANITE_RIDGE_PM = PmLayout("Granite Ridge", 0x11C, 0x12C, 0x13C, 0xD8, 0xEC, 0x434)
RAPHAEL_PM = PmLayout("Raphael", 0x118, 0x128, 0x138, 0xD0, 0xE4, 0x430)
RAPHAEL_PM_0208 = PmLayout("Raphael", 0x11C, 0x12C, 0x13C, 0xD4, 0xE8, 0x434)
# The versions whose layout ZenStates-Core lists without "unverified". Every other one of the two families (all of Raphael's
# among them) is read with its family's layout and shown as not confirmed.
PM_CONFIRMED = (0x620105, 0x620205, 0x621102, 0x621202)


def pm_layout(version):
    family = version >> 16
    if family == 0x62:
        return GRANITE_RIDGE_PM, version in PM_CONFIRMED
    if family == 0x54:
        return (RAPHAEL_PM_0208 if version == 0x540208 else RAPHAEL_PM), version in PM_CONFIRMED
    return None, False


@dataclass
class PowerTable:
    version: int
    layout: PmLayout | None = None
    confirmed: bool = False
    fclk: float | None = None       # MHz
    uclk: float | None = None
    mclk: float | None = None
    vsoc_mv: int | None = None
    vmisc_mv: int | None = None
    vddp_mv: int | None = None
    vdd_vid_mv: int | None = None   # the core rail (one for all cores): asked for, measured, its current, its regulator
    vdd_mv: int | None = None
    vdd_a: float | None = None
    vrm_c: float | None = None
    problem: str = ""

    @property
    def trusted(self):
        """The layout is confirmed for this exact table version."""
        return bool(self.layout and self.confirmed and not self.problem)


def _pm_float(raw, offset):
    if offset + 4 > len(raw):
        return None
    v = struct.unpack_from("<f", raw, offset)[0]
    return v if v == v and abs(v) < 1e9 else None


def read_power_table(version, raw):
    pt = PowerTable(version)
    pt.layout, pt.confirmed = pm_layout(version)
    lay = pt.layout
    if lay is None:
        pt.problem = f"power table version 0x{version:06x} has no known layout"
        return pt
    if not raw:
        pt.problem = "the ryzen_smu driver returned no power table"
        return pt

    def clock(off):
        v = _pm_float(raw, off)
        return v if v is not None and 100 <= v <= 6000 else None

    def millivolts(off, lo, hi):
        v = _pm_float(raw, off)
        return round(v * 1000) if v is not None and lo <= v <= hi else None

    pt.fclk, pt.uclk, pt.mclk = clock(lay.fclk), clock(lay.uclk), clock(lay.mclk)
    pt.vsoc_mv = millivolts(lay.vsoc, 0.5, 1.6)
    pt.vmisc_mv = millivolts(lay.vmisc, 0.5, 1.6)
    pt.vddp_mv = millivolts(lay.vddp, 0.5, 1.6)
    pt.vdd_vid_mv = millivolts(lay.core_rail, 0.2, 1.6)
    pt.vdd_mv = millivolts(lay.core_rail + 4, 0.2, 1.6)
    amps, temp = _pm_float(raw, lay.core_rail + 8), _pm_float(raw, lay.core_rail + 16)
    pt.vdd_a = amps if amps is not None and 0 <= amps <= 500 else None
    pt.vrm_c = temp if temp is not None and 0 < temp <= 150 else None
    if pt.vsoc_mv is None or pt.mclk is None:
        pt.problem = (f"power table 0x{version:06x} ({len(raw)} bytes): VSOC or the memory clock is not where the "
                      f"{lay.name} layout has it")
    return pt


# ------------------------------------------------------------------ DIMM power chips (PMIC), read-only

I2C_SLAVE = 0x0703
I2C_SMBUS = 0x0720
I2C_SMBUS_READ = 1
I2C_SMBUS_BYTE_DATA = 2


class _SmbusData(ctypes.Union):
    _fields_ = (("byte", ctypes.c_uint8), ("word", ctypes.c_uint16), ("block", ctypes.c_uint8 * 34))


class _SmbusIoctl(ctypes.Structure):
    _fields_ = (("read_write", ctypes.c_uint8), ("command", ctypes.c_uint8), ("size", ctypes.c_uint32),
                ("data", ctypes.POINTER(_SmbusData)))


class I2cBus:
    """One SMBus adapter through /dev/i2c-N. It can read one register byte and nothing else: there is no write method on
    purpose, and I2C_SLAVE (not I2C_SLAVE_FORCE) refuses an address a kernel driver owns."""

    def __init__(self, number, dev="/dev"):
        self.number = number
        self.path = f"{dev}/i2c-{number}"
        self._fd = os.open(self.path, os.O_RDWR | os.O_CLOEXEC)

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def read_byte(self, address, register):
        fcntl.ioctl(self._fd, I2C_SLAVE, address)
        data = _SmbusData()
        msg = _SmbusIoctl(I2C_SMBUS_READ, register, I2C_SMBUS_BYTE_DATA, ctypes.pointer(data))
        fcntl.ioctl(self._fd, I2C_SMBUS, msg)
        return data.byte


SPD_TYPE = 2                    # 0x12 = DDR5 SDRAM
SPD_DDR5 = 0x12
SPD_PMIC0 = 198                 # 2 bytes vendor ID, type (bit 7 installed, bits 3:0 model), revision
SPD_PART = slice(521, 551)
PMIC5100 = 2                    # the PMIC of desktop and notebook DIMMs (JESD301-2)
PMIC_BASE_ADDRESS = 0x48        # + the low 3 bits of the SPD hub's address (0x50..0x57)

PMIC_VDD = 0x21                 # SWA: bits 7:1 = (mV - 800) / 5
PMIC_VDDQ = 0x25                # SWB: the same
PMIC_VPP = 0x27                 # SWC: bits 7:1 = (mV - 1500) / 5
PMIC_LDO = 0x2B                 # Richtek: bits 5:4 set = VDD/VDDQ in high-voltage mode
PMIC_ADC_SELECT = 0x30          # bit 7 enabled, bits 6:3 input
PMIC_ADC_VALUE = 0x31
PMIC_VENDOR = (0x3C, 0x3D)
PMIC_REGISTERS = (PMIC_VDD, PMIC_VDDQ, PMIC_VPP, PMIC_LDO, PMIC_ADC_SELECT, PMIC_ADC_VALUE)     # after the vendor ID
STANDARD_MAX_MV = 1435          # the highest VDD/VDDQ of the standard coding (127 steps)

ADC_INPUTS = {0: ("VDD", 15), 2: ("VDDQ", 15), 3: ("VPP", 15), 5: ("5 V input", 70), 8: ("1.8 V", 15), 9: ("1.0 V", 15)}
ADC_TOLERANCE_MV = 45           # 3 steps of 15 mV
VENDORS = {(0x80, 0xB3): "Renesas", (0x8A, 0x8C): "Richtek"}
RICHTEK = (0x8A, 0x8C)
SLOT_NAMES = {0: "A1", 1: "A2", 2: "B1", 3: "B2"}


@dataclass
class Dimm:
    bus: int
    hub: int                        # address of the SPD hub, 0x50..0x57
    part: str = ""
    vdd_mv: int | None = None       # set points
    vddq_mv: int | None = None
    vpp_mv: int | None = None
    mode: str = ""                  # "standard", "high-voltage", or "standard (assumed)"
    alt_vdd_mv: int | None = None   # what the bytes mean in the other mode, when the mode is assumed
    alt_vddq_mv: int | None = None
    adc: tuple | None = None        # (rail, mV) where the BIOS left the chip's ADC switched on
    vendor: str = ""
    raw: dict = field(default_factory=dict)
    problem: str = ""

    @property
    def slot(self):
        return SLOT_NAMES.get(self.hub & 7, f"DIMM {self.hub & 7}")

    @property
    def address(self):
        return PMIC_BASE_ADDRESS | (self.hub & 7)

    @property
    def ok(self):
        return not self.problem and self.vdd_mv is not None


def dimm_devices(sysfs="/sys/bus/i2c/devices"):
    """The SPD hubs of DDR5 DIMMs the kernel knows: (bus, hub address, sysfs folder). Reads no SPD."""
    found = []
    for path in sorted(glob.glob(os.path.join(sysfs, "*-00[0-9a-f][0-9a-f]"))):
        m = re.fullmatch(r"(\d+)-00([0-9a-f]{2})", os.path.basename(path))
        if not m or not 0x50 <= int(m.group(2), 16) <= 0x57:
            continue
        try:
            with open(os.path.join(path, "name")) as f:
                if f.read().strip() != "spd5118":
                    continue
        except OSError:
            continue
        found.append((int(m.group(1)), int(m.group(2), 16), path))
    return found


def find_dimms(sysfs="/sys/bus/i2c/devices"):
    """(bus, hub address, SPD bytes) of every DDR5 DIMM; the SPD is None when the kernel does not offer it."""
    found = []
    for bus, hub, path in dimm_devices(sysfs):
        try:
            with open(os.path.join(path, "eeprom"), "rb") as f:
                spd = f.read(1024)
        except OSError:
            spd = None
        found.append((bus, hub, spd))
    return found


def decode_pmic(d):
    """Fills the DIMM's voltages from d.raw (register -> byte)."""
    r = d.raw
    vendor = (r[PMIC_VENDOR[0]], r[PMIC_VENDOR[1]])
    swa, swb, swc = r[PMIC_VDD], r[PMIC_VDDQ], r[PMIC_VPP]
    low = (800 + (swa >> 1) * 5, 800 + (swb >> 1) * 5)
    high = (800 + swa * 5, 800 + swb * 5)
    d.vpp_mv = 1500 + (swc >> 1) * 5
    sel = r[PMIC_ADC_SELECT]
    if sel & 0x80 and (sel >> 3) & 0xF in ADC_INPUTS:
        rail, step = ADC_INPUTS[(sel >> 3) & 0xF]
        d.adc = (rail, r[PMIC_ADC_VALUE] * step)
    is_high = None
    if vendor == RICHTEK:
        is_high = bool(r[PMIC_LDO] & 0x30)
    elif d.adc and d.adc[0] in ("VDD", "VDDQ"):
        i = 0 if d.adc[0] == "VDD" else 1
        if d.adc[1] > STANDARD_MAX_MV + ADC_TOLERANCE_MV:
            is_high = True
        elif abs(d.adc[1] - low[i]) <= ADC_TOLERANCE_MV or abs(d.adc[1] - high[i]) <= ADC_TOLERANCE_MV:
            is_high = abs(d.adc[1] - high[i]) < abs(d.adc[1] - low[i])
    if is_high is None:
        # A chip uses the high-voltage coding only above the standard coding's range, so only a byte of 0x80 or more can mean
        # two things (Pmic5100Richtek.cs).
        d.vdd_mv, d.vddq_mv = low
        d.alt_vdd_mv = high[0] if swa & 0x80 else None
        d.alt_vddq_mv = high[1] if swb & 0x80 else None
        d.mode = "standard" if d.alt_vdd_mv is None and d.alt_vddq_mv is None else "standard (assumed)"
    else:
        d.mode = "high-voltage" if is_high else "standard"
        d.vdd_mv, d.vddq_mv = high if is_high else low
    if not (800 <= d.vdd_mv <= 2075 and 800 <= d.vddq_mv <= 2075 and 1500 <= d.vpp_mv <= 2135):
        d.problem = "set points outside the chip's range"
    return d


def read_dimm(bus, bus_number, hub, spd):
    """bus: object with read_byte(address, register)."""
    d = Dimm(bus_number, hub, part=spd[SPD_PART].decode("ascii", "replace").strip("\x00 ") if len(spd) > 550 else "")
    if len(spd) <= SPD_PMIC0 + 3 or spd[SPD_TYPE] != SPD_DDR5:
        d.problem = "the SPD does not describe a DDR5 module"
        return d
    kind = spd[SPD_PMIC0 + 2]
    if not kind & 0x80 or kind & 0x0F != PMIC5100:
        d.problem = f"the SPD lists no PMIC5100 power chip (type byte 0x{kind:02x}): not read"
        return d
    spd_vendor = spd[SPD_PMIC0:SPD_PMIC0 + 2]
    try:
        # The vendor ID first: nothing else is read from a chip that is not the one the SPD lists.
        vendor = [bus.read_byte(d.address, reg) for reg in PMIC_VENDOR]
        d.raw.update(zip(PMIC_VENDOR, vendor, strict=True))
        d.vendor = VENDORS.get(tuple(vendor), f"vendor {vendor[0]:02x} {vendor[1]:02x}")
        if vendor[1] in (0x00, 0xFF) or vendor[0] == 0xFF or \
                [b & 0x7F for b in vendor] != [b & 0x7F for b in spd_vendor]:      # bit 7 is a parity bit
            d.problem = (f"the chip at 0x{d.address:02x} reports vendor {vendor[0]:02x} {vendor[1]:02x}, the SPD lists "
                         f"{spd_vendor[0]:02x} {spd_vendor[1]:02x}: not used")
            return d
        for reg in PMIC_REGISTERS:
            d.raw[reg] = bus.read_byte(d.address, reg)
    except OSError as e:
        d.problem = f"the power chip at 0x{d.address:02x} on i2c-{bus_number} cannot be read ({e.strerror or e})"
        return d
    return decode_pmic(d)


def read_dimms(sysfs="/sys/bus/i2c/devices", open_bus=I2cBus):
    dimms, notes, buses = [], [], {}
    try:
        for number, hub, spd in find_dimms(sysfs):
            if spd is None:
                d = Dimm(number, hub)
                d.problem = "its SPD cannot be read, so its power chip is not read (sudo modprobe spd5118)"
                dimms.append(d)
                continue
            if number not in buses:
                try:
                    buses[number] = open_bus(number)
                except OSError as e:
                    buses[number] = None
                    notes.append(f"/dev/i2c-{number} cannot be opened ({e.strerror or e}): DIMM voltages not read"
                                 + (" (sudo modprobe i2c-dev)" if isinstance(e, FileNotFoundError) else ""))
            if buses[number] is not None:
                dimms.append(read_dimm(buses[number], number, hub, spd))
    finally:
        for b in buses.values():
            if b is not None:
                b.close()
    return dimms, notes


def dimm_text(d):
    if d.problem:
        return f"DIMM {d.slot}: {d.problem}"
    text = (f"DIMM {d.slot} ({d.part or '?'}): VDD {d.vdd_mv / 1000:.3f} V  VDDQ {d.vddq_mv / 1000:.3f} V  "
            f"VPP {d.vpp_mv / 1000:.3f} V  (set points, {d.vendor} power chip, {d.mode} coding")
    # only a byte of 0x80 or more has a second meaning (decode_pmic): the other rail keeps its value
    alt = (d.vdd_mv if d.alt_vdd_mv is None else d.alt_vdd_mv, d.vddq_mv if d.alt_vddq_mv is None else d.alt_vddq_mv)
    if alt != (d.vdd_mv, d.vddq_mv):
        text += f"; in high-voltage coding the same bytes mean {alt[0] / 1000:.3f} / {alt[1] / 1000:.3f} V"
    if d.adc:
        text += f"; measured {d.adc[0]} {d.adc[1] / 1000:.3f} V"
    return text + ")"


# ------------------------------------------------------------------ everything together


@dataclass
class Report:
    channels: list = field(default_factory=list)
    power: PowerTable | None = None
    dimms: list = field(default_factory=list)
    vsoc_sensor_mv: int | None = None
    notes: list = field(default_factory=list)

    @property
    def timings(self):
        return next((ch for ch in self.channels if not ch.problem), None)


def collect(smu=None, pm=None, dimms=None, vsoc_sensor=None):
    """Reads every source that is there; one that fails becomes a note, and nothing is raised. Callables or None:
    smu(address) -> SMN register, pm() -> (version, bytes), dimms() -> (list of Dimm, notes), vsoc_sensor() -> mV or None."""
    rep = Report()
    if smu is None:
        rep.notes.append("timings not read: the ryzen_smu driver is not loaded")
    else:
        try:
            rep.channels = read_channels(smu)
            if not rep.channels:
                rep.notes.append("timings not read: no memory channel answers")
        except (OSError, TuneError, struct.error) as e:
            rep.notes.append(f"timings not read: {e}")
    if pm is not None:
        try:
            version, raw = pm()
            rep.power = read_power_table(version, raw)
        except (OSError, TuneError, struct.error, ValueError) as e:
            rep.notes.append(f"SMU power table not read: {e}")
    if dimms is not None:
        try:
            rep.dimms, notes = dimms()
            rep.notes += notes
        except (OSError, ValueError) as e:
            rep.notes.append(f"DIMM voltages not read: {e}")
    if vsoc_sensor is not None:
        try:
            rep.vsoc_sensor_mv = vsoc_sensor()
        except (OSError, ValueError):
            pass
    return rep


def report_lines(rep, raw=False):
    out = []
    same = len({tuple(sorted(ch.t.items())) for ch in rep.channels}) == 1
    for i, ch in enumerate(rep.channels):
        who = f"channel {ch.name} ({ch.dimms} DIMM{'s' if ch.dimms > 1 else ''})"
        if ch.problem:
            out.append(f"{who}: unreadable, {ch.problem}")
        elif i and same:
            out.append(f"{who}: the same")
        else:
            out.append(f"{who}: {timing_text(ch)}")
    pt = rep.power
    if pt is not None:
        if pt.problem:
            out.append(f"SMU power table: {pt.problem}")
        else:
            def mhz(v):
                return f"{v:.0f}" if v is not None else "?"

            def mv(v):
                return f"{v / 1000:.3f} V" if v is not None else "?"
            sure = "" if pt.trusted else (f" ({pt.layout.name} layout not confirmed for this table version: "
                                          f"compare with the BIOS)")
            out.append(f"SMU power table 0x{pt.version:06x}: FCLK {mhz(pt.fclk)}  UCLK {mhz(pt.uclk)}  MCLK {mhz(pt.mclk)} MHz"
                       f"  VSOC {mv(pt.vsoc_mv)}  VDD_MISC {mv(pt.vmisc_mv)}  VDDP {mv(pt.vddp_mv)}{sure}")
            ch = rep.timings
            if ch and pt.mclk and abs(pt.mclk * 2 - ch.t["speed"]) > 0.02 * ch.t["speed"]:
                out.append(f"  note: the power table's memory clock means DDR5-{pt.mclk * 2:.0f}, the controller's ratio "
                           f"DDR5-{ch.t['speed']} (a base clock other than 100 MHz, or a wrong table layout)")
    if rep.vsoc_sensor_mv is not None:
        out.append(f"VSOC sensor (iGPU): {rep.vsoc_sensor_mv / 1000:.3f} V")
    out += [dimm_text(d) for d in rep.dimms]
    out += [f"note: {n}" for n in rep.notes]
    if raw:
        for ch in rep.channels:
            base = UMC_BASE + ch.index * UMC_CHANNEL_STRIDE
            out.append(f"raw channel {ch.name}: " + " ".join(f"{base + off:08x}={v:08x}" for off, v in sorted(ch.raw.items())))
        for d in rep.dimms:
            if d.raw:
                out.append(f"raw DIMM {d.slot} i2c-{d.bus} 0x{d.address:02x}: "
                           + " ".join(f"{reg:02x}={v:02x}" for reg, v in sorted(d.raw.items())))
    return out or ["nothing could be read"]


def summary(rep):
    parts = []
    ch = rep.timings
    if ch:
        t = ch.t
        parts.append(f"DDR5-{t['speed']} {t['CL']}-{t['RCDRD']}-{t['RP']}-{t['RAS']} {'2T' if t['Cmd2T'] else '1T'}")
    for d in rep.dimms:
        if d.ok:
            parts.append(f"{d.slot} VDD {d.vdd_mv / 1000:.3f} VDDQ {d.vddq_mv / 1000:.3f} VPP {d.vpp_mv / 1000:.3f} V")
    if rep.power and not rep.power.problem and rep.power.vsoc_mv:
        parts.append(f"VSOC {rep.power.vsoc_mv / 1000:.3f} V (SMU{'' if rep.power.trusted else ', layout not confirmed'})")
    return ", ".join(parts)


def fingerprint(rep):
    """What must stay the same during a series, as a JSON-able dict; None when the timings were not read."""
    chans = [ch for ch in rep.channels if not ch.problem]
    if not chans or len(chans) != len(rep.channels):
        return None
    return {ch.name: {k: ch.t[k] for k in FINGERPRINT} for ch in chans}


def fingerprint_changes(old, new):
    if not old or not new:
        return []
    out = []
    for name in sorted(set(old) | set(new)):
        a, b = old.get(name), new.get(name)
        if a is None or b is None:
            out.append(f"channel {name} {'appeared' if a is None else 'is gone'}")
            continue
        for k in FINGERPRINT:
            if a.get(k) != b.get(k):
                label = "speed" if k == "speed" else ("t" + k if k not in ("Cmd2T", "GDM", "PowerDown") else k)
                out.append(f"channel {name} {label} {a.get(k)} -> {b.get(k)}")
    return out


def dram_mismatch(rep, rail, mv, tolerance=5):
    """Texts for every DIMM whose set point differs from the DRAM voltage entered. rail: "vdd+vddq", "vdd" or "vddq". A DIMM
    whose coding is assumed passes when either reading fits."""
    out = []
    for d in rep.dimms:
        if not d.ok:
            continue
        for name, value, alt in (("VDD", d.vdd_mv, d.alt_vdd_mv), ("VDDQ", d.vddq_mv, d.alt_vddq_mv)):
            if name.lower() not in rail.split("+"):
                continue
            if abs(value - mv) <= tolerance or (alt is not None and abs(alt - mv) <= tolerance):
                continue
            out.append(f"DIMM {d.slot} {name} is set to {value / 1000:.3f} V, not {mv / 1000:.3f} V")
    return out
