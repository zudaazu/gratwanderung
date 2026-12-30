# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Which machines the tuner writes CO values to: every CPU of the platform table, but no notebook (docs/SEARCHES.md). On a
configuration that is not in CONFIRMED yet (Ryzen 7000, two CCDs, EPYC 4004/4005) a search says so in its log.

Decided from CPUID, the Linux topology and DMI, before the SMU is opened: a refusal changes nothing."""

import glob
import re
from dataclasses import dataclass

from .smu import GRANITE_RIDGE, HARDWARE_REPORT_URL, RAPHAEL, CpuId, Platform, ccd_groups, parse_cpuinfo, platform_for
from .state import TuneError, read_text

# Confirmed on hardware, by (platform, number of CCDs). A new entry needs results on real hardware: a `co probe` log with
# "calibration agrees with the fuses", and a search that ran to its end. A Ryzen 9 9950X (two CCDs) has the first of the two
# since 2026-12-29: its map agreed, the write test passed on 16 cores, and a search made its first tests.
CONFIRMED = {
    (GRANITE_RIDGE, 1): "Ryzen 5 9600X",
}

UNSEEN = {
    RAPHAEL: "Ryzen 7000 (Raphael): the fuse addresses that say which SMU slot each core is have never been "
             "compared with hardware",
}

HWMON = "/sys/class/hwmon"
VSOC_SENSOR = ("amdgpu", "in1", "vddnb")          # the SoC rail, from the driver of the iGPU
DMI = "/sys/class/dmi/id"
DMI_CHASSIS = DMI + "/chassis_type"
# SMBIOS: portable, laptop, notebook, hand held, sub notebook, tablet, convertible, detachable
PORTABLE_CHASSIS = frozenset({8, 9, 10, 11, 14, 30, 31, 32})
NOTEBOOK_NAME = re.compile(r"\d{4}HX")      # Ryzen 9 7945HX (Dragon Range), 9955HX (Fire Range), their X3D
CORES_IN_NAME = re.compile(r"\s+\d+-Core Processor\s*$")
READ_ONLY = "co get, co probe, memory, doctor and status"


def short_name(name):
    """A CPU's name as the kernel gives it, without the words that every model has: "AMD Ryzen 9 9950X 16-Core Processor" ->
    "AMD Ryzen 9 9950X". "" for a name that could not be read."""
    return "" if name == "?" else CORES_IN_NAME.sub("", name).strip()


def read_chassis_type(path=DMI_CHASSIS):
    """The DMI chassis type (3 desktop, 10 notebook, ...), or None when it cannot be read."""
    text = read_text(path) or ""
    return int(text) if text.isdigit() else None


def read_board(folder=DMI):
    """The board and its BIOS from DMI, as {"board", "bios", "date"}; None for what cannot be read."""
    def text(name):
        return read_text(f"{folder}/{name}") or None
    board = " ".join(x for x in (text("board_vendor"), text("board_name")) if x)
    return {"board": board or None, "bios": text("bios_version"), "date": text("bios_date")}


def hwmon_folders(name, hwmon=HWMON):
    """The folders of the kernel's sensors with this driver name (k10temp, amdgpu, spd5118)."""
    return [d for d in sorted(glob.glob(f"{hwmon}/*")) if read_text(f"{d}/name") == name]


def hwmon_input(name, channel, label, hwmon=HWMON):
    """The file with the readings of a sensor's channel (in1, temp1), or None. The label says what the channel measures."""
    return next((f"{d}/{channel}_input" for d in hwmon_folders(name, hwmon) if read_text(f"{d}/{channel}_label") == label), None)


def notebook_reason(cpu, chassis):
    """Why this is a notebook CPU, or None. Either sign is enough: a BIOS can report a wrong chassis type, or none."""
    if chassis in PORTABLE_CHASSIS:
        return f"the DMI chassis type is {chassis}, a portable machine"
    if NOTEBOOK_NAME.search(cpu.name):
        return f"{cpu.name} is a notebook CPU"
    return None


@dataclass(frozen=True)
class Machine:
    cpu: CpuId
    platform: Platform
    ccds: int                   # L3 groups Linux shows; the probe checks them against the CCD fuses
    chassis: int | None         # DMI chassis type

    def notebook(self):
        return notebook_reason(self.cpu, self.chassis)

    @property
    def epyc(self):
        """EPYC 4004 and 4005 have the CPUIDs of Raphael and Granite Ridge; only the name tells them apart."""
        return "EPYC" in self.cpu.name

    def unconfirmed(self):
        """What has never been checked on hardware like this, in a few words each; empty when it is confirmed."""
        if (self.platform, self.ccds) in CONFIRMED and not self.epyc:
            return []
        out = []
        if not any(p == self.platform for p, _ in CONFIRMED):
            out.append(UNSEEN.get(self.platform, f"{self.platform.name} has never been checked on hardware"))
        if self.ccds > 1 and not any(n == self.ccds for _, n in CONFIRMED):
            out.append(f"{self.ccds} CCDs: no search has run to its end on a CPU with more than one CCD (on a Ryzen 9 9950X "
                       f"the cross-check of the core map agreed and the first tests ran)")
        if self.epyc:
            out.append("EPYC: the EPYC 4004 and 4005 share the CPUID of the desktop parts, but have other boards and firmware")
        if not out:
            out.append(f"{self.platform.name} with {self.ccds} CCD(s) has not been confirmed on hardware")
        return out


def machine(system, sysfs=None):
    cpu = parse_cpuinfo(system.cpuinfo())
    plat = platform_for(cpu)
    return Machine(cpu, plat, len(ccd_groups(sysfs)), system.chassis_type())


def refuse_notebook(m):
    """Before a command writes CO values, and before it changes anything: no SMU write at all on a notebook."""
    why = m.notebook()
    if why:
        raise TuneError(f"no Curve Optimizer writes on a notebook ({why}). Notebook CPUs share the CPUID of the "
                        f"desktop parts, but their BIOS has no Curve Optimizer to enter a result in. The read-only "
                        f"commands work: {READ_ONLY}. Nothing was changed.")


def note_unconfirmed(m, log):
    """In the log of a new search: what nobody has checked on hardware like this."""
    reasons = m.unconfirmed()
    if reasons:
        log(f"note: nobody has reported this tool on hardware like this yet ({'; '.join(reasons)}). The checks before the first "
            f"write stop the search when something does not fit. Please send a hardware report, whatever the outcome: "
            f"{HARDWARE_REPORT_URL}")
