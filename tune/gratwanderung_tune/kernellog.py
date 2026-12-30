# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The kernel log: which lines point to a hardware fault, what a machine check says, and the reader of /dev/kmsg."""

import errno
import os
import re
from dataclasses import dataclass

HWERR = re.compile(r"hardware error|machine check|\bmce\b|edac|soft lockup|hard lockup|rcu.{0,20}stall|"
                   r"general protection|invalid opcode|segfault", re.I)
GPUERR = re.compile(r"ring \S+ timeout|job timed out|gpu reset|gpu recovery|gpu hang|page fault|"
                    r"VM_L2_PROTECTION_FAULT|amdgpu.*(lockup|failed to|IH ring buffer overflow)", re.I)
KERNEL_CPU = (re.compile(r"\bCPU (\d+):? Machine Check", re.I), re.compile(r"likely on CPU (\d+)"))
# A corrected DRAM error: the EDAC line, or the decoder's line for the memory controller bank (UMC)
CORRECTED_MEM = re.compile(r"EDAC \S+: \d+ CE\b|Unified Memory Controller", re.I)
UNCORRECTED = re.compile(r"\bUE\b|uncorrected|fatal|\|UC\||panic", re.I)
MCE_LINE = re.compile(r"hardware error|machine check|\bmce\b|edac", re.I)
MCE_LOGGED = re.compile(r"machine check events logged", re.I)
OWN_PROCESSES = ("gratwanderung",)   # the engine reports its own crashes itself

# Machine checks. One error is one record of several lines, all starting "[Hardware Error]: ". With the AMD decoder
# (drivers/edac/mce_amd.c; built in with CONFIG_EDAC_DECODE_MCE), among others:
#   [Hardware Error]: Corrected error, no action required.
#   [Hardware Error]: CPU:4 (1a:44:0) MC2_STATUS[-|CE|MiscV|AddrV|-|-|SyndV|CECC|-|-|-]: 0x9c2040000000011b
#   [Hardware Error]: IPID: 0x000200b000000000, Syndrome: 0x000000005c000002
#   [Hardware Error]: L2 Cache Ext. Error Code: 3              (kernels before 6.x add ", <description>.")
# The status flags are printed with pr_cont: a print of another CPU can cut the line after the first ones.
# Without the decoder (arch/x86/kernel/cpu/mce/core.c: __print_mce), with the "mce: " prefix:
#   mce: [Hardware Error]: CPU 4: Machine Check: 0 Bank 2: 9c2040000000011b
#   mce: [Hardware Error]: TSC 0 ADDR 12a3b4c40 MISC d012000000000000 SYND 5c000002 IPID 200b000000000
# mce_log() adds "mce: [Hardware Error]: Machine check events logged" for every error it queues.
MCE_DECODED = re.compile(r"\bCPU:(\d+) \([0-9a-f]+:[0-9a-f]+:[0-9a-f]+\) MC(\d+)_STATUS\[([^\]]*)", re.I)
MCE_GENERIC = re.compile(r"\bCPU (\d+): Machine Check(?: Exception)?: [0-9a-f]+ Bank (\d+): ([0-9a-f]+)", re.I)
MCE_UNIT = re.compile(r"\[Hardware Error\]: (\S.*?) Ext\. Error Code: \d+")
MCE_IPID = re.compile(r"\bIPID:? (?:0x)?([0-9a-f]+)\b", re.I)
# The per-core MCA banks: the hardware logs an error in the bank of the core it happened on. By their names in the decoder
# (smca_long_names) and their hardware type in the IPID (smca_hwid_mcatypes in arch/x86/kernel/cpu/mce/amd.c: HWID 0xB0;
# McaType 0x0 and 0x10 load-store, 0x1 instruction fetch, 0x2 L2, 0x3 decode, 0x5 execution, 0x6 floating point; 0x7 is the
# L3). The L3, the memory controller (UMC), PIE, the data fabric and the rest are shared: the CPU in their record only read
# the bank.
CORE_BANK_UNITS = frozenset({"Load Store Unit", "Instruction Fetch Unit", "L2 Cache", "Decode Unit", "Execution Unit",
                             "Floating Point Unit"})
CORE_BANK_HWID = 0xB0
CORE_BANK_MCATYPES = frozenset({0x0, 0x10, 0x1, 0x2, 0x3, 0x5, 0x6})


def corrected_memory(lines, after_corrected=False):
    """True when these kernel lines (one burst) are a corrected memory (ECC) error and nothing else, which says nothing about
    the CPU under test. after_corrected: the burst before was one; "Machine check events logged" alone then belongs to it."""
    if after_corrected and all(MCE_LOGGED.search(line) for line in lines):
        return True
    if not any(CORRECTED_MEM.search(line) for line in lines):
        return False
    for line in lines:
        if UNCORRECTED.search(line) or not MCE_LINE.search(line):
            return False
        if "Ext. Error Code" in line and "Unified Memory Controller" not in line:
            return False        # the decoder names another bank: a CPU error in the same burst
    return True


def kernel_cpu(line):
    for rx in KERNEL_CPU:
        m = rx.search(line)
        if m:
            return int(m.group(1))
    return None


@dataclass(frozen=True)
class MachineCheck:
    cpu: int
    bank: int
    unit: str | None              # the decoder's name of the bank, or None
    core_bank: bool | None        # a per-core bank (True), a shared one (False), or not known (None: no name, no IPID)
    uncorrected: bool
    line: str                     # the record's line with the CPU

    def what(self):
        kind = "uncorrected" if self.uncorrected else "corrected"
        return f"{kind} machine check in the {self.unit or f'MCA bank {self.bank}'} of cpu {self.cpu}"


def _core_bank_by_ipid(ipid):
    return (ipid >> 32) & 0xFFF == CORE_BANK_HWID and (ipid >> 48) & 0xFFFF in CORE_BANK_MCATYPES


def machine_checks(lines):
    """The machine check records in these lines, in order: a CPU line, with the bank's name and IPID on the lines after it."""
    out, cur = [], None

    def close():
        if cur is not None:
            unit, ipid = cur["unit"], cur["ipid"]
            core = (unit in CORE_BANK_UNITS) if unit else (_core_bank_by_ipid(ipid) if ipid is not None else None)
            out.append(MachineCheck(cur["cpu"], cur["bank"], unit, core, cur["uc"], cur["line"]))

    for line in lines:
        decoded = MCE_DECODED.search(line)
        start = decoded or MCE_GENERIC.search(line)
        if start:
            close()
            cpu, bank, status = start.groups()
            if decoded:
                uc = bool({"UE", "PCC"} & set(status.split("|")))
            else:
                uc = bool(int(status, 16) >> 61 & 1)            # MCi_STATUS bit 61: UC
            cur = {"cpu": int(cpu), "bank": int(bank), "unit": None, "ipid": None, "uc": uc, "line": line}
            continue
        if cur is None:
            continue
        u = MCE_UNIT.search(line)
        if u and cur["unit"] is None:
            cur["unit"] = u.group(1)
        i = MCE_IPID.search(line)
        if i and cur["ipid"] is None:
            cur["ipid"] = int(i.group(1), 16)
    close()
    return out


def core_bank_cpus(lines, slow_poll=False):
    """The CPUs of machine checks from per-core MCA banks, in order, each once. slow_poll: the kernel polls the banks only
    every few minutes: a corrected error may be an earlier test's, only uncorrected ones (reported at once) count."""
    out = []
    for mc in machine_checks(lines):
        if mc.core_bank and (mc.uncorrected or not slow_poll) and mc.cpu not in out:
            out.append(mc.cpu)
    return tuple(out)


class Kmsg:
    """New kernel messages that point to a hardware fault, without blocking: from the end of the log, each call what is new."""

    def __init__(self, path="/dev/kmsg"):
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        os.lseek(self.fd, 0, os.SEEK_END)

    def errors(self, gpu=False):
        hits = []
        while True:
            try:
                rec = os.read(self.fd, 8192)
            except BlockingIOError:
                break
            except OSError as e:
                if e.errno == errno.EPIPE:      # overwritten records: go on with the next one
                    continue
                raise
            if not rec:
                break
            line = rec.decode(errors="replace").split(";", 1)[-1].strip()
            if any(p in line for p in OWN_PROCESSES):
                continue
            if HWERR.search(line) or (gpu and GPUERR.search(line)):
                hits.append(line)
        return hits

    def close(self):
        os.close(self.fd)
