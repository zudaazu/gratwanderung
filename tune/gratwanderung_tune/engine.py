# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""Runs the stress engine (`gratwanderung`) and the iGPU load (`gratwanderung-gpu`) and turns what they report into a Result.

All knowledge of the engine's command line and exit codes is in this module. A result comes from the exit code and the status
file (runlog.py), never from the log text. The kernel log (kernellog.py) is watched while a test runs, so a machine check or
a GPU fault ends the test at once, and for KMSG_SETTLE_S after every run (Engine._settle). One reader keeps its place across
the runs: a line logged between two of them is reported, and charged to neither."""

import enum
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass

from . import kernellog, runlog
from .context import Stopped
from .state import TuneError

EXIT_OK, EXIT_ERRORS, EXIT_NO_START, EXIT_STOPPED, EXIT_TOO_HOT = 0, 1, 2, 3, 4
STOP_SIGNALS = frozenset({signal.SIGTERM, signal.SIGINT, signal.SIGHUP})
OVERRUN_S = 300                   # the engine must end this long after its --duration, or it counts as hung
KILL_WAIT_S = 10                  # SIGTERM, then SIGKILL after this (and as long again for SIGKILL)
GPU_STOP_WAIT_S = 20
STOP_WAIT_S = 8                   # the same while the service stops; with STOP_KILL_WAIT_S, for the engine and
STOP_KILL_WAIT_S = 2              # the iGPU load together, well inside the unit's TimeoutStopSec, so the tuner
                                  # always gets to close the watchdog (tests/test_engine.py adds them up)
ENGINE_OOM_SCORE_ADJ = 500        # the kernel kills the test, not the tuner (the service runs at -500)

PHASES_DEFAULT = ("full", "square", "stagger", "single", "storm", "corestorm", "burst", "ramp", "isa", "idle")
# run only when named (docs/METHOD.md)
PHASES_OPT_IN = ("steady", "join", "stormstart", "jump", "transition")
PHASES = PHASES_DEFAULT + PHASES_OPT_IN
STORM_PHASES = frozenset({"storm", "corestorm", "stormstart", "jump", "transition"})
PHASE_SLICE_MAX_S = 30            # the engine runs every phase once, in slices of at most this, before any repeats
MIXES = ("heavy", "gemm", "fma", "eigen", "mem", "isa", "light", "int", "ntt", "fft", "bigmul", "fftdram")
# the engine's fixed storm, PROCESSES,BUSY[,KIND][,KEY=VALUE...] (src/storm.hpp). The keys, each at most once: MiB of fresh
# memory and ms of the kernel per process (a number or LO-HI), and how many times a process does both before it ends
STORM_KINDS = ("classic", "short", "avx512", "compute", "memory", "fma", "gemm", "eigen", "ntt", "fft", "avx2", "scalar")
STORM_BOUNDS = {"mb": (0, 1024), "ms": (0, 10000), "cycles": (1, 100)}   # as the engine checks them
STORM_RANGES = ("mb", "ms")                                              # these may be LO-HI
STORM_NO_KEYS = {"short": tuple(STORM_BOUNDS), "avx512": tuple(STORM_BOUNDS), "compute": ("mb",), "memory": ("ms",)}
# a whole number without a leading zero: the engine would read 010 as octal
_STORM_N = r"(?:0|[1-9]\d{0,4})"
_STORM_ITEM = r"(?:(?:" + "|".join(STORM_RANGES) + r")=" + _STORM_N + r"(?:-" + _STORM_N + r")?|cycles=" + _STORM_N + r")"
STORM_SPEC = re.compile(r"(" + _STORM_N + r"),(" + _STORM_N + r")(?:,(" + "|".join(STORM_KINDS) + r"))?((?:,"
                        + _STORM_ITEM + ")*)")
GPU_MODES = ("steady", "burst", "mixed")

KMSG_SETTLE_S = 4                 # after every run: recovery.MCE_CHECK_INTERVAL_S (2), plus the timer's
                                  # rounding to a whole second (round_jiffies) and the decoder's work: 2 s to spare


class EngineError(TuneError):
    """A tool problem (the engine could not start, or ended in a way that is no test result)."""


class Outcome(enum.Enum):
    PASS = "pass"
    FAIL = "fail"
    NOT_TESTED = "not tested"     # the engine was killed without a stop request (OOM killer?), or its storm could not start


@dataclass
class Result:
    outcome: Outcome
    why: str | None = None        # what failed, for the log and the state
    cpu: int | None = None        # the logical CPU the failure was on, when the evidence names one
    status: dict | None = None    # the engine's last status
    log: str | None = None
    from_status: bool = False     # cpu comes from the engine (its status file or its log's crash line), not from the kernel log
    segment: str | None = None    # set by the caller: which part of a step this was
    hot: bool = False             # set by the caller: the part was a storm on a hot CPU (loads.first_to_fail)
    doubt: bool = False           # the kernel lines that failed it may be the run before's (Engine.run, settle_s)
    corrected: list | None = None  # kernel lines of corrected memory (ECC) errors that did not fail this CPU test
    mce_cpus: tuple = ()          # the CPUs machine checks from per-core MCA banks name: set by the hardware
    from_kernel: bool = False     # the failure is a kernel line (any process may be behind it), not the engine's own
    temp_c: float | None = None   # the CPU temperature the run began at, from a test double; else runtime.storm_temp reads it

    @property
    def passed(self):
        return self.outcome is Outcome.PASS


# ------------------------------------------------------------------ results


def interpret(returncode, status, stop_requested, name="gratwanderung", storm=False):
    """Exit code + status file -> Result. Raises Stopped for a requested stop, EngineError for tool problems.
    storm: the run had a storm phase; then exit 2 also means that a storm could not start one process: no test."""
    text, cpu = runlog.failure_from_status(status)
    if returncode == EXIT_OK:
        return Result(Outcome.PASS, status=status)
    if returncode == EXIT_ERRORS:
        return Result(Outcome.FAIL, f"{name}: {text or 'errors reported'}", cpu, status)
    if returncode == EXIT_NO_START and storm:
        started, failed = runlog.processes(status)
        what = (f"the process storm started no process ({failed} failed starts)" if started == 0 or failed
                else "it could not start")
        return Result(Outcome.NOT_TESTED, f"{name} ended with exit 2: {what}; its log says why", None, status)
    if returncode == EXIT_NO_START:
        raise EngineError(f"{name} could not start (exit 2); its log or the service journal says why")
    if returncode == EXIT_TOO_HOT:
        # neither a pass nor a failure of the value under test, and nothing to repeat at once: the DIMMs stay as hot
        hot = runlog.dimm_max(status)
        raise EngineError(f"{name} stopped itself (exit 4): a DIMM reached the temperature limit"
                          + (f", DIMM max {hot:.1f} °C" if hot is not None else "")
                          + ". That is no result. Give the DIMMs more air (a fan over them), then start again")
    sig = -returncode if returncode < 0 else None
    if returncode == EXIT_STOPPED or sig in STOP_SIGNALS or sig == signal.SIGKILL:
        if stop_requested:
            raise Stopped(f"{name} stopped")
        how = "stopped before its end (exit 3)" if sig is None else f"killed by {runlog.signal_name(sig)}"
        return Result(Outcome.NOT_TESTED, f"{name} was {how} without a stop request (out of memory?)", None, status)
    crashed = bool(status and status.get("state") == "crashed")
    if sig is not None or crashed:
        # the engine itself crashed (SIGSEGV, SIGILL ...: a common result of instability)
        crash = status.get("crash") if crashed and isinstance(status.get("crash"), dict) else {}
        ccpu = runlog.int_or_none(crash.get("cpu"))
        why = (f"{name} crashed: {runlog.signal_name(crash.get('signal') or sig)}"
               + (f" on cpu {ccpu}" if ccpu is not None else ""))
        return Result(Outcome.FAIL, why, ccpu if ccpu is not None else cpu, status)
    raise EngineError(f"{name} exited with {returncode} (tool problem)")


def notes(r):
    out = []
    if r.corrected:
        out.append(f"{len(r.corrected)} kernel line(s) of corrected memory (ECC) errors, not counted against the "
                   f"CPU: {r.corrected[0][:160]}")
    _, failed = runlog.processes(r.status)
    if failed:
        out.append(f"{failed} process start(s) of the storm failed")
    return out


def kernel_result(hits, status, logpath, slow_poll=False):
    """The result of a run that kernel lines failed. A machine check from a per-core bank names its CPU (core_bank_cpus), one
    from a shared bank (L3, memory controller, data fabric ...) none: its CPU only read the bank. Any other line, as a
    segfault's, names the CPU it mentions; any process may be behind it."""
    mcs = kernellog.machine_checks(hits)
    cpus = kernellog.core_bank_cpus(hits, slow_poll)
    if cpus:
        mc = next(mc for mc in mcs if mc.core_bank and mc.cpu == cpus[0])
        return Result(Outcome.FAIL, f"kernel: {mc.what()}: {mc.line[:160]}", mc.cpu, status, logpath, mce_cpus=cpus,
                      from_kernel=True)
    if mcs and all(mc.core_bank is not None for mc in mcs):
        mc = mcs[0]
        note = "a shared bank" if mc.core_bank is False else "corrected, and the poll may be minutes late"
        return Result(Outcome.FAIL, f"kernel: {mc.what()} ({note}: names no core): {mc.line[:120]}", None, status,
                      logpath, from_kernel=True)
    first = next((h for h in hits if not kernellog.MCE_LOGGED.search(h)), hits[0])
    return Result(Outcome.FAIL, "kernel: " + first[:200], kernellog.kernel_cpu(first), status, logpath, from_kernel=True)


def add_late(r, late, slow_poll=False):
    """A run's result with the kernel lines of the wait after its end, which belong to it: a run that did not fail fails by
    them. A failed one keeps its failure, and gets the CPUs of their per-core machine checks."""
    if not late:
        return r
    if r.outcome is not Outcome.FAIL:
        return kernel_result(late, r.status, r.log, slow_poll)
    cpus = kernellog.core_bank_cpus(late, slow_poll)
    new = tuple(c for c in cpus if c not in r.mce_cpus)
    if new:
        r.mce_cpus = tuple(r.mce_cpus) + new
        if r.cpu is None:
            r.cpu = new[0]
        mc = next(mc for mc in kernellog.machine_checks(late) if mc.core_bank and mc.cpu == new[0])
        r.why = f"{r.why}; after its end, kernel: {mc.what()}"
    return r


# ------------------------------------------------------------------ command lines


def storm_problem(spec):
    """Why the engine would not take this --storm spec, or None."""
    m = STORM_SPEC.fullmatch(spec)
    if not m:
        return ("not PROCESSES,BUSY[,KIND][,KEY=VALUE...] with the kinds " + ", ".join(STORM_KINDS) + " and the keys "
                + ", ".join(STORM_RANGES) + " (a whole number or LO-HI) and cycles (a whole number)")
    processes, busy, kind, rest = m.groups()
    if not 1 <= int(processes) <= 1000:
        return f"{processes} processes at a time is outside 1 to 1000"
    if int(busy) > 1024:
        return f"{busy} busy threads is more than 1024"
    items = rest.split(",")[1:]
    keys = [item.split("=", 1)[0] for item in items]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        return f"{', '.join(twice)} given more than once"
    kind = kind or "classic"
    barred = [k for k in keys if k in STORM_NO_KEYS.get(kind, ())]
    if barred:
        return f"the kind {kind} takes no {', '.join(barred)}"
    for item in items:
        key, value = item.split("=", 1)
        lo, hi = (int(x) for x in value.split("-")) if "-" in value else (int(value),) * 2
        if lo > hi:
            return f"the range {key}={value} starts above its end"
        low, high = STORM_BOUNDS[key]
        if lo < low or hi > high:
            return f"{key}={value} is outside {low} to {high}"
    return None


def cpu_args(cpus=None, phases=None, mix=None, mem=None, stop_on_error=False, anchor=None, fixed_storm=None):
    if phases:
        unknown = [p for p in phases if p not in PHASES]
        if unknown:
            raise ValueError(f"unknown phase(s) {unknown}")
    if mix is not None and mix not in MIXES:
        raise ValueError(f"unknown mix {mix}")
    if fixed_storm is not None:
        why = storm_problem(fixed_storm)
        if why:
            raise ValueError(f"bad fixed storm {fixed_storm!r}: {why}")
    a = ["cpu"]
    if cpus:
        a += ["--cpus", ",".join(str(c) for c in cpus)]
    if phases:
        a += ["--phases", ",".join(phases)]
    if anchor:
        a += ["--anchor", ",".join(str(c) for c in anchor)]
    if mix:
        a += ["--mix", mix]
    if mem is not None:
        a += ["--mem", f"{mem:g}"]
    if fixed_storm:
        a += ["--storm", fixed_storm]
    if stop_on_error:
        a.append("--stop-on-error")
    return a


def set_oom_score_adj(pid, value):
    try:
        with open(f"/proc/{pid}/oom_score_adj", "w") as f:
            f.write(str(value))
    except OSError:
        pass


def _stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def duration_arg(seconds):
    """--duration in whole seconds, at least 1: the engine reads 0 as "until stopped"."""
    return f"{max(1, round(seconds))}s"


# ------------------------------------------------------------------ running


@dataclass
class GpuLoad:
    mode: str
    mib: int


class Engine:
    """Starts the engine for one test, waits, and always kills it on the way out."""

    def __init__(self, exe, gpu_exe, logdir, stop, *, popen=subprocess.Popen, kmsg=kernellog.Kmsg, clock=time.monotonic,
                 sleep=time.sleep, poll_s=0.5, oom_adj=set_oom_score_adj, stamp=_stamp, heartbeat=None,
                 settle_s=KMSG_SETTLE_S, mce_interval=None):
        self.exe, self.gpu_exe, self.logdir, self.stop = exe, gpu_exe, logdir, stop
        self.popen, self.kmsg, self.clock, self.sleep, self.poll_s = popen, kmsg, clock, sleep, poll_s
        self.oom_adj, self.stamp, self.settle_s = oom_adj, stamp, settle_s
        self.mce_interval = mce_interval or (lambda: None)   # the kernel's machine-check poll in s, None: not known
        self.heartbeat = heartbeat or (lambda: None)   # the watchdog is fed only while this loop makes progress
        self.note = lambda msg: None                    # the series' log, for what a result reports besides itself
        self._km = None                                 # the kernel log reader, kept across runs
        self._last = None                               # the tag of the run before
        self._owed = None                               # until this time (clock) a kernel line may still be the run before's

    def close(self):
        if self._km is not None:
            self._km.close()
            self._km = None

    def _reader(self):
        """The kernel log reader and the lines since the run before ended (none at the first run: it starts at the end)."""
        if self._km is None:
            self._km = self.kmsg()
            return self._km, []
        return self._km, self._km.errors(gpu=True)

    def _between(self, lines, tag):
        """Kernel lines that came after the run before and its wait: no test ran, so they count for neither run."""
        if not lines:
            return
        what = "corrected memory (ECC) errors" if kernellog.corrected_memory(lines) else "hardware error lines"
        mcs = [mc.what() for mc in kernellog.machine_checks(lines)]
        self.note(f"note: {len(lines)} kernel line(s) of {what} came between two tests (after {self._last}, before "
                  f"{tag}): not charged to either. " + ("; ".join(mcs[:3]) if mcs else lines[0][:160]))

    def _paths(self, tag):
        base = os.path.join(self.logdir, f"{self.stamp()}-{tag}")
        return base + ".log", base + ".status.json"

    def cpu(self, seconds, tag, *, cpus=None, phases=None, mix=None, mem=None, gpu=None, stop_on_error=False,
            anchor=None, ecc_fails=False, fixed_storm=None, settle_s=None):
        """A CPU test. ecc_fails: a corrected memory (ECC) error fails it (the VSOC series: the memory controller is on that
        rail); else it is reported. fixed_storm: the engine's --storm, instead of drawn parameters. settle_s: see run()."""
        storm = phases is None or bool(STORM_PHASES & set(phases))
        # long enough that every phase surely ran: a storm that then started no process did not test
        every_phase = seconds >= PHASE_SLICE_MAX_S * len(phases or PHASES_DEFAULT)
        return self.run(cpu_args(cpus, phases, mix, mem, stop_on_error, anchor, fixed_storm), seconds, tag, gpu,
                        storm=storm, count_processes=storm and every_phase, ecc_fails=ecc_fails, settle_s=settle_s)

    def ram(self, seconds, tag):
        return self.run(["ram", "--stop-on-error"], seconds, tag)

    def _kill(self, p, wait=KILL_WAIT_S, kill_wait=KILL_WAIT_S):
        """SIGTERM, then SIGKILL. 'ended', 'killed', or 'stuck' (not even SIGKILL ended it within kill_wait: stuck in the
        kernel, which on a machine under test usually means a hang). Never waits without a limit."""
        if p.poll() is not None:
            return "ended"
        p.terminate()
        try:
            p.wait(timeout=wait)
            return "ended"
        except subprocess.TimeoutExpired:
            p.kill()
        try:
            p.wait(timeout=kill_wait)
            return "killed"
        except subprocess.TimeoutExpired:
            return "stuck"

    def run(self, args, seconds, tag, gpu=None, *, storm=False, count_processes=False, ecc_fails=True, settle_s=None):
        """settle_s: a shorter wait for late kernel lines, for a run that the next one is to follow at once (the load on all
        cores before a hot storm). The rest of the wait runs into the next run: kernel lines that fail that one meanwhile may
        be either's and mark its result (Result.doubt; runtime.RuntimeSeries.heat_doubt)."""
        if not self.exe:
            raise EngineError("the stress engine `gratwanderung` was not found next to the tuner")
        os.makedirs(self.logdir, mode=0o755, exist_ok=True)
        logpath, statuspath = self._paths(tag)
        cmd = [self.exe, *args, "--duration", duration_arg(seconds), "--plain", "--log", logpath, "--status", statuspath]
        km, between = self._reader()
        self._between(between, tag)
        self._last = tag
        owed, self._owed = self._owed, None
        gp = gres = p = None
        corrected = []
        try:
            if gpu is not None:
                gp, gpaths = self._start_gpu(gpu, seconds, tag)
            # stdout: the plain heartbeat lines are in the log anyway; stderr goes to the service journal
            try:
                p = self.popen(cmd, stdout=subprocess.DEVNULL)
            except OSError as e:
                raise EngineError(f"cannot start {self.exe}: {e}") from e
            self.oom_adj(p.pid, ENGINE_OOM_SCORE_ADJ)
            hits, seen, hung = self._watch(p, km, gpu is not None, ecc_fails, corrected, seconds)
            doubt = bool(hits) and owed is not None and seen <= owed
        finally:
            stopping = self.stop.requested
            for proc in (p, gp):
                if proc is not None and proc.poll() is None:
                    proc.terminate()        # both at once, so their ends overlap
            waits = (STOP_WAIT_S, STOP_KILL_WAIT_S) if stopping else (KILL_WAIT_S, KILL_WAIT_S)
            gpu_waits = (STOP_WAIT_S, STOP_KILL_WAIT_S) if stopping else (GPU_STOP_WAIT_S, KILL_WAIT_S)
            try:
                if p is not None and self._kill(p, *waits) == "stuck":
                    hung = True
            finally:
                if gp is not None:
                    gres = self._stop_gpu(gp, *gpaths, *gpu_waits)
        wait = self.settle_s if settle_s is None else min(settle_s, self.settle_s)
        late = self._settle(km, gpu is not None, ecc_fails, corrected, wait)
        if wait < self.settle_s:        # the rest of the wait, and one poll of this reader, run into the next run
            self._owed = self.clock() + self.settle_s - wait + self.poll_s
        status = runlog.read_status(statuspath)
        slow = self.slow_poll()
        if hits:
            r = kernel_result(hits, status, logpath, slow_poll=slow)
            r.doubt = doubt
        elif hung:
            r = Result(Outcome.FAIL, f"gratwanderung hung (still running {OVERRUN_S} s after its duration, or not "
                       f"ended by SIGKILL)", None, status, logpath)
        else:
            r = self._own_result(p.returncode, status, logpath, tag, seconds, storm, count_processes, corrected)
            if r.passed and gres is not None and not gres.passed:
                r = gres
        if late and r.outcome is Outcome.FAIL:
            mcs = [mc.what() for mc in kernellog.machine_checks(late)]
            self.note(f"note ({tag}): {len(late)} kernel line(s) came in the wait after the run had failed; they belong "
                      f"to it: " + ("; ".join(mcs[:3]) if mcs else late[0][:160]))
        return add_late(r, late, slow)

    def _watch(self, p, km, gpu, ecc_fails, corrected, seconds):
        """Waits for the end of the engine `p`, or for kernel lines that fail the run: (those lines, when they were read,
        whether the engine ran on past its time). Raises Stopped at a stop request."""
        hits, hung = [], False
        deadline = self.clock() + seconds + OVERRUN_S
        while p.poll() is None:
            self.sleep(self.poll_s)
            self.heartbeat()
            if self.stop.requested:
                raise Stopped("stop requested")
            seen = self.clock()         # when the lines were read that fail this run, if any do
            hits = self._read(km, gpu, ecc_fails, corrected)
            if hits:
                break
            if self.clock() > deadline:
                hung = True
                break
        if not hits:
            seen = self.clock()
        hits += km.errors(gpu=gpu)
        if hits and not ecc_fails and kernellog.corrected_memory(hits, bool(corrected)):
            corrected += hits
            hits = []
        return hits, seen, hung

    def _own_result(self, returncode, status, logpath, tag, seconds, storm, count_processes, corrected):
        """The Result of a run that no kernel line failed and that did not hang."""
        r = interpret(returncode, status, self.stop.requested, storm=storm)
        r.log = logpath
        if r.outcome is Outcome.FAIL and r.cpu is None and returncode < 0:
            r.cpu = runlog.crash_cpu(logpath)       # a crash whose status file does not name its CPU
            if r.cpu is not None:
                r.why += f" on cpu {r.cpu}"
        r.from_status = r.cpu is not None
        r.corrected = corrected or None
        if r.passed and count_processes and runlog.processes(status)[0] == 0:
            r.outcome = Outcome.NOT_TESTED
            r.why = (f"the process storm started no process in {seconds:.0f} s ({runlog.processes(status)[1]} failed "
                     f"starts): the run did not test what it should")
        for n in notes(r):
            self.note(f"note ({tag}): {n}")
        return r

    def _read(self, km, gpu, ecc_fails, corrected):
        """The new kernel lines that fail the run. Without ecc_fails corrected memory errors go to `corrected` instead."""
        hits = km.errors(gpu=gpu)
        if hits and not ecc_fails:
            self.sleep(self.poll_s)         # the rest of the burst, before it is judged
            hits += km.errors(gpu=gpu)
            if kernellog.corrected_memory(hits, bool(corrected)):
                corrected += hits
                return []
        return hits

    def slow_poll(self):
        """True when the kernel is known to poll the machine-check banks less often than a run waits after its end (recovery
        could not set the interval): a corrected error may then belong to an earlier test."""
        iv = self.mce_interval()
        return iv is not None and iv >= self.settle_s

    def _settle(self, km, gpu, ecc_fails, corrected, seconds):
        """The kernel lines of `seconds` more that fail the run. The kernel finds a corrected machine check at its next poll
        of the MCA banks (every recovery.MCE_CHECK_INTERVAL_S while a series runs), so an error of the run's last seconds is
        reported after its end. The whole wait is read, so a report in parts is not split between two runs. A stop request
        raises Stopped: without its wait the run counts for nothing, and it is repeated at the next start."""
        late = []
        end = self.clock() + seconds
        while self.clock() < end:
            self.sleep(self.poll_s)
            self.heartbeat()
            if self.stop.requested:
                raise Stopped("stop requested")
            late += self._read(km, gpu, ecc_fails, corrected)
        return late

    # -------------------------------------------------- iGPU load

    def _start_gpu(self, gpu, seconds, tag):
        if not self.gpu_exe:
            raise EngineError("the iGPU load `gratwanderung-gpu` was not found next to the tuner")
        if gpu.mode not in GPU_MODES:
            raise ValueError(f"unknown iGPU mode {gpu.mode}")
        logpath, statuspath = self._paths(tag + "-gpu")
        try:
            p = self.popen([self.gpu_exe, "--mode", gpu.mode, "--duration", duration_arg(seconds + 60), "--mib", str(gpu.mib),
                            "--log", logpath, "--status", statuspath], stdout=subprocess.DEVNULL)
        except OSError as e:
            raise EngineError(f"cannot start {self.gpu_exe}: {e}") from e
        return p, (logpath, statuspath)

    def _stop_gpu(self, p, logpath, statuspath, wait=GPU_STOP_WAIT_S, kill_wait=KILL_WAIT_S):
        if self._kill(p, wait, kill_wait) != "ended":
            return Result(Outcome.FAIL, f"iGPU load hung (did not stop within {wait} s of SIGTERM)", None, None, logpath)
        rc = p.returncode
        status = runlog.read_status(statuspath)
        text, _ = runlog.failure_from_status(status)
        if runlog.errors_total(status) > 0 and rc != EXIT_NO_START:
            return Result(Outcome.FAIL, "gratwanderung-gpu: " + (text or "errors reported")[:200], None, status, logpath)
        if rc in (EXIT_OK, EXIT_STOPPED) or (rc < 0 and -rc in STOP_SIGNALS):
            return Result(Outcome.PASS, None, None, status, logpath)
        if rc == EXIT_ERRORS:
            return Result(Outcome.FAIL, "gratwanderung-gpu: " + (text or "errors reported")[:200], None, status, logpath)
        if rc == EXIT_NO_START:
            return Result(Outcome.FAIL, f"iGPU load could not start (GPU unusable?), see {logpath}", None, status, logpath)
        return Result(Outcome.FAIL, f"gratwanderung-gpu crashed (exit {rc})", None, status, logpath)

    def gpu_selftest(self):
        if not self.gpu_exe:
            return False, "gratwanderung-gpu not found"
        try:
            r = subprocess.run([self.gpu_exe, "--selftest", "--mib", "256"], check=False, capture_output=True,
                               text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as e:
            return False, str(e)
        last = (r.stdout.strip().splitlines() or ["failed"])[-1][-160:]
        return r.returncode == 0, last

    # -------------------------------------------------- calibration load

    def load_cpu(self, cpu, seconds, tag="calibration", mix="fma"):
        """One CPU at full load (PM-table calibration: a few seconds; `curve points`: light code, so the core reaches its
        highest clock); returns the process (wait() = exit code)."""
        if not self.exe:
            raise EngineError("the stress engine `gratwanderung` was not found next to the tuner")
        os.makedirs(self.logdir, mode=0o755, exist_ok=True)
        cmd = [self.exe, *cpu_args(cpus=[cpu], phases=["full"], mix=mix, mem=0), "--duration", duration_arg(seconds),
               "--plain", "--log", os.path.join(self.logdir, f"{tag}.log")]
        try:
            return self.popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            raise EngineError(f"the stress engine {self.exe} could not be started: {e}") from e
