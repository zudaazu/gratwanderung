# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""What the series that change values at runtime share (the CO search and the Curve Shaper stage of `curve`): the service loop,
crash accounting by boot ID, suspend detection, and the repeat of a test that did not count."""

import re
import time

from . import conditions, hardware, kernellog, runlog
from . import engine as eng
from .context import Stopped
from .smu import SLOTS_PER_CCD, ccd_groups, changed_slots, fmt
from .state import TuneError, claim_series

# The load on all cores before a storm on a hot CPU (RuntimeSeries.heat). It is short, runs near the values the cores hold,
# and the storm follows it almost at once: as heavy work on all cores that ends and goes on with one core (docs/METHOD.md).
HEAT_S = 20                     # how long all cores are loaded
HEAT_LIFT = 8                   # with every core this far above its last value that passed, or at 0 (heat_values):
                                # short tests pass up to 6 steps below the limit that the end shows, so this is above it
HEAT_SETTLE_S = 1               # the wait for late kernel lines after it (engine.KMSG_SETTLE_S after every other run)
HEAT_CRASHES = 2                # a CPU that crashes this often at CO 0 is not heated again
SUSPEND_LIMIT_S = 5             # more sleep than this during a test makes the result invalid
# The storms of a test that begins on a hot CPU count by the temperature they ran at (docs/SEARCHES.md): the median of the CPU
# temperature over the first STORM_TEMP_S seconds, within HOT_BAND_C of the hottest storm. Measured on a 9600X with an air
# cooler (19 storms, each after 120 s of load on all cores): on a warm cooler one storm differs from the next by up to 1.2 C
# and the storms of one test by up to 1.7 C, while a storm on a cold cooler ran 6 to 9 C lower.
STORM_TEMP_S = 30
HOT_BAND_C = 2.0
HOT_EXTRA = 8                   # at most this many storms more than a test asks for; then it goes on with what it has
MEMORY_ERRORS_HALT = 2          # one-bit memory errors since the last start that halt a series (the first is repeated)
MAX_NOT_TESTED = 3              # a run that did not test (engine killed, storm not started): repeated at most this often

RESET_HINT = re.compile(r"hardware error|machine check|reset reason", re.I)


class Halt(Exception):
    """A series cannot go on by itself (the note in its state says why); its start command resumes it."""


def warn_no_watchdog(log, available, what="search"):
    if not available():
        log(f"WARNING: no hardware watchdog. A total hang then needs the power button; after that the {what} resumes by "
            f"itself.")


def all_cpus(st):
    return sorted(c for cc in st["cpus"] for c in cc)


def take_crash(st, boot_id):
    """The record of a test that was running in an earlier boot (the machine crashed during it), or None. Clears it."""
    t = st.get("testing")
    if t and t.get("boot") != boot_id:
        st["testing"] = None
        return t
    return None


def boot_log_lines(system, log):
    """Hardware errors and the reset reason from this boot's kernel log, each written to the series' log. At boot
    the kernel reports the machine checks the reset left in the MCA banks, with the CPU of the bank."""
    hits = [line for line in system.kernel_log_this_boot().splitlines() if RESET_HINT.search(line)]
    for h in hits:
        log("boot log: " + h[-200:])
    return hits


def hint_text(lines):
    """The boot log lines, short, for the history of the step a crash is charged to."""
    if not lines:
        return ""
    return "; boot log: " + " | ".join(h.split("kernel:", 1)[-1].strip()[:120] for h in lines[:6])


def boot_log_hint(system, log):
    return hint_text(boot_log_lines(system, log))


def named_core(st, cpus):
    """The one core these CPUs belong to, or None (none of this machine's, or more than one core)."""
    cores = {core_of_cpu(st, cpu) for cpu in cpus} - {None}
    return cores.pop() if len(cores) == 1 else None


def crash_core(st, lines, slow_poll=False):
    """(core, from a per-core bank) that the boot log after a crash names. Machine checks from per-core MCA banks count only
    when they name one core: after a hang every core may log one (a watchdog timeout). Those of shared banks name none (their
    CPU only read the bank). Else the core of the CPU a line mentions. slow_poll: as in kernellog.core_bank_cpus."""
    cpus = kernellog.core_bank_cpus(lines, slow_poll)
    if cpus:
        j = named_core(st, cpus)
        return j, j is not None
    if any(mc.core_bank is not None for mc in kernellog.machine_checks(lines)):
        return None, False
    return core_of_cpu(st, kernellog.kernel_cpu(hint_text(lines))), False


def machine_changed(st, platform, groups):
    """Why this machine is not the one the series started on, or None. With another CPU the stored core->slot map is wrong:
    the candidate would go to another core than the one under test, past the checks the start made."""
    ccds = len({s // SLOTS_PER_CCD for s in st["slots"]})
    cores = [c for g in groups for c in g]
    if st.get("platform") != platform:
        return f"this CPU is {platform}, the series started on {st.get('platform')}"
    if len(groups) != ccds:
        return f"this CPU has {len(groups)} CCD(s), the series started on {ccds}"
    if cores != st["cpus"]:
        return f"Linux shows the cores {cores}, the series started with {st['cpus']}"
    return None


def other_machine(st, smu, groups):
    """machine_changed(), and with the core fuses: another CPU of the same model can have other cores fused off, and Linux
    numbers the ones it has from 0 on either way. (Two CPUs with the same cores: conditions.other_cpu.)"""
    return machine_changed(st, smu.platform.name, groups) or changed_slots(smu, groups, st["slots"])


def heat_values(stable):
    """The CO of the load on all cores before a storm on a hot CPU: every core HEAT_LIFT above its last value that passed
    (`stable`), never above 0. A positive value stays: such a core fails at 0."""
    return [v if v > 0 else min(0, v + HEAT_LIFT) for v in stable]


def heat_co(t):
    """The CO of a heat record as text: `[-20 -24 ...]`, or `0` for all cores at 0."""
    return fmt(t["values"]) if any(t["values"]) else "0"


def heating(t, boot_id):
    """The status line while the CPU is heated (RuntimeSeries.heat), or None."""
    if not t or t["kind"] != "heat":
        return None
    if t["boot"] != boot_id:
        return (f"the machine crashed while all cores were loaded at CO {heat_co(t)} for {t['before']} (counted at the next "
                f"service start)")
    return f"now: all cores loaded at CO {heat_co(t)} for {t['before']}, so that it runs on a hot CPU"


def storm_temp(r):
    """The temperature a storm ran at (see STORM_TEMP_S), or None without a reading."""
    return r.temp_c if r.temp_c is not None else runlog.early_temp(r.log, STORM_TEMP_S)


class HotStorms:
    """Counts the storms of one test that begins on a hot CPU: `need` of them must have run hot (HOT_BAND_C). Every storm
    counts without a temperature reading, and when `check` is off (the CPU is not heated any more, RuntimeSeries.heat)."""

    def __init__(self, need, check=True):
        self.need = need
        self.check = check
        self.temps = []             # of the storms that passed, in their order; None: no reading

    def add(self, temp):
        self.temps.append(temp)

    def known(self):
        return [t for t in self.temps if t is not None]

    def hot(self):
        if not self.check or not self.known():
            return len(self.temps)
        top = max(self.known())
        return sum(1 for t in self.temps if t is None or t >= top - HOT_BAND_C)

    def more(self):
        return self.hot() < self.need and len(self.temps) < self.need + HOT_EXTRA

    def text(self):
        """The storms in a line for the log, or None when there is nothing to say (no storm, no reading)."""
        if not self.temps or not self.known():
            return None
        temps = " ".join("?" if t is None else f"{t:.1f}" for t in self.temps)
        extra = len(self.temps) - self.need
        text = f"hot storms at {temps} °C: {self.hot()} of {len(self.temps)} within {HOT_BAND_C:g} °C of the hottest"
        if self.hot() < self.need:
            return (f"note: {text}, {self.need} were wanted. The temperature did not settle in {len(self.temps)} storms; the "
                    f"test goes on with them")
        return text + (f" ({extra} more than planned: the cooler was not warm yet)" if extra > 0 else "")


def heat_lines(st):
    """For the status: a note when the load on all cores before a hot storm runs at CO 0 (heat_at_stock)."""
    if not st.get("heat_stock"):
        return []
    return ["\nnote: the load on all cores before a storm on a hot CPU failed once near the cores' values; it runs at CO 0 "
            "since then, and no value was charged (the log has the failure)."]


def memory_lines(st):
    errs = st.get("memory_errors") or []
    if not errs:
        return []
    out = [f"\nmemory errors, charged to no core ({len(errs)}): one flipped bit each, the sign of the RAM path and not of a "
           f"core. Test the memory with `sudo gratwanderung ram`."]
    for e in errs:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(e["t"]))
        cpu = "" if e.get("cpu") is None else f", read on cpu {e['cpu']}"
        out.append(f"  {when}  bit {e['bit']} (data line {e['lane']}){cpu}, during {e['during']}")
    return out


# The running time of a series, in its state: `run_s`, the seconds of the spells that ended, and `run_from`, when the spell
# under way began (None while the series does not run). A spell begins when the service takes the series up and ends when it
# leaves it: finished, halted, paused, stopped with `stop`, at a shutdown or with an error. A freeze does not end it, so the
# reset and the boot count: they are time the search takes. A state of a version without this has neither key, and counts
# from its next start (`run_partial`: since when).


def timer_new(st, ran=0.0):
    """For a new series. ran: the seconds its start command worked before it wrote the state (the checks of a search). It does
    not run yet: a start that fails before the service leaves no timer running."""
    st.update(run_s=max(0.0, ran), run_from=None)
    st.pop("run_partial", None)


def timer_start(st, now):
    if "run_s" not in st:
        st.update(run_s=0.0, run_partial=now)
    if st.get("run_from") is None:
        st["run_from"] = now


def timer_stop(st, now):
    """Ends the spell under way. True when there was one: the state changed."""
    start = st.get("run_from")
    if start is None:
        return False
    st.update(run_s=st.get("run_s", 0.0) + max(0.0, now - start), run_from=None)
    return True


def run_seconds(st, now):
    """How long the series has run so far, or None for a state without a timer."""
    if "run_s" not in st:
        return None
    start = st.get("run_from")
    return st["run_s"] + (0.0 if start is None else max(0.0, now - start))


def hms(seconds):
    m, sec = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02d}:{sec:02d}"


def timer_text(st, now=None, date=16):
    """For the first line of a status, after the start: "   running 59:14:32", "   ran 59:14:32" once it does not run, or
    nothing. date: so many characters of the time a partial count began at."""
    seconds = run_seconds(st, time.time() if now is None else now)
    if seconds is None:
        return ""
    since = st.get("run_partial")
    return (f"   {'ran' if st.get('run_from') is None else 'running'} {hms(seconds)}"
            + ("" if since is None else f" (counted since {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(since))[:date]})"))


def core_of_cpu(st, cpu):
    """The core (index) a logical CPU belongs to, or None."""
    if cpu is None:
        return None
    return next((k for k, cpus in enumerate(st["cpus"]) if cpu in cpus), None)


class RuntimeSeries:
    """The service loop, crash accounting with its limit, and the repeat of a test that did not count. A subclass sets KIND,
    TITLE, RUNNING (the phases with work to do) and RESUME (the command that resumes it), and implements step, restore and
    charge_crash (boot: the hardware-error lines of this boot's kernel log)."""

    KIND = ""
    TITLE = ""
    RUNNING = ()
    RESUME = ""

    def __init__(self, ctx, smu, engine, sysfs=None):
        self.ctx = ctx
        self.log = ctx.log(self.KIND)
        self.smu = smu
        self.engine = engine
        self.sysfs = sysfs          # None: the real one
        self.heat_lifted = None     # the values of the last load on all cores when they were above the baseline, else None
        self.heat_baseline = None   # its values when heat() ran it at the baseline, else None
        smu.log = engine.note = self.log

    def load(self):
        return self.ctx.store.load(self.KIND)

    def slow_poll(self):
        """For a testing record: the kernel polls the machine-check banks slowly (engine.Engine.slow_poll), so a corrected
        machine check in the boot log after a crash may be older than the test (crash_core)."""
        return self.engine.slow_poll()

    def save(self, st):
        if st["phase"] not in self.RUNNING:
            # in the save that ends the series: a reset right after it must not leave a finished series counting
            timer_stop(st, self.ctx.system.time())
        self.ctx.store.save(self.KIND, st)

    def restore(self, st):
        raise NotImplementedError

    def try_restore(self, st):
        try:
            self.restore(st)
        except Exception as e:
            self.log(f"could not restore the values that passed ({e}); reboot to get the BIOS values back")

    def release(self, st):
        """The series ends here (done, aborted or halted): nothing it set at runtime may stay in effect."""
        self.try_restore(st)

    # -------------------------------------------------- hooks
    def before(self, st):
        """Called first with the loaded state (not None); True when it handled the call itself."""
        return False

    def start_note(self, st):
        return ""

    def resume_cmd(self, st):
        return self.RESUME

    def step(self, st):
        raise NotImplementedError

    def charge_crash(self, st, t, hint, boot=()):
        raise NotImplementedError

    def after(self, st):
        if st["phase"] not in self.RUNNING:
            self.release(st)
            self.ctx.finish_service()
        elif self.ctx.store.stopping():
            self.release(st)        # paused: nothing stays applied; the next step writes every value again
            self.log("STOP file: paused")

    # -------------------------------------------------- the loop
    def service(self):
        st = self.load()
        if st is not None and self.before(st):
            return
        if st is None or st["phase"] not in self.RUNNING:
            self.log(f"service: no {self.TITLE} to run")
            self.ctx.finish_service()
            return
        if self.ctx.store.stopping():
            self.log("service: STOP file present, not running")
            return
        timer_start(st, self.ctx.system.time())
        try:
            self.serve(st)
        except Exception:
            self.end_spell(None)
            raise
        self.end_spell(st)

    def end_spell(self, st):
        """The service leaves the series: its running time stops. Not after a freeze, where nothing runs any more: that
        spell goes on. So no `finally` in service(): the tests' reset is an exception that only a `finally` would see.

        st: None after an error. Then the timer stops in the state on the disk: the one in memory may be half done (a crash
        taken out of it and not charged yet), and saving it would lose that crash."""
        try:
            with self.ctx.lock:
                st = self.load() if st is None else st
                if st is not None and timer_stop(st, self.ctx.system.time()):
                    self.ctx.store.save(self.KIND, st)
        except Exception as e:      # noqa: BLE001 - an error that ended the service is the one to report
            self.log(f"could not save the running time ({e})")

    def serve(self, st):
        why = other_machine(st, self.smu, ccd_groups(self.sysfs))
        if why:
            # Nothing is written: another machine means a power cycle since the last run, so the BIOS values are in effect
            # already, and the stored core->slot map belongs to another CPU. No crash is counted, no test runs.
            st["note"] = f"this is not the machine the series started on ({why})"
            self.save(st)
            self.log(f"halted: {st['note']}. With the CPU it started on, `sudo gratwanderung-tune "
                     f"{self.resume_cmd(st)}` resumes it; on this one, start over with --fresh")
            self.ctx.finish_service()
            return
        self.log(f"service start (boot id {self.ctx.system.boot_id()[:8]}){self.start_note(st)}")
        if not self.account_crash(st) or not self.same_conditions(st):
            return
        # Every way out of the loop ends with the CO at 0: the service is not restarted, and the watchdog goes
        # with it. Each step writes the whole set of values again, so a resume needs nothing applied.
        try:
            while not self.ctx.store.stopping() and st["phase"] in self.RUNNING:
                self.ctx.check_stop()
                self.step(st)
            self.after(st)
        except Stopped as e:
            # service stop or shutdown: not a failure
            self.release(st)
            st["testing"] = None
            self.save(st)
            self.log(f"interrupted ({e}); state kept, the series continues at the next start")
        except Halt:
            self.release(st)
            st["testing"] = None
            self.save(st)
            self.log(f"halted: {st.get('note')}. Fix the cause, then resume: sudo gratwanderung-tune {self.resume_cmd(st)}")
            self.ctx.finish_service()
        except Exception as e:
            self.release(st)        # first: neither a log line nor a save that fails (a full disk) may skip it
            st["testing"] = None    # not a crash
            try:
                self.save(st)
            except Exception as e2:     # noqa: BLE001 - the error that ended the loop is the one to report
                self.log(f"could not save the state ({e2})")
            self.log(f"ERROR {type(e).__name__}: {e}; service exits")
            raise

    def same_conditions(self, st):
        """False when the CPU or the settings differ from the ones the series was tested with (conditions.py): it pauses.
        Called after the crash was accounted for, which happened with the old ones. Nothing is written: the BIOS may hold
        other values."""
        now = conditions.read(self.ctx.system, self.sysfs, self.smu)
        paused = conditions.pause(st, now, self.resume_cmd(st))
        if paused:
            st["note"], text = paused
            self.save(st)
            self.log(f"paused: {text}")
            self.ctx.finish_service()
            return False
        if conditions.record(st, now):
            self.save(st)
            self.log(f"tested with: {conditions.text(st['conditions'])}")
        return True

    def logged_core(self, st, t):
        """(core, text for the log) from the engine's log of the run that the reset of test t ended: the core of its first
        error, else the one whose CPUs stopped first. Any other freeze names no core, also in a phase that loads one core
        only: which core froze the machine would be a guess."""
        run = runlog.crashed_run(self.ctx.paths.logdir, t.get("t", 0))
        if run is None:
            return None, ""
        if run["error"] is None:
            cores = {core_of_cpu(st, c) for c in run["silent"]}
            if len(cores) != 1 or None in cores:
                return None, ""
            core = cores.pop()
            return core, (f"; before it, after {run['seconds']} s, core {core} stopped first (cpu "
                          f"{', '.join(map(str, run['silent']))}), while the others went on")
        return core_of_cpu(st, run["cpu"]), f"; before it, after {run['seconds']} s: {run['error'][:160]}"

    def account_crash(self, st):
        """Counts a test that was running in an earlier boot as a failure. False if the series cannot go on."""
        t = take_crash(st, self.ctx.system.boot_id())
        if t is None:
            return True
        st["crashes"] += 1
        st["not_tested"] = 0
        boot = boot_log_lines(self.ctx.system, self.log)
        if t["kind"] == "heat":
            what = f" for {t['before']}"
            if t["lifted"]:
                st["heat_stock"] = True
                self.log(f"CRASH while all cores were loaded at CO {heat_co(t)}{what}{hint_text(boot)}: no value is charged, "
                         f"since with all cores loaded a freeze names no core. From now on they are loaded at CO 0 "
                         f"before a storm on a hot CPU")
            else:
                st["heat_crashes"] = st.get("heat_crashes", 0) + 1
                self.log(f"CRASH while the CPU was heated at CO 0{what}{hint_text(boot)}: no value is charged. That is no "
                         f"undervolt: the CPU is unstable at stock settings. Check the BIOS and RAM settings")
        else:
            ignored = st.get("ignored", 0)
            self.charge_crash(st, t, hint_text(boot), boot)
            if st.get("ignored", 0) == ignored:
                st["ignored"] = 0               # it counted (not_charged)
        if st.get("ignored", 0) > MAX_NOT_TESTED:
            self.save(st)
            self.log(f"halted: {st['note']}. Fix the cause, then resume: sudo gratwanderung-tune {self.resume_cmd(st)}")
            self.ctx.finish_service()
            return False
        self.save(st)
        if st["phase"] == "aborted":
            self.log(st.get("note", "aborted"))
            self.ctx.finish_service()
            return False
        return True

    def not_charged(self, st, text, when="while values were being written: it may not take them at all"):
        """A crash that is no core's failure: the test is repeated, at most MAX_NOT_TESTED times in a row; then account_crash
        halts the series, with a note that ends with `when`. Every other crash raises a value (in the Curve Shaper stage it can
        count towards a fixed number of tries instead), so only this one could go on for ever."""
        st["ignored"] = st.get("ignored", 0) + 1
        if st["ignored"] > MAX_NOT_TESTED:
            st["note"] = f"the machine crashed {st['ignored']} times in a row {when}"
        self.log(f"{text}; the test is repeated")

    def heat(self, st, values, before, core, stock=None):
        """All cores under full load for HEAT_S, right before a storm on one core. The caller writes the values of its test
        afterwards, and the storm starts HEAT_SETTLE_S later (plus the write).

        values: the CO of that load, near what the cores hold (heat_values). before, core: the test the heat is for, in words, and
        its core. With all cores loaded a freeze names no core, so a failure in this load is charged to none. After one it runs at
        stock (heat_at_stock): CO 0 on every core, or in the CO search what a core needs that is unstable there. After
        HEAT_CRASHES crashes at stock it does not run at all."""
        if st.get("heat_crashes", 0) >= HEAT_CRASHES:
            return
        stock = [0] * len(st["slots"]) if stock is None else list(stock)
        values = stock if st.get("heat_stock") else list(values)
        lifted = values != stock
        st["testing"] = {"kind": "heat", "boot": self.ctx.system.boot_id(), "t": self.ctx.system.time(), "before": before,
                         "core": core, "values": values, "lifted": lifted}
        self.save(st)                       # before the write, as every test
        self.smu.apply_values(st["slots"], values, quiet=True)
        self.log(f"HEAT for {before}: all cores loaded at CO {fmt(values)} for {HEAT_S} s, so that it runs on a hot CPU")
        r = self.load_all_cores()
        self.heat_lifted, self.heat_baseline = (values, None) if lifted else (None, values)
        if r.passed:
            # The record stays, in the state and on the disk, until the storm's own replaces it (record_write): a freeze in
            # between, on a hot CPU that has just lost its load, is a crash at these values. And the storm starts sooner.
            return
        st["testing"] = None
        self.save(st)
        if r.outcome is eng.Outcome.NOT_TESTED:
            # Killed without a stop request, as for lack of memory: nothing failed. The storm runs on a cooler CPU then, and
            # another one follows it (HotStorms).
            self.log(f"the load on all cores for {before} did not run to its end ({r.why}): nothing is charged")
            return
        if lifted:
            self.heat_at_stock(st, f"the CPU failed while all cores were loaded at CO {fmt(values)} ({r.why})")
        else:
            self.log(f"WARNING: the CPU failed while it was heated at CO {fmt(values)} ({r.why}). That is no undervolt: it is "
                     f"unstable at stock settings. Check the BIOS and RAM settings (PBO limits, a memory overclock, VSOC)")

    def load_all_cores(self):
        """The load that heats the CPU before a storm."""
        return self.engine.cpu(HEAT_S, "heat", phases=("full",), mix="heavy", mem=0, stop_on_error=True, settle_s=HEAT_SETTLE_S)

    def heat_at_stock(self, st, why):
        """The load on all cores failed near the cores' values: from now on it runs at the baseline. No core is charged."""
        st["heat_stock"] = True
        self.heat_lifted = None
        self.save(st)
        self.log(f"NOTE: {why}. No value is charged: with all cores loaded nothing here names the core whose value is too "
                 f"low. From now on all cores are loaded at CO 0 before a storm on a hot CPU")

    def heat_doubt(self, st, r):
        """Why the result of a run does not count, or None: a hardware error line of the kernel came so soon after the load on all
        cores that it may belong to that load (engine.Result.doubt). If that ran near the cores' values: heat_at_stock(), and
        the test is repeated after a load at the baseline. After a load at the baseline the line is the test's own, and the
        result counts: a repeat would be the same load, the same wait and the same doubt, and four of them halted a search
        that a resume then halted again."""
        if not r.doubt:
            return None
        if self.heat_baseline is not None:
            r.why = (f"{r.why} (within {eng.KMSG_SETTLE_S} s of the load on all cores, which ran at CO "
                     f"{fmt(self.heat_baseline)}: the line counts for this test)")
            return None
        if self.heat_lifted is not None:
            self.heat_at_stock(st, f"a hardware error line of the kernel came right after all cores were loaded at CO "
                                   f"{fmt(self.heat_lifted)} ({r.why})")
        return (f"a hardware error line of the kernel came within {eng.KMSG_SETTLE_S} s of the load on all cores, and the "
                f"kernel reports such an error late: it may belong to that load")

    def not_tested(self, st, r):
        """The run did not test (the engine was killed without a stop request, or its storm could not start): repeat, at most
        MAX_NOT_TESTED times."""
        st["not_tested"] = st.get("not_tested", 0) + 1
        if st["not_tested"] > MAX_NOT_TESTED:
            st["note"] = f"the engine did not test {st['not_tested']} times in a row: {r.why}"
            raise Halt()
        self.save(st)
        self.log(f"NOT TESTED: {r.why}; the test is repeated ({st['not_tested']} of {MAX_NOT_TESTED})")
        self.restore(st)

    def co_changed(self, st, values):
        """Why the CO in effect is not `values` (they were lost during the test), or None."""
        got = self.smu.co_get_all(st["slots"])
        if got != list(values):
            return f"CO values changed during the test: {fmt(got)} instead of {fmt(values)}"
        return None

    def memory_suspect(self, st, r, what):
        """Why a failed test is not charged to a core: one flipped bit in a memory word is what the RAM path does; a core that
        is too low loses bytes or crashes, and what it flips shows as a machine check. The test is repeated. The second such
        error since the last start halts the series: with a memory that makes errors any crash may be the memory's as well."""
        if r.outcome is not eng.Outcome.FAIL:
            return None
        m = runlog.memory_error(r.why, r.log)
        if m is None or m["bits"] != 1:
            return None
        errs = st.setdefault("memory_errors", [])
        errs.append({"t": self.ctx.system.time(), "bit": m["bit"], "lane": m["lane"], "cpu": r.cpu, "during": what})
        new = errs[st.get("memory_errors_seen", 0):]
        where = f"bit {m['bit']}, data line {m['lane']}" + ("" if r.cpu is None else f", read on cpu {r.cpu}")
        self.log(f"MEMORY ERROR during {what}, charged to no core: one flipped bit in a memory word ({where}). That is the "
                 f"sign of the RAM path (memory, its voltages, the SoC voltage, the memory speed), not of a core. Test it with "
                 f"`sudo gratwanderung ram`. ({r.why})")
        if len(new) >= MEMORY_ERRORS_HALT:
            lanes = ", ".join(str(e["lane"]) for e in new)
            st["note"] = (f"the memory made {len(new)} one-bit errors during this series (data lines {lanes}): with it, no "
                          f"failure can be charged to a core for sure. Test the memory with `sudo gratwanderung ram` and "
                          f"fix what it finds first")
            self.save(st)
            raise Halt()
        return f"one flipped bit in a memory word ({where}): the RAM path, not a core"

    def counted(self, st, r, what, bad):
        """After a test: False when its result does not count (it is then repeated). bad: why it is invalid."""
        st["testing"] = None
        bad = bad or self.heat_doubt(st, r) or self.memory_suspect(st, r, what)
        if bad:
            self.ignored(st, what, bad)
            return False
        st["ignored"] = 0
        if r.outcome is eng.Outcome.NOT_TESTED:
            self.not_tested(st, r)
            return False
        st["not_tested"] = 0
        return True

    def ignored(self, st, what, why):
        """A result that does not count (suspend, lost values, a window not held): repeated, at most MAX_NOT_TESTED times in a
        row."""
        st["ignored"] = st.get("ignored", 0) + 1
        if st["ignored"] > MAX_NOT_TESTED:
            st["note"] = f"{st['ignored']} results in a row did not count: {why}"
            raise Halt()
        self.log(f"IGNORED {what}: {why}; the test is repeated")
        self.save(st)
        self.restore(st)


class SuspendWatch:
    """Started before a test; problem() says whether the machine slept during it."""

    def __init__(self, system):
        self.system = system
        self.start = system.suspended_seconds()

    def problem(self):
        slept = self.system.suspended_seconds() - self.start
        if slept > SUSPEND_LIMIT_S:
            return f"the machine was suspended for {slept:.0f} s during the test"
        return None


# ------------------------------------------------------------------ what a start by hand checks before it goes on


def check_same_machine(st, machine, sysfs, what, command):
    """The map of cores to SMU slots of a series holds only on the machine it started on."""
    why = machine_changed(st, machine.platform.name, ccd_groups(sysfs))
    if why:
        raise TuneError(f"the {what} was started on another machine ({why}), so its map of cores to SMU slots does not hold "
                        f"here. Start over: sudo gratwanderung-tune {command} --fresh. Nothing was changed.")


def check_conditions(ctx, st, smu, sysfs, a, what, log):
    """Before a start by hand goes on from the results in `st`, after check_same_machine(): (the CPU and the settings now,
    whether they differ from the ones in `st`: the caller accepts them). TuneError on another CPU of the same model."""
    why = changed_slots(smu, ccd_groups(sysfs), st["slots"])
    if why:
        raise TuneError(f"the {what} was started on another CPU ({why}), so its results do not hold here. Start over: "
                        f"{conditions.START_OVER}. Nothing was changed.")
    now = conditions.read(ctx.system, sysfs, smu)
    return now, conditions.at_start(st, now, a.same_cpu, what, log)


def check_resume(ctx, open_smu, st, a, machine, sysfs, what, command, log):
    """All of these checks for an unfinished series; nothing is changed. Returns (smu, other, accept). other: the settings are not
    the ones it was tested with. accept(st, log) records in the state what this start agrees to, None when that is nothing."""
    check_same_machine(st, machine, sysfs, what, command)
    hardware.refuse_notebook(machine)
    smu = open_smu(log)
    now, other = check_conditions(ctx, st, smu, sysfs, a, what, log)

    def accept(st, _log):
        conditions.accept(st, now)
    return smu, other, accept if other else None


def resume_runtime(ctx, kind, st, launch, *, what, edit=None, changed=False):
    """Resumes an unfinished runtime series. what: the series in the log; edit(st, log): the command's own options, applied to the
    state read again after the service stopped; changed: those options change the state."""
    store, log = ctx.store, ctx.log(kind)
    claim_series(store, kind)
    if not (st.get("note") or changed or store.stopping()) and ctx.systemd.is_active():
        # A restart of the service would end the test that runs, and it would begin again.
        log(f"the {what} is running: nothing to resume, and nothing was changed")
        return
    store.set_stop(False)
    if st.get("note") or changed:
        ctx.systemd.stop()      # stop the service first, or it would overwrite the edited state with its copy
        with ctx.lock:
            st = store.load(kind)
            if edit is not None:
                edit(st, log)
            st.pop("note", None)
            st["not_tested"] = st["ignored"] = 0
            st["memory_errors_seen"] = len(st.get("memory_errors") or [])     # the count begins again (MEMORY_ERRORS_HALT)
            store.save(kind, st)
    log(f"resuming the {what}")
    launch()
