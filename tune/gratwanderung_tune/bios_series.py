# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""BIOS-driven series: enter a value in the BIOS, test it, bisect, advise (docs/SEARCHES.md). VSOC and DRAM voltage are two
configurations of this one implementation.

They can only be set in the BIOS: there is no verified runtime command for VSOC, and the DIMM PMIC is programmed by the BIOS
before memory training and never written from Linux. After boot VSOC is read from the iGPU sensor (`vddnb`); without that
sensor, and for DRAM, the user enters the value. What the memory runs at (memory.py) is for the record and for warnings; a
result never depends on it. A freeze or crash during a test counts as a failure."""

import re
import statistics
import time
from dataclasses import dataclass

from . import options, runlog
from . import engine as eng
from . import memory as mem
from .context import Stopped
from .hardware import HWMON, VSOC_SENSOR, hwmon_input
from .install import BOOT_WAIT_S
from .runtime import MAX_NOT_TESTED, SuspendWatch, boot_log_hint, take_crash
from .state import TuneError, claim_series, read_value, series_running


@dataclass(frozen=True)
class BiosConfig:
    kind: str                  # state file and command name
    title: str
    first_step: int            # mV down after a pass while no failure is known
    up_after_fail: int         # mV above a failure while nothing has passed
    done_gap: int              # a pass and a failure this close: done
    margin: int                # advised above the lowest pass for daily use
    min_mv: int | None         # no advice below this
    max_mv: int | None         # no advice and no test above this (besides the starting value's own cap)
    input_min: int
    input_max: int
    example: str
    step_mv: int = 5           # BIOS setting step


SOC = BiosConfig(kind="soc", title="VSOC", first_step=20, up_after_fail=30, done_gap=10, margin=30,
                 min_mv=None, max_mv=1300, input_min=900, input_max=1400, example="1.18")
DRAM = BiosConfig(kind="dram", title="DRAM voltage", first_step=20, up_after_fail=40, done_gap=10, margin=30,
                  min_mv=1100, max_mv=None, input_min=1000, input_max=1700, example="1.30")
CONFIGS = {"soc": SOC, "dram": DRAM}

RAILS = {"vdd+vddq": "DRAM VDD and DRAM VDDQ (both the same value)",
         "vdd": "DRAM VDD (VDDQ unchanged)",
         "vddq": "DRAM VDDQ (VDD unchanged)"}

DEFAULT_MINUTES, DEFAULT_RAIL = 30.0, "vdd+vddq"         # of a new series

GPU_MIB = 1024              # iGPU buffers (system RAM, through the same memory controller)
VSOC_TABLE_TOLERANCE = 50   # mV between an entered VSOC and the SMU power table's reading before a warning
VSOC_SAMPLES = 15

# soc: (share, tag, phases, mix, iGPU mode, description). The mixed part runs first: every VSOC failure so far (1140 and
# 1150 mV) came in it.
SOC_SEGMENTS = (
    (0.3, "soc-mixed", None, None, "mixed", "mixed load with process storms"),
    (0.4, "soc-max", ("full",), "mem", "steady", "sustained maximum: all-core memory"),
    (0.3, "soc-jumps", None, "mem", "burst", "load jumps: memory on changing cores"),
)


@dataclass(frozen=True)
class Advice:
    text: str
    next_mv: int | None = None     # the value to set next; None when there is nothing more to test
    done: bool = False             # the series has its result (or cannot go on)
    daily_mv: int | None = None    # advised for daily use when done


def volts(mv):
    return f"{mv / 1000:.3f} V"


def round_step(mv, cfg):
    return int(round(mv / cfg.step_mv)) * cfg.step_mv


def cap(st, cfg):
    """No advice above this: the starting value, and for VSOC 1.30 V."""
    return min(st["start_mv"], cfg.max_mv) if cfg.max_mv else st["start_mv"]


def next_step(st, cfg):
    """The advice for this state. Pure: the state is not changed."""
    steps = st["steps"]
    passed = [s["mv"] for s in steps if s["ok"]]
    failed = [s["mv"] for s in steps if not s["ok"]]
    lo = min(passed) if passed else None
    hi = max(failed) if failed else None
    top = cap(st, cfg)
    if lo is not None and hi is not None and lo > hi:
        if lo - hi <= cfg.done_gap:
            daily = max(lo, min(lo + cfg.margin, top))
            return Advice(f"DONE: lowest pass {volts(lo)}, failure at {volts(hi)}. For daily use set {volts(daily)} "
                          f"(up to {cfg.margin} mV above the lowest pass: a {st['minutes']:g} min test does not catch "
                          f"rare errors{', and DDR5 needs more voltage when it is warmer' if cfg is DRAM else ''})"
                          + (", and confirm it with `sudo gratwanderung ram --duration 2h` at your normal DIMM "
                             "temperature" if cfg is DRAM else "") + ".", None, True, daily)
        nxt = round_step((lo + hi) / 2, cfg)
        if not hi < nxt < lo:
            nxt = lo - cfg.step_mv
        return Advice(f"Pass at {volts(lo)}, failure at {volts(hi)}. Next: set {volts(nxt)}.", nxt)
    if hi is not None:
        if lo is not None:
            return Advice(f"Failure at {volts(hi)} although {volts(lo)} (lower) passed: the result is not repeatable "
                          f"(temperature? other BIOS changes?). Check the settings, then start a new series with "
                          f"--fresh.", None, True)
        if hi >= st["start_mv"]:
            return Advice(f"Your starting value {volts(hi)} already FAILS: the system is not stable at your current "
                          f"settings. Fix that first, then start a new series with --fresh.", None, True)
        nxt = min(round_step(hi + cfg.up_after_fail, cfg), top)
        if nxt <= hi:
            return Advice(f"Failure at {volts(hi)}, and the series does not advise above {volts(top)}. Go back to "
                          f"your starting value {volts(st['start_mv'])}.", None, True)
        return Advice(f"Failure at {volts(hi)}. Next: set {volts(nxt)}.", nxt)
    if lo is not None:
        if cfg.min_mv is not None and lo <= cfg.min_mv:
            daily = max(lo, min(lo + cfg.margin, top))
            return Advice(f"{volts(lo)} passed. That is the lowest value the series tries ({volts(cfg.min_mv)}). "
                          f"For daily use set {volts(daily)} and confirm it with a long test.", None, True, daily)
        nxt = lo - cfg.first_step
        if cfg.min_mv is not None:
            nxt = max(cfg.min_mv, nxt)
        return Advice(f"{volts(lo)} passed. Next: set {volts(nxt)}.", nxt)
    return Advice(f"No step tested yet. The starting value {volts(st['start_mv'])} is tested first.", st["start_mv"])


def not_testable(st, cfg, mv):
    done = [s for s in st["steps"] if s["mv"] == mv]
    if done:
        return f"{volts(mv)} was already tested ({'pass' if done[-1]['ok'] else 'FAIL'})"
    failed = [s["mv"] for s in st["steps"] if not s["ok"]]
    if failed and mv < max(failed):
        return f"{volts(mv)} is below a value that already failed ({volts(max(failed))}): not tested"
    if mv > cap(st, cfg):
        return f"{volts(mv)} is above the series' limit {volts(cap(st, cfg))} (the starting value" + \
            (f" or {volts(cfg.max_mv)}" if cfg.max_mv else "") + "): not tested"
    return None


def parse_mv(v, cfg):
    mv = round(v * 1000)
    if not cfg.input_min <= mv <= cfg.input_max:
        raise TuneError(f"the {cfg.title} must be between {cfg.input_min / 1000:g} and {cfg.input_max / 1000:g} V (give volts, "
                        f"e.g. {cfg.example})")
    return mv


def mem_gib(avail_gib, reserve_gib=0.0):
    """CPU memory under test next to the iGPU load."""
    return round(max(1.0, min(22.0, avail_gib * 0.7 - reserve_gib * 1.5)), 1)


def read_vsoc(hwmon=HWMON, sleep=time.sleep):
    """Median of idle readings of the SoC rail (amdgpu `vddnb`), in mV; None without that sensor, or when it gave no
    reading (while the GPU resets the driver answers with an error)."""
    path = hwmon_input(*VSOC_SENSOR, hwmon)
    if path is None:
        return None
    vals = []
    for _ in range(VSOC_SAMPLES):
        try:
            vals.append(int(read_value(path)))
        except (OSError, ValueError):
            pass
        sleep(0.2)
    return int(statistics.median(vals)) if vals else None


def dmi_memory(system):
    """Configured memory speed, voltage and part numbers from the BIOS tables (SMBIOS type 17), for the record."""
    rc, out = system.run(["dmidecode", "-t", "17"], timeout=20)
    if rc != 0:
        return ""
    speeds = set(re.findall(r"Configured Memory Speed:\s*(.+)", out)) - {"Unknown"}
    vols = set(re.findall(r"Configured Voltage:\s*(.+)", out)) - {"Unknown"}
    parts = sorted({p.strip() for p in re.findall(r"Part Number:\s*(\S.*)", out)} - {"Unknown", "Not Specified"})
    return ", ".join(x for x in ("/".join(sorted(speeds)), "configured " + "/".join(sorted(vols)) if vols else "",
                                 "/".join(parts)) if x)


# ------------------------------------------------------------------ the service


class BiosSeries:
    """sensor: callable -> mV or None (VSOC only). co: object with current() -> values or None and apply_result() -> values
    (VSOC only, for --with-co and to log the CO in effect). memory: callable -> memory.Report, or None."""

    def __init__(self, cfg, ctx, engine, sensor=None, co=None, memory=None):
        self.cfg = cfg
        self.ctx = ctx
        self.engine = engine
        self.sensor = sensor
        self.co = co
        self.memory = memory
        self.log = ctx.log(cfg.kind)
        engine.note = self.log

    def load(self):
        return self.ctx.store.load(self.cfg.kind)

    def save(self, st):
        self.ctx.store.save(self.cfg.kind, st)

    def service(self):
        st = self.load()
        if st is None or st.get("phase") != "active":
            self.log(f"service: no {self.cfg.title} series to run")
            self.ctx.finish_service()
            return
        if self.ctx.store.stopping():
            self.log("service: STOP file present, not running")
            return
        self.account_crash(st)
        if self.finish_if_done(st):
            return
        mv, reading = self.current_value(st)
        if mv is None:
            return
        why = not_testable(st, self.cfg, mv)
        if why:
            st["pending"] = None
            self.save(st)
            self.log(f"{why}. {next_step(st, self.cfg).text}")
            return
        self.test(st, mv, reading)

    def account_crash(self, st):
        t = take_crash(st, self.ctx.system.boot_id())
        if t is None:
            return
        hint = boot_log_hint(self.ctx.system, self.log)
        st["steps"].append({"mv": t["mv"], "ok": False, "why": "machine crashed (reboot)" + hint, "t": self.ctx.system.time()})
        self.save(st)
        self.log(f"CRASH during the test at {volts(t['mv'])}: counted as a failure{hint}")

    def finish_if_done(self, st):
        adv = next_step(st, self.cfg)
        if not adv.done:
            return False
        st["phase"] = "done"
        st["result"] = adv.daily_mv
        st["pending"] = None
        self.save(st)
        self.log(f"series finished. {adv.text}")
        self.ctx.finish_service()
        return True

    def current_value(self, st):
        """(BIOS value in mV, sensor reading or None), or (None, None) when there is nothing to test now."""
        if st.get("sensor"):
            reading = self.sensor() if self.sensor else None
            if reading is None:
                self.log(f"the {self.cfg.title} sensor is gone (iGPU off?): stop, then start the series again with --fresh")
                return None, None
            mv = round_step(reading + st["offset"], self.cfg)
            if 0 < mv - cap(st, self.cfg) <= self.cfg.step_mv:
                mv = cap(st, self.cfg)      # a reading some mV higher than at the start rounds to the next step: still that value
            self.log(f"service start (boot {self.ctx.system.boot_id()[:8]}); {self.cfg.title} reads {reading} mV "
                     f"= BIOS {volts(mv)}")
            return mv, reading
        mv = st.get("pending")
        if mv is None:
            self.log(f"waiting for the BIOS value: after a BIOS change run "
                     f"`sudo gratwanderung-tune {self.cfg.kind} volts <value>`. {next_step(st, self.cfg).text}")
            return None, None
        self.log(f"service start (boot {self.ctx.system.boot_id()[:8]}); {self.cfg.title} {volts(mv)} as entered")
        return mv, None

    def run_test(self, st, mv):
        minutes = st["minutes"]
        self.vsoc_min = None                # the lowest SoC voltage of all parts; None without the sensor
        if self.cfg is DRAM:
            return self.engine.ram(minutes * 60, f"dram-{mv}")
        gpu = st.get("gpu", False)
        gib = mem_gib(self.ctx.system.mem_available_gib(), GPU_MIB / 1024 if gpu else 0)
        r = None
        for share, tag, phases, mix, gmode, part in SOC_SEGMENTS:
            what = part + (" + iGPU" if gpu else "")
            self.log(f"  part: {what} ({share * minutes:.0f} min, CPU memory under test {gib} GiB)")
            r = self.engine.cpu(minutes * 60 * share, f"{tag}-{mv}", phases=phases, mix=mix, mem=gib,
                                gpu=eng.GpuLoad(gmode, GPU_MIB) if gpu else None, ecc_fails=True)
            self.vsoc_min = min((x for x in (self.vsoc_min, runlog.vsoc_min(r.status)) if x is not None), default=None)
            if not r.passed:
                r.why = f"{r.why} ({what})"
                return r
        return r

    def co_text(self, st):
        if self.co is None:
            return None, "as set in the BIOS"
        if st.get("with_co"):
            values = self.co.apply_result()
            return values, f"CO search result {values}"
        values = self.co.current()
        return values, (f"from the BIOS {values}" if values else "as set in the BIOS")

    def memory_check(self, st, mv):
        """(one line on what the memory runs at, warnings). Stores the timings of the first step. A failed reading
        is no warning."""
        if self.memory is None:
            return "", []
        try:
            rep = self.memory()
        except Exception as e:      # noqa: BLE001 - a reading must never stop a series
            self.log(f"memory settings not read: {e}")
            return "", []
        warnings = []
        fp = mem.fingerprint(rep)
        if fp and not st.get("memory"):
            st["memory"] = fp
        changed = mem.fingerprint_changes(st["memory"], fp) if fp else []
        if changed:
            warnings.append("the memory settings changed since the series started (" + ", ".join(changed[:6])
                            + (", ..." if len(changed) > 6 else "") + "): results before and after do not belong together; a "
                            "new series: start --fresh")
        if self.cfg is DRAM:
            warnings += [f"{w}: check the BIOS; this step is recorded as {volts(mv)}"
                         for w in mem.dram_mismatch(rep, st["rail"], mv)]
        elif (not st.get("sensor") and rep.power is not None and rep.power.trusted and rep.power.vsoc_mv
              and abs(rep.power.vsoc_mv - mv) > VSOC_TABLE_TOLERANCE):
            warnings.append(f"the SMU power table reads VSOC {volts(rep.power.vsoc_mv)}, entered was {volts(mv)}: check the "
                            f"BIOS; this step is recorded as {volts(mv)}")
        return mem.summary(rep), warnings

    def test(self, st, mv, reading):
        """With --with-co the CO search result is applied for this step only, and back to 0 after it."""
        try:
            self.run_step(st, mv, reading)
        finally:
            if self.co is not None and st.get("with_co"):
                self.release_co()

    def release_co(self):
        try:
            wrote = self.co.release()
        except Exception as e:      # noqa: BLE001 - logged; a reboot brings the BIOS values back as well
            self.log(f"could not set CO back to 0 ({e}); reboot to get the BIOS values back")
            return
        if wrote:
            self.log("CO back to 0 (the BIOS values) after the test")

    def run_step(self, st, mv, reading):
        cfg = self.cfg
        if self.co is not None and st.get("with_co"):
            # saved (with fsync) before the CO write: a CO the VSOC under test cannot hold crashes the machine at once, and
            # that crash is charged to this step at the next boot
            st["testing"] = {"mv": mv, "boot": self.ctx.system.boot_id(), "t": self.ctx.system.time()}
            self.save(st)
        try:
            co_now, co_txt = self.co_text(st) if cfg is SOC else (None, "")
        except Exception:
            st["testing"] = None    # nothing was tested (no CO result to apply, an SMU error): no crash either
            self.save(st)
            raise
        dmi = dmi_memory(self.ctx.system) if cfg is DRAM else ""
        mem_txt, warnings = self.memory_check(st, mv)
        r = None
        for attempt in range(MAX_NOT_TESTED + 1):
            st["testing"] = {"mv": mv, "boot": self.ctx.system.boot_id(), "t": self.ctx.system.time()}
            self.save(st)
            what = RAILS[st["rail"]] if cfg is DRAM else cfg.title
            self.log(f"TEST {what} = {volts(mv)} for {st['minutes']:g} min"
                     + (f" (memory: {', '.join(x for x in (mem_txt, dmi) if x) or '?'})" if cfg is DRAM else
                        f" (iGPU load {'on' if st.get('gpu') else 'off'}, CO {co_txt}"
                        + (f", memory: {mem_txt}" if mem_txt else "") + ")"))
            for w in warnings:
                self.log(f"WARNING: {w}")
            watch = SuspendWatch(self.ctx.system)
            try:
                r = self.run_test(st, mv)
            except Stopped as e:
                st["testing"] = None
                self.save(st)
                self.log(f"interrupted ({e}); the value is tested again at the next start")
                return
            except eng.EngineError as e:
                st["testing"] = None
                st["note"] = str(e)         # `status` says why the series stands still (a DIMM too hot, no engine)
                self.save(st)
                self.log(f"NOT TESTED: {e}")
                raise TuneError(str(e)) from e
            except Exception:
                st["testing"] = None        # the tool failed, not the machine: the next start must not count a crash
                self.save(st)
                raise
            st["testing"] = None
            bad = watch.problem()
            if not bad and co_now is not None and self.co.current() != co_now:
                bad = "the CO values changed during the test"
            if bad:
                self.save(st)
                self.log(f"IGNORED: {bad}; the value is tested again at the next start")
                return
            if r.outcome is not eng.Outcome.NOT_TESTED:
                break
            self.save(st)
            self.log(f"NOT TESTED: {r.why}; the test is repeated ({attempt + 1} of {MAX_NOT_TESTED})")
        else:
            st["note"] = f"the engine was killed {MAX_NOT_TESTED + 1} times without a stop request (out of memory?)"
            self.save(st)
            self.log(f"{st['note']}: fix that, then restart the step (`{cfg.kind} start`)")
            return
        dmax = runlog.dimm_max(r.status)
        measured = {"sensor_mv": reading, "co": co_now, "dimm_max": dmax, "vsoc_min": self.vsoc_min, "dmi": dmi or None,
                    "memory": mem_txt or None, "warnings": warnings or None}
        step = {"mv": mv, "ok": r.passed, "why": failure_text(r), "t": self.ctx.system.time(),
                "minutes": st["minutes"], **{name: v for name, v in measured.items() if v is not None}}
        st["steps"].append(step)
        st["pending"] = None
        st.pop("note", None)
        self.save(st)
        adv = next_step(st, cfg)
        self.log(f"{'PASS' if r.passed else 'FAIL'} {volts(mv)}" + (f": {step['why']}" if step["why"] else "")
                 + (f" (DIMM max {dmax:.1f} °C)" if dmax is not None else "")
                 + (f" (sensor at the lowest {volts(self.vsoc_min)})" if self.vsoc_min is not None else "") + f". {adv.text}")
        self.finish_if_done(st)


def failure_text(r):
    """Why a step failed (None: it passed), with the errors by kind and by test when the RAM test counted them."""
    ram = (r.status or {}).get("ram")
    if r.passed or not isinstance(ram, dict):
        return r.why
    by_test = ", ".join(f"{k} {v}" for k, v in (ram.get("by_test") or {}).items())
    return (f"{r.why} (errors {runlog.errors_total(r.status)}: transient {ram.get('transient', 0)}, "
            f"persistent {ram.get('persistent', 0)}" + (f"; by test: {by_test}" if by_test else "") + ")")


# ------------------------------------------------------------------ commands


def new_series(ctx, cfg, a, mv, minutes, sensor, gpu_usable, log):
    """The state of a new series that starts at mv."""
    st = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": "active", "start_mv": mv,
          "minutes": minutes, "steps": [], "testing": None, "pending": mv, "not_tested": 0}
    if cfg is DRAM:
        st["rail"] = a.rail or DEFAULT_RAIL
        log(f"new DRAM voltage series: {RAILS[st['rail']]}, starting at {volts(mv)}, {minutes:g} min per step "
            f"(memory: {dmi_memory(ctx.system) or '?'})")
        return st
    reading = sensor() if sensor else None
    gpu = not a.no_gpu and (gpu_usable() if gpu_usable else False)
    st.update(sensor=reading is not None, with_co=a.with_co, gpu=gpu)
    if reading is None:
        log(f"no VSOC sensor: values are entered by hand (BIOS {volts(mv)} now)")
    else:
        st.update(offset=mv - reading, pending=None)
        log(f"VSOC sensor reads {reading} mV at BIOS {volts(mv)}: offset {st['offset']:+d} mV")
    log(f"new VSOC series: {minutes:g} min per step, CO {'from the CO search' if a.with_co else 'as set in the BIOS'}"
        f", iGPU load {'on' if gpu else 'off'}")
    return st


def start(ctx, cfg, a, launch, sensor=None, gpu_usable=None, co_gate=None):
    """`soc start` / `dram start`: a new series (with --volts), or continue the existing one. Everything is checked before
    the running service is stopped; the state is read again after the stop, so a result the service saved meanwhile is kept.
    co_gate() raises when --with-co may not write the CO here."""
    store = ctx.store
    log = ctx.log(cfg.kind)
    try:
        st = store.load(cfg.kind)
    except TuneError:
        if not a.fresh:
            raise
        st = None
    new = st is None or a.fresh
    if not new:
        if st.get("phase") == "done":
            raise TuneError(f"the {cfg.title} series is finished: {next_step(st, cfg).text} "
                            f"A new series: start --fresh --volts <BIOS value now>")
        options.refuse_changes(f"{cfg.title} series", f"{cfg.kind} start --fresh --volts V", {
            "--minutes": a.minutes not in (None, st["minutes"]),
            **({"--with-co": a.with_co and not st["with_co"], "--no-gpu": a.no_gpu and st["gpu"]} if cfg is SOC else
               {"--rail": a.rail not in (None, st["rail"])})})
    minutes = DEFAULT_MINUTES if a.minutes is None else a.minutes
    if minutes < 1:
        raise TuneError("--minutes must be 1 or more")
    mv = None
    if new:
        if a.volts is None:
            raise TuneError(f"give the {cfg.title} set in the BIOS right now, e.g. --volts {cfg.example}")
        mv = parse_mv(a.volts, cfg)
        if cfg.max_mv and mv > cfg.max_mv:
            raise TuneError(f"{volts(mv)} is above {volts(cfg.max_mv)}; the {cfg.title} series does not test or "
                            f"advise above that. Set a lower value in the BIOS first.")
    elif a.volts is not None:
        if st.get("sensor"):
            raise TuneError("this series reads VSOC from the sensor; no need to give --volts (or start with --fresh)")
        mv = parse_mv(a.volts, cfg)
    if cfg is SOC and co_gate is not None and (a.with_co if new else st.get("with_co")):
        co_gate()
    claim_series(store, cfg.kind)
    ctx.systemd.stop()      # a running test must not overwrite the state written below when it exits
    if new:
        st = new_series(ctx, cfg, a, mv, minutes, sensor, gpu_usable, log)
        path = store.archive(cfg.kind)
        if path:
            log(f"the earlier {cfg.title} series is kept as {path}")
        store.save(cfg.kind, st, new=True)
    else:
        with ctx.lock:
            st = store.load(cfg.kind)
            st["phase"] = "active"
            st.pop("note", None)
            if mv is not None:
                st["pending"] = mv
            store.save(cfg.kind, st)
        log(f"continuing the {cfg.title} series")
    store.set_stop(False)
    launch()
    return st


def enter_volts(ctx, cfg, value, launch):
    """`soc volts` / `dram volts`: the value now set in the BIOS (default: the advised one); starts its test."""
    store = ctx.store
    st = store.load(cfg.kind)
    if not st or st.get("phase") != "active":
        raise TuneError(f"no active {cfg.title} series: sudo gratwanderung-tune {cfg.kind} start --volts <BIOS value now>")
    if st.get("sensor"):
        raise TuneError("this machine reads VSOC from its sensor; no need to enter it (the test starts after boot)")
    if value is None:
        adv = next_step(st, cfg)
        if adv.next_mv is None:
            raise TuneError(f"no advised value: give the value you set, e.g. {cfg.kind} volts {cfg.example}\n{adv.text}")
        mv = adv.next_mv
    else:
        mv = parse_mv(value, cfg)
    if mv > cap(st, cfg):
        raise TuneError(f"{volts(mv)} is above the series' limit {volts(cap(st, cfg))}: not tested")
    claim_series(store, cfg.kind)
    ctx.systemd.stop()
    with ctx.lock:
        st = store.load(cfg.kind)
        st["pending"] = mv
        store.save(cfg.kind, st)
    store.set_stop(False)
    ctx.log(cfg.kind)(f"value entered: {volts(mv)}; the test starts now")
    launch()
    return mv


def enter_fail(ctx, cfg, value):
    """`dram fail` / `soc fail`: a value that did not boot or train."""
    store = ctx.store
    st = store.load(cfg.kind)
    if not st or st.get("phase") != "active":
        raise TuneError(f"no active {cfg.title} series")
    mv = parse_mv(value, cfg)
    if mv > cap(st, cfg):
        raise TuneError(f"{volts(mv)} is above the series' limit {volts(cap(st, cfg))}")
    passed = [s["mv"] for s in st["steps"] if s["ok"]]
    if passed and mv >= min(passed):
        raise TuneError(f"{volts(min(passed))} passed, so {volts(mv)} should boot; if it really did not, the settings "
                        f"changed: start a new series with --fresh")
    other = store.active()
    if other and other != cfg.kind and not store.stopping() and series_running(other, store.load(other)):
        raise TuneError(f"a {other} series is running; stop it first (sudo gratwanderung-tune stop). Nothing was changed.")
    mine = other == cfg.kind            # the service is this series' only then: another one's is left alone
    if mine:
        ctx.systemd.stop()  # a running test must not overwrite this entry with its older copy of the state
    with ctx.lock:
        st = store.load(cfg.kind)
        st["steps"].append({"mv": mv, "ok": False, "why": "did not boot / memory training failed (entered by hand)",
                            "t": ctx.system.time()})
        st["pending"] = None
        st["testing"] = None
        adv = next_step(st, cfg)
        if adv.done:
            st["phase"] = "done"
            st["result"] = adv.daily_mv
        store.save(cfg.kind, st)
    ctx.log(cfg.kind)(f"FAIL {volts(mv)} entered by hand (did not boot). {adv.text}")
    if adv.done and mine:
        ctx.finish_service()
    return adv


def status_lines(st, cfg, boot_id):
    if cfg is DRAM:
        head = f"DRAM voltage series ({st['phase']}) started {st['created']}: {RAILS[st['rail']]}"
    else:
        how = "entered by hand" if not st.get("sensor") else f"from the sensor (BIOS = sensor {st['offset']:+d} mV)"
        head = (f"VSOC series ({st['phase']}) started {st['created']}: CO during tests "
                f"{'from the CO search' if st.get('with_co') else 'as set in the BIOS'}, iGPU load "
                f"{'on' if st.get('gpu') else 'off'}, VSOC {how}")
    out = [head + f", start {volts(st['start_mv'])}, {st['minutes']:g} min per step"
           + (f"   note: {st['note']}" if st.get("note") else ""), ""]
    for s in sorted(st["steps"], key=lambda s: -s["mv"]):
        out.append(f"  {volts(s['mv'])}  {'pass' if s['ok'] else 'FAIL'}  {time.strftime('%m-%d %H:%M', time.localtime(s['t']))}"
                   + (f"  DIMM max {s['dimm_max']:.1f} °C" if s.get("dimm_max") is not None else "")
                   + (f"  sensor min {volts(s['vsoc_min'])}" if s.get("vsoc_min") is not None else "")
                   + (f"  {s['why']}" if s.get("why") else ""))
        out += [f"           WARNING: {w}" for w in s.get("warnings", ())]
    t = st.get("testing")
    if t:
        stale = t.get("boot") != boot_id
        out.append(f"  {volts(t['mv'])}  " + ("crashed (counted at the next service start)" if stale else
                                             f"testing since {time.strftime('%H:%M', time.localtime(t['t']))}"))
    elif st.get("pending") is not None and st["phase"] == "active":
        out.append(f"  {volts(st['pending'])}  entered, waiting for its test")
    adv = next_step(st, cfg)
    out.append("")
    if st["phase"] == "done":
        out.append(adv.text)
    else:
        out.append(adv.text + (f" Then: sudo gratwanderung-tune {cfg.kind} volts" if not st.get("sensor") and adv.next_mv
                               else f" Then reboot; the test starts {BOOT_WAIT_S} s after boot." if adv.next_mv else ""))
    return out
