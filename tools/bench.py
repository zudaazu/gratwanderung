#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""bench.py: the intensity numbers of the stress engine, as Markdown tables.

Measures units/s per kernel (all threads, one run per work mix), processes/s of the process storm
(all CPUs, and on the threads of one core as the CO search runs it) and GB/s of the RAM test.
docs/dev/PERFORMANCE.md says how to compare two versions with it.

    tools/bench.py ./gratwanderung

Needs an idle machine: it starts only below a load average of 1, waits before every run until all
processes together use less than half a CPU, and repeats a run that other processes disturbed.
No root. Takes about 20 minutes with the default 3 runs.
"""
import argparse
import fcntl
import os
import pty
import re
import statistics
import struct
import subprocess
import sys
import termios
import time

MIXES = ["heavy", "gemm", "fma", "eigen", "isa", "mem", "light", "int", "ntt", "fft", "bigmul", "fftdram"]
MEM_MIX_GIB = 4                   # the mem mix needs memory under test; all other mixes run with --mem 0
# The storms that are measured: (seed, processes at a time, busy threads, work mix of the busy threads).
# The engine gets the parameters with --storm; its random numbers are then drawn in a frozen order, so the same
# seed starts the same processes in the same order in every version.
STORMS = [(6, 13, 1, "fma"), (3, 36, 0, "heavy")]           # on 12 threads
CORE_STORMS = [(2, 3, 0, "gemm"), (3, 6, 1, "heavy")]       # on the threads of one core (two with SMT)
CPU_S, STORM_S, RAM_S = 10, 30, 30
PARTS = ("cpu", "storm", "core", "ram", "display")


def threads_of_core(cpu=4):
    """The CPUs of the core of CPU `cpu`, as --cpus takes them: 4,10 on 6 cores with SMT, 4,12 on 8, 4 without SMT."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            return f.read().strip()
    except OSError:
        return "4,10"


def engine(binary, test, duration, seed, cpus=None, phase=None, mix=None, mem=None, storm=None):
    """The command for one run, and the same as text for the table headings."""
    cmd = [binary, test] + (["--cpus", cpus] if cpus else []) + (["--phases", phase] if phase else [])
    cmd += (["--storm", storm] if storm else []) + (["--mix", mix] if mix else []) + ["--plain"]
    cmd += (["--mem", str(mem)] if mem is not None else []) + ["--duration", f"{duration}s", "--seed", str(seed)]
    shown = [x for x in cmd[1:] if x != "--plain"]
    text = " ".join(shown[:shown.index("--seed")])
    return cmd, text.replace(f"--mix {mix}", "--mix X") if mix else text


def cpu_ticks():
    """(all, idle) jiffies of the whole machine since boot."""
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:9]]
    return sum(v), v[3] + v[4]           # idle + iowait


def busy_cpus(seconds=2.0):
    """CPUs' worth of work the whole machine did during the next `seconds`."""
    a_all, a_idle = cpu_ticks()
    time.sleep(seconds)
    b_all, b_idle = cpu_ticks()
    return ((b_all - a_all) - (b_idle - a_idle)) / os.sysconf("SC_CLK_TCK") / seconds


def wait_idle():
    """Returns when all processes together used less than half a CPU for 2 s. Gives up after an hour."""
    for i in range(1800):
        if busy_cpus() < 0.5:
            return
        if i % 30 == 0:
            print("  (machine is busy, waiting)", file=sys.stderr)
    sys.exit("the machine did not become idle within an hour: no numbers taken")


def run(cmd, log, start=None):
    """Runs the engine and returns its log lines. A run during which other processes used more than 0.3 CPUs
    is thrown away and repeated: its numbers would be wrong. `start(cmd)` returns the exit code and the error text."""
    for _ in range(10):
        wait_idle()
        if os.path.exists(log):
            os.unlink(log)
        t0, (all0, idle0), own0 = time.monotonic(), cpu_ticks(), os.times()
        code, err = (start or start_plain)(cmd + ["--log", log])
        wall, (all1, idle1), own1 = time.monotonic() - t0, cpu_ticks(), os.times()
        if code != 0:
            sys.exit(f"{' '.join(cmd)}: exit code {code}\n{err}")
        machine = ((all1 - all0) - (idle1 - idle0)) / os.sysconf("SC_CLK_TCK")
        engine = (own1.children_user - own0.children_user) + (own1.children_system - own0.children_system)
        foreign = (machine - engine) / wall
        if foreign < 0.3:
            with open(log) as f:
                return f.read().splitlines()
        print(f"  (other processes used {foreign:.1f} CPUs during a run: repeating it)", file=sys.stderr)
    sys.exit("other processes kept disturbing the runs: no numbers taken")


def start_plain(cmd):
    r = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return r.returncode, r.stderr


def start_on_terminal(cmd):
    """On a pseudo-terminal of 120 x 40, so the engine shows its full-screen display."""
    pid, fd = pty.fork()
    if pid == 0:
        try:
            os.environ["TERM"] = "xterm"
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
            os.execv(cmd[0], cmd)
        finally:
            os._exit(127)
    try:
        while os.read(fd, 65536):
            pass
    except OSError:
        pass                                     # the terminal closes when the engine ends
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    os.close(fd)
    return code, "(on a terminal)"


def bench_display(binary, runs, out):
    """Does the full-screen display cost throughput? The same run with --plain and on a terminal."""
    print(f"### Display: units/s, `{engine(binary, 'cpu', CPU_S, 1, phase='full', mix='gemm', mem=0)[1]}`\n")
    cmd = [c for c in engine(binary, "cpu", CPU_S, 1, phase="full", mix="gemm", mem=0)[0] if c != "--plain"]
    values = {"--plain": [], "full-screen display": []}
    for i in range(runs):                        # alternating, so a drift of the machine hits both alike
        for name in values:
            lines = run(cmd + ["--plain"], f"{out}/ui-plain-{i}.log") if name == "--plain" else \
                run(cmd, f"{out}/ui-display-{i}.log", start_on_terminal)
            values[name].append(int(re.search(r" gemm=(\d+)", last(lines, "DONE")).group(1)) / CPU_S)
    plain, shown = statistics.median(values["--plain"]), statistics.median(values["full-screen display"])
    print("| output | gemm units/s |")
    print("|---|---|")
    for name, v in values.items():
        print(f"| {name} | {spread(v)} |")
    print(f"\nDifference: {100 * (shown - plain) / plain:+.2f} %\n")


def spread(values, fmt="{:.0f}"):
    """median (lowest–highest)"""
    med = fmt.format(statistics.median(values))
    return med if len(values) == 1 else f"{med} ({fmt.format(min(values))}–{fmt.format(max(values))})"


def last(lines, word):
    hit = [ln for ln in lines if f" {word}" in ln]
    if not hit:
        sys.exit(f"no {word} line in the log")
    return hit[-1]


def bench_cpu(binary, runs, out):
    print(f"### Compute kernels: units/s, all threads, `{engine(binary, 'cpu', CPU_S, 1, phase='full', mix='X', mem=0)[1]}`\n")
    table, names = {}, []
    for mix in MIXES:
        mem = MEM_MIX_GIB if mix == "mem" else 0
        for i in range(runs):
            lines = run(engine(binary, "cpu", CPU_S, 1, phase="full", mix=mix, mem=mem)[0], f"{out}/cpu-{mix}-{i}.log")
            units = dict(re.findall(r" (\w+)=(\d+)", last(lines, "DONE").split("units:")[1]))
            names = list(units)
            hb = [int(m.group(1)) for ln in lines if (m := re.search(r" HB .*units/s=(\d+)", ln))]
            row = table.setdefault(mix, {"hb": [], **{k: [] for k in units}})
            row["hb"].append(statistics.median(hb[1:-1]))
            for k, v in units.items():
                row[k].append(int(v) / CPU_S)
    names = [k for k in names if any(sum(table[m][k]) for m in MIXES)]
    print("| mix | units/s (median second) | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for mix in MIXES:
        cells = [spread(table[mix][k]) if sum(table[mix][k]) else "–" for k in names]
        print(f"| {mix} | {spread(table[mix]['hb'])} | " + " | ".join(cells) + " |")
    print(f"\nKernel columns: units of that kernel in the run / {CPU_S} s. Runs per value: {runs}; median (lowest–highest).")
    print(f"The mem mix runs with `--mem {MEM_MIX_GIB}` (70 % memory units of 1 MiB, 30 % gemm).\n")


def bench_storm(binary, runs, out, core):
    where = "on one core" if core else "on all CPUs"
    mem = 1 if core else 0
    shown = engine(binary, "cpu", STORM_S, 1, core, "storm", mix="M", mem=mem, storm="N,B")[1].replace("--mix X", "--mix M")
    print(f"### Process storm {where}: processes/s, `{shown}`\n")
    print("| seed | storm | processes/s |")
    print("|---|---|---|")
    for kind in ("", ",short"):
        for seed, conc, bg, mix in (CORE_STORMS if core else STORMS):
            rates, phases = [], []
            for i in range(runs):
                cmd = engine(binary, "cpu", STORM_S, seed, core, "storm", mix=mix, mem=mem, storm=f"{conc},{bg}{kind}")[0]
                lines = run(cmd, f"{out}/storm-{'core' if core else 'all'}-{seed}{kind.replace(',', '-')}-{i}.log")
                rates.append(int(re.search(r"processes=(\d+)", last(lines, "DONE")).group(1)) / STORM_S)
                phases = [f"{m.group(1)} {m.group(2)} at a time, {m.group(3)} threads busy, mix {m.group(4)}" for ln in lines
                          if (m := re.search(r"PHASE storm \((\d+) ((?:very )?short).*?(\d+) pinned.*mix=(\w+)", ln))]
            print(f"| {seed} | {'; then '.join(phases)} | {spread(rates)} |")
    print()


def bench_ram(binary, runs, out):
    print(f"### RAM test: GB/s, `{engine(binary, 'ram', RAM_S, 1, mem=8)[1]}`, not root\n")
    total, ops = [], {}
    for i in range(runs):
        lines = run(engine(binary, "ram", RAM_S, 1, mem=8)[0], f"{out}/ram-{i}.log")
        hb = [float(m.group(1)) for ln in lines if (m := re.search(r" HB +([\d.]+) GB/s", ln))]
        total.append(statistics.median(hb[1:-1]))
        for name, share, speed in re.findall(r" (\w+) (\d+)% ([\d.]+)GB/s", last(lines, "time share")):
            ops.setdefault(name, ([], []))
            ops[name][0].append(float(share))
            ops[name][1].append(float(speed))
    print("| | GB/s | share of time, % |")
    print("|---|---|---|")
    print(f"| all operations (median second) | {spread(total, '{:.1f}')} | 100 |")
    for name, (share, speed) in ops.items():
        print(f"| {name} | {spread(speed, '{:.1f}')} | {spread(share)} |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("binary")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="cpu,storm,core,ram", help="parts to run (default: cpu,storm,core,ram; also: display)")
    ap.add_argument("--mixes", help="work mixes of the cpu part, separated by commas (default: all)")
    ap.add_argument("--core", default=threads_of_core(),
                    help="CPU list of the one-core storm (default: the threads of core 4, here %(default)s)")
    ap.add_argument("--out", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "gratwanderung-bench"),
                    help="folder for the logs of the runs")
    a = ap.parse_args()
    parts = a.only.split(",")
    if unknown := [p for p in parts if p not in PARTS]:
        ap.error(f"--only: no part {', '.join(unknown)} (the parts: {', '.join(PARTS)})")
    binary = os.path.abspath(os.path.expanduser(a.binary))
    for i in range(360):                     # the 1-minute load also remembers an earlier run of this script
        if os.getloadavg()[0] < 1:
            break
        if i % 6 == 0:
            print(f"  (load average {os.getloadavg()[0]:.2f}, waiting for it to fall below 1)", file=sys.stderr)
        time.sleep(10)
    else:
        sys.exit("load average stays above 1: numbers taken under load are worthless, try again on an idle machine")
    os.makedirs(a.out, exist_ok=True)
    if a.mixes:
        MIXES[:] = a.mixes.split(",")
    if "cpu" in parts:
        bench_cpu(binary, a.runs, a.out)
    if "storm" in parts:
        bench_storm(binary, a.runs, a.out, None)
    if "core" in parts:
        bench_storm(binary, a.runs, a.out, a.core)
    if "ram" in parts:
        bench_ram(binary, a.runs, a.out)
    if "display" in parts:
        bench_display(binary, a.runs, a.out)


if __name__ == "__main__":
    main()
