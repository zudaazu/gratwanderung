# Performance: measuring the intensity of the engine

For developers. Intensity is what this program is for: a change that makes the engine do less work per
second makes it a weaker test, even when every test still passes. This document says how to measure it
and what counts as a drop.

## The rule

A change must not lower any of these numbers by more than **3 %** against the code before it, measured
on the same machine in the same session:

- units/s of each compute kernel mix (all threads),
- processes/s of the process storm, on all CPUs and on the threads of one core,
- GB/s and finished cycles of the RAM test.

If a number drops by more than that, find the cause before the change goes in. Do not widen the
tolerance, and do not change a measurement so that it gives the old number again.

## How to measure

```
tools/bench.py ./gratwanderung                         # all parts but display, 3 runs each, about 20 minutes
tools/bench.py --only cpu --mixes heavy,eigen ./gratwanderung
tools/bench.py --only display ./gratwanderung          # --plain against the full-screen display
```

`tools/bench.py` runs the engine with fixed seeds and prints Markdown tables: median (lowest–highest) of
the runs. It needs no root. Parts: `cpu` (one run per work mix), `storm` (process storm on all CPUs),
`core` (process storm on the threads of one core, as the CO search runs it: core 4 by default, `--core`
takes another CPU list), `ram`, and `display`. `--runs`, `--out` (the folder for the logs of the runs) and `--help` give the
rest.

To compare two versions, build both (for example in two work trees, both with `make STATIC=1`), and run
the script on both in the same session, one after the other, on an idle machine. A number measured on
another day is no reference: the RAM test's random and stride operations, for one, change by 6 to 10 %
with the share of memory the kernel backs with huge pages, and that share changes with uptime.

### An idle machine

The numbers are worthless when anything else runs. The script helps: it starts only below a load average
of 1, waits before every run until all processes together use less than half a CPU, and repeats a run
during which other processes used more than 0.3 CPUs. It cannot see everything:

- **clangd** (and other language servers) re-index after every edited C++ file and take CPU time for
  about a minute. Do not edit or compile while a benchmark runs.
- Close browsers, builds, indexers and other sessions that may use the machine. Check `/proc/stat` (or
  `top`) yourself before you start: the load average lags.
- Use the same power settings for both versions (cpufreq governor, EPP, boost, the BIOS settings).

### When the storm rate changes

With `--storm N,B` (a hidden option of the engine: N processes at a time, B busy threads) and only the
storm phase, the run is one single storm and its random numbers are drawn in a frozen order: the same seed
starts the same processes in the same order in every version. That is what the storm rows of the script
use, so they stay comparable across versions. The kernels of the storm processes are part of that: such a
run draws them from the kernels there were when the order was frozen (`Storm::spawn_random_child`), and
its mix, when `--mix` gives none, from the table of then. A kernel added later runs in the storms of every
other run, and has its own row in the kernel table.

With these parameters the number of processes per second is set by how long the children run (2 to
300 ms each for the classic storm), not by how fast a process starts. So if processes/s changes without
a reason in the code, the children do different work: time a single storm child of both builds, and
compare their machine code (`objdump -d --no-show-raw-insn` of `build/storm.o` and of the kernels the
child runs). The compiler has changed what a child does before, after a source file was split.

### Notes from earlier measurements

- The `eigen` mix varies by 1 to 2 % between runs. Compare its median over several rounds, side by side.
- Workers and storm processes run at the priority the program was started with. Running the workers at
  nice 19 cost the one-core storm 6 % of its processes per second, and let any other load take the CPUs.
- The build settings `-march=znver4` (instead of the CPU's own target) and static linking cost the
  `eigen` mix about 3 %, and changed no other number by more than 1 %. The release is built that way.
  Measure the build you ship.
- The full-screen display costs nothing measurable (`--only display`, the acceptance is less than 1 %).
- The march and random operations of the RAM test write with non-temporal stores, straight to the DIMM.
  Against writes through the cache, march is about 4 % slower and random about 5 % faster. The hidden
  option `--ram-writes` switches between the two forms for such a comparison.
- The storm rows do not show everything a storm process does. On all CPUs the processes wait for the memory, so
  a slower loop in them hardly changes the rate: a build whose processes checked their fresh memory 29 % slower
  (4.0 clock cycles a word instead of 3.1) lost 1 % in these rows, and a single process alone took 11 % longer.
  The cause was the place of the loop's closing branch, across two cache lines, after code around the loop had
  changed. Since then both memory loops are functions of their own at the start of a cache line
  (`fresh_memory_write`, `fresh_memory_check` in `src/storm.cpp`). When a storm process changes, time one alone
  on both builds, in turn, 10 times or more: `perf stat -e task-clock:u,cycles:u,instructions:u taskset -c 2
  ./gratwanderung child 2 0 256 0 -1 0 -1` (kernel 2 = `scalar`, 0 ms, 256 MiB, a reference of 0: it ends with exit
  code 42 after its memory and one unit, which is fine for the timing).
- The operations of the RAM test come in two sets of speeds from one start of the program to the next, with
  the same binary, 100 % huge pages and the same total (61.1 to 61.6 GB/s): mirror 63.5, random 65, stride 51
  GB/s in one start, mirror 70, random 60, stride 48 in another. A build with the same machine code in the RAM
  test (`objdump -d` of `memtest.o` and `ram_test.o`) showed both. So compare the total of all operations and
  the finished cycles, and take a difference in one operation only from several starts of both builds in turn.

## Reference numbers

There is no table of absolute numbers here: they hold for one machine, one kernel and one day. A change is judged by the old and
the new build, measured in the same session. `tools/release-build.sh` makes the build to measure: GCC 16 and Eigen 5, static, in a
pinned container.
