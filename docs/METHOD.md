# Method: what the tests do

Gratwanderung stresses a Zen 4 or Zen 5 CPU and its DDR5 memory as hard and as varied as it can, checks every result, and
writes down what it was doing every second. The searches built on these tests are in [SEARCHES.md](SEARCHES.md).

## Principles

- **Every unit of work is checked.** A compute kernel returns a checksum of the exact bit patterns of its results and is
  compared with a reference computed at the start on two different cores. Memory is written with patterns that depend only on
  the address, so any word can be checked at any time.
- **Idle means idle.** A worker thread with nothing to do sleeps in the kernel, so its core drops into deep C-states. Load
  steps then go from real idle to full boost, where a marginal core fails.
- **The log survives a freeze.** Every line is synced to disk. After a reset the last lines show the phase, the temperatures and
  the time.
- **Errors name their CPU**, the kernel or memory check, and the values, whenever that is known.

## The CPU test (`gratwanderung cpu`)

One worker thread is pinned to each logical CPU. A controller thread plays **phases**: it tells the workers when to run and when
to sleep, in slices of 10 to 30 seconds. A **work mix** decides which kernels the busy workers run.

### Phases

| Phase | What happens | Weight |
|---|---|---|
| `single` | One core at a time (one or both threads), steady or toggling with a period of 1 ms to 1 s: the highest clock and lowest voltage a core sees | 3 |
| `storm` | Short-lived processes on all CPUs, from 2 in all up to 3 per thread at a time, with up to half of the workers busy too | 3 |
| `corestorm` | Small storms (2 to 6 processes) on the two threads of one core, moving from core to core | 3 |
| `burst` | Each worker switches between busy (20 µs to 5 ms) and asleep (20 µs to 50 ms) on its own timer | 3 |
| `square` | All workers on and off together, period 0.5 ms to 4 s: the largest current steps | 2 |
| `stagger` | Every worker toggles on its own random schedule (1 ms to 2 s) | 2 |
| `ramp` | A staircase from 0 to all threads and back, in a new order each time | 1 |
| `full` | All threads at 100 % | 1 |
| `isa` | All threads, switching between scalar, AVX2 and AVX-512 code on every unit | 1 |
| `idle` | Nothing runs (3 to 12 s) | 1 |

Every phase runs once before any phase repeats, the storms first. A higher weight means extra turns. The single-core phases take
their cores from a shuffled bag in the same way, so no core is left out. A run of 10 minutes or more opens with storms alone, for
a quarter of its time (at most 15 minutes), because they find the most. `--phases LIST` restricts the test, `--seed` repeats one.

Five more phases run only when `--phases` names them. The first four are for the searches:

| Phase | What happens |
|---|---|
| `stormstart` | Small storms on one core, 1.5 to 6 s long, each from an idle core. One thread computes `fma`. Beside it short processes, one at a time, take fresh memory, write it and check it. Also the first storms of a long run |
| `jump` | One small storm that jumps to another core at random after 0.2 to 3 s. Every pair of cores comes equally often |
| `steady` | The threads join one at a time, 1 s apart, then all hold a steady load |
| `join` | One core stays busy while all others switch on and off together |
| `transition` | Changes between idle, light code and heavy work. Every round begins with all cores asleep for 3 ms to 2 s. Then light code may start on one or two cores (steady or in short bursts), then heavy work may arrive on one, some or all cores at once (half of the time a storm), then one core may go on alone with light code |

### Process storms

A storm keeps a number of short-lived processes alive: when one ends, the next starts. Each is this same program, started
fresh. It computes one kernel, checks it, and exits.

- **short**: writes and checks up to 256 MiB of fresh memory, then runs a heavy kernel for 2 to 300 ms.
- **very short**: 1 to 8 ms of any kernel, no memory. About 700 process starts and ends per second on one core.

A process that finds an error reports the kernel, the values and the CPU. One that crashes does the same from its crash handler.
A process killed at the end of the test or by the out-of-memory killer is no error. A storm that cannot start a single process
ends the run with exit code 2: a run without its storms is no pass.

### Kernels and mixes

| Heavy kernels | What they run |
|---|---|
| `fma` | AVX-512: 12 multiply-add and 8 add chains, loaded and stored at every step: as much on the load and store paths as on the FMA units |
| `gemm` | AVX-512 24×8 matrix-multiply kernel in L2: the most power |
| `eigen` | Eigen: a matrix product, then a triangular solve |
| `avx2` | The FMA chains on 256-bit vectors |
| `scalar` | Integer code with data-dependent branches and table lookups |
| `ntt` | AVX-512 integer: butterflies as in a number-theoretic transform (52-bit, 64-bit and 32-bit multiplies, permutes), as y-cruncher's integer tests load a core |
| `fft` | AVX-512: Lucas-Lehmer squarings with a floating-point FFT, as Prime95 does them |

| Light kernels | What they run (no wide vectors, so a single core stays at its highest clock) |
|---|---|
| `int`, `fpdiv`, `aes`, `crc`, `clmul`, `bmi2`, `sse`, `movsb`, `chase` | One family of instructions each: multiply and divide, floating-point divide and root, AES, CRC32, carry-less multiply, bit fields, legacy SSE, string copy, pointer chasing |
| `bigmul` | 2048-bit multiplies on the MULX, ADCX and ADOX carry chains |
| `fftdram` | The squaring of `fft` in legacy SSE2, on digits streamed from a buffer four times the size of the L3: as Prime95 with large FFTs |

| Mix | Kernels |
|---|---|
| `heavy` | 40 % gemm, 25 % fma, 20 % eigen, 5 % avx2, 10 % memory units |
| `int` | 70 % ntt, 30 % bigmul |
| `isa` | scalar, fma, avx2, ntt, bigmul, gemm, scalar, fft, avx2, eigen in turn |
| `mem` | 70 % memory units, 30 % gemm |
| `light` | The eleven light kernels in turn |
| `gemm`, `fma`, `eigen`, `ntt`, `fft`, `bigmul`, `fftdram` | Only that kernel |

Each phase draws its mix, half of the time `heavy`. The single-core and burst phases run `light` 6 times out of 10. `--mix M`
fixes one mix for the whole run. A **memory unit** checks 1 MiB of the worker's own memory against the pattern written one pass
earlier, then rewrites it (`--mem GiB`, default half of the free memory, at most 16 GiB).

**A checksum must not forget an error.** Sums and products round low bits away, so the kernels add the bit patterns of their
intermediate values to a running checksum. A unit test flips one random bit at one random step, 1000 times per kernel: at least
99 % of the flips must change the result.

The kernels are this project's own code, written from published methods: the irrational-base weighted transform of Crandall and
Fagin, Shoup's modular multiplication, Karatsuba's step. No code of Prime95 or y-cruncher is used. The details are at the top of
`src/kernels_fft.hpp`, `src/kernels.cpp` and `src/kernels_light.cpp`.

### Timing and hangs

The controller raises its own priority (nice −10) where the system allows it, so load steps arrive on time even when every CPU is
busy. Workers and storm processes keep the priority the program was started with.

A marginal core can also hang instead of computing a wrong result. Once a second the test looks for a storm process that runs or
sleeps far longer than its work needs (`CHILD HUNG`), and for a worker that used CPU time for 5 s without finishing a unit
(`WORKER STALLED`). Both are confirmed on three looks over 2 s and by the thread's own CPU time, so a thread that only waits for a
CPU on a loaded machine is not flagged. The idea is CoreCycler's, the code is not.

## Why the searches use these loads

Measured with `rank` on one Ryzen 5 9600X, past the limits of each core, one core at a time, at most 2 minutes per test. Other
CPUs may differ. That is what [`rank`](SEARCHES.md#rank-start-which-loads-does-my-cpu-need) is for.

**At free-running clocks** (4 steps past the limits, cores 0, 1, 2 and 4):

| Load | Failed tests | Failures per minute |
|---|---|---|
| One thread on `fma`, beside it processes that take fresh memory (`storm`) | 11 of 12 | 3.1 |
| 2 processes, each 256 MiB of fresh memory, then `fma` (`storm-fma-mem256`) | 10 of 12 | 1.5 |
| The same with 8 MiB | 4 of 8 | 0.4 |
| No fresh memory, or one process at a time with the other thread idle | 0 of 8 | 0 |

In a race before that, steady, toggling and bursting loads, and the kernels without fresh memory, failed no core in 12 minutes
each. So a core fails while one of its threads computes `fma` and the other takes fresh memory. Why is not known. Two steps past
the limits, core 3 failed only under `storm-fma-mem256` (1 of 3 tests), and core 5 under nothing.

**Inside a frequency band** there are two kinds of core. Failed tests one step past each core's limit in the band:

| Load | High, cores 0, 3, 5 | High, cores 1, 2 | Med, cores 0, 3, 4, 5 | Med, cores 1, 2 |
|---|---|---|---|---|
| AVX-512 on and off together (`square`) | 9 of 9 | 0 of 6 | 12 of 12 | 1 of 6 |
| AVX-512 on one core, steady or on and off (`single`) | 3 of 3 | 0 of 2 | 11 of 12 | 0 of 6 |
| `storm` | 6 of 9 | 6 of 6 | 0 of 4 | 1 of 2 |

Very short processes beside a busy thread failed cores 1 and 2 in Med 5 times in 0.3 minutes. `storm` did it once in 2.3 minutes.
So the Curve Shaper stage tests with all three kinds: `switch` (`square` and `single`), `veryshort` and `storm`, and with
`storm-full` since the race below.

**What one load missed.** With `storm` alone a search had accepted −36 for core 4 and −35 for core 5, after about 45 minutes of it on
each. In a later race with 2 minutes per test, other storms crashed both cores there: core 4 at −35 under `storm-gemm` after 32
seconds and at −36 under `storm-full` after 96, core 5 at −35 under `storm-full` after 66. All 12 failures of that race came in storms
of processes that take fresh memory. The seven loads without them ran 448 minutes and failed no core. Which of the storms is the
hardest could not be told apart.

In the BIOS, together with the Curve Shaper table, the limits failed as well: the PC froze when all cores ran one kernel after the
other, each from idle, and 3 steps higher, at −31, a storm of 3 processes at a time crashed core 4 after 10 seconds. The searches
had run cooler: 80 °C while one core was loaded, against 93 °C in that test, which followed 9 minutes of load on all cores.

A replay told the causes apart: 2 minutes of load on all cores, then 3 minutes of that storm on core 4, again and again, with the
values set in different ways.

| CO of core 4 | Set by | Curve Shaper table | Storms on core 4 | Failures |
|---|---|---|---|---|
| −31 | BIOS | in the BIOS | 7 minutes | 2: a crash after 10 seconds, a freeze after 13 |
| −33 | BIOS | in the BIOS | 6 minutes | 2 |
| −31 | BIOS | none | 93 minutes | 0 |
| −34, the limit | BIOS | none | 73 minutes | 1: a freeze after 73 minutes |
| −33 | BIOS | none | 178 minutes | 1: a freeze after 178 minutes |
| −31 | `co set` | in the BIOS | 38 minutes, and 20 cool ones | 0 |

So the table made the difference, not the heat and not the storm: with the same heat and the same storm the CO values held alone
at 3 steps of margin, and at the limit itself the first failure came after 73 minutes, not after seconds. The table costs this core
more than 3 steps at its highest clock, where its values are only −2 and 0.

**These runs were made at a SoC voltage of 1.20 V, which was too low for this PC.** The memory test found a wrong bit about every 77
minutes there and none in 5 hours at 1.22 V, and at 1.22 V the limits without a table ran more than 234 minutes of these storms
without a freeze. The search that found the table ran at 1.20 V as well. So neither the table nor its failures are proven: it
has to be searched again.

The voltage was measured later (2026-12-22, `gratwanderung-tune vid`, SoC voltage 1.22 V), with core 4 alone under a steady load:

- **The table takes more at high clocks than `curve start` assumes**: at 5.38 GHz as much voltage as 4 to 5 CO steps, not 1.6. The
  voltages of two tables (this one, and High at −10 with the rest at 0) fit a High point at 5.525 GHz (5.50 to 5.575) and a Med
  point at 4.775 GHz (4.70 to 4.825). With High at 5.3 GHz they do not fit. This is one CPU, and nothing was measured above
  5.46 GHz.
- **That does not explain the failures of core 4 by itself**: its storms ran at 5.48 to 5.58 GHz, where these points give about 2
  steps, and −31 with 2 steps more is not below the limit of −34. Between idle and that clock the table takes more: about 5
  steps at 5.3 GHz and 9 at 5.0. Whether the core failed there is not known.
- **A CO written at runtime does not hide the table**: with −5 written on top of it the voltage fell by about 5 steps more, at every
  clock from 3.6 to 5.4 GHz. The same −5 entered in the BIOS gave the same voltage (within 5 mV). So why the last row of the table
  above passed is not known.
- **CO and table together go below −50**, the CPU's limit for the CO (2026-12-27, core 4 under a steady load at 4.5 GHz, Min, Low and
  Med at the same value). −50 gave 911 to 915 mV both as −33 with −17 from the table and as −20 with −30, −54 gave 906 mV and −58
  gave 892 mV: 21 mV for 8 steps, where 10 steps of the CO alone, from −30 to −40, gave 22 mV. With the CO alone the voltage hardly
  fell from −40 to −50 (1 mV), probably because the other cores, without a table, asked for more by then.

The two freezes without the table name no core, and one step more for core 4 did not end them. They did not come back at the higher
SoC voltage, so they likely came from that and not from the CO values.

Three things follow:

- **Only a test with every value entered in the BIOS proves a table.** That is `curve verify`. It writes nothing, and it does not
  start after a CO value was written since boot.
- **`curve verify` tests every core alone first, with such storms on a heated CPU.** Before, each core had 18 cool minutes there,
  and this table passed.
- **What the search of `curve start` finds is a proposal.** Where the table can be written at runtime, every test writes it, but
  inside one frequency window at a time. At its free-running clocks a core passes all of them. So the stage then tests the whole
  table, without a window, and raises it until it passes. That saves rounds in the BIOS, but it does not replace the test there.
  Where the table cannot be written, the search shifts the CO instead, and takes one step of the shaper for one step of the CO.

**What the stage does about the High point.** Its place differs between CPUs, so the stage does not rely on it: it takes the point
anywhere from the one given up to the CPU's maximum, and tests what the table can have there at the lowest. High counts with its
whole value up to the maximum (window `Boost`), and between Med and High a window of its own (`Slope`) is tested at the middle of
the two values. Where the search writes the table itself, it does not have to assume that: in both windows the table acts as it is.

What that is worth was simulated with the verification included, 4000 CPUs per case. The limits were random, but one group had
the shape measured on all six cores of the 9600X: a limit that falls fast just below the maximum and slower further down.

| | Shape of the 9600X: before | after | Other shapes: before | after |
|---|---|---|---|---|
| Tables of the search a step or more too low | 20 % | 3 % | 42 % | 0 % |
| The same after `curve verify` | 5 % | 2 % | 6 % | 0 % |
| Rounds in the BIOS | 1.8 | 1.5 | 2.5 | 1.7 |
| Hours, with the verification | 25.0 | 26.3 | 30.1 | 30.6 |
| Med after the verification | −11.9 | −11.7 | −11.3 | −7.5 |

With the shape of the 9600X nearly all of the gain comes from High's rule. `Slope` adds little there (2.9 % to 2.2 %, about the
error of the simulation) and costs 2 hours: it is an insurance for CPUs with another shape, where it brings 5 % down to 0. No
real CPU has shown a failure yet that only `Slope` found.

Without a table, heat made no difference that could be measured: in the race, hot rounds failed no more often than cool ones (4
failures in 119 minutes of storms, against 7 in 155). The searches still load all cores before the storms of their long tests, have
more than one load (`storm` and `storm-full`), and begin their final check with every kind of work in turn on all cores.

**The moment the load arrives needs a test of its own.** In the final checks of the 9600X one core failed again and again (gemm,
AVX2) at values it had passed alone, the last time in 37 minutes. Four of those errors came in a storm on that core, and the
processes that found them were born 0.01, 0.2, 0.4 and 2.2 seconds after the storm had moved there from another core. A fifth was
born just after it had moved away. The first 0.7 seconds are 22 % of that core's time in such storms, so three of four in there is
likely no chance (4 %), but five errors are few. The test of one core alone never moves the load. In the `jump` phase a storm
arrives on another core about once a second, about 580 times on each core in 10 minutes per core. In the hour of the final check
it is about 55 times. In its last four final checks, at two neighbouring values, that core failed about once in 70 arrivals. The
jump test failed it at −31, −30 and −29 within 10 minutes each (2026-12-25), then it passed the hour at −28. Two days later the
same test at −28 failed it after less than 2 minutes, and it passed the hour at −27. So an hour without a failure is not enough
to call a value safe.

**One core busy, the others on and off.** On 2026-12-26 a table froze the 9600X 58 minutes into an hour of all phases. Core 4
stopped first, 4 seconds after a `join` phase had made it the busy core: FFT code on its two threads, the ten other threads on for
13.5 ms and off for 3.8 ms, 5.08 GHz, 96 °C. The CO search ended with three hours of the default test then, which does not have this
phase, so whether the table was at fault or the CO alone is not known. An hour of all phases gives a core about 4 such turns of 3 to 8
seconds, and most of them not with the FFT. So the searches have a test of it now, 10 minutes per core: half with the FFT, half with
every kind of work. This is one freeze: how often it comes is not known.
In the first run of that test, an hour on 2026-12-27 with the CO values of the freeze and no table, nothing failed.

**The same step with a table.** On 2026-12-29 the stage tested a table of its own search on that 9600X, written at runtime: Min
−30, Low −30, Med −24, High 0, Max 0. The join test froze the PC three times, an hour apart, at Med −22, −21 and −19: each time
core 4 stopped first, 0.6 to 5.9 seconds after its turn as the busy core began, at 96 °C. With the freeze of 2026-12-26 (Med −17,
after 3.6 seconds) that is four, and no table below 0 has passed this step on that core. Without a table it passed 122 such turns
of the core in an hour.

- **What the search had tested.** Every core had held Med −24 for 52 minutes inside the window `Slope`, and all cores together.
  That window ends at 5239 MHz. In the join test the busy core ran at 5.25 to 5.32 GHz while the others were off.
- **What Med does there.** The points of this CPU were measured the same day: High's is at 5500 MHz, not 5300. Between 5.0 and
  5.3 GHz ten steps of Med moved the core's voltage by 15 to 42 mV, so Med −22 took 33 to 94 mV where the CO is at its limit.
- **What is not separated**: whether the clocks above the window made the difference, or the load itself. No window ran this step
  on a core for more than a few seconds.
- **What the tool did after each freeze.** No band failed alone, so it raised every band below 0 by 1: Min and Low as well, which
  take nothing above 4.8 GHz. One step cost 66 minutes and a reset.

So a test of a core above the Med point now ends with this step, at clocks that are free from the Med point up. **It did not
find the failure.** The same evening the window `Slope` was searched again on that CPU, with the step. All six cores passed 1
minute of it at Med −24. Core 4 then passed 12 minutes of it at Med −24: 153 settings of the period, the highest clock between
5.0 and 5.6 GHz, up to 96.6 °C. Three things differ between the step and the test of the table, and they are not separated:

- **The clocks of the other cores.** The step keeps every core at or above the Med point: the average clock of all cores did not
  fall below 4.5 GHz. In the test of the table it fell to 1.6 GHz at times.
- **The values of the other cores.** In the step they are 2 CO steps above their results, as in every test of one core. In the
  test of the table every core is at its result. Min and Low were at −27 there, and at −24 in the step.
- **The busy core.** It is the same for the whole step. In the test of the table another core takes the turn every 6 seconds.

Until that is known the search does not find this failure, and the test of the table finds it with one freeze for each step of
Med. After a failure of a busy core only the bands are tested alone and raised whose value can act at the lowest clock of that
run. That rule has not run on a CPU yet.

**Which bands the CO search tests.** On the 9600X the tests of all cores at the end of a CO search have their highest clock above
4.8 GHz, in High and Max, for 94 to 100 % of the time (39 000 readings from 2026-12-19 to 27, one per second). Low and Med get 2
to 4 % of the final check, on the way up, and Min nearly nothing. A failure in the upper two is therefore the CO's. For the lower
three the CO result says little.

**Changes between idle, light and heavy work.** The jump test moves one small storm, and the core it lands on was asleep. In no
phase did heavy work arrive on one core while another ran light code at its highest clock, and in none did a core go on with light
code when the load of the others stopped. The phase `transition` does both, and lets the whole CPU sleep before. Calculated for 6
cores, an hour of it holds about 4400 rounds. A storm arrives on each core about 1000 times (in the hour of the jump test: 580), and
heavy threads as often again. In about 1100 rounds the work arrives beside a core with light code. The phase is new, it has not
failed a core yet, and no search uses it. `rank` can compare it with the jump test: the loads `transition-all` and `jump-all`
([SEARCHES.md](SEARCHES.md)).

**Which core froze the machine.** A freeze leaves no error. But the machine often runs on for a second or two after a core has hung,
until the other cores wait for an answer from it: in 5 freezes on the 9600X the storm could start no process any more in the last
heartbeats of the log, while the log was still written. The kernel counts the time of every CPU, busy or idle, and the counters of a
dead one stand still. In a test of more than one core two threads look at these counters, 5 times a second each, and the log says
`SILENT cpus=5,11` when some have not moved for 0.25 seconds. After the reset the search takes the first of these as the core that
failed. On a healthy machine under full load no counter stood still in 450 looks in 45 seconds. When everything stops at once there is
no such line. The first freeze it named was one of the jump test, on 2026-12-25: core 5 stood still 2.4 seconds before the log ended.

**All cores together need a long test of their own.** On the 9600X every core had passed its long test, its end test and 27 more
minutes alone in the BIOS. With 10 seconds of one kernel on all cores (`bigmul`, 5.4 GHz, 123 W), each time from idle, came:

| Values in the BIOS | Failures in runs of 10 seconds |
|---|---|
| CO result and Curve Shaper table | 2 of 29: a freeze, and a crash that named core 2 |
| CO result | 1 of 18: a freeze |
| Every CO value 3 steps higher | 0 of 80 |

These are few failures: by chance the last two rows differ this much in 18 of 100 cases. The final check of the search had run
that load 3 times per check and passed. At 1 failure in 18 runs it misses the fault 5 times in 6, but the 310 runs of the long test
do not (at 1 in 100 they miss it 4 times in 100).

After a freeze each core has a turn at its result with the others N steps higher. How well that finds one core at fault depends on N
and on how fast failures get rarer with each step, which is not known. Calculated for 6 cores, 15 minutes a turn and 1 failure
in 18 runs at the result, if the failures get 3 times rarer per step: with N = 1 the core at fault also fails in 69 % of the turns
of the others, and it is practically never the only one that fails. With N = 3 it fails in 12 %, and it is the only one in 51 % of
the cases. That holds when it asks for clearly more voltage than the others, else the others raise the shared voltage and can hide
it. A wrong core that moves up costs a little speed, never stability: the long test decides at the new values.

**A short test finds a value, it does not prove it.** A short test some steps lower does not replace the long test either: that
would rest on failures that get about twice as frequent with every step. The searches on the
9600X have 49 cases in which a core's lowest pass of a short test and the value that then passed the long test are both known. In 45 of
them the long test passed at most 3 steps higher, in 4 it took 4 or 5 steps. One of these: inside Med core 5 passed 5 minutes
at −30, −29 and −28, and then failed the long test at −29, −28 and −27, after 57, 21 and 25 minutes. And none of 77 short tests 3
steps below a value ever failed, so they showed nothing. So every core takes the long test at the value itself, which costs 14 to 18
hours on 6 cores (calculated).

**In a band where all cores have failed together, 10 minutes are too short.** In the same search the 9600X froze inside Med with all
cores loaded, at −26 after 226 seconds and at −25 after 567, and passed 10 minutes at −24. With 33 seconds more at −25 that value
would have passed too. Every core had passed it alone. So after the first such failure these tests take at least an hour in that band.

**The load on all cores before a storm** is 20 seconds, with every core 8 steps above the last value it passed (or at 0), and the storm
starts about a second after it. Until 2026-12-21 it was 2 minutes at CO 0, with 4 seconds before the storm. What was measured
with that longer load, in one CO search on the 9600X with an air cooler (143 loads, each followed by a storm):

- The CPU was at its temperature limit of 95 °C after 3 seconds. The rest of the 2 minutes warmed the cooler: at that limit the
  package power fell from 145 W to 140 W after 30 seconds, 137 W after 60 and 134 W after 120, and was still falling.
- A storm ran at about 89 °C in its first 30 seconds, against 82 °C for the same storm without that load, and its temperature
  followed the power at the end of the load: 0.42 °C per watt within one test.
- In the 4 seconds before the storm the CPU cooled from 95 °C to about 76 °C.

So after 20 seconds of load the cooler is less warm and a storm is expected to run about 3 °C cooler than it did, by that power
curve. It has not been measured yet, and the log of a search lists the temperatures of its storms. What the short load and the
short pause give instead is the step itself: work on one core that follows heavy work on all cores within a second, at values
near the ones under test.

**The order of the tests at the end.** The CO search tests every core alone first (the long test, then the end test beside the
results of the others), and then all cores together. What each kind of test found on the 9600X in 43 hours, from 2026-12-19 to 27:

| Test | Failures | Hours | Failures per hour | Minutes until it failed |
|---|---|---|---|---|
| Short tests | 18 | 1.9 | 9.5 | 0 to 3 |
| Jump test | 4 | 2.4 | 1.7 | 2, 4, 6, 9 |
| Long test of one core | 15 | 12.7 | 1.2 | 3 to 63 |
| End test | 7 | 10.6 | 0.7 | 2 to 58 |
| Final check | 3 | 9.4 | 0.3 | 18, 25, 30 |

The long test of all cores and its turns one by one failed 3 times in 4.8 hours, the join test not once in its only hour. All 23
hours of tests of one core ran at values that the tests of all cores raised afterwards, by 1 to 11 steps. That looks like wasted
time, so other orders were compared in a simulation: the recorded failures give each core and each kind of test a failure rate that
about doubles with every step, and every order searched the same CPUs, drawn from that. The table has the failure rate of the result
against that of the order in use (above 1: worse), for 6 cores. The ranges come from several sets of assumptions: this CPU or others,
how far the cores differ in what they are weak to, and whether a failure comes at any time or rather at the start of a test.

| Order | Hours | All loads | Loads on one core | Loads on all cores |
|---|---|---|---|---|
| **In use: long test, end test, join, jump, all cores, final check** | **28–34** | **1** | **1** | **1** |
| Tests of all cores first, no long test: jump, all cores, join, end test, final check | 18–22 | 0.94–1.04 | 1.1–1.9 | 0.81–0.95 |
| The same, jump test 15 minutes per core, end test 110 minutes | 26–30 | 0.69–0.91 | 1.0–1.4 | 0.62–0.83 |
| In use, a jump test of 1 minute per core before it, and later one of 15 | 28–33 | 0.83–0.95 | 0.92–1.03 | 0.81–0.93 |
| In use with 15 minutes per core of `jump` | 29–36 | 0.81–0.94 | 0.89–0.98 | 0.80–0.94 |

No order that is clearly faster gives a result that is as good in every column. The hours of one core alone are not wasted: a test
that passed at a low value says more about the higher value of the result than the same test at the result. So the order stays. More
time in the jump test makes the result better and the search about an hour longer.

This is a calculation from one CPU and few failures, above all in the join test and the test of all cores. At its result a CPU still
fails now and then in tests as hard as these, in every order. Each step up makes that about half as frequent, which is more than most
differences in the table: that is what the margin of 3 steps for daily use is for.

**How long a test must be.** Two or more steps past its limit a core failed within a minute of storms (22 failures, all within
54 s). One step past it, 22 % of the tests had failed after 5 minutes, 78 % after 20 and 89 % after 25. So a short test of
2 minutes finds the rough limit, and the long one of 30 minutes decides.

## The RAM test (`gratwanderung ram`)

Written for DDR5 on AM5. It is inspired by the test methods of TestMem5 and the anta777 DDR5
configurations for it (a background pattern that is checked after it sat in DRAM, strided passes, in-place
mirror swaps), but no code of either is used. It adds cache bypass, march and random-order passes,
complementary pattern pairs, and a precise report.

Run it as **root**. Then the memory is locked (otherwise the kernel may move part of it to swap, and
that part is not tested in the DIMMs) and errors show physical addresses.

### Layout

By default the test takes the available memory minus a reserve of max(1.5 GiB, 6 %). Each thread owns a
slice, split into blocks of 32 MiB (larger with few threads, so that the blocks in work are always at
least four times the L3 cache and a re-read cannot come from the cache). The memory should be backed
by huge pages. The test reports the share and warns below 90 %.

### Cycles and operations

In cycle *c* every block still holds the pattern written in cycle *c* − 1. For each block the test runs
one operation on that old data, checks the block once more, and rewrites it with the pattern of cycle
*c* using non-temporal stores, so the next read comes from DRAM and not from the cache.

| Operation | What it does | Stresses |
|---|---|---|
| `mirror` | Check, then two rounds of swapping lines from both ends inward, in 1, 2 or 4 regions, words reversed | The most mixed read/write traffic |
| `march` | Ascending: check each line, write its inverse straight to the DIMM. Descending: check, write it back | Read-then-write on every line |
| `random` | The same two passes in random line order | A row miss on almost every access: tRCD, tRP, tRAS, tRC, tRRD, tFAW, tWR |
| `stride` | Check, then write a random pattern in interleaved stride order (64 B to 32 KiB apart) and check it twice in that order | Row and bank conflicts |

The operation of a block changes from cycle to cycle so that after 40 cycles every block has had every
operation with every pattern.

### Patterns

The background pattern cycles through complementary pairs: random and its inverse, a 32-bit toggle
pattern in which every data line flips on every beat, zeros and ones, a checkerboard and its inverse.
Every cell therefore holds both 0 and 1, whatever the memory controller's data scrambling does, and the
data sits for a full cycle (seconds) before it is checked.

### Reading an error line

```
!!! RAM ERROR #3 cpu=5 test=march-up pattern=~random age=4.2s vaddr=0x7f.. phys=0x1a2b3c.. want=.. got=.. xor=0000000000000200 bits=1 DQ=9 TRANSIENT (...) DIMM=41.5/39.0C
```

- **test**: which check found it. `retention` = the data sat untouched for a cycle and changed.
  `march-up`, `march-down`, `random-1`, `random-2`, `stride` = during that operation. `after-…` = the
  block was wrong after the operation.
- **TRANSIENT**: a second read after a cache flush gave the right value. The read went wrong: timings,
  signal integrity, VDDQ, VSOC or the memory controller.
- **PERSISTENT**: the wrong value is stored in DRAM: the write path, refresh (tRFC, tREFI) or the cells
  (VDD or VPP too low). DDR5 chips correct single weak cells themselves, so these appear once a voltage
  is clearly too low. "This address failed before" points to a weak cell. In the CPU test of a core past its
  limit it can also be the core: a 512-bit store that lost a byte.
- **CHANGING**: the second read differs from both.
- **DQ**: the data line within the 32-bit DDR5 subchannel (bit number modulo 32). Errors that always hit
  the same lines point to one chip or one signal path.
- **age**: how long the data had been in memory. **DIMM**: the module temperatures at that moment.
  DDR5 errors depend strongly on temperature.

The summary lists the errors by check, by data line and by the CPU that read the bad word.

### The stop at a hot DIMM

The test reads the temperature sensor of every DIMM once a second (DDR5: the SPD hub, kernel driver `spd5118`).
When a DIMM reads 85 °C or more three times in a row, the test stops with exit code 4: that is no pass, and no
error of the memory. `--dimm-limit C` sets another limit, `--dimm-limit 0` switches the stop off. Without a
sensor the test cannot stop, and says so at its start.

Why 85 °C: the makers specify DDR5 chips for 0 to 85 °C at the chip's case, and for 85 to 95 °C only when the
chips are refreshed twice as often. 100 °C is the absolute maximum rating, past which the datasheets no longer
rule out permanent damage. Below it no temperature marks where damage begins: heat ages the chips faster the
hotter they are. Errors come much earlier than damage, because a warm cell loses its charge faster. The sensor
sits in the middle of the module and not on a memory chip, so the chips can be hotter than it reads.

## Self-test (`gratwanderung selftest`)

Checks the error detection of the build itself. It makes 34 faults on purpose: a wrong result of each of the 18 compute kernels, a
flipped bit in the CPU test's memory, storm processes that get a wrong reference, crash, spin or sleep, a worker stuck inside a
unit, and one flipped bit for each of the 10 RAM checks. Each must be reported exactly once, for the right CPU, check, address and
bit. It takes about two seconds.

## What the engine leaves behind

- **The log** (`--log FILE`, by default a new file in `/var/log/gratwanderung` as root, else in
  `~/.local/state/gratwanderung`): a header, one heartbeat per second, every change of phase with its parameters, every error, the
  summary. The CPU's power is in it only as root.
- **The status file** (`--status FILE`): the state of the test as one line of JSON, rewritten every second. `gratwanderung-tune`
  decides by this file and the exit code, never by the log's text.
- **A crash line** says where the program or a storm process crashed:

  ```
  !!! CHILD CRASHED #1 pid=2002022 signal=11 (Segmentation fault) cpu=6 in=fma age=114ms for=37ms addr=0x0 ip=+0x4942a planned=128MiB+45ms
  ```

  `in=` is what it was doing (`start`, `memory-write`, `memory-check`, `free`, a kernel, `exit`), `age=` how long the process had lived,
  `for=` how long it had been in that stage, `addr=` the address it could not use, `ip=+0x...` the instruction in the program's
  file, and `planned=` its fresh memory and kernel time.

### Exit codes

| Exit code | Meaning |
|---|---|
| 0 | No errors |
| 1 | Errors were found |
| 2 | The test could not start, or a process storm could not start a single process: no pass |
| 3 | Stopped before `--duration` ended: no pass |
| 4 | The RAM test stopped itself because a DIMM reached the temperature limit: no pass, and no error of the memory |

## The iGPU load (`gratwanderung-gpu`, experimental)

A separate program that loads the SoC from the graphics side, with checked memory traffic and arithmetic in compute shaders. The
`soc` series runs it together with the CPU test.
