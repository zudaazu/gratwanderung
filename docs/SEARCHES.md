# The searches (`gratwanderung-tune`)

How to run the searches, what they do, and what their results mean. The tests themselves are in [METHOD.md](METHOD.md),
known problems in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

```
gratwanderung-tune doctor                      what is missing on this system, and how to install it
sudo gratwanderung-tune co start               the Curve Optimizer search (Ryzen 7000 and 9000)
sudo gratwanderung-tune curve start            Ryzen 9000: the Curve Shaper on top of the CO result
sudo gratwanderung-tune curve verify           after entering the result in the BIOS
gratwanderung-tune status [--watch]            progress, results, what to do next
gratwanderung-tune results                     every search so far with its result
gratwanderung-tune plan                        the tests of a CO search, in their order, and a file to change them
sudo gratwanderung-tune stop                   pause (CO back to 0), the start command goes on
sudo gratwanderung-tune rank start             which loads make the cores of this CPU fail
sudo gratwanderung-tune co get                 the CO of every core as it is now
sudo gratwanderung-tune co set -20,-25,...     one CO value per core, by hand (lost at the next reboot)
gratwanderung-tune report [FILE.zip]           one file with results and logs, for a hardware report
sudo gratwanderung-tune report --new-cpu       the same from a CPU nobody has reported yet, with readings of its cores
```

Only one search is active at a time. Every command has `--help`.

## Before you start

- Run `gratwanderung-tune doctor` and fix what it names.
- In the BIOS: **Curve Optimizer 0 on every core**, and on Ryzen 9000 **every field of the Curve Shaper 0**. After each crash
  the BIOS values are active again, and 0 is the known-stable ground. Keep the PBO and boost settings you will use later: the
  limits depend on them.
- ASUS boards: Boot → Boot Configuration → "Wait For 'F1' If Error" = Disabled.
- The machine must boot without input: no disk passphrase, no boot menu that waits (`doctor` checks).
- The machine must be stable now: `gratwanderung cpu --duration 30m` and `sudo gratwanderung ram` at the memory settings you
  will keep. A memory error looks like a CPU error to a search.
- Check once that the watchdog works: `sudo gratwanderung-tune recovery test --yes-reset-this-machine`. The machine must reset
  within about 30 seconds, and `status` says so afterwards.
- Search at the temperatures you will have. A core needs more voltage when it is hot. For the safest values warm the room and
  reduce the cooling as far as is safe, and keep it that way until the end. The tool does not change fans.
- Close monitoring tools that use the `ryzen_smu` driver, and stop power managers that rewrite cpufreq limits
  (power-profiles-daemon, tuned, tlp, auto-cpufreq) while `curve` runs.

## What happens at a crash

Crashes are how a limit is found. A search runs as a systemd service that exists only while the search is active:

- The service opens the hardware watchdog with a timeout of 30 s and feeds it only while its own main loop makes progress. The
  kernel is set to panic on lockups and to reboot 10 s after a panic.
- Every test is written to disk, with its values, before the values are applied. After the reset the service starts by itself,
  waits until the machine has been up for 20 s, counts the crash as a failure of the test that ran, and goes on.
- The number of crashes has no limit, and needs none: each one raises a value, so a search comes to its end (in the Curve Shaper
  stage a crash can count towards a fixed number of tries instead). One kind of crash is charged to no value: the reset came while
  values were being written, and the value under test was not in effect yet (a test at 0 or above, or a core alone at its result),
  or a core above 0 was still below its value, where it is known to fail. That test is repeated, and after 4 such crashes in a
  row the search halts.

**A search pauses when the settings changed.** It records the board, the BIOS version, the memory speed and the CPU's maximum
clock, and compares them at every start: a BIOS can lose its settings in a crash, and what fails with a slower memory or another
boost limit says nothing about the values found before. Nothing runs then, the BIOS values are in effect, and `status` names the
change. Check the BIOS, then give the start command again. With the old settings back it goes on where it was. With the new ones
it goes on too, and in a CO search the tests at the end run again, also those that had passed. Timings and voltages are not
compared.

**With another CPU a search starts from the beginning**, also when it is the same model. The tool sees it by the cores that are
fused off, and by the order in which the firmware ranks the cores, which differs from chip to chip. A BIOS might change that order
too: if it is the same CPU, add `--same-cpu`. Two chips with the same cores and the same ranking are not told apart: after a swap
use `co start --fresh` in any case.

**Not every freeze ends by itself.** On the author's PC up to one crash in six stayed stuck until the power button was pressed.
The cause is not known. The search goes on after the button too, but it waits until someone presses it.

## `co start`: the Curve Optimizer search

It finds the most negative value at which each core still passes. All cores share one supply voltage, and a core at 0 asks for
more of it than a core at −25. So the values of the *other* cores decide what a test of one core means, and the search keeps
them near their own limits. These are its tests. A [search plan](#search-plans) changes their order, loads and lengths:

1. **Short tests** (2 minutes for each load) locate the boundary of each core, in rounds over all cores. Only one core is loaded.
   Every other core is 5 steps above the last value it passed. With that room a failure, also a freeze, is the tested core's own.
   Each short test begins with 2 seconds of light code on the core: a value that is far too low may show an error there, where a
   storm would freeze the PC.
2. **Long tests** (30 minutes for each load) confirm each boundary. They begin **on a hot CPU**, with four storms of 2 minutes on
   the core: before each one all cores run at full load for 20 seconds, every core 8 steps above the last value it passed, and the
   storm starts about a second later, as work on one core does that follows heavy work on all of them. A core that passed stays 3
   steps above its value from then on. If a long test fails, the value goes up by 1 and is tested again.
3. **The end test**: each core alone at its result, with the others at theirs. It begins with eight such storms on a hot CPU. A
   failure moves that core up by 1. Its last part is the default test on the core, work that no test before it ran on one core.
   A core's limit for that work can lie many steps above the one its loads found. Once that part has failed a core, it runs
   first in the end tests of that core, and for as long as a load.
4. **The join test**: all cores at their results, one core busy without a pause while all the others switch on and off together,
   and another busy core every few seconds (10 minutes per core of the CPU, half of them with FFT code, then every kind of work).
   Such work froze the author's PC, with a Curve Shaper table, at values that had passed every other test here
   ([METHOD.md](METHOD.md#why-the-searches-use-these-loads)). The core that the failure names moves up by 1.
5. **The jump test**: all cores at their results, and one small storm that jumps to another core at random after 0.2 to 3 seconds
   (10 minutes per core of the CPU, so an hour with 6). A core can hold a storm that stays on it and fail in the moment it arrives.
   An error names the core, which moves up by 1.
6. **The long test of all cores**: one load runs on all of them at their results, 310 times for 10 seconds and each time from
   idle (75 minutes). A core can pass alone for hours and fail here, and rarely: on the author's CPU in about 1 of 18 runs. An
   error that names a core moves that core up by 1.

   A freeze names a core only when that core stopped a moment before the others: then the engine still writes to the log which one
   it was. If it did not, in one of these three tests, **the cores are tested one by one** with the load that failed,
   each for 15 minutes at its result and the others 1 step above theirs. Every core that fails in its turn moves up by 1, or all
   of them when none does. Then the test that failed starts again.
7. **The final check**: all cores together. First every kind of work in turn, 10 to 30 seconds each and each from idle, three times
   over (15 minutes), then the default test for 1 hour. A failure moves the core it names up by 1, or every core when it names none
   (a freeze in which no core stopped before the others).

**No number of failures stops a search.** In the tests 3 to 7 a core moves up as often as it fails, and the test runs again. A
core that fails at 0 goes on above it, at the most to +10. Only a failure at +10 ends the search (see "A core that fails at 0"
below).

**A hot storm counts by its temperature, not by the clock.** The CPU temperature in its first 30 seconds must be within 2 °C of
the hottest storm of the test. While the cooler is still warming up, more storms follow (at most 8 more), so a water loop takes
more of them than an air cooler. A failure counts in every storm. The log lists the temperatures.

**The load on all cores before a hot storm is no test.** With all cores loaded nothing names the core whose value is too low, so
a failure there charges no core: the log notes it, and from then on that load runs at CO 0. The same holds for a hardware error
that the kernel reports in the first seconds of the storm, since the kernel reports such errors late: that test is repeated.
Once the load runs at CO 0, such an error is the storm's and fails the test.

The default loads are `storm` and `storm-full` ([the table](#rank-start-which-loads-does-my-cpu-need)). Expect 28 to 34 hours on 6
cores (calculated from the failures of one CPU) and about 50 failures. In two searches on that CPU 24 of 40 and 25 of 36 were
freezes or resets of the PC. `status` shows how long the search has run, and about how long the tests still take when nothing
more fails at the end. The running time counts through a reset and the boot after it, and stands still while the search is
stopped. The options:

| Option | Meaning |
|---|---|
| `--plan PLAN` | The tests, their order, loads and lengths: see [Search plans](#search-plans) |
| `--floor N` | The most negative value tried (default: the CPU's limit, −50), new search only |
| `--margin N` | Adds N to each limit before the end test, so the values are tested with your margin already in them, also for a search under way |
| `--loads A,B` | The loads that test each core, in place of those of the plan (a new search, or with `--cores`), see [`rank`](#rank-start-which-loads-does-my-cpu-need) |
| `--known-fail=-30,-35,...` | Values that failed before, one per core (new search only), saves time and resets |
| `--cores 3,5` | Search only these cores again, over a finished search. The others keep their results |
| `--final-only` | Over a finished search: every core keeps its result, and only the tests of all cores together run again |
| `--fresh` | Discard an unfinished search and start over |
| `--same-cpu` | Go on although the firmware ranks the cores in another order (see [above](#what-happens-at-a-crash)) |

Apart from the options that also work for a search under way, an unfinished search goes on with the settings it began with. A start
command that gives others stops with a message that names them, and changes nothing. That holds for the other series below too.

**The result** is in `status`: the limits found, the offset that `--margin` and the tests at the end added, and the values to
enter in the BIOS. They are the limits themselves. For daily use take 3 steps of margin (−25 → −22): temperature, ageing
and other loads move a limit a little.

**A core that fails at 0** gets a positive value. The search tries +1 to +10 for it, with a long test and an end test alone at
each step, and says so. Such a value raises the voltage of that core: it is a workaround, not a tuning result. A failure at +10
ends the search.

- A core that fails alone at 0, beside cores at 0, is unstable at stock settings. So is one that a machine check of its own bank
  names at 0. The cause is more likely the BIOS or memory settings or the hardware than the Curve Optimizer.
- A core that fails at 0 only in a test of all cores, without such a machine check, is not shown to be that. There the other
  cores are at their results, and they ask for less of the shared voltage than cores at 0. `status` says which of the two it was.
- A failure that names no core moves every core up, and none above 0 while any core is still below 0.
- A kernel message that is no machine check of one core's own bank moves no value above 0: a fault of another program, a machine
  check of a shared bank, a memory error line. That test is repeated, and four such results in a row halt the search.

`--margin` never makes a value positive. `curve` does not run on a result with a positive value.

## Search plans

A plan is a text file with the tests of a CO search, **one line for each test, in the order they run**. `gratwanderung-tune plan`
shows the one for your CPU:

```
short       minutes=2   loads=storm,storm-full
long        minutes=30  loads=storm,storm-full  hot-storms=4
end         minutes=20  loads=storm,storm-full  hot-storms=8
join        minutes-per-core=10  mixes=fft,all
jump        minutes-per-core=10  mixes=all
together    minutes=75  load=full-bigmul  seconds=10
final       rounds=3  hours=1
freeze      minutes=15  others-lift=1
```

To change it, take a copy, edit it, check it, and search with it:

```
gratwanderung-tune plan > my.plan                  a copy, with comments
gratwanderung-tune plan my.plan                    says what is wrong in it, or how long it takes
sudo gratwanderung-tune co start --plan my.plan    a search with it
```

Change a value, move a line, or take a line out with a `#` in front. For example, this plan runs the tests of all cores first, and a
quick jump test before them:

```
short       minutes=2   loads=storm,storm-full
jump        minutes-per-core=1   mixes=all
jump        minutes-per-core=15  mixes=all
together    minutes=75  load=full-bigmul  seconds=10
join        minutes-per-core=10  mixes=fft,all
end         minutes=30  loads=storm,storm-full  hot-storms=8
final       rounds=3  hours=1
freeze      minutes=15  others-lift=1
```

It is no recommendation: in a [simulation](METHOD.md#why-the-searches-use-these-loads) such an order was faster, but its result
failed more often with one core loaded.

| Line | The test | Its values |
|---|---|---|
| `short` | Finds the limit of each core. Always the first line | `minutes` for each load, `loads` |
| `long` | Confirms the limit. Right after `short`, or left out | `minutes` for each load, `loads`, `hot-storms`: how many storms on a hot CPU come first |
| `end` | Each core alone at its result, the others at theirs. Always there: at 0 and above it tests a core beside the others at 0, as at stock settings | `minutes`: five sixths of them for each load, one sixth for the default test on the core (five sixths once it has failed that core). `loads`, `hot-storms` |
| `join` | All cores: one busy, the others switch on and off together | `minutes-per-core` of the CPU, `mixes` |
| `jump` | All cores: a small storm that jumps from core to core | `minutes-per-core`, `mixes` |
| `transition` | All cores: changes between idle, light code and heavy work. Only a comment in the built-in plans: not measured yet | `minutes-per-core`, `mixes` |
| `together` | All cores: one load again and again, each time from idle | `minutes`, `load`, `seconds` for each run |
| `final` | Every kind of work, `rounds` times over, then the default test for some `hours`. Always the last test | `rounds`, `hours` |
| `freeze` | No test of its own: the tests one by one after a freeze that names no core | `minutes` for each core, `others-lift`: how many steps the others are above their results |

- `join`, `jump`, `transition` and `together` can stand anywhere after `short` and `long` and before `final`, be left out, or be
  there more than once.
- `loads` are those of [`rank`](#rank-start-which-loads-does-my-cpu-need) that run on one core. `mixes` are the engine's (`--mix`),
  which share the time equally. `all` is every kind of work. After a wrong name the error lists the right ones.
- `others-lift`: the cores share one voltage. With few steps the core at fault can fail in the turns of the others too, and then all
  of them move up. With many steps the higher voltage can hide it in its own turn.
- Without `long` the first test of all cores moves the cores many times. A core at 0 or above still gets a long test at each
  step.
- **A search keeps its plan**, also when the file changes. `co start --plan` with another one changes a search under way: the limits
  found stay, and a test at the end that passed runs again only if its line is different. The loads of `short` and `long` cannot
  change, since the limits hold for them: that takes a new search (`--fresh`).
- Over a finished search, `co start --final-only --plan my.plan` runs only the tests of all cores again, as the new plan says.

`zen5` and `zen4` are built in (`gratwanderung-tune plan zen4` shows the other one), and a search takes the one for its CPU. Both
have the same values today: no Zen 4 CPU has been measured yet. The Curve Shaper stage and `curve verify` run the tests of all cores
as `zen5` has them, whatever the plan of the search was. `rank` uses no plan.

## `curve start`: the Curve Shaper (Ryzen 9000)

**This stage is experimental**: no table it found has been proven yet (see "What is not proven yet" at the end of this section).
The result of `co start` does not need it.

The Curve Shaper is one table for all cores, with five frequency points (Min, Low, Med, High, Max). The CO search tests a core
at its highest clocks. This stage finds, band by band, the one correction that all cores share there. Without a finished CO
search, `curve start` runs that search first.

It has two parts. The **search** holds the CPU inside one band's frequency window (through `amd-pstate`) and looks for the
lowest value of that band that every core holds. For each test it writes the Curve Shaper itself: the core keeps its CO result,
and the table has the value under test. The **test of the table** then writes the whole table that the search found, and raises
it until it passes. You enter only that table in the BIOS.

Both need a CPU on which the shaper can be written and read back at runtime. `curve start` finds out by itself, in about 40
seconds ([how](#experimental-the-curve-shaper-at-runtime)). Where it does not work, the search emulates the table: it shifts the
CO of every core by the value under test, inside the same windows. The stage then gives you the table right after the search,
and only `curve verify` tests it.

- **Bands.** The windows end at 3600, 4200, 4800 and 5300 MHz (`--points`) and at the CPU's maximum. A CPU whose maximum is not
  more than 50 MHz above 5300 MHz gets the same shares of its own maximum: 3325, 3875, 4425 and 4900 MHz with a maximum of 5271 MHz (a 9800X3D).
  These points were measured on
  a 9950X ([SkatterBencher](https://skatterbencher.com/2024/09/06/undervolt-ryzen-9000/)). Your CPU may have others, so where the
  table can be written at runtime the stage [measures them first](#experimental-where-the-points-of-the-curve-shaper-lie). On a 9600X
  the voltages of two tables fit a High point at 5525 MHz ([how it was measured](METHOD.md#why-the-searches-use-these-loads)). So the stage takes the High point
  to be anywhere from the one given up to the CPU's maximum, and you need not know it.
  `sudo gratwanderung-tune curve probe` checks in 30 s that the windows hold. Where the two CCDs of a CPU have their points in
  different places, each CCD gets windows of its own ([below](#experimental-where-the-points-of-the-curve-shaper-lie)).
- **Max stays at 0**: the CO result was found at those clocks. **High** acts on the clocks up to Max as well, so a negative High
  is also tested in a window of its own between the two (`Boost`), and goes no lower than every core passed alone. With a High
  point less than 200 MHz below the maximum there is no such window, and High does not go below 0.
- **Med** acts on the clocks above its point too, where the table climbs to High's value and where a CPU with all cores loaded
  often runs. So a Med below High is also tested in the window `Slope`, which ends halfway between the Med point and the
  maximum. The table is in effect there as it is, wherever the points of your CPU lie. What does not hold raises Med. Above that
  window, up to the High point, a low Med still takes some steps (Med −17 and High 0 on a 9600X: about 5 steps at 5.3 GHz),
  and a core that stays busy while the others pause runs there.
- **The join step.** A window's cap takes away a core's choice of its clock. So where the search writes the table, a test of
  a core at a value below 0 in `High`, `Boost` or `Slope` ends with that core busy with FFT code while all the others switch on
  and off together: 1 minute in a short test, 12 in a long one, with the clocks free from the Med point up.
  [The same work froze a 9600X in the test of the table](METHOD.md#why-the-searches-use-these-loads) at values that every other load had passed. **In the search
  the step has not found that failure**: the core in question passed 12 minutes of it at Med −24, and in the test of the table it
  had stopped within 6 seconds of its turn at Med −19 to −22. What makes the difference is not known, so the test of the table
  still decides. A search that emulates the table cannot leave the clocks free and
  has no such step. It takes the middle of the two values in `Slope`, the lowest it can be: one step less then raises Med by 2,
  and with a High point below the maximum Med can come out higher than it had to ([what a simulation showed](METHOD.md#why-the-searches-use-these-loads)).
- **The test of a band** goes over the cores one at a time, the others 2 steps above the offset under test, with four loads.
  Short tests (1 minute per load) find the offset. To prove it, every core takes a long test of 52 minutes there
  (`--band-core-minutes`): [a short one is not enough](METHOD.md#why-the-searches-use-these-loads). Then all cores run
  together for 10 minutes (`--band-minutes`). A failure raises the band by 1, and only what has not passed at that offset or below
  runs again.
- **Once all cores have failed together in a band**, every later test of all cores there takes at least 60 minutes, also in the test of
  the table and in `curve verify`. `status` lists them in the last row of the band: `all cores: -26X -25X -24ok`.
- **Every test of a core begins on a hot CPU**: all cores are loaded for 20 seconds, 8 steps above the CO result, then a storm
  runs on the core about a second later, inside the window (one storm in a short test, four of 2 minutes in a long one). The table
  itself is tested this way later, and a failure there costs more time than here. The storms count by their
  temperature, as in `co start`. Before them 2 seconds of light code run at the new value.
- **Range.** From −30 (`--range`) up to CO 0 on every core. −50 is the CPU's limit for the CO alone. CO and shaper together can go
  below it, and on a Ryzen 5 9600X the voltage goes on falling there ([measured](METHOD.md#why-the-searches-use-these-loads)). A search that
  emulates the table ends where the first core would reach −50.

Expect 43 to 50 hours on 6 cores for the search and 4 to 5 days on 16 (calculated, not measured): nearly all of it is the long test of
every core in every band. `--band-core-minutes 26` saves about a third, for a result that is less well proven. `--loads` and
`--fresh` are the stage's here: `--loads` names the loads of its tests, and `--fresh` starts the stage over and keeps the CO result.
`--plan`, `--floor`, `--margin` and `--known-fail` go to the CO search that `curve start` runs first when there is none.

**The test of the table** follows by itself: the tool writes the CO per core and the five shaper values, and runs the tests listed
below for `curve verify`, about 8 hours on 6 cores if nothing fails. After a failure it raises the table and goes on. What passed at
a lower table is not repeated. Every write is read back, and a crash is charged to the test that ran. CO and Curve Shaper are
back at 0 after a `stop`, after an error and at the end. It gives up after 20 failures.

**A value above 0 is only for bands that the CO search does not test.** A core that fails where the table takes nothing has a CO
that is too low, and a positive value for all cores would hide that. So in High and Max, where the tests of `co start` run, no
value goes above 0: the CO of the core that failed goes up by 1 instead, in the search and in the tests of the table. (If the
failure names no core, every CO goes up. A core that is at CO 0 already and fails there ends the stage: it is unstable at stock
settings.) Min, Low and Med can become positive, when a core fails inside their windows. The stage
reads from the logs of the CO search at which clocks its tests ran: on a CPU that runs all cores inside Med at its power limit,
Med counts as tested too.

**Enter the result** when `status` says so: the CO per core and the five shaper values, the same value in all three temperature
columns of a band. Reboot, then run `sudo gratwanderung-tune curve verify`. It tests what the BIOS really does, so it decides:

- **It writes nothing**, and it does not start after a CO value was written since boot (a search, `co set`, `rank`): reboot first.
  With a table in the BIOS, values written at runtime passed where the same values entered in the BIOS failed within minutes.
  That was one CPU, at a SoC voltage that turned out too low, and why is not known, so this check stays, also for a table that
  passed at runtime.
- **It compares the shaper in effect with the result**, where the shaper can be read, and names a field that is different. If your
  BIOS does show the right values, `--table-entered` goes on.
- **Every core alone**, first: four storms of 2 minutes, each right after 20 seconds of load on all cores, then the stage's loads
  for 18 minutes. A table can fail a core on a hot CPU within seconds and pass it for 18 cool minutes.
- **All cores together**: every kind of work in turn (15 minutes), the join test, the jump test and the long test of all cores as in
  `co start` (an hour each with 6 cores, and 75 minutes), then all phases for an hour (`curve verify --final-hours` changes
  that last part).
- **Every band alone** inside its window, 10 minutes each, or 60 where all cores have failed together before.

That is about 8 hours on 6 cores. A core that fails alone is tested again inside every band's window, to find the band that is too
low for it. Then the tool raises the table, `status` shows the new one for the BIOS, and the next round begins with that core. If
the machine does not boot with the values, clear the CMOS.

When all cores together fail, the bands are tested alone: one that fails is raised by 2, and when none does, every band below 0
is raised by 1. If the core that failed was the busy core of the join test, the engine's log tells the lowest clock it ran at, and
only the bands whose value can act there are tested and raised. A busy core runs no slower than all cores together, and Min
and Low take nothing up there.

**What is not proven yet.** Take the table as a proposal until the tests of the table itself have passed. So far:

- **The search in its present form has not run to its end on hardware.** The join step of the search and the rule for the bands
  after a failure of a busy core were built after the run below. The step has run once, in the window `Slope` of one 9600X
  (2026-12-29): all six cores passed 1 minute of it at −24, and one core 12 minutes. It did not find the failure of the test of
  the table that it was built for (next point). The rule for the bands has not run on a CPU.
- **The stage has not run on a CPU with two CCDs.** On a 9950X the points of all 16 cores were measured, and the two CCDs have
  different ones ([what was measured](#experimental-where-the-points-of-the-curve-shaper-lie)). The windows for each CCD that
  follow from that have run against simulated hardware only.
- **The test of the table at runtime has run twice**, on one Ryzen 5 9600X. On 2026-12-26 its first table froze the PC after 4
  hours. The tool raised every value by 1, and that table passed. But the work that ran at the freeze did not come up again on that
  core, and the CO search had never run it, so the CO result may have been too low and not the table. The join test was built for
  this. It ran for an hour with the same CO values and no table, and passed.
  On 2026-12-29 a search that wrote the table for every test ended with Min −30, Low −30, Med −24. The tests of that table
  froze the PC four times in a row: once with a core alone, then three times in the join test, an hour apart, each time within 6
  seconds of the same core's turn as the busy core. The tool raised the table by 1 or 2 after each freeze. The run was stopped at
  Med −19 ([what was measured](METHOD.md#why-the-searches-use-these-loads)). The window `Slope` was then searched again with the join step, and that run was
  stopped before it tested a table.
- **Two tables of earlier searches did not hold in the BIOS.** Those searches emulated the table. The first passed the verification
  of that time, which gave each core 18 cool minutes. Then the PC froze under a benchmark that loads all cores, and with 3 steps of
  margin a storm on one core failed twice within 13 seconds on a hot CPU. Without the table the same CO values ran such storms for
  93 minutes. The SoC voltage was too low in those runs, so they prove nothing for certain
  ([METHOD.md](METHOD.md#why-the-searches-use-these-loads)). With the second table the PC froze 2 minutes into the tests of all
  cores, and it froze without the table as well: there the fault was in the CO result, and the long test of all cores was built
  for it.
- **An emulated table rests on two assumptions**: that one step of the shaper equals one step of the CO, and that the points of
  your CPU are the ones above.

## `rank start`: which loads does my CPU need?

A search is as good as the loads it tests with, and **no single load fails every core**. On the author's CPU some cores fail in
process storms, others when AVX-512 work is switched on and off. Another CPU, above all a Zen 4, may need other loads. `rank`
measures it, core by core, after a CO search:

```
sudo gratwanderung-tune co start                # until status shows a pass and a fail one step apart for every core
sudo gratwanderung-tune stop
sudo gratwanderung-tune rank start
gratwanderung-tune status                       # the result, and the command that uses it
```

How it chooses:

- One core at a time is set 1 step past its limit, every other core 5 steps above its own. Every load runs on it for at most
  2 minutes (`--minutes`), in random order. A test ends at the first error or crash.
- **Every core has a race of its own.** Once a core has failed, the loads that failed it stay, with the hardest ones of all
  cores, for 3 rounds (`--rounds`). A core that no load fails goes one step further, with every load again, up to 5 steps.
- Every second round runs on a hot CPU: before each of its tests all cores are loaded for 20 seconds, as before a storm of a long
  test. Some failures come on a cool core at its highest clock, others only on a hot one.
- A load **covers** a core once it has failed it twice. One failure may be chance: such a core runs up to 3 rounds more, and stays
  marked as "once: not certain" if no load fails it again.
- The result is the **smallest set of loads that covers every core that failed**: for each core its hardest load, or one with at
  least half as many failures per minute that chance alone may separate from it and that another core needs as well.
- A core that no load failed is listed as **NOT COVERED**. Its limit is then only as good as the loads that did not fail it.

```
LOADS FOR EVERY CORE THAT FAILED: storm, storm-fma-mem256
  core 0: storm, 3 of 3 tests failed
  core 3: storm-fma-mem256, 2 of 5 tests failed
  core 5: NOT COVERED, no load failed it down to -43
The loads of the CO search (storm, storm-full) are not enough for core(s) 3: the limit found there may be too deep. To search with the loads above:
  sudo gratwanderung-tune co start --cores 3 --loads storm,storm-fma-mem256
```

Every load of a search has the full test time to itself, and the load that failed a core last goes first on it. A failure in
a storm on a hot CPU does not count for that order, also when the storm has the name of a load: on a hot CPU it is another test.
So more loads make a search longer, never weaker: each extra one adds about 5 hours to a CO search on 6 cores. If `rank` shows
that a default load stands for no core of yours, you can leave it out.

| Load | What runs on the core | Default of |
|---|---|---|
| `storm` | Storms from idle: one thread computes AVX-512 `fma`, beside it short processes take fresh memory, one at a time | `co`, `curve` |
| `storm-full` | One storm without a pause: 3 processes at a time, each takes fresh memory, then runs a heavy kernel. The hottest load of one core | `co`, `curve` |
| `storm-fma-mem256` | Storms from idle, 2 processes at a time: each takes 256 MiB of fresh memory, then runs `fma` | |
| `storm-gemm` | 2 processes at a time: fresh memory, then the AVX-512 matrix product | |
| `veryshort` | 4 processes of 1 to 8 ms at a time beside a busy thread | `curve` |
| `switch` | AVX-512 work switched on and off, on both threads together or on each | `curve` |
| `burst` | AVX-512 work, busy 20 µs to 5 ms, asleep 20 µs to 50 ms | |
| `light` | Light code at the highest clock | |
| `steady-gemm`, `steady-int`, `steady-fftdram` | Steady load: matrix product, integer as y-cruncher, and SSE2 FFT on data from DRAM as Prime95 | |
| `alone` | The whole default test on this core. It only scouts: the phase that fails a core joins its race as `only-PHASE` | |

Three more loads run only when `--loads` names them. They test **how the load arrives**: `transition` (changes between idle, light
code and heavy work on the core under test), and two that run on all cores while one core is past its limit, `transition-all` and
`jump-all` (the jump test of `co start`). Give them more time, because the load is on the core under test only a part of it:

```
sudo gratwanderung-tune rank start --loads transition-all,jump-all,transition,storm --minutes 10
```

A core that only a load on all cores fails is listed as not covered: the tests of one core in a search do not find that failure.

The one full race so far took 15 hours on 6 cores, with 6 resets. Useful options: `--cores 2,3`, `--past 2` to begin further past the limits,
`--offset=-25,-29,...` to give the limits yourself, and `--band med` (or `min`, `low`, `high`, `max`) to race inside one band of the
Curve Shaper, after or during a `curve` search, where other loads may win. The CO is back at 0 after every test.

The result file is `/var/lib/gratwanderung/load-rank.json` (with `--band`, `load-rank-BAND.json`): `chosen` (the loads, the load
of each core, the cores not covered), `ranking` and `by_core` (failures per minute with their 90 % range), and every test.

## Which hardware the tool writes to

Curve Optimizer values are written through the SMU, only on Ryzen 7000 (Raphael) and 9000 (Granite Ridge) desktop CPUs, and
only after these checks: the CPUID and the driver agree on the CPU, and the map from Linux cores to SMU slots, read from the fuses,
agrees with the SMU's power table under load, and a write test sets each core to −1 alone and sees no other core move. Every write
is read back, and a different value stops everything. The tool writes −50 to +10 and never sets a voltage directly.
The Curve Shaper is written on a Ryzen 9000 only, −50 to +30, and by a search only after `curve start` has shown on this machine
that a write takes effect and reads back.

- Only a Ryzen 9000 with one CCD is confirmed on hardware. On a Ryzen 7000, a CPU with two CCDs or an EPYC the same checks run, and
  the log of a new search says what nobody has checked there yet. [TESTING.md](TESTING.md) has the order of steps for such a CPU.
- On one Ryzen 9 9950X (two CCDs) the start of a search has run (2026-12-29 and 30): the core map from the fuses agreed with the
  measured one, the write test passed on all 16 cores, and every core was tested at its first value, the first two also at
  their second. Four of these tests failed, all on cores of the first CCD: two crashed the test program and two froze the PC. The
  watchdog reset it, and the search went on by itself with the next core. `stop` set every core back to 0. No search has run to
  its end on such a CPU.
- When the power table gives no clear answer about the cores, nothing is written, on any CPU: the map from the fuses is never used
  unchecked.
- Notebook CPUs get no writes, with any option: their BIOS has no Curve Optimizer to enter a result in.
- `sudo gratwanderung-tune co probe` is read-only and shows the core map. The line to look for is "PM-table calibration agrees
  with the fuses".

## How a failure is charged to a core

- A failure in a test of one core is that core's, since only it was loaded and the others had room.
- A **machine check** of a per-core bank (load-store, instruction fetch, L2, decode, execution, floating point) names its core in
  the hardware. It counts against that core, also when another one was under test. Machine checks of shared banks (L3, memory
  controller, data fabric) name none.
- A corrected memory error (ECC) does not fail a CO or `curve` test. It is logged.
- **One flipped bit in a memory word** is charged to no core. That is the sign of the RAM path (the memory, its voltages, the
  SoC voltage, the memory speed). A core that is too low loses whole bytes or crashes. The test is repeated, and `status` lists
  the error. The second one halts the search: test the memory with `sudo gratwanderung ram`, fix what it finds, and give the
  start command again.
- A test does not count and is repeated when the machine slept, the CO or the Curve Shaper changed, a frequency window was not
  held, or the engine was killed (out of memory). Four such results in a row halt the search with a note.

## Earlier results, files, and removing everything

`gratwanderung-tune results` lists every search on this machine with its result, the oldest first.

A new start over a finished search, and `--fresh`, first save the old state in `/var/lib/gratwanderung/archive/`. To put one
back: `stop`, then copy it over `/var/lib/gratwanderung/co.json` (and `shaper.json` of the same time for a `curve` result).

| Path | What |
|---|---|
| `/var/lib/gratwanderung/` | The state and result of each search: `co.json`, `shaper.json` (`curve`), `rank.json`, `load-rank*.json` |
| `/var/log/gratwanderung/` | A log per search (`co.log`, `shaper.log`, `rank.log`) and one for every run of the engine |
| `/usr/local/lib/gratwanderung/` | The copies of the programs that the service runs |
| `/etc/systemd/system/gratwanderung-tune.service` | Only while a search is active |
| `/run/gratwanderung/` | The kernel settings and cpufreq limits to restore |

While a search runs it also changes the Curve Optimizer at runtime (`curve` the Curve Shaper and the cpufreq limits too), kernel
settings (a lockup restarts the machine) and the hardware watchdog. All of that goes back by itself when the search ends, on `stop`, and
at every restart. The kernel modules it loads (`ryzen_smu`, `sp5100_tco`, for `curve` also `msr`) stay until the next restart.

`sudo gratwanderung-tune uninstall` removes the service, the copies and the state (save the results you want to keep first),
with `--purge-logs` also the logs. The BIOS values stay as you set them.

## Experimental: voltage series and memory readout

These are not checked for this release. You set each voltage in the BIOS. The tool tests it and says which value to try next.
It never sets a voltage and writes nothing to a DIMM.

```
sudo gratwanderung-tune soc start --volts 1.20     # the SoC voltage set in the BIOS now (each step runs 30 minutes)
sudo gratwanderung-tune dram start --volts 1.35    # the DRAM voltage (VDD and VDDQ together)
gratwanderung-tune status                          # the result and the next value to set
sudo gratwanderung-tune dram volts                 # after the BIOS change: the advised value is set now
sudo gratwanderung-tune dram fail 1.24             # a value that did not boot
sudo gratwanderung-tune memory                     # speed, timings and voltages as they are now
```

After a pass the advice is 20 mV lower, after a failure halfway back, and at the end **30 mV above the lowest pass**: a
30-minute test misses rare errors, and here they are silent bit flips, not crashes. With the iGPU's sensor `status` also shows the
lowest SoC voltage of each step: on a 9600X set to 1.20 V it read 1.19 V most of the time and 1.17 V at the lowest. A low reading
did not go together with failures there, so it is for information. The `soc` series reads the voltage from
the iGPU's sensor and loads the iGPU as well (`gratwanderung-gpu`). `--with-co` applies the CO result during its tests.

## Experimental: the voltage the cores ask for

```
sudo gratwanderung-tune vid                        # 5 seconds, --seconds 60 for longer
```

For each core it shows the CO in effect, how busy it is and the clock it ran at, then the voltage asked for (the VID) with its clock,
and the core rail, which all cores share: volts, amps and the temperature of the voltage regulator.

It only reads: it starts no load, sets no clock limit and writes no CO value. It needs the kernel's `msr` driver (`sudo modprobe msr`
where `/dev/cpu/0/msr` is missing). The CO and the core rail also need `ryzen_smu`. Reading wakes an idle core ten times a second.

- **Compare readings with one busy core**, at the same clock and temperature. On a Ryzen 5 9600X every core shows the same VID: that
  of the busy core. So run a steady load on one core in another terminal, for example
  `gratwanderung cpu --cpus 4 --phases full --mix fma --mem 0 --duration 2m`.
- **The clock asked for and the clock the core ran at should be close** on a core at 100 %. If they are far apart, do not trust the
  VID on that CPU either: it comes from the same register as the clock asked for.
- **The VID contains the Curve Optimizer**: on core 4 of that 9600X, held at 4.2 GHz, 10 steps were 25 mV (one measurement, in steps
  of 5 mV). At other clocks a step was 1.5 mV (3.6 GHz) to 7.4 mV (5.4 GHz).
- **It contains the Curve Shaper too**: a table in the BIOS made it 30 to 45 mV lower between 3.6 and 5.4 GHz on that CPU. No result
  of a search rests on the VID.

## Experimental: the Curve Shaper at runtime

```
sudo gratwanderung-tune curve live-test            # about 40 seconds
```

`curve start` runs this check by itself, before its search, and sets all five points to +1 for a moment. The command shows every
step of it. The commands of the SMU are public ([ZenStates-Core](https://github.com/irusanov/ZenStates-Core)), but whether the
read answers with the table may depend on the SMU firmware. **On a Ryzen 5 9600X with SMU firmware 98.84.0 both work** (one run,
2026-12-25): 10 steps on the Low point moved the voltage from 995 to 1020 mV and back, and every read gave back what was
written. This command finds out on your machine: it raises the Low point by 10 steps, which is more voltage and so makes nothing
unstable, measures the voltage of one loaded core at 4.2 GHz before, with and after it, and compares what it reads with what it
wrote. For a moment, and without a load, it also writes −1, −2 and +3 there, to see that the three temperature columns are kept
apart, with their signs (not which column is for which temperature). At the end the old values go back. A reboot brings back the
BIOS values in any case.

It needs Curve Optimizer 0 on every core, no running search, and the kernel's `msr` driver (`sudo modprobe msr`, but `curve start`
loads it itself). If you have a Ryzen 9000, its output helps: send it with a hardware report.

## Experimental: where the points of the Curve Shaper lie

```
sudo gratwanderung-tune curve points               # about 8 minutes for each core it measures
sudo gratwanderung-tune curve points --cores all   # every core: do the cores, or the CCDs, have the same points?
```

The table has one value for each of five frequency points, and between two points both values act, each with a share that changes
with the clock. No document says where the points lie, and they differ between CPUs. Where the table can be written at runtime,
**`curve start` measures them once, before its first search, and tests each value inside a window that ends at its point.** The
result is kept with the other state: it belongs to the CPU, and it is measured again only when a new version of this tool measures
in another way, or with this command. Where the table cannot be written, the search keeps the assumed points.

How it measures: one core runs light code, and all CPUs are held below one clock after another, from the highest down, every 50
MHz. At each clock the voltage that the core asks for is read with the table at 0, with all five points raised by 10 steps, and
with each point raised alone. **A point is only ever raised**, which is more voltage and so makes nothing unstable. The Curve
Optimizer is not touched, and at the end the table is at 0 again. The share of a point at a clock is what its 10 steps add to the
voltage there, out of what the steps of all five add. The points are the five places that explain all shares best, with
straight lines between them. The command prints them with the range each can lie in, and how well the lines fit.

`curve start` measures the first core of each CCD. When every measured core has the same points (within 50 MHz), the stage
holds all cores in one window with them. A High point at or above the CPU's maximum is taken just below it.
The command needs what `curve live-test` needs, and every field of the Curve Shaper at 0 in the BIOS. The result is in
`gratwanderung-tune report`, with every reading: if you have a Ryzen 9000, it helps.

**A CPU with two CCDs whose points differ gets windows for each CCD.** The table stays one for all cores, and so do the order
of the search and its rules. Only the clock a core is held at changes: in a test of a band every core is in the window of its
own CCD, which ends at that CCD's point. It works like this:

- The points of a CCD are the middle value of its cores whose readings the tool accepted. When it does not accept the readings
  of a core, `curve start` measures the next core of that CCD, at most three per CCD (about 8 minutes each).
- Min, Low and Med of a CCD's cores must lie within 100 MHz of each other's middle. Cores of one CCD that differ more would each
  need a window, and the stage then keeps one set of windows with the assumed points. So it does when a CCD has no core whose
  readings count. High is left out of that comparison: it often lies above the clocks a core reaches.
- The windows between two points (`Boost`, `Slope`) are searched only when every CCD has them. Without one, the rule of a CPU
  without it holds for the table: High not below 0, or Med not below High.
- Before the search the windows of every further CCD are tried on its first core for 30 seconds. A window of High or Max
  above the clocks those cores reach counts as held: they run at their own maximum there.
- All cores together are one run of the test program, which reads the fastest CPU. Its clock is checked against the window
  that ends highest, so that check is weaker for the cores of the other CCD. The same holds for the join step.
- `status` lists the windows of each CCD. `rank start --band` is refused on such a stage: the race holds every core in one
  window.

**None of this has run on a CPU with two CCDs yet**, only against simulated hardware. If the kernel does not take a limit on
such a CPU, the test does not count, it is repeated, and after four times the stage stops with that reason.

**What was measured so far** (2026-12-29, one CPU of each kind):

- **Ryzen 5 9600X**, two cores: Min 3650, Low 4200, Med 4800, High 5500 MHz, the same on both. Max takes nothing at the clocks a
  core reaches.
- **Ryzen 9 9950X**, all 16 cores: the two CCDs have different points, and the cores of one CCD the same within 100 MHz. Low
  and Med are where the 9600X has them, on every core (4135 to 4245 and 4750 to 4870 MHz). The cores of the first CCD have Min at
  3875 to 3970 MHz, High at 5175 to 5240 MHz and Max near 5800 MHz, which is above the clocks they reach. The cores of the second
  CCD have Min at 3575 to 3640 MHz. Six of them have High at about 5500 MHz, as the 9600X has, above the clocks they reach (5265
  to 5410 MHz). On the other two the measurement put High at the highest clock the core reached.
- **On seven of those 16 cores the tool did not accept its own readings**, five of the first CCD and two of the second: at 8 to
  10 of about 38 clocks the five points raised one by one did not add what all five add together. The likely cause, not proven:
  another core asked for more voltage than the core under load. A core of the second CCD needs up to 145 mV more at the same
  clock, and the measurement holds every core below the same clock. The first core of the first CCD is one of the seven.
- **The windows that follow for that CPU**, from the cores whose readings count: they end at 3925, 4200, 4825 and 5175 MHz on
  the first CCD and at 3600, 4200, 4800 and 5500 MHz on the second. With one set of windows at the assumed points, High would be
  tested at 5300 MHz on the first CCD, where Max already takes a part of the table's value.

The tests of the table at the end run at free clocks and do not use the points, so a table that passed them was tested where
it acts, whatever the windows were.
