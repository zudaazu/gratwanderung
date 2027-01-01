# Changelog

## 0.1.0 (not released yet)

The first public release.

### The searches (`gratwanderung-tune`)

- `co start`: the Curve Optimizer limit of every core (Ryzen 7000 and 9000). One core is tested at a time, with every other core
  near its own limit, then each core alone at its result, then all together: one core busy while the others switch on and off, a
  storm that jumps between the cores, a long test with one load, many times from idle, then every kind of work. After a freeze
  the log names the core that stopped first, if the others went on for a moment. If not, the cores are tested one by one. Long
  tests and the end test begin with storms on a heated CPU, which count only when they ran hot. One flipped bit in a memory word
  is charged to no core. No number of failures stops a search: a core moves up as often as a test fails on it, from 0 on above
  it, and only a failure at +10 ends the search. Once the default test at the end of an end test has failed a core, it runs
  first in that core's end tests, and for as long as a load.
- Search plans: the tests of a CO search are in a text file, one line each, in the order they run. `gratwanderung-tune plan` shows
  the built-in one for your CPU and checks your own, and `co start --plan FILE` uses it.
- `curve start` (Ryzen 9000, experimental): the Curve Shaper on top of the CO result, one value per frequency band, each tested
  inside that band through the `amd-pstate` limits. Every test of a core begins with a storm on a heated CPU. The clocks between
  two points are tested too, from Med up to the maximum. Where the Curve Shaper can be written and read back at runtime (`curve start`
  checks it), every test writes the table itself, and above the Med point a test of a value below 0 ends with that core busy while
  all others switch on and off, at free clocks. The stage then tests the whole table and raises it by itself until it passes,
  and you enter only that one in the BIOS. After a failure of a core that never idled it raises only the bands that act at its
  clocks. A CPU whose two CCDs have their frequency points in different places gets frequency windows for each CCD (tested
  against simulated hardware only). Elsewhere the search emulates the table with the CO. `curve verify` tests the values you
  entered in the BIOS: every core alone on a heated CPU first, then all cores together, then every band. It writes nothing, it
  does not start after a CO value was written since boot, and it names a shaper field that is not the result's.
- `rank start`: which loads make the cores of this CPU fail. Every core has a race of its own, and the result is the smallest set of
  loads that fails every core that failed, with the command that searches with it (`--loads`). With `--band` inside one band of the
  Curve Shaper. It can also compare tests of how the load arrives, on one core or on all of them (`transition`, `transition-all`,
  `jump-all`).
- A search runs as a systemd service, survives the crashes it causes, and goes on by itself: a hardware watchdog resets a frozen
  machine, and every crash is counted against the values that were applied.
- Values are written through the SMU only after the core map was cross-checked, every write is read back, and the CO is back at 0
  after a search. Never on notebooks.
- A search pauses when the board, the BIOS version, the memory speed or the maximum clock changed since it started. On another CPU,
  also of the same model, it has to start from the beginning. The answer to an SMU command counts by the SMU's own response register:
  `ryzen_smu` 0.1.7 reports a rejected command as done.
- `status` and `status --watch` show how long a search has run: through a reset and the boot after it, not while it is stopped.
- `status --watch`, `results` (every search so far), `stop`, `doctor` (what is missing, with the install command for your
  distribution), `report` (one file for a hardware report, without your user and host name), `recovery test`, `uninstall`.
- `report --new-cpu`: on a CPU nobody has reported yet, one command reads what it takes to confirm or add it: the core fuses, and the
  SMU's power table while one core after another is loaded. It writes no value.

### The stress test (`gratwanderung`)

- One static binary for Zen 4 and Zen 5 that runs on any Linux distribution.
- `cpu`: load jumps between idle and full boost, single cores at their highest clock, process storms, switching between scalar, AVX2
  and AVX-512 code, and 18 checked compute kernels. Crashes, hangs and wrong results name their CPU.
- `ram`: a DDR5 test over almost all free memory, with a report that tells a wrong read from a wrong stored value and names the data
  lines and the DIMM temperatures. It stops when a DIMM reaches 85 °C (`--dimm-limit`, exit code 4).
- `selftest` makes 34 faults on purpose and checks that each is found. `info` describes the machine for a report.
- A full-screen display, plain lines through a pipe, and a log that is on disk before the machine can freeze. The summary names the
  lowest SoC voltage of the run (with an iGPU).

### Experimental

- `gratwanderung-tune soc` and `dram`, series for the SoC and the DRAM voltage that you set in the BIOS. `gratwanderung-tune memory`,
  a readout of speed, timings and voltages. `gratwanderung-tune vid`, a readout of the voltage the cores ask for, their clocks and
  the core rail. `gratwanderung-tune curve live-test`, which finds out whether the Curve Shaper can be written and read back at
  runtime. `gratwanderung-tune curve points`, which measures where the frequency points of the Curve Shaper lie on a CPU (`curve
  start` does it once by itself, where the table can be written). `gratwanderung-gpu`, a checked load for the iGPU.
