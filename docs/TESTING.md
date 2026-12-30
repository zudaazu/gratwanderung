# Testing Gratwanderung on your hardware

So far a whole search has run on a Ryzen 9000 with one CCD only. On one Ryzen 9 9950X (two CCDs) the first steps have run, up to
the first tests of a search (step 9, 2026-12-29). Everything else, above all every **Ryzen 7000**, has been tested only against
simulated hardware. This document is for you if you want to help change that.

## One command for a CPU nobody has reported yet

If you have little time, run this one. It needs the [`ryzen_smu`](https://github.com/amkillam/ryzen_smu) driver
(`./gratwanderung-tune doctor` shows how to install it) and the unpacked release archive:

```
sudo ./gratwanderung-tune report --new-cpu
```

- **It writes no value**, neither to the CPU nor to the BIOS. It loads one core after another for a few seconds and reads what the
  CPU says meanwhile: about a minute on 6 cores, three on 16. Close other programs first, they disturb the readings.
- It works on every AMD CPU with Zen 4 or newer cores, also where the searches refuse: Ryzen 8000G and 8000F, Threadripper,
  notebooks.
- It writes one file, `gratwanderung-report-….zip`, and sends nothing. Your user and host name are replaced. Read it, then attach it to a
  [hardware report](https://github.com/zudaazu/gratwanderung/issues/new?template=hardware-report.yml).

**On a Ryzen 7000 or 9000, five more minutes** make the report worth twice as much: set the Curve Optimizer in the BIOS to a different
small value for each core (core 0 to -1, core 1 to -2, and so on to -8, then again from -1), run the command again, and say in the
report what you set. That shows whether the numbers of the cores in your BIOS are the ones the tool uses. Set the values back
afterwards.

## All steps

The steps go from harmless to risky. Do as many as you are comfortable with, in this order, and stop at any point: a report of the
first steps alone already helps. At the end run `sudo gratwanderung-tune report`: it writes one file with the CPU, the results and
the logs, without your user and host name. Read it, then attach it to a
[hardware report](https://github.com/zudaazu/gratwanderung/issues/new?template=hardware-report.yml), with the outputs the tables
below ask for.

**Before you start**

- Back up your data. Steps 8 and later reset the machine, some of them many times.
- Use the release archive, unpacked in a folder of its own. The commands below are written as if the
  programs are installed (see step 2 of the README). From the unpacked folder, write
  `./gratwanderung` and `sudo ./gratwanderung-tune` instead.
- Read every output before you post it. `gratwanderung info` hides the UUIDs and the encryption options
  of the kernel command line, but your own boot options may say more than you want.

## Part 1: no root, nothing changes

| # | Command | What it proves | Send |
|---|---|---|---|
| 1 | `gratwanderung --version` and `gratwanderung info` | The program starts on this CPU and identifies it: family, model, CCDs, sensors | Both outputs |
| 2 | `gratwanderung selftest` | The error detection works on this CPU: it must end with "selftest OK" and exit code 0 | The last lines and the exit code (`echo $?`) |
| 3 | `gratwanderung-tune doctor` | What the searches need is found, and the install commands fit your distribution | The output, and any hint that did not work |

## Part 2: the stress test (no setting changes)

Run these at the settings you use every day. A machine that is stable should pass them. A failure at
stock settings is a finding in itself.

| # | Command | What it proves | Send |
|---|---|---|---|
| 4 | `gratwanderung cpu --duration 30m` | The CPU test runs to its end: the display, the sensors, the storms | The summary after the run and the exit code |
| 5 | `sudo gratwanderung ram --duration 1h` | The RAM test as root: the memory is locked, errors show physical addresses | The summary and the exit code |

## Part 3: root, read-only on the hardware

These read the SMU and write nothing to it. They load single cores for a short time.

| # | Command | What it proves | Send |
|---|---|---|---|
| 6 | `sudo gratwanderung-tune report --new-cpu` | Which SMU slot belongs to which core. It loads one core at a time for about 10 seconds (about 3 minutes on 16 cores) and compares what the SMU power table shows with the fuses | The file it writes. The important line on the screen is one of "PM-table calibration agrees with the fuses", "inconclusive" or "disagree" |
| 7 | `sudo gratwanderung-tune curve probe` (Ryzen 9000 only) | The frequency windows of the Curve Shaper stage (`curve start`) hold on this machine. It changes the cpufreq limits for about 30 seconds and restores them | The output |

Step 6 is what confirms a new CPU, or lets it be added: nobody has seen its output yet on anything but a Ryzen 5 9600X and a
Ryzen 9 9950X. If you go no further, send this.

## Part 4: the machine resets

| # | Command | What it proves | Send |
|---|---|---|---|
| 8 | `sudo gratwanderung-tune recovery test --yes-reset-this-machine`, then after the reset `gratwanderung-tune status` | The hardware watchdog resets a frozen machine within about 30 seconds, which every search relies on | The output of `status` |

## Part 5: a Curve Optimizer search (writes CO values, many resets)

This is the step that lowers the CPU's voltage on purpose, through Curve Optimizer offsets, until a core
fails. Read the README's safety section and [SEARCHES.md](SEARCHES.md) first. In the BIOS: Curve
Optimizer 0 on every core (and Curve Shaper 0 on Ryzen 9000), the PBO and boost settings you will use
later, and on ASUS boards "Wait For 'F1' If Error" off.

On a Ryzen 7000 or an EPYC nobody has run these commands yet, and on a CPU with two CCDs only step 9 has run, on one Ryzen 9
9950X. Please send step 6 before you start, and go on only if it says "agrees".

| # | Command | What it proves | Send |
|---|---|---|---|
| 9 | `sudo gratwanderung-tune co start`, after a few minutes `sudo gratwanderung-tune stop`, then `sudo gratwanderung-tune co get` | The cross-check and the write test pass on this CPU, the first values go to the right cores, and `stop` sets every core back to 0 | The first 40 lines of `/var/log/gratwanderung/co.log` and the output of `co get` |
| 10 | `sudo gratwanderung-tune co start` (it resumes), then `gratwanderung-tune status --watch` | A whole search: every crash is counted and the search resumes by itself, until it ends. That takes 28 to 34 hours on 6 cores | `status` at the end, and `/var/log/gratwanderung/co.log` |
| 11 | After step 10: `sudo gratwanderung-tune co get`, `systemctl status gratwanderung-tune` and `cat /proc/sys/kernel/panic` | Nothing is left active: CO 0 on every core, no unit, the kernel setting as before the search (note its value before step 9) | The three outputs |
| 12 | Enter the values `status` shows in the BIOS, reboot, then `gratwanderung cpu --duration 1h` | The result holds with the values the BIOS applies | The summary and the exit code |

## Part 6: which loads does this CPU need?

The loads of the search were found on one Ryzen 9000. **On a Ryzen 7000 this is the most useful test of all**: nobody knows yet
which loads find its limits. It needs a finished step 10, or that search stopped once `status` shows for every core a pass and a
fail one step apart. In the BIOS: Curve Optimizer 0 on every core.

| # | Command | What it proves | Send |
|---|---|---|---|
| 13 | `sudo gratwanderung-tune rank start`, then `gratwanderung-tune status` | Which loads make which cores fail: up to 15 hours on 6 cores, with resets | The report (`gratwanderung-tune report`) |
| 14 | The command that `status` shows at the end, if it shows one | Whether the limits change when the search uses the loads this CPU needs | The report |

On a Ryzen 9000 you can go on with `sudo gratwanderung-tune curve start` after step 11 (instead of step 12): it is
experimental and takes 50 to 60 hours more. Then the table goes into the BIOS and `curve verify` tests it (see [SEARCHES.md](SEARCHES.md)).

Afterwards, `sudo gratwanderung-tune uninstall` removes the service's copies and the state (make the report first).

## On a notebook

Notebook CPUs (Ryzen 7045HX, 9055HX, 9955HX, and the Zen 4 and Zen 5 notebook CPUs) get no Curve
Optimizer writes. Steps 1 to 5 are useful there, and two more:

| # | Command | What it proves | Send |
|---|---|---|---|
| N1 | `sudo gratwanderung-tune co start` | The tuner refuses and changes nothing on a notebook | The output |
| N2 | `sudo gratwanderung-tune report --new-cpu` | The core map of a Ryzen 7045HX or 9055HX, which share the SMU of the desktop parts. On the others, what the SMU shows | The file it writes |

## What happens with your report

A report of step 6 that says "agrees", together with a search that ran to its end, confirms that CPU
configuration: the tool then stops calling it unconfirmed. Reports of step 13 decide which loads become the default for a CPU generation. A report that says
"inconclusive" or "disagree" is just as useful: it shows where the tool must learn more before it writes anything.
