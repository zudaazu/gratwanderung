# Gratwanderung

Automatically finds the lowest stable **Curve Optimizer** value of each core and, on Ryzen 9000, the lowest stable **Curve Shaper**
values. It runs on Linux, for **AMD Ryzen 7000 and 9000 series desktop CPUs (socket AM5)**. It also heavily tests **DDR5 memory** for
errors. The motivation for this tool came from the fact that current well-known stress tests could not catch all instabilities. The
aim of this tool is to automatically and reliably find as many instabilities as possible.

Steady stress tests miss instabilities. Gratwanderung switches its load between idle and full boost thousands of
times a second, starts storms of short processes, loads one core at a time at its highest clock, preheats the CPU, and checks every
result. The searches run by themselves: they change the values at runtime, count each crash against the core under test and go on after
a crash and reboot. At the end the tool presents the lowest stable Curve Optimizer and Curve Shaper values it has found.

**This early version has run on little hardware.** Reports from other hardware help most: [docs/TESTING.md](docs/TESTING.md).

[Safety](#safety) · [Is my CPU supported?](#is-my-cpu-supported) · [Step by step](#step-by-step) ·
[Reading the result of a test](#reading-the-result-of-a-test) · [Help](#help-and-problems)

## Safety

**A search crashes the PC on purpose.** Expect about 4 to 6 freezes and resets per core in a whole search.

- **Run it on a test system, not your main system.** Hard resets can damage files or corrupt file systems. I recommend installing
  CachyOS on a separate SSD just for this.
- **Stay within reach of the power button.** A hardware watchdog resets a frozen PC, but not every time.
- **Nothing is written to the BIOS or to a memory module.** A search changes the values only at runtime and a restart clears them.
  You enter the result in the BIOS yourself at the end.
- PBO, Curve Optimizer and memory overclocking can affect your warranty. This software comes with no warranty.

## Is my CPU supported?

| CPU | Stress and memory test | Curve Optimizer search | Curve Shaper search (experimental) |
|---|---|---|---|
| Ryzen 9000 desktop, EPYC 4005 | yes | yes | yes |
| Ryzen 7000 desktop, EPYC 4004 | yes | yes | no, these CPUs have none |
| Ryzen 8000G and 8000F, Threadripper 7000 and 9000 | yes | not yet | no |

Most of these models have not been tested yet: a whole search has run on a Ryzen 5 9600X, and on a Ryzen 9 9950X the checks and
the first tests of one ([what was tested, and how to test yours](docs/TESTING.md)). Before its first write the tool checks in two
independent ways which core is which, and it writes nothing when they do not agree.

**You can help with your CPU.** After [step 2](#2-install-and-check), this command reads what it takes to confirm or add it. It writes
no value and takes about 10 seconds per core. Attach its file to a
[hardware report](https://github.com/zudaazu/gratwanderung/issues/new?template=hardware-report.yml).

```
sudo gratwanderung-tune report --new-cpu
```

The stress and memory test run on any Linux distribution. The searches also need Python 3.10 or newer, systemd and the
[`ryzen_smu`](https://github.com/amkillam/ryzen_smu) driver, the one for the Curve Shaper also `amd-pstate`. Step 2 shows what is
missing on your system.

## Step by step

Do the steps in this order: to a search, a memory error looks like a CPU error.

| Step | What you do | Time on 6 cores |
|---|---|---|
| [1](#1-prepare-the-pc-and-the-bios) | Prepare the PC and the BIOS | 10 minutes, and the Linux installation |
| [2](#2-install-and-check) | Install, and check what is missing | 10 minutes |
| [3](#3-test-the-memory) | Test the memory | 2 hours, better a night |
| [4](#4-test-the-cpu-as-it-is-once) | Test the CPU as it is once | 30 minutes |
| [5](#5-test-the-reset) | Test that a frozen PC resets | 2 minutes |
| [6](#6-find-the-curve-optimizer-limits) | Find the Curve Optimizer limits | 28 to 34 hours |
| [7](#7-ryzen-9000-add-the-curve-shaper) | Ryzen 9000, optional: add the Curve Shaper | 50 to 60 hours |
| [8](#8-enter-the-values-and-check-them) | Enter the values, and check them | 1 hour, with the Curve Shaper 8 hours |

You can pause the long steps. With more cores they take longer.

### 1. Prepare the PC and the BIOS

**Two suggestions:**

- **Install Linux on a separate SSD, only for this test.** I recommend [CachyOS](https://cachyos.org). Unplug your other drives.
- **Cool the PC worse than usual**, to simulate the worst conditions of the hot season: a hot core needs more voltage, and values found in a cool PC can
  fail on a hot day. Turn the fans down a bit, or cover part of the case's air inlets and outlets. Leave it like that until the last
  step has passed, then undo it. **Do not overdo it.** Never stop a fan, never close the case completely, and keep the power supply's openings free. The memory test stops when a module reaches 85 °C.

**In the BIOS.** The limits depend on these settings, so choose them now and keep them:

1. Update the BIOS first, if you want to update it at all. The values a search finds can change slightly with the BIOS version.
2. Load the **memory profile** (EXPO or XMP) or your own timings, and set your desired **PBO limits** and the boost clock you will use.
3. Set the **Curve Optimizer to 0 on every core** and, on a Ryzen 9000, **every field of the Curve Shaper to 0**. Leave the CPU core
   voltage on Auto. You usually find both under Advanced → AMD Overclocking → Precision Boost Overdrive.
4. Turn off "Wait For 'F1' If Error", if your board has it (on ASUS under Boot → Boot Configuration).
5. Save the settings as a BIOS profile. A board can lose them in a crash.

The PC must **start without your help**: no disk passphrase, no boot menu that waits.

### 2. Install and check

Install the pending updates of your system first, and restart.

**On CachyOS**, these commands then install everything the searches need:

```
sudo pacman -S --needed base-devel git dkms python dmidecode paru $(cat /usr/lib/modules/$(uname -r)/pkgbase)-headers
paru -S ryzen_smu-dkms-git           # the driver, from the AUR
sudo modprobe ryzen_smu
```

On other distributions, `doctor` below prints the commands.

Download `gratwanderung-VERSION-x86_64-linux.tar.gz` from the [releases](https://github.com/zudaazu/gratwanderung/releases), then:

```
tar xf gratwanderung-*-x86_64-linux.tar.gz && cd gratwanderung-*/
sudo install -m755 gratwanderung gratwanderung-tune gratwanderung-gpu /usr/local/bin/
gratwanderung selftest               # must end with "selftest OK"
sudo gratwanderung-tune doctor       # what the searches still need
```

`doctor` prints the command that installs what is missing. Run it again until no line says `MISSING`.

If `sudo` does not find the programs, write `sudo /usr/local/bin/...`.

### 3. Test the memory

```
sudo gratwanderung ram --duration 2h
```

**The last lines must say `errors=0`.** Some errors come less than once an hour, so a whole night (`--duration 8h`) is better.

**If it finds an error**, change one thing in the BIOS and run it again from the start:

- Lower the memory speed by one step, or loosen the timings.
- Or raise a voltage by a small step: the memory voltage (VDD and VDDQ) within the limits of your modules, or the SoC voltage (never
  above 1.30 V).

Do not go on with a single error left. [What an error line says](docs/METHOD.md#reading-an-error-line).

### 4. Test the CPU as it is once

```
gratwanderung cpu --duration 30m
```

It must end without an error too. If the PC fails here, with the Curve Optimizer at 0, the cause is the BIOS settings (PBO, memory,
voltages), the cooling or the hardware. Fix that first.

### 5. Test the reset

**Save your work: this command resets the PC** within about 30 seconds.

```
sudo gratwanderung-tune recovery test --yes-reset-this-machine
gratwanderung-tune status            # after the restart: must say "passed"
```

If it does not reset, press the button and see [Troubleshooting](docs/TROUBLESHOOTING.md#there-is-no-devwatchdog). A search still
works then, but every freeze waits for you to press the power button.

### 6. Find the Curve Optimizer limits

Close your programs. Then:

```
sudo gratwanderung-tune co start     # starts the search, which runs in the background
gratwanderung-tune status --watch    # shows how far it is, at any time (q closes the view)
```

**Freezes and resets are normal now.** After each one the search goes on by itself, also when nobody logs in. If the PC is still
frozen after a few minutes, press the power button. To use the PC in between:

```
sudo gratwanderung-tune stop         # pause: every core back to 0
sudo gratwanderung-tune co start     # goes on where it was
```

At the end `status` shows one value for each core, core 0 first, for example:

```
RESULT (enter in the BIOS, Curve Optimizer per core 0..5): [-20 -24 -18 -28 -33 -31].
```

With a Ryzen 9000 you can now go on with step 7. In that case **leave the BIOS at 0**. Otherwise go to step 8.

### 7. Ryzen 9000: add the Curve Shaper

Optional and **experimental**: the Curve Shaper lowers the voltage further where there is room, mostly at low and medium clocks. No
table that this search has found is proven yet
([what is missing](docs/SEARCHES.md#curve-start-the-curve-shaper-ryzen-9000)).

```
sudo gratwanderung-tune curve start  # goes on from the result of step 6
gratwanderung-tune status --watch
```

Pause it with `stop`, and go on with `curve start`. When `status` says **enter in the BIOS**, it shows the Curve Optimizer value of
each core and five Curve Shaper values: Min, Low, Med, High and Max.

### 8. Enter the values and check them

**Without the Curve Shaper:**

1. In the BIOS, set the Curve Optimizer to "Per Core". Enter each negative value **3 steps closer to 0** than the result (−28
   becomes −25). Most boards ask for the sign and the number separately.
2. Check it: `gratwanderung cpu --duration 1h`.

**With the Curve Shaper**, the values for daily use are the Curve Optimizer 3 steps closer to 0, and the Curve Shaper exactly as
found. But first check the result itself, because `curve verify` accepts no other values:

1. Enter the values **exactly** as `status` shows them: the Curve Optimizer per core, and each Curve Shaper value in all three
   temperature columns (Low, Med, High) of its frequency.
2. After the restart run `sudo gratwanderung-tune curve verify`, about 8 hours. If something fails, `status` shows a new table: enter
   it, restart, and run the command again.
3. When it has passed, move each negative Curve Optimizer value 3 steps closer to 0. Leave the Curve Shaper as it is.

**Why the margin:** to be on the safe side. Right at the limit, a core might still fail from time to time.

**If something goes wrong later:**

- **The PC does not boot:** clear the CMOS (see the board's manual) and load the BIOS profile you saved in step 1. Then enter the values
  again, each Curve Optimizer value 3 more steps closer to 0.
- **The PC crashes or freezes in daily use:** run `gratwanderung cpu --duration 1h`. If an error line names a CPU, for example `cpu=10`,
  look up its core in the `core:cpus` line of `gratwanderung info`, and move that core 3 more steps closer to 0. If no line names a CPU,
  move every core.
- **You change the memory settings, the BIOS version or the PBO limits:** the values may no longer be stable. Set the Curve Optimizer and
  the Curve Shaper back to 0, and start again with [the memory test](#3-test-the-memory).

All options, and how to fit the tests to your CPU: [docs/SEARCHES.md](docs/SEARCHES.md).

## Reading the result of a test

- **Exit code 0**: no errors. Every other [exit code](docs/METHOD.md#exit-codes) is no pass.
- **The PC froze or reset**: the most common sign of a CPU voltage that is too low. The last lines of the log
  (`/var/log/gratwanderung` as root, else `~/.local/state/gratwanderung`) say what was running.
- **`COMPUTE ERROR`**, **`CHILD CRASHED`**, **`CHILD HUNG`**, **`WORKER STALLED`**: a wrong result, a crash or a hang. The line
  names the CPU.
- **`RAM ERROR`**: a wrong word in memory. [What the line says](docs/METHOD.md#reading-an-error-line).

## Help and problems

- Known problems: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). For anything else
  [open an issue](https://github.com/zudaazu/gratwanderung/issues/new/choose). `gratwanderung-tune report` collects what is needed in
  one file. Security problems: [SECURITY.md](SECURITY.md).
- `sudo gratwanderung-tune uninstall` removes what a search has installed and its results, with `--purge-logs` also the logs
  ([what a search changes on your system](docs/SEARCHES.md#earlier-results-files-and-removing-everything)).
- How the tests work: [docs/METHOD.md](docs/METHOD.md). Build it yourself: [CONTRIBUTING.md](CONTRIBUTING.md#building).

## License and credits

Copyright (C) 2026 Dario Romaniello. Free software under the GNU General Public License, version 3 or (at your option) any later
version ([LICENSE](LICENSE)), WITHOUT ANY WARRANTY. The release binaries contain Eigen and the GNU C Library
([THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)).

Built on the work of **ZenStates-Core** and **ZenTimings** (SMU commands, fuse addresses, memory registers), **`ryzen_smu`** (the
driver) and **Eigen** (the matrix kernel). **TestMem5** with the **anta777** configurations inspired the memory test, **CoreCycler**
the search for hanging threads. No code of TestMem5, its configurations or CoreCycler is used.

AMD, Ryzen, EPYC and Threadripper are trademarks of Advanced Micro Devices, Inc. This project is not affiliated with AMD or endorsed
by it.
