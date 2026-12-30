# Troubleshooting

Problems that have a known cause, what you see, and what to do. Start with `gratwanderung-tune doctor`: it
checks most of the requirements below and prints the command that fixes them on your distribution.

If your problem is not here, open an issue (see the README's "Help and problems").

## The stress test

### "this CPU (…) has no …"

```
gratwanderung 0.1.0: this CPU (…) has no avx512f. The program needs an AMD Zen 4 or Zen 5 CPU (AVX-512 with the extensions of Zen 4).
```

The CPU, or the operating system, lacks an instruction set the test uses. The program cannot run there
(exit code 2). Zen 3 and older have no AVX-512. In a virtual machine, pass the host CPU through (for
example `-cpu host` in QEMU). If the message says "no support for AVX-512 by the operating system",
the kernel has AVX-512 switched off.

### The terminal is broken after a crash

The full-screen display switches the terminal to another screen and mode. The engine restores it when it
ends, also after most crashes. After a reset or a `kill -9` it cannot. Type `reset` and press Enter (you
may not see what you type).

### The display looks wrong, or there is none

Through a pipe, with `TERM=dumb`, or with `--plain`, the test prints plain lines instead: that is
intended. A terminal smaller than 60 columns or 16 lines gets a compact display.

### The RAM test says it cannot lock its memory

Run it as root: `sudo gratwanderung ram`. Without root, the kernel may move part of the memory to swap,
and that part is then not tested in the DIMMs, and errors also show no physical addresses.

### The RAM test stopped: "DIMM … TOO HOT" (exit code 4)

A DIMM reached the temperature limit of 85 °C, where the normal operating range of DDR5 ends. The run is no
pass and no error of the memory. Give the DIMMs more air (a fan that blows over them) and run the test again.
`--dimm-limit C` sets another limit and `--dimm-limit 0` none: see
[the stop at a hot DIMM](METHOD.md#the-stop-at-a-hot-dimm). A `dram` series stops at this point and tests the
same voltage again at the next `dram start`.

### "RAM ERROR" in a CPU test or a search

```
!!! RAM ERROR #1 cpu=4 test=retention … xor=000000ff00000000 bits=8 DQ=0,1,2,3,4,5,6,7 PERSISTENT (wrong value in DRAM: …)
```

This does not have to be the memory. The line says that a word in memory is wrong, not who made it wrong, and a core whose
voltage is too low can lose part of what it writes. Look at `xor`, which marks the wrong bits:

- **Several bits, all in one byte** (two neighbouring digits of `xor`, as above), while a core runs with a negative Curve
  Optimizer or Curve Shaper value: most likely the core named by `cpu=`. A search counts it as a failure of the core under test
  and goes on by itself. There is nothing to do. In a test of your own, raise that core's value by a few steps.
- **One bit** (`bits=1`): most likely the memory, its voltages, the SoC voltage or the memory speed. A search charges it to no
  core, repeats the test, and halts at the second one.

To be sure, set the Curve Optimizer and the Curve Shaper to 0 in the BIOS and run `sudo gratwanderung ram`. Errors there come
from the memory or its settings. [METHOD.md](METHOD.md#reading-an-error-line) explains every field of the line.

### A run over SSH stopped

A dropped SSH connection ends a test that runs in the foreground (exit code 3). Start long runs inside
`tmux` or `screen`. The searches run as a service and are not affected.

### Exit code 2 after a CPU test that ran

A process storm could not start a single process, so the run is incomplete and no pass. The log says
why: usually a limit on the number of processes (`ulimit -u`, or `TasksMax` of the session or the
container), or too little memory.

### `gratwanderung-gpu`: "no GPU whose renderer name contains "raphael""

The iGPU is switched off in the BIOS, or it has another name. The program prints the renderers it
skipped: pass a part of the right name with `--match NAME`. The iGPU of a Ryzen 8000G, for example, is
not called `raphael`.

## Installing and starting

### "command not found" under sudo

`sudo` searches its own list of folders (`secure_path`), not yours. openSUSE's sudo, for one, searches
`/usr/sbin:/usr/bin:/sbin:/bin`, so it does not find a program in `/usr/local/bin`. Give the full path:

```
sudo /usr/local/bin/gratwanderung-tune status
```

or run the programs from the unpacked release folder (`sudo ./gratwanderung-tune …`).

### "gratwanderung-tune needs Python 3.10 or newer, found 3.6"

Install a newer Python and run the tuner with it. On openSUSE Leap: `sudo zypper install python311`, then
`sudo python3.11 ./gratwanderung-tune …`. The service of a search runs with the interpreter you started
the tuner with when it lives in a system folder (such as `/usr/bin`), else with the system's `python3` if
that is 3.10 or newer. A Python in a home folder or a virtual environment is not used for the service.

### The build stops: "… does not know -march=znver4"

The compiler is too old. Gratwanderung needs GCC 13 or newer (or 12.3), or clang 16 or newer. On Ubuntu
22.04: `sudo apt install g++-12`, then `make CXX=g++-12`. On Debian 12: `sudo apt install clang-16`, then
`make CXX=clang++-16`. The release archive needs no compiler at all.

### A search refuses to start: "systemd is not the init system here", or "read-only file system"

The searches run as a systemd service, and install it in `/etc/systemd/system` with copies of the
programs in `/usr/local/lib/gratwanderung`. Without systemd, or where one of these folders is read-only
(NixOS, image-based distributions such as Fedora Silverblue), every start refuses and changes nothing.
The stress test, `co get`, `co probe`, `memory` and `doctor` work there.

## The `ryzen_smu` driver

### "Key was rejected by service"

Secure Boot is on, and the kernel refuses a module whose signing key it does not know. DKMS signs the
modules it builds with its own key. Enrol that key once:

```
sudo mokutil --import /var/lib/dkms/mok.pub     # asks for a one-time password. On Ubuntu: /var/lib/shim-signed/mok/MOK.der
sudo reboot
```

At the next boot a blue screen (MOK manager) appears: choose "Enroll MOK", confirm, and enter the
password. Then `sudo modprobe ryzen_smu` works. `doctor` shows whether Secure Boot and the kernel
lockdown are on.

### The driver is not installed

`gratwanderung-tune doctor` prints the command for your distribution. The maintained driver is
[github.com/amkillam/ryzen_smu](https://github.com/amkillam/ryzen_smu). This project ran with version
0.1.7. On Fedora the kernel headers are `kernel-devel-$(uname -r)`. On NixOS the driver is the option
`hardware.cpu.amd.ryzen-smu.enable = true;` (the searches themselves do not run on NixOS, see above). After
a kernel update DKMS rebuilds the module. If `modprobe ryzen_smu` fails after an update, look at
`sudo dkms status`.

### "… also use(s) the ryzen_smu driver"

Another program (a monitoring tool, for example) has the driver's files open. The driver has one
argument buffer for everyone, and this tool's lock does not cover other programs. Close them while a
search runs.

## The searches

### "the cross-check of the core map is inconclusive"

The tool could not confirm which SMU slot belongs to which core, so it writes nothing. It loads one core at a time for this and
looks for the value that reacts in the SMU's power table: another program that loads the CPU disturbs it. Close such programs and try
again. If it stays like this, please run `sudo gratwanderung-tune report --new-cpu` and send the file it writes as a
[hardware report](https://github.com/zudaazu/gratwanderung/issues/new?template=hardware-report.yml): it lets the check learn the
power table of your CPU.

### "no Curve Optimizer writes on a notebook"

Notebook CPUs (a model name with HX, or a portable DMI chassis type) share the CPUID of the desktop parts,
but their BIOS has no Curve Optimizer to enter a result in. The tool writes nothing there, with any
option. `co get`, `co probe`, `memory`, `doctor` and `status` work.

### "the Curve Shaper exists on Ryzen 9000 only"

`curve` finds Curve Shaper values, which a Ryzen 7000 does not have. `sudo gratwanderung-tune co start` is the whole method there.

### `curve start`: no frequency windows

The Curve Shaper stage holds a core inside a frequency band through the cpufreq limits of `amd-pstate`. Check the driver:

```
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver     # amd-pstate-epp or amd-pstate
```

With `acpi-cpufreq`, add `amd_pstate=active` to the kernel command line, and check that CPPC is enabled
in the BIOS. `co start` does not need it. A running power manager (power-profiles-daemon, tuned,
tlp, auto-cpufreq) can rewrite the limits: `doctor` names it. Stop it while the Curve Shaper stage runs.

### There is no `/dev/watchdog`

The searches use the AM5 chipset's watchdog through the `sp5100_tco` driver, and load it themselves.
Some distributions blacklist the module. That only stops it from loading at boot, not the tool's
`modprobe`. If it still does not appear:

```
sudo modprobe sp5100_tco
sudo dmesg | grep -i sp5100
```

After a system update that replaced the kernel, the running one can load no driver any more, this one included. The commands that
start a search say so and change nothing: restart the PC first.

A message that the watchdog is disabled means the board's firmware switched it off. Without a hardware
watchdog a search still runs, but a total freeze then needs the power button, and the search resumes after
it.

### The board stops at a prompt after a few crashes

ASUS boards ask for F1 after a failed boot. Switch it off: Boot → Boot Configuration → "Wait For 'F1' If
Error" = Disabled. Other boards may have a similar setting.

### The machine waits at a passphrase or a boot menu after a crash

A search resumes by itself only when the machine boots without input. `doctor` reads the settings below
(without root it says which files it could not read, and `sudo gratwanderung-tune doctor` reads them all) and
names each one that would hold the boot:

- **An encrypted disk that asks for a passphrase.** An `/etc/crypttab` entry without a key file or a
  TPM2/FIDO2 token, or `cryptdevice=` / `rd.luks.uuid=` on the kernel command line without a key. Every
  crash then stops at the passphrase prompt until someone types it. The watchdog reset cannot help, it
  only brings the machine back to that prompt. Be at the machine while a search runs, or unlock without
  input: a TPM2 key (`sudo systemd-cryptenroll --tpm2-device=auto <device>` and `tpm2-device=auto` in
  `/etc/crypttab`), or a key file in the initramfs. `doctor` cannot see a Clevis or TPM2 key that is
  enrolled in the volume's header only, so check its note against your setup.
- **GRUB's recordfail (Ubuntu and its derivatives).** After an unclean reset Ubuntu's GRUB shows its menu
  for `GRUB_RECORDFAIL_TIMEOUT` seconds before it boots. The default is 30, and the boot goes on.
  `GRUB_RECORDFAIL_TIMEOUT=-1` in `/etc/default/grub` makes it wait for a key: remove that line and run
  `sudo update-grub`. Debian and Fedora have no recordfail. Fedora shows its hidden menu after a boot
  that did not finish, for `GRUB_TIMEOUT` seconds (5 by default), then boots.
- **A boot menu without a timeout.** `GRUB_TIMEOUT=-1` (GRUB, any distribution) or `timeout menu-force`
  in systemd-boot's `loader/loader.conf` (or set with `bootctl set-timeout menu-force`) waits for a choice
  at every boot. Set a timeout in seconds. Other boot loaders (rEFInd, Limine) have the same kind of
  setting, but `doctor` does not read theirs.

### The PC stays dead or stuck after a crash

The hardware watchdog resets a frozen machine, but not every time: on the author's PC up to one crash in six stayed stuck, for
hours at night, until the power button was pressed. The cause is not known. Press the button: the search counts the crash and
goes on by itself.

### A search does not go on after a crash

- **The first 20 seconds after boot.** The service waits until the machine has been up for 20 seconds, so
  that the boot has settled. `status` shows the crashed test as "counted at the next service start" until
  then. `sudo gratwanderung-tune stop` works at any time, also while a test runs.
- **It halted.** `status` says why, for example that the machine crashed 4 times in a row while values were being written.
  Fix the cause, then give the start command again: the search goes on where it was.
- **The memory made errors.** `status` says "the memory made 2 one-bit errors". Such an error is the RAM path and not a
  core ([how a failure is charged](SEARCHES.md#how-a-failure-is-charged-to-a-core)), and with it no result would be
  reliable. Test the memory with `sudo gratwanderung ram`, fix what it finds, then give the start command again.
- **The load on all cores failed.** `status` says "the load on all cores before a storm on a hot CPU failed once near the
  cores' values". The search goes on: no core was charged, and that load runs at CO 0 since then. If the CPU fails there as
  well, the log says it is unstable at stock settings: check the BIOS and RAM settings.
- **It was stopped.** After `stop` the service does not start again. The start command resumes.
- **The service ended with an error.** `status` shows "the service stopped with an error". The details
  are in `journalctl -u gratwanderung-tune`. The service tries again at the next boot.

### `status` says "NOT COVERED" for a core after `rank`

No load made that core fail, even 5 steps past the limit the CO search found (or at the lowest value the CPU takes). The limit is
then either right for every load in the table, or the load that would break it is not in the table. Keep a larger margin on that
core, or run `rank start` again with `--past 5 --rounds 5 --cores` and its number.

### `stop` takes long

`stop` ends the running test, puts the CO back to 0 and restores the kernel settings and the watchdog
before the service ends. systemd gives it up to 90 seconds for that.

### Removing everything by hand

If the tool itself is gone, this removes what a search leaves behind:

```
sudo systemctl disable --now gratwanderung-tune.service
sudo rm -f /etc/systemd/system/gratwanderung-tune.service
sudo systemctl daemon-reload
sudo rm -rf /usr/local/lib/gratwanderung /var/lib/gratwanderung    # the state and the saved results
sudo reboot                                                        # unloads ryzen_smu, sp5100_tco and msr
```

The logs are in `/var/log/gratwanderung/`.
