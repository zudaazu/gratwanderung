# Security

## What runs with which rights

- `gratwanderung` (the stress test) runs as your user. Run as root, it also locks its memory, reads
  physical addresses for the RAM test's error report, and writes its log to `/var/log/gratwanderung/`.
- `gratwanderung-tune` runs as root for every command that changes something. It writes Curve Optimizer
  values and, on Ryzen 9000, the Curve Shaper table to the SMU of the CPU through the `ryzen_smu` driver, sets
  the frequency limits of the CPUs (cpufreq), reads CPU registers (`/dev/cpu/*/msr`) and the kernel log, installs and starts a systemd service that
  runs as root and resumes after every reboot, changes kernel settings at runtime, arms the hardware
  watchdog, loads kernel modules, and keeps its state in `/var/lib/gratwanderung/`. The service runs the
  copies of the programs in `/usr/local/lib/gratwanderung/`.

A flaw in the tuner can therefore do more than crash a test: a wrong SMU write, a file written where it
should not be, or a service that does not end are security problems here, and so is anything that lets
another user influence what the root service runs or writes.

## Reporting a vulnerability

Please report it privately, through GitHub's private vulnerability reporting: on the repository's page,
**Security → Report a vulnerability**
(<https://github.com/zudaazu/gratwanderung/security/advisories/new>). Do not open a public issue for it.

Say which version (`gratwanderung --version`, `gratwanderung-tune --version`), what an attacker can do,
and how to reproduce it. Once a fix is released, the advisory is published, with credit to you if you
want it.

## Supported versions

Only the newest release gets security fixes.
