# Contributing

Reports, questions, ideas and changes are welcome.

| You want to | How | What you need |
|---|---|---|
| Report how it runs on your hardware | One command: [docs/TESTING.md](docs/TESTING.md). A Ryzen 7000 helps most | The CPU |
| Report a problem, ask, or propose something | [Open an issue](https://github.com/zudaazu/gratwanderung/issues/new/choose) | – |
| Improve a document | [Send a change](#sending-a-change) | A text editor |
| Change the searches (`gratwanderung-tune`) | [Send a change](#sending-a-change) | Linux, Python 3.10 or newer and `make`. No compiler, no AMD CPU |
| Change the stress or memory test (`gratwanderung`) | [Send a change](#sending-a-change), and read [Intensity is the product](#intensity-is-the-product) | A [compiler](#building), and a Zen 4 or Zen 5 CPU for the tests |

A security problem goes into a [private report](SECURITY.md), not into an issue.

## Sending a change

1. For more than a small fix, open an issue first and say what you plan. That saves you work that does not fit.
2. Fork the repository on GitHub, clone your fork, and make a branch. The repository uses SHA-256, so you need Git 2.30 or newer.
3. Make the change. If it changes what a program does, add a test for it where you can.
4. Run the checks for what you changed:

   | You changed | Run |
   |---|---|
   | A document | Nothing: CI checks its links and commands |
   | The searches | `make check-python` |
   | One module only, while you work on it | `python3 tests/run.py test_plan` (any file in `tests/`) |
   | The stress or memory test | `make check` and `make lint` |

5. Open a pull request. CI runs what it can, also the linters you do not have. If it fails and you do not see why, just ask there.

To try the searches from the source, without building or installing: `PYTHONPATH=tune python3 -m gratwanderung_tune status`. Commands
that change something need root and act on the real hardware.

## Where is what

| Path | What is in it |
|---|---|
| `src/` | The engine `gratwanderung`, in C++: `cpu_test.cpp` and `cpu_phases.cpp` (the CPU test), `storm.cpp` (the storms of short processes), `kernels*.cpp` (the calculations it checks), `ram_test.cpp` and `memtest.cpp` (the memory test), `ui.cpp` (the display) |
| `tune/gratwanderung_tune/` | The searches, in Python: `co.py` (Curve Optimizer), `curve.py`, `shaper.py` and `shaper_policy.py` (Curve Shaper), `rank.py` (which loads fail a core), `loads.py` (the table of loads), `plans/` (the tests of a search), `smu.py` (reads and writes the values in the CPU), `cli.py` (the commands) |
| `tests/` | `unit.cpp` for the engine, `test_*.py` for the rest, `fakes.py` (the simulated machine) |
| `docs/` | [METHOD.md](docs/METHOD.md) (how the tests work and why), [SEARCHES.md](docs/SEARCHES.md) (every option of the searches), [TESTING.md](docs/TESTING.md), [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) |

Every Python module and every C++ header (`.hpp`) says at its top what it is for.

## Building

The engine needs GCC 13 or newer (or 12.3), or clang 16 or newer, because it is built for `-march=znver4`,
the Eigen headers, 3.4 or 5, GNU make and pkg-config. The tuner needs Python 3.10 or newer. The iGPU load
needs the EGL and OpenGL ES headers, without them `make` skips it and says so.

| Distribution | Packages | Then |
|---|---|---|
| Arch Linux | `sudo pacman -S --needed base-devel eigen pkgconf python libglvnd` | `make` |
| Debian 13, Ubuntu 24.04 | `sudo apt install g++ make pkg-config libeigen3-dev python3 libegl-dev libgles-dev` | `make` |
| Debian 12 | the same, plus `clang-16` (its g++ 12.2 does not know `-march=znver4`) | `make CXX=clang++-16` |
| Ubuntu 22.04 | the same, plus `g++-12` (12.3) | `make CXX=g++-12` |
| Fedora | `sudo dnf install gcc-c++ make pkgconf-pkg-config eigen3-devel python3 libglvnd-devel` | `make` |
| openSUSE Tumbleweed, Leap 16.0 | `sudo zypper install gcc-c++ make pkgconf-pkg-config eigen3-devel python3 Mesa-libEGL-devel Mesa-libGLESv3-devel` | `make` |
| openSUSE Leap 15.6 | `sudo zypper install gcc13-c++ make eigen3-devel python311 Mesa-libEGL-devel Mesa-libGLESv3-devel` (its default GCC is 7, its `python3` 3.6) | `make CXX=g++-13`, and run the tuner with `python3.11` |

For the linters: `clang` (any distribution), `shellcheck` (`ShellCheck` on Fedora and openSUSE), and
`ruff` and `reuse` (from your distribution where it has them, else `pipx install ruff reuse`). The
Makefile finds the Eigen headers in `/usr/include/eigen3` also without pkg-config.

```
make                # gratwanderung, gratwanderung-tune, and gratwanderung-gpu when the EGL/GLES headers are there
make STATIC=1       # the engine linked statically
make CXX=clang++    # with clang
make clean
```

The target CPU is fixed (`ARCH=znver4`), so a binary built on any machine runs on every supported CPU. A
package must keep it: the engine's behaviour has been measured with this code. `CPPFLAGS`, `CXXFLAGS`,
`CFLAGS` and `LDFLAGS` of a package build are used, and `-mtune` follows `ARCH`. Without git (a source
archive) the version comes from `.version`, a packager can set it with `make VERSION=…`.

`make install` (as root, after `make` as your user) installs the three programs to `$(PREFIX)/bin`
(`PREFIX=/usr/local` by default, `DESTDIR` works) with the documents and the licences, `make uninstall`
removes exactly those files.

The release binaries do not come from `make STATIC=1` on a developer's machine: a distribution that builds
its C library for a newer CPU would put that code into the static binary. `tools/release-build.sh` builds
them in containers pinned by digest and by package archive date (podman or docker), and `make dist` packs
`gratwanderung-VERSION-x86_64-linux.tar.gz`.

## Tests

```
make check                                  # C++ unit tests, the Python tests, ./gratwanderung selftest
make check-python                           # only the Python tests
make lint                                   # every source with g++ and clang++ and -Werror, ruff, shellcheck, reuse
make check-unit BUILD=build/asan CXXFLAGS="-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined"
```

The last line builds the C++ unit tests with the address and undefined-behaviour sanitizers, as CI does.
`make lint` skips a tool that is not installed and says so (clang++, ruff, shellcheck, reuse), CI runs all
of them.

**The engine's tests need AVX-512.** The C++ unit tests, the selftest and the Python tests of the engine
run only on a Zen 4 or Zen 5 CPU (or another CPU with the same instruction sets). On a CPU without
AVX-512, `make check` runs the rest and ends with "check: PARTIAL". GitHub's runners mostly have no
AVX-512, so **CI cannot run these tests**: run `make check` on a Zen 4 or Zen 5 machine before you send a
change to the engine, and say in the pull request that you did. If you have no such CPU, say that instead: the
tests then run on one before the change is merged.

The tuner never touches real hardware in its tests: `tests/fakes.py` simulates the SMU, the driver, the
watchdog, systemd and the engine. A change to code that writes to the SMU needs a test against the fakes
that shows what is written, and that nothing is written when it should not be.

## Intensity is the product

A change must not make the engine do less work per second. If units/s, processes/s or GB/s drop by more
than **3 %** against the code before the change, find the cause first. Measure with `tools/bench.py` on
an idle machine, both versions in the same session, [docs/dev/PERFORMANCE.md](docs/dev/PERFORMANCE.md)
says how, and what disturbs a measurement (clangd re-indexing after an edit, other load, the huge-page
share of the RAM test). If the storm's processes/s changes without a reason, time a single storm child
and compare its machine code: the compiler has changed what a child does before.

## Style

<!-- REUSE-IgnoreStart -->
- C++20, the style of the surrounding code, no new dependencies.
- Python: the standard library only, Python 3.10, `ruff check tools tune tests` clean.
- Messages and documents: plain English, short sentences, no marketing words. Every command and option a
  document names must exist as written.
- Every new file carries `SPDX-License-Identifier: GPL-3.0-or-later` and
  `SPDX-FileCopyrightText: <year> <name>` (Markdown files are covered by `REUSE.toml`), `reuse lint` must
  pass.
<!-- REUSE-IgnoreEnd -->

## Licence

Gratwanderung is licensed under GPL-3.0-or-later. By sending a change you agree that it is published under
that licence.
