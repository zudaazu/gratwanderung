# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""All Python tests, in several processes side by side: python3 tests/run.py [MODULE ...]  (`make check`, `make check-python`).

One after the other they take minutes. The tests that run the engine come after the others: those of the display side by side,
since they mostly wait, and those that measure times while the engine loads the CPU one module at a time.
"""
import os
import re
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DISPLAY = ("test_ui",)
ALONE = ("test_dimm_limit", "test_hang", "test_status", "test_storm")
GROUP = 12                      # tests in one process


def ids(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from ids(t)
        else:
            yield t.id()


def groups(module):
    """The tests of a module in groups, the slow neighbours spread over them. A module that cannot be imported is one group: its
    process then fails with the reason."""
    tests = list(ids(unittest.defaultTestLoader.loadTestsFromName(module)))
    if module in ALONE or any(t.startswith("unittest.loader.") for t in tests):
        return [([module], len(tests))]
    n = -(-len(tests) // GROUP)
    return [(tests[i::n], len(tests[i::n])) for i in range(n)]


def environment():
    """The files of the tests go to RAM: the tuner syncs every state it writes, which takes most of the time on a slow disk."""
    ram = {"TMPDIR": "/dev/shm"} if os.access("/dev/shm", os.W_OK) else {}
    return {**ram, **os.environ, "PYTHONPATH": HERE}


def run(group):
    """(did every test run and pass, how many ran, how many of them were skipped, the output)."""
    names, expected = group
    r = subprocess.run([sys.executable, "-m", "unittest", *names], check=False, capture_output=True, text=True,
                       cwd=os.path.dirname(HERE), env=environment())
    ran, skipped = (sum(map(int, re.findall(pattern, r.stderr))) for pattern in (r"(?m)^Ran (\d+) test", r"skipped=(\d+)"))
    return r.returncode == 0 and ran == expected, ran, skipped, r.stdout + r.stderr


def main(modules):
    sys.path.insert(0, HERE)
    modules = modules or sorted(f[:-3] for f in os.listdir(HERE) if re.fullmatch(r"test_\w+\.py", f))
    started, results = time.monotonic(), []
    stages = [[m for m in modules if m not in DISPLAY + ALONE], [m for m in modules if m in DISPLAY],
              *([m] for m in modules if m in ALONE)]
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        for stage in stages:
            results += pool.map(run, [g for m in stage for g in groups(m)])
    for passed, _, _, output in results:
        if not passed:
            print(output, file=sys.stderr)
    failed = sum(not passed for passed, *_ in results)
    print(f"{sum(r[1] for r in results)} tests, {sum(r[2] for r in results)} skipped, {time.monotonic() - started:.0f} s: "
          + (f"FAILED in {failed} of {len(results)} groups" if failed else "OK"))
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
