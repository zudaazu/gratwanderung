# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""gratwanderung-tune: unattended searches for the Curve Optimizer, VSOC and DRAM voltage limits."""

import sys

# Every entry point imports this package first, so this check runs before any module that needs 3.10 (an older Python fails
# there with a TypeError that does not say why). Keep this file in syntax that Python 3.6 parses.
if sys.version_info < (3, 10):  # noqa: UP036 - the check is for interpreters older than the minimum
    sys.exit(f"gratwanderung-tune needs Python 3.10 or newer, found {sys.version_info[0]}.{sys.version_info[1]}")

try:
    from ._version import __version__   # written by the Makefile into the zipapp
except ImportError:
    __version__ = "0.1.0-dev"
