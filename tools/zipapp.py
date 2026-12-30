#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""zipapp.py: builds gratwanderung-tune, the tuner as one executable zip, byte for byte the same for the same
sources and version.

Python's own zipapp takes file times from the disk and, before Python 3.12, the order of the folder; here
the entries are sorted, every entry has the time SOURCE_DATE_EPOCH (or 1980-01-01) and mode 0644, and the
version goes into gratwanderung_tune/_version.py.

    tools/zipapp.py --version 0.1.0 -o gratwanderung-tune tune/gratwanderung_tune/*.py tune/gratwanderung_tune/plans/*.plan
"""
import argparse
import io
import os
import time
import zipfile

MAIN = "# -*- coding: utf-8 -*-\nimport gratwanderung_tune.cli\ngratwanderung_tune.cli.main()\n"


def build(sources, version, out, epoch):
    stamp = time.gmtime(max(epoch, 315532800))[:6]    # a zip cannot hold a time before 1980
    entries = {"__main__.py": MAIN.encode(), "gratwanderung_tune/_version.py": f'__version__ = "{version}"\n'.encode()}
    for path in sources:
        name = path[path.rindex("gratwanderung_tune/"):]        # with its folder below the package
        if name.endswith("/_version.py"):
            continue
        with open(path, "rb") as f:
            entries[name] = f.read()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=stamp)
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, entries[name])
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"#!/usr/bin/env python3\n")
        f.write(buf.getvalue())
    os.chmod(tmp, 0o755)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("sources", nargs="+")
    a = ap.parse_args()
    build(a.sources, a.version, a.output, int(os.environ.get("SOURCE_DATE_EPOCH", "0") or 0))


if __name__ == "__main__":
    main()
