#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
#
# distro-smoke.sh: the release archive on other distributions, each in a container (podman or docker).
#
#   tools/distro-smoke.sh ARCHIVE|DIR [IMAGE...]
#
# ARCHIVE is dist/gratwanderung-VERSION-x86_64-linux.tar.gz (its .sha256 is checked when it is next to it);
# DIR is a folder with the binaries, for example the work tree after `make STATIC=1`. Without IMAGE, every
# image of IMAGES below. CONTAINER=podman or CONTAINER=docker chooses the tool; SELFTEST=0 skips the engine's
# selftest and info even on a CPU that could run them.
#
# In each container: gratwanderung --version, gratwanderung-tune --version, --help and doctor (python3 is
# installed where the image lacks it); on a CPU with what -march=znver4 needs, also `gratwanderung selftest`
# and `gratwanderung info`. In a Python 3.9 image the tuner must refuse with its message instead.
# The images are tags, not digests, on purpose: the point is the distributions as users have them today.

set -euo pipefail

IMAGES=(
    docker.io/library/archlinux:latest
    docker.io/cachyos/cachyos:latest
    docker.io/library/debian:12
    docker.io/library/debian:13
    docker.io/library/ubuntu:22.04          # Python 3.10, the oldest the tuner supports
    docker.io/library/ubuntu:24.04
    docker.io/library/fedora:latest
    docker.io/opensuse/tumbleweed:latest
    docker.io/library/alpine:latest         # musl: the engine is static and must run anyway
    docker.io/library/python:3.9-slim       # the tuner must say that it needs Python 3.10
)

# The CPU features the engine checks before it starts (src/entry.cpp, FEATURES), as /proc/cpuinfo names them.
ENGINE_FLAGS="avx2 fma bmi2 adx avx512f avx512dq avx512bw avx512vl avx512cd avx512ifma avx512vbmi avx512_vbmi2
              avx512_vnni avx512_bitalg avx512_vpopcntdq gfni vaes vpclmulqdq"

die() { echo "distro-smoke: $*" >&2; exit 1; }

[ $# -ge 1 ] || { sed -n '5,12p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
src=$1; shift
[ $# -gt 0 ] && IMAGES=("$@")

if [ -z "${CONTAINER:-}" ]; then
    if command -v podman >/dev/null; then CONTAINER=podman
    elif command -v docker >/dev/null; then CONTAINER=docker
    else die "needs podman or docker (or CONTAINER=...)"; fi
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [ -d "$src" ]; then
    dir=$(cd "$src" && pwd)
else
    [ -f "$src" ] || die "$src: no such archive or folder"
    if [ -f "$src.sha256" ]; then
        (cd "$(dirname "$src")" && sha256sum -c "$(basename "$src").sha256") || die "$src: checksum mismatch"
    fi
    tar -C "$TMP" -xzf "$src"
    dir=$(find "$TMP" -mindepth 1 -maxdepth 1 -type d -name 'gratwanderung-*' | head -n1)
    [ -n "$dir" ] || die "$src has no folder gratwanderung-*"
    # a release archive carries the licence texts of what is linked into the engine (THIRD-PARTY-NOTICES.md)
    for text in LGPL-2.1.txt MPL-2.0.txt GCC-RUNTIME-LIBRARY-EXCEPTION.txt; do
        [ -s "$dir/licenses/$text" ] || die "$src has no licenses/$text"
    done
fi
# The archive's folder is gratwanderung-VERSION-x86_64-linux: both programs must say that version.
version=''
case $(basename "$dir") in gratwanderung-*-x86_64-linux) version=$(basename "$dir" -x86_64-linux); version=${version#gratwanderung-} ;; esac
echo "distro-smoke: $dir${version:+ (version $version)}" >&2

engine_runs=1
for flag in $ENGINE_FLAGS; do
    grep -qw "$flag" /proc/cpuinfo || { engine_runs=0; break; }
done
[ "${SELFTEST:-1}" = 0 ] && engine_runs=0
if [ "$engine_runs" = 1 ]; then
    echo "distro-smoke: this CPU runs the engine: selftest and info run in every container" >&2
else
    echo "distro-smoke: selftest and info are skipped (this CPU lacks a feature the engine needs, or SELFTEST=0)" >&2
fi

# Runs in the container with /bin/sh (busybox in Alpine, dash in Debian): POSIX sh only.
# shellcheck disable=SC2016  # expanded in the container, not here
SCRIPT='
set -eu
say() { echo "--- $*"; }
check_old_python() {
    say "gratwanderung-tune --help on Python $(python3 -c "import sys; print(sys.version.split()[0])")"
    rc=0; out=$(/gw/gratwanderung-tune --help 2>&1) || rc=$?
    echo "$out"
    case $out in *"needs Python 3.10 or newer"*) ;; *) echo "FAIL: no message about Python 3.10"; exit 1 ;; esac
    [ "$rc" -ne 0 ] || { echo "FAIL: exit code 0 on an old Python"; exit 1; }
    case $out in *Traceback*) echo "FAIL: a traceback instead of the message"; exit 1 ;; esac
}
if command -v python3 >/dev/null && ! python3 -c "import sys; sys.exit(sys.version_info < (3, 10))"; then
    check_old_python
    exit 0
fi
grep "^PRETTY_NAME=" /etc/os-release 2>/dev/null || true
if ! command -v python3 >/dev/null; then
    say "installing python3"
    if command -v apt-get >/dev/null; then
        apt-get update -qq >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3 >/dev/null
    elif command -v dnf >/dev/null; then dnf -y -q install python3 >/dev/null
    elif command -v zypper >/dev/null; then zypper -n -q install python3 >/dev/null
    elif command -v pacman >/dev/null; then pacman -Sy --noconfirm --noprogressbar python >/dev/null
    elif command -v apk >/dev/null; then apk add -q --no-cache python3 >/dev/null
    else echo "FAIL: no package manager known here"; exit 1; fi
fi
cd /tmp
say "gratwanderung --version"
out=$(/gw/gratwanderung --version); echo "$out"          # a second line names the compiler
[ -z "$GW_VERSION" ] || [ "$(echo "$out" | head -n 1)" = "gratwanderung $GW_VERSION" ] || { echo "FAIL: expected gratwanderung $GW_VERSION"; exit 1; }
say "gratwanderung-tune --version ($(python3 --version))"
out=$(/gw/gratwanderung-tune --version); echo "$out"
[ -z "$GW_VERSION" ] || [ "$out" = "gratwanderung-tune $GW_VERSION" ] || { echo "FAIL: expected gratwanderung-tune $GW_VERSION"; exit 1; }
say "gratwanderung-tune --help"
/gw/gratwanderung-tune --help >/dev/null
say "gratwanderung-tune doctor"
rc=0; out=$(/gw/gratwanderung-tune doctor 2>&1) || rc=$?
echo "$out"
# exit code 1 is normal here: a container has no ryzen_smu and no systemd. A crash is not.
case $out in *Traceback*) echo "FAIL: doctor crashed"; exit 1 ;; esac
[ "$rc" -le 1 ] || { echo "FAIL: doctor exit code $rc"; exit 1; }
if [ "$ENGINE_RUNS" = 1 ]; then
    say "gratwanderung selftest"
    /gw/gratwanderung selftest --log /tmp/selftest.log
    say "gratwanderung info"
    /gw/gratwanderung info
fi
'

failed=()
for image in "${IMAGES[@]}"; do
    echo "=== $image" >&2
    # :ro,z: read-only, and labelled so that SELinux (Fedora hosts) lets the container read it
    if "$CONTAINER" run --rm -v "$dir:/gw:ro,z" -e GW_VERSION="$version" -e ENGINE_RUNS="$engine_runs" \
        "$image" /bin/sh -c "$SCRIPT"; then
        echo "=== $image: passed" >&2
    else
        echo "=== $image: FAILED" >&2
        failed+=("$image")
    fi
done

if [ ${#failed[@]} -gt 0 ]; then
    die "failed on: ${failed[*]}"
fi
echo "distro-smoke: passed on ${#IMAGES[@]} images" >&2
