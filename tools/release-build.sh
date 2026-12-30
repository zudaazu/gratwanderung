#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
#
# release-build.sh: builds the release binaries in pinned containers, with podman or docker.
#
#   tools/release-build.sh [engine] [gpu] [sources]     (no argument: all three)
#
#   engine   gratwanderung (static) and gratwanderung-tune, in Arch Linux with the packages of one day; with them the
#            licence texts of what is linked into the engine, into dist/licenses/
#   gpu      gratwanderung-gpu, in Ubuntu 22.04, so it runs with an older glibc
#   sources  the sources of the glibc and the Eigen in the static engine, into dist/sources/
#
# The binaries land in the top of the work tree, ready for `make dist`; dist/BUILD-INFO.txt says what built
# them. CONTAINER=podman or CONTAINER=docker chooses the container tool (default: podman if installed).
#
# Why containers: the engine's behaviour depends on the code the compiler generates, and every measurement so
# far used GCC 16 and Eigen 5. A runner's compiler changes under us; an image pinned by digest plus a package
# archive pinned by date gives the same compiler for every release. And a distribution that builds its C
# library for a newer CPU (CachyOS) would put that code into a static binary, which then dies before its own
# CPU check on an older CPU; Arch Linux builds for plain x86-64.
#
# The container gets the tracked files of this work tree as a tar on stdin and returns the binaries as a tar
# on stdout: no folder of the host is mounted, so there are no root-owned files, no SELinux labels, and no
# stale objects from a build on the host.
#
# To move to a newer toolchain: pick a new ARCH_DATE (https://archive.archlinux.org/repos/), check that it
# still has GCC 16.x and Eigen 5.0.x, then update EXPECT_GLIBC/EXPECT_EIGEN and the source pins below from
# the Arch packaging repositories (the build stops if they do not match what the date installs). Then measure
# with tools/bench.py (docs/dev/PERFORMANCE.md): the archive's engine must be as intense as before.

set -euo pipefail

# --- pins (checked 2026-12-11) --------------------------------------------------------------------------------
# Docker Hub, tag base-devel-20261206.0.635019 (the same digest as base-devel on that day): only the starting
# point, as pacman then moves every package to ARCH_DATE.
ARCH_IMAGE=docker.io/library/archlinux:base-devel@sha256:4ae23828f35c51930f5c86bb48832100e371907cd9762bd1a1ff5dcee6dae062
ARCH_IMAGE_TAG=base-devel-20261206.0.635019
# The Arch Linux Archive on this day: gcc 16.2.1+r23+gd564253eb6c8-1, glibc 2.44+r78+gfcfb867c58ab-1,
# eigen 5.0.1-2, python 3.14.10-1 (from the core.db and extra.db of that day).
ARCH_DATE=2026/12/06
EXPECT_GLIBC=2.44+r78+gfcfb867c58ab-1
EXPECT_EIGEN=5.0.1-2
# Docker Hub, ubuntu:22.04 as of 2026-11-23.
UBUNTU_IMAGE=docker.io/library/ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb

# The sources Arch built those two packages from, with the checksums of their PKGBUILDs (makepkg's checksum of
# a git source is that of `git -c core.abbrev=no archive --format tar`): an independent check that what we
# attach is what was compiled.
GLIBC_GIT=https://forge.sourceware.org/glibc/glibc-mirror      # the mirror the glibc PKGBUILD uses
GLIBC_COMMIT=fcfb867c58ab5dc402a072fe23534fa3b8ff2616
GLIBC_B2SUM=baf721a21a3e64ec099ba4e49c891cc7ffbf461f1eee2b471d1334b28e08c977450595147c9499d1b53db34c1079995596c02787a5efb07acc07345877375dcd
GLIBC_PKG_GIT=https://gitlab.archlinux.org/archlinux/packaging/packages/glibc.git
GLIBC_PKG_COMMIT=5b4d5568d43dadf8c46fd6374c1319f435a2ed4b      # its tag 2.44+r78+gfcfb867c58ab-1
EIGEN_GIT=https://gitlab.com/libeigen/eigen.git
EIGEN_TAG=5.0.1
EIGEN_COMMIT=bc3b39870ecb690a623a3f49149a358b95c5781d
EIGEN_SHA256=5f1252d70f39d43243b1346f3cdeb944178d6d28cd18c44ed3614625d371e6f0
# ---------------------------------------------------------------------------------------------------------------

die() { echo "release-build: $*" >&2; exit 1; }

usage() { sed -n '5,15p' "$0" | sed 's/^# \{0,1\}//'; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

want_engine='' want_gpu='' want_sources=''
[ $# -eq 0 ] && set -- engine gpu sources
for arg; do
    case $arg in
        engine) want_engine=1 ;;
        gpu) want_gpu=1 ;;
        sources) want_sources=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

# The version and the file time come from the Makefile itself, on the host: inside the container there is no
# git (and a worktree's .git points to a path the container does not have).
# shellcheck disable=SC2016  # $(VERSION) is make's, not the shell's
read -r VERSION SOURCE_DATE_EPOCH < <(make -s --no-print-directory \
    --eval 'release-build-print: ; @echo "$(VERSION) $(SOURCE_DATE_EPOCH)"' release-build-print)
if [ -z "$VERSION" ] || [ -z "$SOURCE_DATE_EPOCH" ]; then die "could not get VERSION and SOURCE_DATE_EPOCH from the Makefile"; fi
echo "release-build: version $VERSION, source date $SOURCE_DATE_EPOCH" >&2

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

if [ -n "$want_engine$want_gpu" ]; then
    if [ -z "${CONTAINER:-}" ]; then
        if command -v podman >/dev/null; then CONTAINER=podman
        elif command -v docker >/dev/null; then CONTAINER=docker
        else die "needs podman or docker (or CONTAINER=...)"; fi
    fi
    command -v "$CONTAINER" >/dev/null || die "$CONTAINER is not installed"
    echo "release-build: containers run with $CONTAINER" >&2
fi

# The tracked files as they are on disk (a deleted file is skipped), as a tar on stdout.
source_tar() {
    git ls-files -z | tar --null -T - --ignore-failed-read -cf -
}

# run_in IMAGE SCRIPT OUTDIR: runs SCRIPT with bash in IMAGE, the sources on its stdin; the tar it writes to
# fd 3 is unpacked into OUTDIR. Everything else the script prints goes to stderr.
run_in() {
    local image=$1 script=$2 out=$3
    mkdir -p "$out"
    source_tar | "$CONTAINER" run --rm -i \
        -e GW_VERSION="$VERSION" -e SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" \
        -e ARCH_DATE="$ARCH_DATE" -e EXPECT_GLIBC="$EXPECT_GLIBC" -e EXPECT_EIGEN="$EXPECT_EIGEN" \
        "$image" bash -c "$script" | tar -C "$out" -xf -
}

# Runs inside the Arch container. The sources are unpacked first, before anything else can read stdin.
# shellcheck disable=SC2016  # expanded in the container, not here
ENGINE_SCRIPT='
set -euo pipefail
exec 3>&1 1>&2
mkdir /work
tar -C /work --no-same-owner -xf -
exec </dev/null
# All packages as they were on ARCH_DATE; -uu also moves the newer packages of the image back to that day.
echo "Server = https://archive.archlinux.org/repos/$ARCH_DATE/\$repo/os/\$arch" > /etc/pacman.d/mirrorlist
pacman-key --init
pacman-key --populate archlinux
# --disable-sandbox: the downloader sandbox (landlock, a separate user) fails in some container setups, and the
# packages are checked by their signatures anyway.
pacman --disable-sandbox --noconfirm -Syuu --needed gcc make eigen pkgconf python file tar licenses
got_glibc=$(pacman -Q glibc | cut -d" " -f2)
got_eigen=$(pacman -Q eigen | cut -d" " -f2)
if [ "$got_glibc" != "$EXPECT_GLIBC" ] || [ "$got_eigen" != "$EXPECT_EIGEN" ]; then
    echo "release-build: $ARCH_DATE gives glibc $got_glibc and eigen $got_eigen, the pins say $EXPECT_GLIBC and" \
         "$EXPECT_EIGEN: update the pins in tools/release-build.sh, so the attached sources match" >&2
    exit 1
fi
cd /work
make STATIC=1 BUILD=build/release VERSION="$GW_VERSION" SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" \
    -j"$(nproc)" gratwanderung gratwanderung-tune
# grep without -q: with pipefail, grep -q may end before file has written, and file then dies of SIGPIPE
file gratwanderung | grep "statically linked" || { file gratwanderung; echo "not static" >&2; exit 1; }
{
    echo "  compiler:    $(gcc --version | head -n1)"
    echo "  glibc:       $(pacman -Q glibc) (linked statically)"
    echo "  libstdc++:   $(pacman -Q gcc-libs) (from GCC, linked statically)"
    echo "  Eigen:       $(pacman -Q eigen) (header-only)"
    echo "  packages:    $(pacman -Q gcc binutils make pkgconf python | tr "\n" " ")"
    echo "  file:        $(file -b gratwanderung)"
} > engine-info.txt
# The licence texts of what is linked into the engine (THIRD-PARTY-NOTICES.md): the LGPL asks for its text with the binary.
mkdir licenses
text() {    # text NAME FILE...: the first FILE that is there, as licenses/NAME
    name=$1
    shift
    for f; do
        if [ -f "$f" ]; then cp "$f" "licenses/$name"; return; fi
    done
    echo "release-build: no licence text for $name in this container (looked for: $*)" >&2
    exit 1
}
text LGPL-2.1.txt /usr/share/licenses/spdx/LGPL-2.1-or-later.txt /usr/share/licenses/spdx/LGPL-2.1-only.txt
text MPL-2.0.txt /usr/share/licenses/eigen/COPYING.MPL2 /usr/share/licenses/spdx/MPL-2.0.txt
# Arch has split gcc-libs: the text comes with libstdc++ and libgcc, the two that are linked in, and with gcc.
text GCC-RUNTIME-LIBRARY-EXCEPTION.txt /usr/share/licenses/libstdc++/RUNTIME.LIBRARY.EXCEPTION \
    /usr/share/licenses/libgcc/RUNTIME.LIBRARY.EXCEPTION /usr/share/licenses/gcc-libs/RUNTIME.LIBRARY.EXCEPTION \
    /usr/share/licenses/gcc/RUNTIME.LIBRARY.EXCEPTION
tar -cf - gratwanderung gratwanderung-tune engine-info.txt licenses >&3
'

# Runs inside the Ubuntu container.
# shellcheck disable=SC2016  # expanded in the container, not here
GPU_SCRIPT='
set -euo pipefail
exec 3>&1 1>&2
mkdir /work
tar -C /work --no-same-owner -xf -
exec </dev/null
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends gcc make libc6-dev libegl-dev libgles-dev
cd /work
make VERSION="$GW_VERSION" SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH" gratwanderung-gpu
needs=$(objdump -T gratwanderung-gpu | grep -o "GLIBC_[0-9.]*" | sort -uV | tail -n1)
{
    echo "  compiler:    $(gcc --version | head -n1)"
    echo "  packages:    $(dpkg-query -W -f "\${Package} \${Version}  " gcc libc6-dev libegl-dev libgles-dev)"
    echo "  needs:       glibc ${needs#GLIBC_} or newer, libEGL and libGLESv2 (from the graphics driver)"
} > gpu-info.txt
tar -cf - gratwanderung-gpu gpu-info.txt >&3
'

if [ -n "$want_engine" ]; then
    echo "release-build: engine and tuner in $ARCH_IMAGE_TAG, packages of $ARCH_DATE" >&2
    run_in "$ARCH_IMAGE" "$ENGINE_SCRIPT" "$TMP/engine"
    install -m755 "$TMP/engine/gratwanderung" "$TMP/engine/gratwanderung-tune" .
    rm -rf dist/licenses && mkdir -p dist/licenses
    install -m644 "$TMP"/engine/licenses/* dist/licenses/
fi
if [ -n "$want_gpu" ]; then
    echo "release-build: gratwanderung-gpu in ubuntu:22.04" >&2
    run_in "$UBUNTU_IMAGE" "$GPU_SCRIPT" "$TMP/gpu"
    install -m755 "$TMP/gpu/gratwanderung-gpu" .
fi

# fetch DIR URL REF COMMIT: the one commit, checked by its id.
fetch() {
    local dir=$1 url=$2 ref=$3 commit=$4
    git init -q "$dir"
    git -C "$dir" fetch -q --depth 1 "$url" "$ref"
    [ "$(git -C "$dir" rev-parse 'FETCH_HEAD^{commit}')" = "$commit" ] || die "$url $ref is not commit $commit"
}

# pack DIR COMMIT NAME: dist/sources/NAME.tar.gz with the folder NAME/, the same bytes every time.
pack() {
    git -C "$1" archive --format=tar --prefix="$3/" "$2" | gzip -n -9 > "dist/sources/$3.tar.gz"
}

if [ -n "$want_sources" ]; then
    # GitHub renames release files with a "+" in the name: use "-" instead.
    glibc_name=glibc-${EXPECT_GLIBC%-*}
    glibc_name=${glibc_name//+/-}
    eigen_name=eigen-$EIGEN_TAG
    rm -rf dist/sources && mkdir -p dist/sources
    echo "release-build: glibc sources ($GLIBC_COMMIT)" >&2
    fetch "$TMP/glibc" "$GLIBC_GIT" "$GLIBC_COMMIT" "$GLIBC_COMMIT"
    sum=$(git -C "$TMP/glibc" -c core.abbrev=no archive --format tar "$GLIBC_COMMIT" | b2sum | cut -d" " -f1)
    [ "$sum" = "$GLIBC_B2SUM" ] || die "glibc sources: b2sum $sum, the PKGBUILD says $GLIBC_B2SUM"
    pack "$TMP/glibc" "$GLIBC_COMMIT" "$glibc_name"
    fetch "$TMP/glibc-pkg" "$GLIBC_PKG_GIT" "refs/tags/$EXPECT_GLIBC" "$GLIBC_PKG_COMMIT"
    pack "$TMP/glibc-pkg" "$GLIBC_PKG_COMMIT" "$glibc_name-archlinux-packaging"
    echo "release-build: Eigen sources ($EIGEN_TAG)" >&2
    fetch "$TMP/eigen" "$EIGEN_GIT" "refs/tags/$EIGEN_TAG" "$EIGEN_COMMIT"
    sum=$(git -C "$TMP/eigen" -c core.abbrev=no archive --format tar "$EIGEN_COMMIT" | sha256sum | cut -d" " -f1)
    [ "$sum" = "$EIGEN_SHA256" ] || die "Eigen sources: sha256 $sum, the PKGBUILD says $EIGEN_SHA256"
    pack "$TMP/eigen" "$EIGEN_COMMIT" "$eigen_name"
    (cd dist/sources && sha256sum -- *.tar.gz > sources.sha256)
    {
        echo "  $glibc_name.tar.gz"
        echo "      glibc, commit $GLIBC_COMMIT of $GLIBC_GIT"
        echo "      (a mirror of https://sourceware.org/git/glibc.git), which Arch Linux built glibc $EXPECT_GLIBC"
        echo "      from; its tree matches the b2sum in that package's PKGBUILD"
        echo "  $glibc_name-archlinux-packaging.tar.gz"
        echo "      how Arch Linux built it: $GLIBC_PKG_GIT, tag $EXPECT_GLIBC (commit $GLIBC_PKG_COMMIT)"
        echo "  $eigen_name.tar.gz"
        echo "      Eigen $EIGEN_TAG, commit $EIGEN_COMMIT of $EIGEN_GIT; its tree matches the sha256 in the"
        echo "      PKGBUILD of Arch Linux's eigen $EXPECT_EIGEN"
        echo "  checksums: sources.sha256"
    } > "$TMP/sources-info.txt"
fi

# dist/BUILD-INFO.txt, from the parts this run built.
part() { if [ -f "$1" ]; then cat "$1"; else echo "  (not built in this run)"; fi; }
mkdir -p dist
{
    echo "Gratwanderung $VERSION: how the release binaries were built (tools/release-build.sh)"
    echo
    echo "commit:      $(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD 2>/dev/null || echo ' (with uncommitted changes)')"
    echo "source date: $SOURCE_DATE_EPOCH ($(date -u -d "@$SOURCE_DATE_EPOCH" +%Y-%m-%dT%H:%M:%SZ))"
    echo
    echo "gratwanderung, gratwanderung-tune"
    echo "  image:       $ARCH_IMAGE"
    echo "               ($ARCH_IMAGE_TAG)"
    echo "  packages of: https://archive.archlinux.org/repos/$ARCH_DATE/"
    part "$TMP/engine/engine-info.txt"
    echo
    echo "gratwanderung-gpu"
    echo "  image:       $UBUNTU_IMAGE"
    part "$TMP/gpu/gpu-info.txt"
    echo
    echo "sha256"
    for f in gratwanderung gratwanderung-tune gratwanderung-gpu; do
        if [ -f "$f" ]; then sha256sum "$f" | sed 's/^/  /'; fi
    done
    echo
    echo "sources of the statically linked libraries (attached to the release; LGPL-2.1 and MPL-2.0)"
    part "$TMP/sources-info.txt"
} > dist/BUILD-INFO.txt
echo "release-build: done; dist/BUILD-INFO.txt" >&2
