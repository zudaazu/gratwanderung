# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
#
#   make              gratwanderung, the tuner gratwanderung-tune (a Python zipapp), and gratwanderung-gpu (the iGPU
#                     load) when the EGL/GLES headers are installed
#   make STATIC=1     the same, gratwanderung linked statically. A binary for others comes from the release
#                     build (tools/release-build.sh), not from this: a distribution that builds its C library
#                     for a newer CPU (CachyOS, for example) puts that code into a static binary too, and the
#                     binary then dies before its own CPU check on an older CPU.
#   make check        unit tests, the tuner's Python tests and `gratwanderung selftest`
#   make check-python only the Python tests
#   make dist         the release archive in dist/, from what is built
#   make lint         every source compiled with -Werror by g++ and clang++; ruff; shellcheck
#   make install      what `make` built, to $(PREFIX)/bin (default /usr/local), with the documents;
#                     make uninstall removes it again
#   make clean
#
# The target CPU is fixed (ARCH=znver4: Zen 4 and newer), so a binary built anywhere runs on every supported CPU.
# A package must keep it: the engine's behaviour was measured with this code. ARCH=native builds for this
# machine only. CPPFLAGS, CXXFLAGS, CFLAGS and LDFLAGS of a package build are used; -mtune follows ARCH.

CXX     ?= g++
CC      ?= gcc
ARCH    ?= znver4
PREFIX  ?= /usr/local
DOCDIR  ?= $(PREFIX)/share/doc/gratwanderung
LICENSEDIR ?= $(PREFIX)/share/licenses/gratwanderung
BUILD   ?= build

# The version: VERSION=... from a packager; else the file .version, which `git archive` (and so every source
# archive GitHub offers) fills in from the tag (see .gitattributes); else git, but only when this folder is
# the top of its own work tree (not a package build folder inside another repository); else the base version.
BASE_VERSION := 0.1.0
OWN_GIT := $(filter $(realpath $(CURDIR)),$(realpath $(shell git rev-parse --show-toplevel 2>/dev/null)))
ifeq ($(origin VERSION),undefined)
VERSION := $(shell sed -n '/^\$$Format/!{s/^v//;p;q;}' .version 2>/dev/null)
ifeq ($(VERSION),)
ifneq ($(OWN_GIT),)
VERSION := $(shell git describe --tags --match 'v[0-9]*' --dirty 2>/dev/null | sed 's/^v//')
ifeq ($(VERSION),)
VERSION := $(BASE_VERSION)-dev$(shell git rev-parse --short HEAD 2>/dev/null | sed 's/^/+g/')$(shell git diff --quiet HEAD 2>/dev/null || echo .dirty)
endif
else
VERSION := $(BASE_VERSION)
endif
endif
endif
# file times in the release archive: the time of the last commit (reproducible builds)
SOURCE_DATE_EPOCH ?= $(or $(if $(OWN_GIT),$(shell git log -1 --format=%ct 2>/dev/null)),$(shell stat -c %Y Makefile))
export SOURCE_DATE_EPOCH

EIGEN_CFLAGS := $(patsubst -I%,-isystem %,$(shell pkg-config --cflags eigen3 2>/dev/null || echo -I/usr/include/eigen3))
WARN     := -Wall -Wextra $(if $(WERROR),-Werror)
CXXFLAGS ?= -O2
CFLAGS   ?= -O2
ALL_CXXFLAGS := -std=c++20 $(CPPFLAGS) $(CXXFLAGS) -march=$(ARCH) -mtune=$(ARCH) -pthread $(WARN) -I$(BUILD) -MMD -MP
ENGINE_LDFLAGS := $(LDFLAGS) -pthread $(if $(STATIC),-static)   # STATIC=1: the engine only (EGL cannot be static)

SRC      := entry common log sensors status ui kernels kernels_light kernels_fft kernels_fft_sse memtest test_common \
            storm cpu_watch cpu_test cpu_phases ram_test info options main
OBJ      := $(SRC:%=$(BUILD)/%.o)
LIB_OBJ  := $(filter-out $(BUILD)/main.o,$(OBJ))

HAVE_GLES := $(shell echo | $(CC) -E -include EGL/egl.h -include GLES3/gl31.h -x c - >/dev/null 2>&1 && echo 1)

all: gratwanderung gratwanderung-tune $(if $(HAVE_GLES),gratwanderung-gpu,no-gpu)

no-gpu:
	@echo "skipped gratwanderung-gpu (the iGPU load): EGL/GLES headers are missing (libglvnd / libegl-dev, libgles-dev)"

gratwanderung: $(OBJ) $(BUILD)/link.flags
	$(CXX) $(OBJ) $(ENGINE_LDFLAGS) -o $@

# The tuner: one executable zip with a `#!/usr/bin/env python3` line; the same bytes for the same sources
# (tools/zipapp.py: sorted entries, fixed times).
TUNE_PY := $(wildcard tune/gratwanderung_tune/*.py tune/gratwanderung_tune/plans/*.plan)
gratwanderung-tune: $(TUNE_PY) $(BUILD)/version.h tools/zipapp.py
	python3 tools/zipapp.py --version "$(VERSION)" -o $@ $(TUNE_PY)

gratwanderung-gpu: src/gpu_load.c $(BUILD)/version.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -Wall -Wextra $(if $(WERROR),-Werror) -include $(BUILD)/version.h $< $(LDFLAGS) -o $@ \
	    -lEGL -lGLESv2 -lm

# Eigen's templates trip -Wmaybe-uninitialized in GCC (clang has no such warning); that is the only place it is off.
IS_CLANG := $(findstring clang,$(shell $(CXX) --version 2>/dev/null))
# EIGEN_MPL2_ONLY: a build error if an Eigen part under another licence than the MPL-2.0 were used.
$(BUILD)/kernels.o: private ALL_CXXFLAGS += $(EIGEN_CFLAGS) -DEIGEN_MPL2_ONLY $(if $(IS_CLANG),,-Wno-maybe-uninitialized)
# The CPU check runs before everything else and must run on any x86-64 CPU (see src/entry.cpp).
# (private, here and below: compile.flags is a prerequisite, and it would record the flags of this one file.)
$(BUILD)/entry.o: private ALL_CXXFLAGS := -std=c++20 $(CPPFLAGS) $(CXXFLAGS) -march=x86-64 -mtune=generic $(WARN) -I$(BUILD) -MMD -MP
# The light kernels must stay what their source says: no packing of their scalar and 128-bit code into wide vectors.
# The SSE2 FFT kernel is one of them, and its whole file is built without AVX: code in the legacy SSE encoding.
NO_VECTORIZE := $(if $(IS_CLANG),-fno-vectorize -fno-slp-vectorize,-fno-tree-loop-vectorize -fno-tree-slp-vectorize)
$(BUILD)/kernels_light.o: private ALL_CXXFLAGS += $(NO_VECTORIZE)
$(BUILD)/kernels_fft_sse.o: private ALL_CXXFLAGS += $(NO_VECTORIZE) -mno-avx
# The FFT kernels: a multiply and an add are fused where the source says so and nowhere else (GCC would fuse more
# by default, clang less), so both compilers build the same arithmetic.
$(BUILD)/kernels_fft.o $(BUILD)/kernels_fft_sse.o: private ALL_CXXFLAGS += -ffp-contract=off

$(BUILD)/%.o: src/%.cpp $(BUILD)/compile.flags $(BUILD)/version.h
	$(CXX) $(ALL_CXXFLAGS) -c $< -o $@

$(BUILD)/unit.o: tests/unit.cpp $(BUILD)/compile.flags
	$(CXX) $(ALL_CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/unit: $(BUILD)/unit.o $(LIB_OBJ)
	$(CXX) $^ $(CXXFLAGS) -pthread -o $@

# A compiler that does not know the target CPU (GCC before 12.3, clang before 16) fails early with advice.
ARCH_OK := $(shell echo 'int main() {}' | $(CXX) -march=$(ARCH) -x c++ -fsyntax-only - >/dev/null 2>&1 && echo 1)

# Rewritten only when their content changes, so a new flag or a new version rebuilds what depends on it.
$(BUILD)/compile.flags: FORCE
	@$(if $(ARCH_OK),true,echo "$(CXX) does not know -march=$(ARCH). Gratwanderung needs GCC 13 or newer (or 12.3), or clang" \
	    "16 or newer. On Ubuntu 22.04: sudo apt install g++-12, then make CXX=g++-12 (12.3); on Debian 12:" \
	    "sudo apt install clang-16, then make CXX=clang++-16. The release" \
	    "archive needs no compiler at all." >&2; exit 1)
	@mkdir -p $(BUILD)
	@echo '$(CXX) $(ALL_CXXFLAGS) $(EIGEN_CFLAGS)' | cmp -s - $@ || echo '$(CXX) $(ALL_CXXFLAGS) $(EIGEN_CFLAGS)' > $@
$(BUILD)/link.flags: FORCE
	@mkdir -p $(BUILD)
	@echo '$(CXX) $(ENGINE_LDFLAGS)' | cmp -s - $@ || echo '$(CXX) $(ENGINE_LDFLAGS)' > $@
$(BUILD)/version.h: FORCE
	@mkdir -p $(BUILD)
	@echo '#define GW_VERSION "$(VERSION)"' | cmp -s - $@ || echo '#define GW_VERSION "$(VERSION)"' > $@

# The engine and its tests are built for Zen 4 and newer. On an older CPU (a CI runner) they cannot run: `make check`
# then runs what does not need the engine and ends with "check: PARTIAL". Exit code 2 is the CPU check's refusal
# (src/entry.cpp); a program that ends in any other way is broken, and its tests have to fail.
RUNS_HERE = { $(1) --help >/dev/null 2>&1; [ $$? -ne 2 ]; }
check: gratwanderung gratwanderung-tune $(BUILD)/unit
	@set -e; runs=; if $(call RUNS_HERE,./gratwanderung); then runs=1; fi; \
	if [ -n "$$runs" ]; then echo "+ $(BUILD)/unit"; $(BUILD)/unit; \
	else echo "C++ unit tests SKIPPED: this CPU does not run them (./gratwanderung info says why)"; fi; \
	echo "+ python3 tests/run.py"; BUILD=$(BUILD) python3 tests/run.py; \
	if [ -n "$$runs" ]; then echo "+ ./gratwanderung selftest"; ./gratwanderung selftest --log $(BUILD)/selftest.log; \
	    echo "check: all passed"; \
	else echo "selftest SKIPPED: this CPU does not run it"; \
	    echo "check: PARTIAL: the C++ unit tests, the selftest and the Python tests of the engine did not run (this CPU)"; fi

# only the C++ unit tests (CI builds them with sanitizers: CXXFLAGS="-O1 -g -fsanitize=address,undefined
# -fno-sanitize-recover=undefined")
check-unit: $(BUILD)/unit
	@if $(call RUNS_HERE,$(BUILD)/unit); then set -x; $(BUILD)/unit; \
	else echo "C++ unit tests SKIPPED: this CPU does not run them"; fi

# only the Python tests: the tuner, and (when the engine is built) the status file and the display
check-python:
	BUILD=$(BUILD) python3 tests/run.py

PY_DIRS  := $(wildcard tools tune tests)
SH_FILES := $(or $(shell git ls-files '*.sh' 2>/dev/null),$(wildcard tools/*.sh))     # without git: a source archive

# Compiles everything again with both compilers and -Werror, into build/lint-*; then the script linters.
lint:
	$(MAKE) --no-print-directory BUILD=$(BUILD)/lint-gcc CXX=g++ CC=gcc WERROR=1 lint-objects
	@if command -v clang++ >/dev/null; then \
	    $(MAKE) --no-print-directory BUILD=$(BUILD)/lint-clang CXX=clang++ CC=clang WERROR=1 lint-objects; \
	else echo "lint: clang++ not installed, skipped"; fi
	@if command -v ruff >/dev/null; then ruff check $(PY_DIRS); else echo "lint: ruff not installed, skipped"; fi
	@if ! command -v shellcheck >/dev/null; then echo "lint: shellcheck not installed, skipped"; \
	elif [ -n "$(SH_FILES)" ]; then shellcheck $(SH_FILES); fi
	@if command -v reuse >/dev/null; then reuse lint --quiet && echo "reuse: every file has its licence"; \
	else echo "lint: reuse not installed, skipped (the licence headers; CI runs it)"; fi
	@echo "lint: clean"

lint-objects: $(OBJ) $(BUILD)/unit.o $(if $(HAVE_GLES),$(BUILD)/gpu_load.lint)

$(BUILD)/gpu_load.lint: src/gpu_load.c $(BUILD)/version.h
	$(CC) $(CFLAGS) -Wall -Wextra -Werror -include $(BUILD)/version.h -fsyntax-only $<
	@touch $@

install:
	@test -x gratwanderung -a -x gratwanderung-tune || { echo "install: run make first (as your user, then make install as root)"; exit 1; }
	install -Dm755 gratwanderung $(DESTDIR)$(PREFIX)/bin/gratwanderung
	install -Dm755 gratwanderung-tune $(DESTDIR)$(PREFIX)/bin/gratwanderung-tune
	@if [ -x gratwanderung-gpu ]; then set -x; install -Dm755 gratwanderung-gpu $(DESTDIR)$(PREFIX)/bin/gratwanderung-gpu; fi
	install -Dm644 -t $(DESTDIR)$(DOCDIR) README.md CHANGELOG.md $(DIST_DOCS)
	install -Dm644 -t $(DESTDIR)$(LICENSEDIR) LICENSE THIRD-PARTY-NOTICES.md

# Removes exactly the files `make install` put there. A search leaves files of its own (a systemd unit,
# copies in /usr/local/lib/gratwanderung, its state): `sudo gratwanderung-tune uninstall` removes those, before this.
uninstall:
	rm -f $(addprefix $(DESTDIR)$(PREFIX)/bin/,gratwanderung gratwanderung-tune gratwanderung-gpu)
	rm -f $(addprefix $(DESTDIR)$(DOCDIR)/,README.md CHANGELOG.md METHOD.md SEARCHES.md TESTING.md TROUBLESHOOTING.md)
	rm -f $(addprefix $(DESTDIR)$(LICENSEDIR)/,LICENSE THIRD-PARTY-NOTICES.md)
	-rmdir $(DESTDIR)$(DOCDIR) $(DESTDIR)$(LICENSEDIR) 2>/dev/null

# The release archive, from what is built: run `make STATIC=1` first (the release build does). The same
# sources and binaries give the same bytes: sorted names, the commit's time, no owner names, gzip without a time.
DIST_NAME := gratwanderung-$(VERSION)-x86_64-linux
DIST_DOCS := docs/METHOD.md docs/SEARCHES.md docs/TESTING.md docs/TROUBLESHOOTING.md
dist:
	@test -x gratwanderung -a -x gratwanderung-tune || { echo "dist: build first (make STATIC=1)"; exit 1; }
	rm -rf dist/$(DIST_NAME) && mkdir -p dist/$(DIST_NAME)/docs
	cp gratwanderung gratwanderung-tune README.md LICENSE CHANGELOG.md THIRD-PARTY-NOTICES.md CONTRIBUTING.md SECURITY.md \
	    dist/$(DIST_NAME)/
	@if [ -x gratwanderung-gpu ]; then cp gratwanderung-gpu dist/$(DIST_NAME)/; \
	else echo "dist: no gratwanderung-gpu (the iGPU load) in this archive"; fi
	cp $(DIST_DOCS) dist/$(DIST_NAME)/docs/
	@if [ -d dist/licenses ]; then set -x; cp -r dist/licenses dist/$(DIST_NAME)/licenses; \
	else echo "dist: no licence texts of the linked libraries in this archive (the release build puts them into dist/licenses)"; fi
	chmod -R u=rwX,go=rX dist/$(DIST_NAME)
	tar -C dist --sort=name --owner=0 --group=0 --numeric-owner --mtime=@$(SOURCE_DATE_EPOCH) -cf - $(DIST_NAME) \
	    | gzip -n -9 > dist/$(DIST_NAME).tar.gz
	cd dist && sha256sum $(DIST_NAME).tar.gz > $(DIST_NAME).tar.gz.sha256
	rm -rf dist/$(DIST_NAME)
	@echo "dist/$(DIST_NAME).tar.gz"

clean:
	rm -rf $(BUILD) dist gratwanderung gratwanderung-tune gratwanderung-gpu

FORCE:
.PHONY: all check check-unit check-python dist lint lint-objects install uninstall clean no-gpu FORCE
-include $(OBJ:.o=.d) $(BUILD)/unit.d
