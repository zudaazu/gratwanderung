// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The command line of `gratwanderung cpu | ram | selftest`.
#pragma once

#include "cpu_test.hpp"
#include "ram_test.hpp"

#include <string>

struct Options {
    std::string test;               // cpu, ram or selftest
    TestOptions both;               // what both tests have; main() copies it into the two below
    CpuOptions cpu;
    RamOptions ram;
    bool plain = false;             // no full-screen display
    std::string status_path;
};

// The options after argv[1]. False with a message for the user in `error`.
bool parse_options(int argc, char **argv, Options &o, std::string &error);
