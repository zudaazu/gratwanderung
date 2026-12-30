// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "info.hpp"

#include "common.hpp"
#include "sensors.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include <dirent.h>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace {

void row(const char *name, const std::string &text) { printf("%-10s %s\n", name, text.c_str()); }

// "always [madvise] never" -> "madvise"
std::string chosen(const std::string &s) {
    size_t a = s.find('['), b = s.find(']');
    return a != std::string::npos && b != std::string::npos && b > a ? s.substr(a + 1, b - a - 1) : (s.empty() ? "?" : s);
}

std::string or_unknown(const std::string &s) { return s.empty() ? "?" : s; }

}   // namespace

int run_info(const char *version) {
    row("program", std::string("gratwanderung ") + version);
    utsname u {};
    uname(&u);
    row("system", std::string(u.sysname) + " " + u.release + ", " + (geteuid() == 0 ? "running as root" : "not root"));
    row("cmdline", redact_cmdline(read_str("/proc/cmdline")));

    row("cpu", cpuinfo("model name") + " (family " + cpuinfo("cpu family") + ", model " + cpuinfo("model") + ", stepping "
                   + cpuinfo("stepping") + ", microcode " + cpuinfo("microcode") + ")");
    // (a CPU without them does not get here: see entry.cpp)
    std::string note = untested_cpu_note();
    row("supported", note.empty() ? "yes: an AMD Zen 4 or Zen 5 CPU, with every instruction set the test uses"
                                  : "the instruction sets are there, but this is not an AMD Zen 4 or Zen 5 CPU: untested");

    std::vector<int> cpus = allowed_cpus();
    std::vector<std::vector<int>> cores = cores_of(cpus);
    std::vector<int> numbers = core_numbers(cores);   // as the tuner counts them, also when not every CPU is usable
    std::map<int, std::string> by_ccd;
    for (size_t c = 0; c < cores.size(); c++) {
        std::string &ccd = by_ccd[l3_id(cores[c][0])];
        ccd += (ccd.empty() ? "" : "  ") + std::to_string(numbers[c] >= 0 ? numbers[c] : (int)c) + ":" + cpu_list_str(cores[c]);
    }
    row("topology", std::to_string(cores.size()) + " cores, " + std::to_string(cpus.size()) + " threads, "
                        + std::to_string(by_ccd.size()) + " CCD(s); usable CPUs " + cpu_list_str(cpus));
    for (auto &e : by_ccd) row("", "CCD " + std::to_string(e.first) + ", core:cpus  " + e.second);
    std::string cache = "/sys/devices/system/cpu/cpu" + std::to_string(cpus[0]) + "/cache/";
    row("caches", "L2 " + or_unknown(read_str(cache + "index2/size")) + " per core, L3 " + std::to_string(l3_bytes(cpus) >> 20)
                      + " MiB in all");
    std::string freq = "/sys/devices/system/cpu/cpu" + std::to_string(cpus[0]) + "/cpufreq/";
    std::string boost = read_str("/sys/devices/system/cpu/cpufreq/boost");
    row("frequency", "driver " + or_unknown(read_str(freq + "scaling_driver")) + ", governor "
                         + or_unknown(read_str(freq + "scaling_governor")) + ", EPP "
                         + or_unknown(read_str(freq + "energy_performance_preference")) + ", boost "
                         + (boost == "1" ? "on" : boost == "0" ? "OFF" : "?"));

    char b[200];
    snprintf(b, sizeof b, "%.1f GiB total, %.1f GiB available, swap %.1f GiB", (double)meminfo_kb("MemTotal") / 1048576.0,
             (double)meminfo_kb("MemAvailable") / 1048576.0, (double)meminfo_kb("SwapTotal") / 1048576.0);
    row("memory", b);
    row("huge pages", "transparent huge pages " + chosen(read_str("/sys/kernel/mm/transparent_hugepage/enabled")) + ", defrag "
                          + chosen(read_str("/sys/kernel/mm/transparent_hugepage/defrag")));
    rlimit rl {};
    getrlimit(RLIMIT_MEMLOCK, &rl);
    row("mlock", geteuid() == 0 ? "the RAM test can lock its memory (root)"
                 : rl.rlim_cur == RLIM_INFINITY ? "the RAM test can lock its memory (no limit for this user)"
                 : "the RAM test cannot lock its memory: run it as root (limit " + std::to_string(rl.rlim_cur >> 20) + " MiB)");

    Sensors sensors;
    sensors.find(cpus);
    row("sensors", sensors.found());
    row("", sensors.read().text());

    int nice_now = getpriority(PRIO_PROCESS, 0);
    getrlimit(RLIMIT_NICE, &rl);
    bool can_raise = geteuid() == 0 || rl.rlim_cur >= 30;   // the limit is 20 - nice; RLIM_INFINITY is the largest number
    row("priority", "nice " + std::to_string(nice_now) + "; the controller thread " + (can_raise ? "can" : "cannot")
                        + " raise itself to nice -10" + (can_raise ? "" : " (root can): load steps under 1 ms are less exact"));

    std::string wd;
    if (DIR *d = opendir("/sys/class/watchdog")) {
        while (dirent *e = readdir(d)) {
            if (strncmp(e->d_name, "watchdog", 8) != 0) continue;
            std::string dir = std::string("/sys/class/watchdog/") + e->d_name + "/";
            wd += (wd.empty() ? "" : "; ") + std::string(e->d_name) + ": " + or_unknown(read_str(dir + "identity")) + ", timeout "
                  + or_unknown(read_str(dir + "timeout")) + " s, nowayout " + or_unknown(read_str(dir + "nowayout"));
        }
        closedir(d);
    }
    row("watchdog", wd.empty() ? "none (AM5 boards have one in the chipset: module sp5100_tco)" : wd);
    std::string smu = read_str("/sys/kernel/ryzen_smu_drv/drv_version");
    row("ryzen_smu", smu.empty() ? "not loaded (gratwanderung-tune needs it for the Curve Optimizer search)" : "loaded, version " + smu);
    return EXIT_OK;
}
