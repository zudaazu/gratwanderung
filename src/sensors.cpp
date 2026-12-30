// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
#include "sensors.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <dirent.h>
#include <unistd.h>

static double milli(const std::string &path) {
    long v = path.empty() ? LONG_MIN : read_long(path);
    return v == LONG_MIN ? NAN : (double)v / 1000.0;
}

// The file "<prefix>N_input" of a hwmon folder whose "<prefix>N_label" reads `label`, or "".
static std::string by_label(const std::string &dir, const char *prefix, const char *label) {
    for (int n = 0; n < 16; n++) {
        std::string base = dir + prefix + std::to_string(n);
        if (read_str(base + "_label") == label) return base + "_input";
    }
    return "";
}

void Sensors::find(const std::vector<int> &cpus, const std::string &root) {
    *this = Sensors();
    std::vector<std::string> dirs;
    if (DIR *d = opendir((root + "/sys/class/hwmon").c_str())) {
        while (dirent *e = readdir(d))
            if (!strncmp(e->d_name, "hwmon", 5)) dirs.push_back(root + "/sys/class/hwmon/" + e->d_name + "/");
        closedir(d);
    }
    std::sort(dirs.begin(), dirs.end());
    std::vector<std::pair<long, std::string>> dimms;   // I2C address, file
    for (const std::string &d : dirs) {
        std::string name = read_str(d + "name");
        if (name == "k10temp") {
            tctl_ = by_label(d, "temp", "Tctl");
            for (int ccd = 1; ccd <= 8; ccd++) {
                std::string p = by_label(d, "temp", ("Tccd" + std::to_string(ccd)).c_str());
                if (!p.empty()) tccd_.push_back(p);
            }
        } else if (name == "spd5118" || name == "jc42") {
            // the device is ".../i2c-4/4-0051": the I2C address (0x50-0x57 = slot 0-7) follows the dash
            char link[512];
            ssize_t n = readlink((d + "device").c_str(), link, sizeof link - 1);
            long addr = -1;
            if (n > 0) {
                link[n] = 0;
                const char *dash = strrchr(link, '-');
                if (dash) addr = strtol(dash + 1, nullptr, 16);
            }
            if (access((d + "temp1_input").c_str(), R_OK) == 0) dimms.push_back({addr, d + "temp1_input"});
        } else if (name == "amdgpu") {
            // only the iGPU of the CPU has the SoC rail "vddnb"; a graphics card has other labels
            std::string v = by_label(d, "in", "vddnb");
            if (!v.empty()) {
                vsoc_ = v;
                if (access((d + "temp1_input").c_str(), R_OK) == 0) igpu_ = d + "temp1_input";
            }
        } else if (name == "nvme" && nvme_.empty()) {
            if (access((d + "temp1_input").c_str(), R_OK) == 0) nvme_ = d + "temp1_input";
        }
    }
    std::sort(dimms.begin(), dimms.end());
    for (auto &e : dimms) {
        // AM5 boards wire the SPD addresses 0x50..0x53 to the slots A1, A2, B1, B2
        static const char *slots[] = {"A1", "A2", "B1", "B2"};
        char nm[24];
        if (e.first >= 0x50 && e.first <= 0x53) snprintf(nm, sizeof nm, "%s", slots[e.first - 0x50]);
        else if (e.first >= 0) snprintf(nm, sizeof nm, "0x%lx", e.first);
        else nm[0] = 0;
        dimm_.push_back(e.second);
        dimm_names_.push_back(nm);
    }
    // CPU packages only ("package-0"): the cores are part of them. The kernel names the zones intel-rapl on AMD
    // too. Since CVE-2020-8694 only root may read the counter.
    const std::string caps = root + "/sys/class/powercap/";
    for (int n = 0; n < 8; n++) {
        std::string zone = caps + "intel-rapl:" + std::to_string(n) + "/";
        if (read_str(zone + "name").rfind("package", 0) != 0) continue;
        if (read_long(zone + "energy_uj") == LONG_MIN) power_root_only_ = true;
        else energy_.push_back({zone + "energy_uj", read_long(zone + "max_energy_range_uj"), LONG_MIN});
    }
    for (int c : cpus) {
        std::string p = root + "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/scaling_cur_freq";
        freq_.push_back(access(p.c_str(), R_OK) == 0 ? p : "");
    }
    cpus_ = cpus;
    last_times_.assign(cpus.size(), CpuTime());
}

// The busy share of each CPU since the last call.
std::vector<double> Sensors::read_load() const {
    std::vector<double> load(cpus_.size(), 0.0);
    const std::map<int, CpuTime> times = cpu_times(read_cpu_lines());
    for (size_t i = 0; i < cpus_.size(); i++) {
        auto now = times.find(cpus_[i]);
        if (now == times.end()) continue;
        CpuTime &last = last_times_[i];
        const double all = (double)now->second.all - (double)last.all, idle = (double)now->second.idle - (double)last.idle;
        if (last.all && all > 0) load[i] = std::clamp(1 - idle / all, 0.0, 1.0);
        last = now->second;
    }
    return load;
}

double Sensors::read_power() const {
    const double t = now_s(), dt = t - energy_at_;
    const bool first = energy_.empty() || energy_[0].last_uj == LONG_MIN;
    if (energy_.empty() || (!first && dt < 0.1)) return power_w_;   // too short to measure: the last result holds
    double uj = 0;
    bool ok = true;
    for (const EnergyCounter &e : energy_) {
        const long now = read_long(e.file);
        if (now == LONG_MIN || e.last_uj == LONG_MIN) {
            ok = false;   // no reading now, or none before it: there is no difference to take
        } else {
            long d = now - e.last_uj;
            if (d < 0 && e.range_uj > 0) d += e.range_uj;
            uj += (double)d;
        }
        e.last_uj = now;
    }
    energy_at_ = t;
    double w = uj * 1e-6 / dt;
    // a counter that was reset (a suspend) looks like a wrap: no desktop CPU draws 2 kW
    power_w_ = ok && w >= 0 && w < 2000 ? w : NAN;
    return power_w_;
}

SensorValues Sensors::read() const {
    SensorValues v;
    v.power_w = read_power();
    v.power_root_only = power_root_only_;
    v.tctl = milli(tctl_);
    for (auto &p : tccd_) v.tccd.push_back(milli(p));
    for (auto &p : dimm_) v.dimm.push_back(milli(p));
    v.igpu = milli(igpu_);
    v.nvme = milli(nvme_);
    long mv = vsoc_.empty() ? LONG_MIN : read_long(vsoc_);
    if (mv != LONG_MIN) v.vsoc_mv = (double)mv;
    double sum = 0, mx = 0;
    int n = 0;
    for (auto &p : freq_) {
        long khz = p.empty() ? LONG_MIN : read_long(p);
        double ghz = khz > 0 ? (double)khz / 1e6 : NAN;
        v.cpu_ghz.push_back(ghz);
        if (khz > 0) { sum += ghz; mx = std::max(mx, ghz); n++; }
    }
    if (n) { v.fmax_ghz = mx; v.favg_ghz = sum / n; }
    v.cpu_load = read_load();
    return v;
}

std::string Sensors::found() const {
    std::string s;
    auto add = [&](bool have, const std::string &what) { if (have) s += (s.empty() ? "" : ", ") + what; };
    add(!tctl_.empty(), "Tctl");
    add(!tccd_.empty(), std::to_string(tccd_.size()) + " Tccd");
    for (auto &n : dimm_names_) add(true, "DIMM " + (n.empty() ? std::string("?") : n));
    add(!vsoc_.empty(), "VSOC (iGPU)");
    add(!nvme_.empty(), "NVMe");
    add(!energy_.empty(), "CPU power");
    add(power_root_only_, "CPU power (only root can read it)");
    return s.empty() ? "none" : s;
}

// ---------------------------------------------------------------- SensorValues

void SensorValues::keep_max(const SensorValues &now) {
    auto up = [](double &m, double v) { if (!std::isnan(v) && !(m >= v)) m = v; };
    auto up_all = [&](std::vector<double> &m, const std::vector<double> &v) {
        if (m.size() < v.size()) m.resize(v.size(), NAN);
        for (size_t i = 0; i < v.size(); i++) up(m[i], v[i]);
    };
    up(tctl, now.tctl);
    up(igpu, now.igpu);
    up(nvme, now.nvme);
    if (!std::isnan(now.vsoc_mv) && !(vsoc_min_mv <= now.vsoc_mv)) vsoc_min_mv = now.vsoc_mv;   // too low is what fails
    up(power_w, now.power_w);
    up(fmax_ghz, now.fmax_ghz);
    up_all(tccd, now.tccd);
    up_all(dimm, now.dimm);
}

static std::string joined(const std::vector<double> &v) {
    std::string s;
    for (double x : v) {
        char b[16];
        if (std::isnan(x)) snprintf(b, sizeof b, "%s?", s.empty() ? "" : "/");
        else snprintf(b, sizeof b, "%s%.1f", s.empty() ? "" : "/", x);
        s += b;
    }
    return s;
}

std::string SensorValues::dimm_text() const { return dimm.empty() ? "" : joined(dimm) + "C"; }

std::string SensorValues::text() const {
    std::string s;
    char b[64];
    auto add = [&](const char *fmt, double v) {
        if (std::isnan(v)) return;
        snprintf(b, sizeof b, fmt, v);
        s += (s.empty() ? "" : " ") + std::string(b);
    };
    add("Tctl=%.1f", tctl);
    if (!tccd.empty()) s += (s.empty() ? "" : " ") + ("Tccd=" + joined(tccd));
    if (!dimm.empty()) s += (s.empty() ? "" : " ") + ("DIMM=" + joined(dimm));
    add("nvme=%.0f", nvme);
    add("iGPU=%.0f", igpu);
    add("VSOC=%.0fmV", vsoc_mv);
    add("power=%.0fW", power_w);
    add("fmax=%.2fGHz", fmax_ghz);
    add("favg=%.2fGHz", favg_ghz);
    return s.empty() ? "no sensors" : s;
}
