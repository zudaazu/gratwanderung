# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""`gratwanderung-tune doctor`: what the series need, and how to install what is missing. Only reads; needs no root."""

import glob
import os
import re
import sys

from . import freqwin, hardware, memory, recovery, smu
from .install import ENGINE_NAME, GPU_NAME, find_binary, preflight_problems
from .state import TuneError, read_text

RYZEN_SMU_GIT = "https://github.com/amkillam/ryzen_smu"
AVX512 = ("avx512f", "avx512dq", "avx512bw", "avx512vl")
POWER_MANAGERS = ("power-profiles-daemon", "tuned", "tlp", "auto-cpufreq")
DKMS_KEYS = ("/var/lib/dkms/mok.pub", "/var/lib/shim-signed/mok/MOK.der")       # the key DKMS signs with; the second: Ubuntu


def distro(os_release="/etc/os-release", ostree="/run/ostree-booted"):
    """The distribution family. 'fedora-atomic' (Silverblue, Kinoite, Bazzite): dnf does not install there."""
    ids = []
    try:
        with open(os_release) as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k in ("ID", "ID_LIKE"):
                    ids += v.strip('"').split()
    except OSError:
        pass
    for fam in ("nixos", "gentoo", "arch", "debian", "ubuntu", "fedora", "rhel", "suse", "opensuse"):
        if fam in ids or (fam == "suse" and any(i.startswith("opensuse") for i in ids)):
            dist = {"ubuntu": "debian", "rhel": "fedora", "opensuse": "suse"}.get(fam, fam)
            return "fedora-atomic" if dist == "fedora" and os.path.exists(ostree) else dist
    return "other"


def install_cmd(what, dist):
    build = (f"git clone {RYZEN_SMU_GIT} && cd ryzen_smu && sudo make dkms-install && sudo modprobe ryzen_smu "
             f"(the maintained driver; this project ran with version {smu.TESTED_DRIVER})")
    cmds = {
        "ryzen_smu": {
            "arch": "sudo pacman -S --needed base-devel git dkms $(cat /usr/lib/modules/$(uname -r)/pkgbase)-headers, then "
                    "the AUR package ryzen_smu-dkms-git (paru -S ryzen_smu-dkms-git, or with yay), then: sudo modprobe ryzen_smu",
            "debian": f"sudo apt install dkms git build-essential linux-headers-$(uname -r) && {build}",
            "fedora": f"sudo dnf install dkms git make gcc kernel-devel-$(uname -r) && {build}",
            "fedora-atomic": "dnf and DKMS do not work on an image-based Fedora (Silverblue, Kinoite, Bazzite): the "
                             "driver needs a kernel module built into the image (akmods), or another distribution",
            "suse": f"sudo zypper install dkms git make gcc kernel-default-devel && {build}",
            "gentoo": f"sudo emerge --ask sys-kernel/dkms dev-vcs/git (with the sources of the running kernel) && {build}",
            "nixos": "in configuration.nix: hardware.cpu.amd.ryzen-smu.enable = true; then: sudo nixos-rebuild switch",
            "other": f"build the DKMS module: {build}",
        },
        "dmidecode": {"arch": "sudo pacman -S dmidecode", "debian": "sudo apt install dmidecode",
                      "fedora": "sudo dnf install dmidecode", "fedora-atomic": "rpm-ostree install dmidecode, then reboot",
                      "suse": "sudo zypper install dmidecode", "gentoo": "sudo emerge --ask sys-apps/dmidecode",
                      "nixos": "add pkgs.dmidecode to environment.systemPackages", "other": "install dmidecode"},
    }
    return cmds[what][dist]


def secure_boot(efivars="/sys/firmware/efi/efivars"):
    """From the SecureBoot EFI variable (four bytes of attributes, then the value); None when it cannot be read."""
    try:
        name = next(n for n in os.listdir(efivars) if n.startswith("SecureBoot-"))
        with open(os.path.join(efivars, name), "rb") as f:
            data = f.read()
    except (OSError, StopIteration):
        return None
    return data[4] == 1 if len(data) >= 5 else None


def dkms_key(keys=DKMS_KEYS):
    """The key file that is there, else the usual one."""
    return next((k for k in keys if os.path.exists(k)), keys[0])


def lockdown(path="/sys/kernel/security/lockdown"):
    """The kernel lockdown mode in effect ('none', 'integrity', 'confidentiality'), or None."""
    m = re.search(r"\[(\w+)\]", read_text(path) or "")
    return m.group(1) if m else None


def driver_version(system, drv=smu.DRV):
    """The ryzen_smu version: of the loaded driver, else of the installed module; None when unknown."""
    loaded = read_text(os.path.join(drv, "drv_version"))
    if loaded is not None:
        return loaded
    rc, out = system.run([system.which("modinfo") or "modinfo", "-F", "version", smu.DRIVER_MODULE])
    return (out.strip() or None) if rc == 0 else None


def power_managers(system):
    """The services running that can rewrite the cpufreq limits the Curve Shaper stage sets."""
    return [name for name in POWER_MANAGERS if system.run(["systemctl", "is-active", "-q", name + ".service"])[0] == 0]


# ------------------------------------------------------------------ what holds the boot at a prompt

ESP_DIRS = ("boot", "efi", "boot/efi")                   # where systemd-boot's loader/loader.conf can be
SYSTEMD_BOOT_GUID = "4a67b082-0a4c-41cf-b6c7-440b29bb8c4f"
CRYPT_UNLOCK_OPTS = ("tpm2-device=", "fido2-device=", "pkcs11-uri=", "keyscript=")   # unlock without typing
UNLOCK_FIX = ("be at the machine while a search runs, or unlock without input: a TPM2 key (sudo systemd-cryptenroll "
              "--tpm2-device=auto <device>, and tpm2-device=auto in /etc/crypttab), or a key file in the initramfs")


def _read(path, unreadable=None):
    """The file's text, or None. A file that exists but needs root is added to unreadable (when given)."""
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except PermissionError:
        if unreadable is not None:
            unreadable.append(path)
    except (OSError, ValueError):
        pass
    return None


def crypttab_entries(text, keys_dir):
    """(name, device, asks) of each /etc/crypttab entry unlocked at boot (noauto ones are not). asks: no key file (none, - or
    empty, and none in /etc/cryptsetup-keys.d), and no token or keyscript in the options."""
    found = []
    for line in text.splitlines():
        f = line.split()
        if len(f) < 2 or f[0].startswith("#"):
            continue
        name, device = f[0], f[1]
        key = f[2] if len(f) > 2 else "none"
        opts = f[3].split(",") if len(f) > 3 else []
        if "noauto" in opts:
            continue
        asks = (key in ("-", "none") and not any(o.startswith(CRYPT_UNLOCK_OPTS) for o in opts)
                and not os.path.exists(os.path.join(keys_dir, name + ".key")))
        found.append((name, device, asks))
    return found


def cmdline_prompts(cmdline, entries):
    """The kernel command line's encrypted volumes that ask for a passphrase in the initramfs: cryptdevice= (Arch's encrypt
    hook) without cryptkey=, and rd.luks.uuid=/rd.luks.name= (systemd, dracut) without a key or a token. A volume that a
    crypttab entry names is judged by that entry."""
    args = cmdline.split()

    def values(*keys):
        return [a.split("=", 1)[1] for a in args if "=" in a and a.split("=", 1)[0] in keys]

    found = []
    if not values("cryptkey"):
        found += [f"cryptdevice={v}" for v in values("cryptdevice")]
    if any(v in ("0", "no") for v in values("rd.luks", "luks")):
        return found
    if values("rd.luks.key", "luks.key") or any(o in v for v in values("rd.luks.options", "luks.options")
                                                    for o in CRYPT_UNLOCK_OPTS):
        return found
    for key, v in [(k, v) for k in ("rd.luks.uuid", "luks.uuid") for v in values(k)] + \
                  [(k, v.split("=", 1)[0]) for k in ("rd.luks.name", "luks.name") for v in values(k)]:
        uuid = v.removeprefix("luks-").lower()
        if not any(uuid in device.lower() for _, device, _ in entries):
            found.append(f"{key}={v}")
    return found


def dm_crypt_active(sysblock):
    """True when a dm-crypt volume is unlocked now (readable without root)."""
    for d in glob.glob(os.path.join(sysblock, "dm-*")):
        if (_read(os.path.join(d, "dm", "uuid")) or "").startswith("CRYPT-"):
            return True
    return False


def grub_settings(etc):
    """The numbers in /etc/default/grub, then /etc/default/grub.d/*.cfg: the last one counts, as grub-mkconfig does."""
    found = {}
    for path in [os.path.join(etc, "default", "grub")] + sorted(glob.glob(os.path.join(etc, "default", "grub.d",
                                                                                         "*.cfg"))):
        for line in (_read(path) or "").splitlines():
            m = re.match(r"\s*(?:export\s+)?(GRUB_TIMEOUT|GRUB_RECORDFAIL_TIMEOUT)=([\"']?)(-?\d+)\2\s*(#.*)?$", line)
            if m:
                found[m.group(1)] = int(m.group(3))
    return found


def efi_string(path):
    """An EFI variable that holds a UTF-16 string (four bytes of attributes first), or None."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    return data[4:].decode("utf-16-le", errors="replace").rstrip("\0").strip()


def boot_prompts(root="/"):
    """What holds the boot at a prompt after a crash, so a series cannot resume: [(what, fix)], and files only root reads."""
    def at(*parts):
        return os.path.join(root, *parts)

    found, unreadable = [], []
    # 1. a passphrase for an encrypted volume
    crypttab, why = [], []
    for name in ("crypttab", "crypttab.initramfs"):          # the second: Arch's sd-encrypt initramfs
        locked = []
        text = _read(at("etc", name), locked)
        if text is not None:
            crypttab += crypttab_entries(text, at("etc", "cryptsetup-keys.d"))
        elif locked and dm_crypt_active(at("sys", "block")):
            unreadable += locked                            # an unlocked volume, and its entry cannot be read
    asks = [n for n, _, a in crypttab if a]
    if asks:
        why.append("/etc/crypttab: " + ", ".join(asks))
    cmd = cmdline_prompts(_read(at("proc", "cmdline")) or "", crypttab)
    if cmd:
        why.append("kernel command line: " + ", ".join(cmd))
    if why:
        found.append((f"an encrypted volume asks for a passphrase at boot ({'; '.join(why)}): after every crash the "
                      f"machine waits at that prompt, and the watchdog reset cannot help (unless a TPM2/FIDO2 or "
                      f"Clevis key enrolled in the volume unlocks it)", UNLOCK_FIX))
    # 2. GRUB: a menu that waits for a choice
    grub = grub_settings(at("etc"))
    regen = "then regenerate grub.cfg (sudo update-grub; Fedora: sudo grub2-mkconfig -o /boot/grub2/grub.cfg)"
    if grub.get("GRUB_TIMEOUT") == -1:
        found.append(("GRUB_TIMEOUT=-1 in /etc/default/grub: the GRUB menu waits for a choice at every boot, also "
                      "after a crash", f"set GRUB_TIMEOUT=5, {regen}"))
    if grub.get("GRUB_RECORDFAIL_TIMEOUT") == -1:
        found.append(("GRUB_RECORDFAIL_TIMEOUT=-1 in /etc/default/grub: after a crash (an unclean reset) the GRUB "
                      "menu waits for a choice", f"remove it (Ubuntu's default shows the menu for 30 s, then boots), "
                      f"{regen}"))
    # 3. systemd-boot: timeout menu-force (an EFI variable set by bootctl or the t/T keys comes before the file)
    var = next(((n, v) for n in ("LoaderConfigTimeoutOneShot", "LoaderConfigTimeout")
                if (v := efi_string(at("sys", "firmware", "efi", "efivars", f"{n}-{SYSTEMD_BOOT_GUID}")))), None)
    if var:
        if var[1] == "menu-force":
            found.append((f"the systemd-boot menu waits for a choice at every boot (EFI variable {var[0]} = "
                          f"menu-force)", "sudo bootctl set-timeout 3"))
    else:
        blocked = []
        for d in ESP_DIRS:
            if any(d.startswith(b + "/") for b in blocked):
                continue
            if os.path.isdir(at(d)) and not os.access(at(d), os.R_OK | os.X_OK):
                blocked.append(d)                           # an ESP mounted for root only (umask 0077)
                unreadable.append(at(d))
                continue
            text = _read(at(d, "loader", "loader.conf"), unreadable)
            if text and any(ln.split()[:2] == ["timeout", "menu-force"] for ln in text.splitlines()):
                found.append((f"the systemd-boot menu waits for a choice at every boot (timeout menu-force in "
                              f"/{d}/loader/loader.conf)", "set a timeout in seconds there, e.g. timeout 3"))
    return found, unreadable


class _Lines:
    def __init__(self, out):
        self.out, self.missing = out, 0

    def __call__(self, state, what, fix=None):
        if state == "missing":
            self.missing += 1
        tag = {"ok": "  ok    ", "missing": "  MISSING", "note": "  note  "}[state]
        self.out(f"{tag} {what}")
        if fix:
            self.out(f"           -> {fix}")


def _check_cpu(line, system, sysfs):
    try:
        info = system.cpuinfo()
        cpu = smu.parse_cpuinfo(info)
        flags = next((ln.split(":", 1)[1].split() for ln in info.splitlines() if ln.startswith("flags")), [])
        try:
            plat = smu.platform_for(cpu)
            line("ok", f"CPU {cpu.name}: {plat.name} (family {cpu.family}, model {cpu.model})")
            m = hardware.machine(system, sysfs)            # sysfs: a fake topology in the tests
            why = m.notebook()
            if why:
                line("note", f"a notebook ({why}): the tuner writes no Curve Optimizer values here; "
                             f"{hardware.READ_ONLY} work")
            elif m.unconfirmed():
                line("note", f"{'EPYC on ' if m.epyc else ''}{plat.name} with {m.ccds} CCD(s): nobody has reported this tool on "
                             f"hardware like this yet",
                     f"please run `{smu.NEW_CPU_COMMAND}` first (it writes no value) and send the file it writes")
        except TuneError:
            line("missing", f"CPU {cpu.name} (family {cpu.family}, model {cpu.model}): the CO search supports "
                            f"Ryzen 7000 (Raphael) and 9000 (Granite Ridge) desktop CPUs only",
                 f"to help add a Zen 4 or Zen 5 CPU: `{smu.NEW_CPU_COMMAND}`, and send the file it writes")
        lack = [f for f in AVX512 if f not in flags]
        line("missing" if lack else "ok", "AVX-512 (the stress engine needs it)" + (f": no {', '.join(lack)}" if lack else ""))
    except (OSError, TuneError) as e:
        line("missing", f"CPU: {e}")


def _check_board(line, system):
    b = system.board()
    line("ok" if b["bios"] else "note", f"board {b['board'] or 'unknown'}, BIOS {b['bios'] or 'unknown'}"
         + (f" of {b['date']}" if b["date"] else ""))


def _check_service(line, system, paths):
    problems = preflight_problems(paths, system)
    for p in problems:
        line("missing", p, "no search can start like this; `co get`, `co probe`, `memory` and `doctor` can")
    if not problems:
        line("ok", "systemd, systemctl and writable folders for the service")


def _check_driver(line, system, dist):
    sb = secure_boot()
    mode = lockdown()
    if os.path.isdir(smu.DRV):
        line("ok", "ryzen_smu driver loaded (CO search; memory timings in the VSOC and DRAM series)")
        others = smu.other_users()
        if others:
            line("note", f"{smu.users_text(others)} also use(s) ryzen_smu: they share its argument buffer with the "
                         f"searches", "close them while a search runs")
    elif system.has_module(smu.DRIVER_MODULE) and sb:
        line("note", "ryzen_smu driver installed, not loaded, and Secure Boot is on: the kernel refuses a module "
                     "whose signing key is not enrolled (\"Key was rejected by service\")",
             f"sudo modprobe ryzen_smu; if that is refused: sudo mokutil --import {dkms_key()} (the key DKMS signs "
             f"with), reboot, choose \"Enroll MOK\" and enter the password you set")
    elif system.has_module(smu.DRIVER_MODULE):
        line("ok", "ryzen_smu driver installed, not loaded: the searches load it themselves")
    else:
        line("missing", "ryzen_smu driver (CO search; the VSOC and DRAM series run without it, but then do not "
                        "record the memory timings)", install_cmd("ryzen_smu", dist))
    ver = driver_version(system)
    if ver and ver != smu.TESTED_DRIVER:
        line("note", f"ryzen_smu version {ver}; this project ran with {smu.TESTED_DRIVER} ({RYZEN_SMU_GIT}). The tool "
                     f"checks the CPU code name and reads every write back, so it is used anyway")
    if sb is not None or mode:
        line("note", f"Secure Boot {'on' if sb else 'off' if sb is not None else 'unknown'}, kernel lockdown "
                     f"{mode or 'unknown'}")


def _check_frequency_windows(line, system):
    drv = freqwin.driver()
    if drv and drv.startswith("amd-pstate"):
        line("ok", f"frequency windows through {drv} (the Curve Shaper stage holds a core inside a frequency band)")
    else:
        line("note", f"no frequency windows (cpufreq driver {drv or 'none'}, not amd-pstate): the Curve Shaper stage "
                     f"(`curve start`) cannot run; `co start` can", "boot with amd_pstate=active")
    active = power_managers(system)
    if active:
        line("note", f"{', '.join(active)} running: it can rewrite the cpufreq limits that the Curve Shaper stage sets",
             "stop it while a curve search runs (sudo systemctl stop " + " ".join(a + ".service" for a in active) + ")")


def _check_watchdog(line, system):
    wds = sorted(os.listdir("/sys/class/watchdog")) if os.path.isdir("/sys/class/watchdog") else []
    if wds:
        line("ok", f"hardware watchdog: {', '.join(wds)}")
    elif system.has_module(recovery.WATCHDOG_MODULE):
        line("ok", f"hardware watchdog driver {recovery.WATCHDOG_MODULE} available (loaded while a series runs; a "
                   f"blacklist entry does not stop that)")
    else:
        line("note", "no hardware watchdog driver: after a total freeze press the power button; the series then "
                     "resumes by itself")


def _check_boot(line, root):
    prompts, unreadable = boot_prompts(root)
    for what, fix in prompts:
        line("note", what, fix)
    if not prompts:
        line("ok", "no passphrase prompt and no boot menu that waits after a crash" + (
            f" (not readable without root: {', '.join(unreadable)}; sudo gratwanderung-tune doctor checks them)"
            if unreadable else ""))


def _check_sensors(line):
    if hardware.hwmon_input(*hardware.VSOC_SENSOR):
        line("ok", "iGPU VSOC sensor (vddnb): the VSOC series reads the value itself, and can load the iGPU")
    else:
        line("note", "no iGPU VSOC sensor (iGPU off in the BIOS?): the VSOC series asks for each value "
                     "(soc volts), and runs without the iGPU load")
    dimms = len(hardware.hwmon_folders("spd5118"))
    if dimms:
        line("ok", f"DIMM temperature sensors: {dimms}")
    else:
        line("note", "no DIMM temperature sensors (spd5118)", "sudo modprobe spd5118   (kernel 6.11 or newer)")
    buses = sorted({bus for bus, _, _ in memory.dimm_devices()})
    if buses and all(os.path.exists(f"/dev/i2c-{b}") for b in buses):
        line("ok", "DIMM voltages (VDD, VDDQ, VPP as set on the DIMMs) can be read as root: "
                   "sudo gratwanderung-tune memory")
    elif buses:
        line("note", "the DIMM voltages are not read: no /dev/i2c-" + "/".join(map(str, buses)),
             "sudo modprobe i2c-dev")


def _check_programs(line, system, paths, dist):
    for name, need in ((ENGINE_NAME, "the stress engine"), (GPU_NAME, "the iGPU load (VSOC series)")):
        p = find_binary(name, paths)
        if p:
            line("ok", f"{need}: {p}")
        else:
            line("missing" if name == ENGINE_NAME else "note", f"{need} `{name}` not found next to gratwanderung-tune",
                 "build it with make in the source folder, or unpack the release archive in one folder")
    for prog, need, fix in (("dmidecode", "dmidecode (records the memory configuration in the DRAM series)",
                             install_cmd("dmidecode", dist)),
                            ("journalctl", "journalctl (reads the reset reason after a crash)", None),
                            ("systemd-inhibit", "systemd-inhibit (no suspend while a series runs)", None)):
        if system.which(prog):
            line("ok", need)
        else:
            line("note", need + ": not found", fix)


def doctor(ctx, out=print, sysfs=None, root="/"):
    system, paths = ctx.system, ctx.paths
    dist = distro()
    line = _Lines(out)
    out(f"gratwanderung-tune doctor (distribution: {dist})")
    line("ok", f"Python {sys.version_info.major}.{sys.version_info.minor}")         # an older one does not get here (__init__.py)
    _check_cpu(line, system, sysfs)
    _check_board(line, system)
    _check_service(line, system, paths)
    _check_driver(line, system, dist)
    _check_frequency_windows(line, system)
    _check_watchdog(line, system)
    _check_boot(line, root)
    _check_sensors(line)
    _check_programs(line, system, paths, dist)
    out("all needed parts are present" if not line.missing else f"{line.missing} part(s) missing (see above)")
    return 1 if line.missing else 0
