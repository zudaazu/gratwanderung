# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The tuner on other distributions: the Python version check, the preflight before a start, `doctor`'s hints,
and the unit file checked by systemd-analyze."""

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import fakes
from gratwanderung_tune import bios_series, cli, context, doctor, install
from gratwanderung_tune.state import Paths

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "tune", "gratwanderung_tune")


class PythonVersion(unittest.TestCase):
    def test_too_old_says_why(self):
        with open(os.path.join(PACKAGE, "__init__.py")) as f:
            src = f.read()
        old = sys.version_info
        sys.version_info = (3, 9, 18, "final", 0)
        try:
            with self.assertRaises(SystemExit) as e:
                exec(compile(src, "__init__.py", "exec"), {"__name__": "gratwanderung_tune", "__package__": None})
        finally:
            sys.version_info = old
        self.assertEqual(str(e.exception.code), "gratwanderung-tune needs Python 3.10 or newer, found 3.9")

    def test_the_check_parses_on_old_pythons(self):
        import ast
        with open(os.path.join(PACKAGE, "__init__.py")) as f:
            ast.parse(f.read(), feature_version=(3, 7))         # the oldest grammar ast offers


class Preflight(unittest.TestCase):
    def setUp(self):
        self.ctx = fakes.make_ctx()
        self.t = fakes.FakeTransport(lock=self.ctx.lock)
        self.app = cli.App(self.ctx, self.t, out=lambda *a, **k: None, engine=fakes.FakeEngine(self.t, [-20] * 6),
                           recovery=lambda log: contextlib.nullcontext(), dimms=lambda: ([], []), vsoc=lambda: None)
        self.app.launch = lambda: self.fail("launched")

    def main(self, *argv):
        return fakes.run_cli(self.app, *argv)

    def assert_unchanged(self):
        self.assertFalse(os.path.exists(self.ctx.paths.var))
        self.assertEqual((self.t.values, self.t.calls, self.ctx.systemd.calls), ({}, [], []))

    def test_without_systemctl_nothing_changes(self):
        self.ctx.system.missing.add("systemctl")
        for argv in (("co", "start"), ("curve", "start"), ("curve", "verify"), ("dram", "start", "--volts", "1.35"),
                     ("soc", "volts", "1.2"), ("rank", "start")):
            code, err = self.main(*argv)
            self.assertEqual(code, 1, argv)
            self.assertIn("systemctl was not found", err)
            self.assertIn("Nothing was changed", err)
        self.assert_unchanged()

    def test_without_systemd(self):
        os.rmdir(self.ctx.paths.systemd_run)
        code, err = self.main("co", "start")
        self.assertEqual(code, 1)
        self.assertIn("systemd is not the init system", err)
        self.assert_unchanged()

    def test_read_only_unit_folder(self):
        real = install.read_only
        install.read_only = lambda d: d == self.ctx.paths.unit_dir
        try:
            code, err = self.main("co", "start")
        finally:
            install.read_only = real
        self.assertIn("read-only file system", err)
        self.assert_unchanged()

    def test_a_kernel_update_without_a_restart(self):
        """From the field (2026-12-28): the update had removed the running kernel's modules, and the search ran without the
        watchdog, whose driver could not be loaded."""
        self.ctx.system.replaced = "7.4.0-2-arch"
        for argv in (("co", "start"), ("curve", "start"), ("curve", "verify"), ("rank", "start"), ("soc", "start")):
            code, err = self.main(*argv)
            self.assertEqual(code, 1, argv)
            self.assertIn("a system update replaced the kernel that runs (7.4.0-2-arch)", err)
            self.assertIn("restart the PC, then give the command again. Nothing was changed.", err)
        self.assert_unchanged()

    def test_whose_modules_are_on_the_disk(self):
        folder = tempfile.mkdtemp()
        self.assertIsNone(context.replaced_kernel("7.4.0-2", folder))                      # none at all: they are elsewhere
        self.assertIsNone(context.replaced_kernel("7.4.0-2", os.path.join(folder, "none")))
        for release in ("7.4.0-6", "7.4.0-2"):
            os.makedirs(os.path.join(folder, release))
        open(os.path.join(folder, "7.4.0-6", "modules.dep"), "w").close()
        self.assertEqual(context.replaced_kernel("7.4.0-2", folder), "7.4.0-2")            # a folder that was left behind
        self.assertIsNone(context.replaced_kernel("7.4.0-6", folder))

    def test_fine_here(self):
        self.assertEqual(install.preflight_problems(self.ctx.paths, self.ctx.system), [])
        self.assertFalse(install.read_only(os.path.join(tempfile.mkdtemp(), "not", "there")))

    def test_dram_fail_needs_no_service(self):
        bios_series.start(self.ctx, bios_series.DRAM, fakes.bios_args(volts=1.35), lambda: None)
        self.ctx.system.missing.add("systemctl")
        self.assertEqual(self.main("dram", "fail", "1.20")[0], 0)


class Doctor(unittest.TestCase):
    def os_release(self, text, ostree=False):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "os-release"), "w") as f:
            f.write(text)
        if ostree:
            open(os.path.join(d, "ostree-booted"), "w").close()
        return doctor.distro(os.path.join(d, "os-release"), os.path.join(d, "ostree-booted"))

    def test_distributions(self):
        cases = (('ID=arch\n', False, "arch"), ('ID=cachyos\nID_LIKE=arch\n', False, "arch"),
                 ('ID=ubuntu\nID_LIKE=debian\n', False, "debian"), ('ID=fedora\n', False, "fedora"),
                 ('ID=fedora\nVARIANT_ID=silverblue\n', True, "fedora-atomic"),
                 ('ID=bazzite\nID_LIKE="fedora"\n', True, "fedora-atomic"),
                 ('ID="opensuse-tumbleweed"\nID_LIKE="opensuse suse"\n', False, "suse"),
                 ('ID="opensuse-leap"\nID_LIKE="suse opensuse"\n', False, "suse"),
                 ('ID=gentoo\n', False, "gentoo"), ('ID=nixos\n', False, "nixos"), ('ID=void\n', False, "other"))
        for text, ostree, want in cases:
            self.assertEqual(self.os_release(text, ostree), want, text)

    def test_every_distribution_has_every_hint(self):
        for what in ("ryzen_smu", "dmidecode"):
            for dist in ("arch", "debian", "fedora", "fedora-atomic", "suse", "gentoo", "nixos", "other"):
                self.assertTrue(doctor.install_cmd(what, dist))
        self.assertIn("kernel-devel-$(uname -r)", doctor.install_cmd("ryzen_smu", "fedora"))
        self.assertIn("hardware.cpu.amd.ryzen-smu.enable = true", doctor.install_cmd("ryzen_smu", "nixos"))
        self.assertNotIn("dnf", doctor.install_cmd("ryzen_smu", "fedora-atomic").split(":")[1])
        self.assertIn("amkillam/ryzen_smu", doctor.install_cmd("ryzen_smu", "debian"))

    def test_secure_boot_and_lockdown(self):
        d = tempfile.mkdtemp()
        self.assertIsNone(doctor.secure_boot(d))
        name = os.path.join(d, "SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c")
        for value, want in ((1, True), (0, False)):
            with open(name, "wb") as f:
                f.write(bytes([6, 0, 0, 0, value]))
            self.assertIs(doctor.secure_boot(d), want)
        path = os.path.join(d, "lockdown")
        with open(path, "w") as f:
            f.write("none [integrity] confidentiality\n")
        self.assertEqual(doctor.lockdown(path), "integrity")
        self.assertIsNone(doctor.lockdown(os.path.join(d, "missing")))

    def test_power_managers(self):
        system = fakes.FakeSystem()
        system.run_result["systemctl"] = (3, "")
        self.assertEqual(doctor.power_managers(system), [])
        system.run_result["systemctl"] = (0, "")
        self.assertEqual(doctor.power_managers(system), list(doctor.POWER_MANAGERS))


GUID = doctor.SYSTEMD_BOOT_GUID


class DkmsKey(unittest.TestCase):
    def test_the_key_that_is_there_is_named(self):
        """Ubuntu keeps the key that DKMS signs with in another place. Without either file the usual one is named."""
        d = tempfile.mkdtemp()
        usual, ubuntu = os.path.join(d, "mok.pub"), os.path.join(d, "MOK.der")
        self.assertEqual(doctor.dkms_key((usual, ubuntu)), usual)
        open(ubuntu, "w").close()
        self.assertEqual(doctor.dkms_key((usual, ubuntu)), ubuntu)
        open(usual, "w").close()
        self.assertEqual(doctor.dkms_key((usual, ubuntu)), usual)
        self.assertIn("pkgbase)-headers", doctor.install_cmd("ryzen_smu", "arch"))         # no build without the headers
CMDLINE = "proc/cmdline"


def efivar(text):
    return bytes([7, 0, 0, 0]) + (text + "\0").encode("utf-16-le")


class BootPrompts(unittest.TestCase):
    """doctor: what holds the boot at a prompt after a crash, from fake /etc, /proc/cmdline, /sys and ESP files."""

    def prompts(self, files):
        found, unreadable = doctor.boot_prompts(fakes.fake_root(files))
        return [what for what, fix in found], unreadable

    def test_nothing_there(self):
        self.assertEqual(doctor.boot_prompts(tempfile.mkdtemp()), ([], []))
        self.assertEqual(self.prompts({CMDLINE: "root=UUID=5e1c rw quiet splash\n"}), ([], []))

    def test_crypttab(self):
        crypttab = ("# <name> <device> <key file> <options>\n"
                    "cryptroot UUID=aaaa none luks,discard\n"
                    "home UUID=bbbb /etc/keys/home.key luks\n"
                    "data UUID=cccc - tpm2-device=auto\n"
                    "usb UUID=dddd none fido2-device=auto\n"
                    "backup UUID=eeee none noauto\n"
                    "swap /dev/nvme0n1p3 /dev/urandom swap,cipher=aes-xts-plain64\n"
                    "media UUID=ffff\n"
                    "vault UUID=9999 none luks\n")
        what, _ = self.prompts({"etc/crypttab": crypttab, "etc/cryptsetup-keys.d/vault.key": "k"})
        self.assertEqual(len(what), 1)
        self.assertIn("/etc/crypttab: cryptroot, media", what[0])
        self.assertIn("after every crash the machine waits at that prompt, and the watchdog reset cannot help",
                      what[0])
        found, _ = doctor.boot_prompts(fakes.fake_root({"etc/crypttab": crypttab}))
        self.assertIn("systemd-cryptenroll --tpm2-device=auto", found[0][1])
        self.assertEqual(self.prompts({"etc/crypttab": "home UUID=bbbb /root/home.key\n"}), ([], []))
        self.assertIn("/etc/crypttab: root", self.prompts({"etc/crypttab.initramfs": "root UUID=a none\n"})[0][0])

    def test_kernel_command_line(self):
        cases = (("cryptdevice=UUID=aaaa:cryptroot root=/dev/mapper/cryptroot", "cryptdevice=UUID=aaaa:cryptroot"),
                 ("cryptdevice=UUID=aaaa:cryptroot cryptkey=rootfs:/root.key", None),
                 ("rd.luks.uuid=luks-AAAA rhgb quiet", "rd.luks.uuid=luks-AAAA"),
                 ("rd.luks.name=aaaa=root root=/dev/mapper/root", "rd.luks.name=aaaa"),
                 ("rd.luks.uuid=aaaa rd.luks.options=tpm2-device=auto", None),
                 ("rd.luks.uuid=aaaa rd.luks.key=/k.bin:UUID=bbbb", None),
                 ("rd.luks.uuid=aaaa rd.luks=0", None),
                 ("root=UUID=aaaa rw", None))
        for cmdline, want in cases:
            what, _ = self.prompts({CMDLINE: cmdline + "\n"})
            if want is None:
                self.assertEqual(what, [], cmdline)
            else:
                self.assertIn(f"kernel command line: {want})", what[0], cmdline)

    def test_a_crypttab_entry_speaks_for_the_command_line_volume(self):
        files = {CMDLINE: "rd.luks.uuid=luks-AAAA\n", "etc/crypttab": "luks-aaaa UUID=aaaa none tpm2-device=auto\n"}
        self.assertEqual(self.prompts(files), ([], []))
        files["etc/crypttab"] = "luks-aaaa UUID=aaaa none discard\n"      # named once, by crypttab
        what, _ = self.prompts(files)
        self.assertIn("(/etc/crypttab: luks-aaaa)", what[0])

    @unittest.skipIf(os.geteuid() == 0, "root reads every file")
    def test_unreadable_files_are_no_error(self):
        root = fakes.fake_root({"etc/crypttab": "cryptroot UUID=aaaa none\n", "etc/default/grub": "GRUB_TIMEOUT=-1\n",
                                "boot/loader/loader.conf": "timeout menu-force\n"})
        for path in ("etc/crypttab", "etc/default/grub"):
            os.chmod(os.path.join(root, path), 0)
        os.chmod(os.path.join(root, "boot"), 0)
        try:
            self.assertEqual(doctor.boot_prompts(root), ([], [os.path.join(root, "boot")]))
            # an unlocked dm-crypt volume: then the unreadable crypttab matters
            fakes.fake_root({"sys/block/dm-0/dm/uuid": "CRYPT-LUKS2-aaaa-cryptroot\n"}, root)
            self.assertEqual(doctor.boot_prompts(root)[1], [os.path.join(root, "etc", "crypttab"),
                                                            os.path.join(root, "boot")])
        finally:
            os.chmod(os.path.join(root, "boot"), 0o755)

    def test_dm_crypt_active(self):
        root = fakes.fake_root({"sys/block/dm-0/dm/uuid": "LVM-xyz\n"})
        self.assertFalse(doctor.dm_crypt_active(os.path.join(root, "sys", "block")))
        fakes.fake_root({"sys/block/dm-1/dm/uuid": "CRYPT-LUKS2-0123-root\n"}, root)
        self.assertTrue(doctor.dm_crypt_active(os.path.join(root, "sys", "block")))

    def test_grub(self):
        ubuntu = 'GRUB_DEFAULT=0\nGRUB_TIMEOUT_STYLE=hidden\nGRUB_TIMEOUT=0\nGRUB_CMDLINE_LINUX_DEFAULT="quiet splash"\n'
        self.assertEqual(self.prompts({"etc/default/grub": ubuntu}), ([], []))       # recordfail: 30 s, then boots
        self.assertEqual(self.prompts({"etc/default/grub": "GRUB_TIMEOUT=5\nGRUB_RECORDFAIL_TIMEOUT=30\n"}), ([], []))
        what, _ = self.prompts({"etc/default/grub": ubuntu + 'GRUB_RECORDFAIL_TIMEOUT="-1"\n'})
        self.assertEqual(len(what), 1)
        self.assertIn("GRUB_RECORDFAIL_TIMEOUT=-1", what[0])
        self.assertIn("after a crash (an unclean reset) the GRUB menu waits", what[0])
        what, _ = self.prompts({"etc/default/grub": "GRUB_TIMEOUT=-1  # always\n"})
        self.assertIn("GRUB_TIMEOUT=-1", what[0])
        # /etc/default/grub.d/*.cfg comes after the main file, in name order
        files = {"etc/default/grub": "GRUB_TIMEOUT=-1\n", "etc/default/grub.d/50-a.cfg": "export GRUB_TIMEOUT=-1\n",
                 "etc/default/grub.d/60-b.cfg": "GRUB_TIMEOUT='5'\n"}
        self.assertEqual(self.prompts(files), ([], []))
        self.assertEqual(self.prompts({"etc/default/grub": "#GRUB_TIMEOUT=-1\nGRUB_TIMEOUT=$X\n"}), ([], []))

    def test_systemd_boot(self):
        for esp in ("boot", "efi", "boot/efi"):
            what, _ = self.prompts({f"{esp}/loader/loader.conf": "default @saved\ntimeout menu-force\n"})
            self.assertIn(f"timeout menu-force in /{esp}/loader/loader.conf", what[0])
        self.assertEqual(self.prompts({"boot/loader/loader.conf": "timeout 3\n"}), ([], []))
        # the EFI variable (bootctl set-timeout, the t/T keys) comes before loader.conf
        var = f"sys/firmware/efi/efivars/LoaderConfigTimeout-{GUID}"
        files = {"boot/loader/loader.conf": "timeout menu-force\n", var: efivar("5")}
        self.assertEqual(self.prompts(files), ([], []))
        what, _ = self.prompts({var: efivar("menu-force")})
        self.assertIn("LoaderConfigTimeout = menu-force", what[0])
        what, _ = self.prompts({var: efivar("5"), f"sys/firmware/efi/efivars/LoaderConfigTimeoutOneShot-{GUID}":
                                efivar("menu-force")})
        self.assertIn("LoaderConfigTimeoutOneShot = menu-force", what[0])

    def test_doctor_prints_them(self):
        root = fakes.fake_root({"etc/crypttab": "cryptroot UUID=aaaa none luks\n",
                                "etc/default/grub": "GRUB_RECORDFAIL_TIMEOUT=-1\n"})
        lines = []
        doctor.doctor(fakes.make_ctx(), lines.append, root=root)
        text = "\n".join(lines)
        self.assertIn("note   an encrypted volume asks for a passphrase at boot (/etc/crypttab: cryptroot)", text)
        self.assertIn("-> be at the machine while a search runs, or unlock without input", text)
        self.assertIn("note   GRUB_RECORDFAIL_TIMEOUT=-1", text)
        self.assertNotIn("no passphrase prompt", text)
        lines.clear()
        doctor.doctor(fakes.make_ctx(), lines.append, root=tempfile.mkdtemp())
        self.assertIn("ok     no passphrase prompt and no boot menu that waits after a crash", "\n".join(lines))


class UnitFile(unittest.TestCase):
    def test_systemd_analyze_verify(self):
        analyze, inhibit, python = shutil.which("systemd-analyze"), shutil.which("systemd-inhibit"), shutil.which("python3")
        if not (analyze and inhibit and python):
            self.skipTest("systemd-analyze, systemd-inhibit or python3 not here")
        d = tempfile.mkdtemp()
        unit = os.path.join(d, install.UNIT_NAME)
        with open(unit, "w") as f:
            f.write(install.unit_text(Paths(), python, inhibit))
        r = subprocess.run([analyze, "verify", unit], capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(install.UNIT_NAME, r.stderr)           # no warning about this unit


class ReleaseScripts(unittest.TestCase):
    """The scripts in tools/ that a release needs, as far as they run without a container."""

    def run_script(self, name, *args):
        r = subprocess.run([os.path.join(ROOT, "tools", name), *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return r.returncode, r.stdout, r.stderr

    def test_without_arguments_each_shows_its_usage(self):
        for name, args, last_words in (("changelog-notes.sh", (), "tools/changelog-notes.sh v0.1.0-rc1"),
                                       ("distro-smoke.sh", (), "on a CPU that could run them."),
                                       ("release-build.sh", ("nothing",), "(default: podman if installed).")):
            code, _, err = self.run_script(name, *args)
            self.assertEqual(code, 2, name)
            self.assertTrue(err.startswith(name + ": ") and err.rstrip().endswith(last_words), err)

    def test_the_release_notes_come_from_the_changelog(self):
        code, notes, _ = self.run_script("changelog-notes.sh", "v0.1.0-rc1")
        self.assertEqual((code, notes.strip() != ""), (0, True))
        with open(os.path.join(ROOT, "CHANGELOG.md")) as f:
            section = re.search(r"(?ms)^## 0\.1\.0 [^\n]*\n(.*?)(?=^## |\Z)", f.read()).group(1)
        self.assertEqual(notes.split(), section.split())            # every word of the section, in its order, and no other
        self.assertRegex(section, r"(?m)^- .*\n  \S")                # the changelog wraps its lines,
        self.assertNotRegex(notes, r"(?m)^ +[^-*+\s]")                # the notes do not
        code, notes, err = self.run_script("changelog-notes.sh", "v99.0.0")
        self.assertEqual((code, notes), (1, ""))
        self.assertIn("no section '## 99.0.0'", err)

    def test_a_paragraph_and_a_list_item_of_the_notes_are_one_line_each(self):
        # GitHub shows every line break of a release text as a break; in a Markdown file it does not.
        path = os.path.join(tempfile.mkdtemp(), "CHANGELOG.md")
        with open(path, "w") as f:
            f.write("# Changelog\n\n## 9.9.9 (2027-01-01)\n\nOne paragraph\nover two lines.\n\n### Heading\n\n"
                    "- item one\n  goes on\n  - nested item\n    goes on too\n1. numbered\n   more\n\n"
                    "```\ncode line 1\n  code line 2\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## 9.9.8 (2026-12-31)\n\nold\n")
        code, notes, err = self.run_script("changelog-notes.sh", "v9.9.9", path)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(notes, "One paragraph over two lines.\n\n### Heading\n\n"
                                "- item one goes on\n  - nested item goes on too\n1. numbered more\n\n"
                                "```\ncode line 1\n  code line 2\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")

    def test_the_smoke_test_knows_the_cpu_features_the_engine_needs(self):
        with open(os.path.join(ROOT, "src", "entry.cpp")) as f:
            engine = re.findall(r'\{"(\w+)", \d, \d, \d, \d+\}', f.read())
        with open(os.path.join(ROOT, "tools", "distro-smoke.sh")) as f:
            smoke = re.search(r'^ENGINE_FLAGS="([^"]+)"', f.read(), re.M).group(1).split()
        self.assertIn("avx512f", engine)
        self.assertEqual(sorted(engine), sorted(flag.replace("_", "") for flag in smoke))


if __name__ == "__main__":
    unittest.main()
