#!/usr/bin/env python3

if __name__ != "__main__":
    raise SystemExit(f'Utility script "{__file__}" should not be used as a module!')

import hashlib
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../misc/scripts"))

import package_release as release
import test_release as smoke

VERSION = release.Version("4.8-refii1")
LINUX = ("linux", "x86_64")
WINDOWS = ("windows", "x86_64")
NVIDIA = {system: {name: f"{system} {name}".encode() for name in files} for system, files in release.DLSS_FILES.items()}
CHECKSUMS = {
    system: {name: hashlib.sha256(data).hexdigest() for name, data in files.items()} for system, files in NVIDIA.items()
}


def binary(platform: str, arch: str, dlss: bool) -> bytes:
    """Just enough of a program for `check_binary()`."""
    data = bytearray(256)
    if platform == "linux":
        data[:4] = b"\x7fELF"
        data[18] = {"x86_64": 62, "arm64": 183}[arch]
        data += b"GLIBC_2.35\0"
        if dlss and arch == "x86_64":
            data += release.NGX_SYMBOL
    else:
        data[:2] = b"MZ"
        data[0x3C] = 0x80
        data[0x84:0x86] = {"x86_64": 0x8664, "arm64": 0xAA64}[arch].to_bytes(2, "little")
        data += b"sl.interposer.dll"
    data += VERSION.templates.encode()
    return bytes(data)


def write_sums(files: Path) -> None:
    release.write_sums(VERSION, files, "desktop")


def rewrite(path: Path, remove: str, add: dict[str, bytes]) -> None:
    """Changes a ZIP file: takes out the file with this name, and adds others to the folder it is in."""
    result = io.BytesIO()
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(result, "w") as new:
        root = old.namelist()[0].split("/")[0]
        for name in old.namelist():
            if name != f"{root}/{remove}":
                new.writestr(name, old.read(name))
        for name, data in add.items():
            new.writestr(f"{root}/{name}", data)
    path.write_bytes(result.getvalue())


class ReleaseTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = Path(folder.name) / "files"
        self.bin = Path(folder.name) / "bin"
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(release, "DLSS_FILES", CHECKSUMS).start()
        mock.patch("builtins.print").start()

    def build(self, dlss: bool) -> None:
        for name in ["Api/Debug/GodotSharp.dll", "Api/Release/GodotSharp.dll", "Tools/GodotTools.dll"]:
            path = self.bin / "GodotSharp" / name
            path.parent.mkdir(parents=True)
            path.write_bytes(b"dll")
        packages = self.bin / "GodotSharp" / "Tools" / "nupkgs"
        packages.mkdir()
        for name in VERSION.package_files():
            (packages / name).write_bytes(b"package")
        for platform, arch in release.DESKTOP:
            for binaries in [VERSION.editor_binaries(platform, arch), VERSION.template_binaries(platform, arch)]:
                for name in binaries:
                    (self.bin / name).write_bytes(binary(platform, arch, dlss))
        for files in NVIDIA.values():
            for name, data in files.items():
                (self.bin / name).write_bytes(data)

    def package(self, dlss: bool) -> None:
        self.build(dlss)
        self.files.mkdir()
        release.package_desktop(VERSION, self.bin, self.files, dlss)

    def verify(self, dlss: bool) -> None:
        release.verify(VERSION, self.files, "desktop", None, dlss)

    def nvidia_files(self) -> dict[str, list[str]]:
        found = {}
        for path in self.files.iterdir():
            if path.suffix in [".zip", ".tpz"]:
                with zipfile.ZipFile(path) as archive:
                    names = [name.split("/")[-1] for name in archive.namelist() if release.FORBIDDEN_NAMES.search(name)]
                if names:
                    found[path.name] = sorted(names)
        return found

    def assert_fails(self, message: str, dlss: bool) -> None:
        with self.assertRaisesRegex(SystemExit, message):
            self.verify(dlss)

    def test_with_dlss(self) -> None:
        self.package(True)
        self.verify(True)
        expected = {
            VERSION.editor_file(*system): sorted([*files, release.DLSS_README]) for system, files in NVIDIA.items()
        }
        expected[VERSION.templates_file] = sorted([release.DLSS_TEMPLATES_LICENSE, release.DLSS_README])
        self.assertEqual(self.nvidia_files(), expected)
        self.assert_fails("may not be published", False)

    def test_without_dlss(self) -> None:
        self.package(False)
        self.verify(False)
        self.assertEqual(self.nvidia_files(), {})
        self.assert_fails("doesn't contain", True)

    def test_package_stops_on_wrong_input(self) -> None:
        self.files.mkdir()
        self.build(True)
        with self.assertRaisesRegex(SystemExit, "has NVSDK_NGX_VULKAN_Init"):
            release.package_desktop(VERSION, self.bin, self.files, False)
        (self.bin / "sl.common.dll").write_bytes(b"development")
        with self.assertRaisesRegex(SystemExit, "sl.common.dll isn't the expected file"):
            release.package_desktop(VERSION, self.bin, self.files, True)
        (self.bin / "sl.common.dll").unlink()
        with self.assertRaisesRegex(SystemExit, "sl.common.dll is missing"):
            release.package_desktop(VERSION, self.bin, self.files, True)
        for name in VERSION.editor_binaries(*LINUX):
            (self.bin / name).write_bytes(binary(*LINUX, False))
        with self.assertRaisesRegex(SystemExit, "has no NVSDK_NGX_VULKAN_Init"):
            release.package_desktop(VERSION, self.bin, self.files, True)

    def test_verify_stops_on_wrong_archives(self) -> None:
        self.package(True)
        windows = self.files / VERSION.editor_file(*WINDOWS)
        original = windows.read_bytes()
        for message, remove, add in [
            ("doesn't contain .*nvidia-dlss-license.txt", "nvidia-dlss-license.txt", {}),
            ("doesn't contain .*nvidia-dlss-readme.txt", release.DLSS_README, {}),
            ("isn't the expected file", "sl.dlss.dll", {"sl.dlss.dll": b"development"}),
            ("sl.imgui.dll, which may not", "", {"sl.imgui.dll": b""}),
            ("sl.nvperf.dll, which may not", "", {"sl.nvperf.dll": b""}),
            ("development/sl.dlss.dll, which may not", "", {"development/sl.dlss.dll": NVIDIA[WINDOWS]["sl.dlss.dll"]}),
        ]:
            with self.subTest(message):
                windows.write_bytes(original)
                rewrite(windows, remove, add)
                write_sums(self.files)
                self.assert_fails(message, True)
        windows.write_bytes(original)

        # Not in the templates, and not for ARM.
        for file in [VERSION.templates_file, VERSION.editor_file("windows", "arm64")]:
            with self.subTest(file):
                original = (self.files / file).read_bytes()
                rewrite(self.files / file, "", {"sl.dlss.dll": NVIDIA[WINDOWS]["sl.dlss.dll"]})
                write_sums(self.files)
                self.assert_fails("sl.dlss.dll, which may not", True)
                (self.files / file).write_bytes(original)
        write_sums(self.files)
        self.verify(True)

    def test_notes(self) -> None:
        for dlss, text in [(True, "nvidia-dlss-readme.txt"), (False, "there are no NVIDIA files")]:
            with mock.patch("builtins.print") as output:
                release.notes(VERSION, None, dlss)
            result = output.call_args.args[0]
            self.assertIn(text, result)
            self.assertNotIn("{", result)
            # NVIDIA's static library is in the Linux programs, so not everything is under the MIT license.
            self.assertEqual("is built into the editor and the export templates" in result, dlss)
            # Both explain how to turn it on, and what is used without it.
            self.assertIn(release.DLSS_SETTING, result)
            self.assertIn("FSR 3.1", result)
            self.assertEqual("is free under the MIT license, except" in result, dlss)

    def test_setting(self) -> None:
        self.assertIn(release.DLSS_SETTING, release.license_path(release.DLSS_README).read_text(encoding="utf-8"))
        for source in [
            "drivers/streamline/streamline.cpp",
            "platform/linuxbsd/export/export_plugin.cpp",
            "platform/windows/export/export_plugin.cpp",
            "servers/rendering/renderer_viewport.cpp",
        ]:
            with self.subTest(source):
                self.assertIn(release.DLSS_SETTING, (release.ROOT / source).read_text(encoding="utf-8"))
        # What the smoke test turns it on and off with.
        section, name = release.DLSS_SETTING.split("/", 1)
        for value in ["true", "false"]:
            settings = smoke.PROJECT.format(dlss=value).split(f"[{section}]\n")[1]
            self.assertIn(f"\n{name}={value}\n", settings)

    def test_switch(self) -> None:
        for value, expected in [("", "dlss=yes"), ("yes", "dlss=yes"), ("no", "dlss=no")]:
            environment = {"GITHUB_REF_TYPE": "branch", "RELEASE_DLSS": value}
            with mock.patch.dict(os.environ, environment), mock.patch("builtins.print") as output:
                release.info()
            self.assertIn(mock.call(expected), output.call_args_list)
        with mock.patch.dict(os.environ, {"GITHUB_REF_TYPE": "branch", "RELEASE_DLSS": "nope"}):
            self.assertRaises(SystemExit, release.info)


unittest.main()
