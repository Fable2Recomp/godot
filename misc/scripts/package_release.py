#!/usr/bin/env python3
"""Puts together, checks and describes the files of our own releases. Used by
`.github/workflows/release.yml` and `release_macos.yml`.

File names and the layout inside the archives follow the official Godot releases. The Mac files have their own template
archive and checksum lists, because the others may be published before them and must not change after that. The Android
templates have their own too, so that the files for the desktop are the same with and without them.
"""

import argparse
import hashlib
import io
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parents[2]

# Binaries in bin/ are named after the SCons platform, the files of a release after the export platform.
DESKTOP = [("linux", "x86_64"), ("linux", "arm64"), ("windows", "x86_64"), ("windows", "arm64")]
SCONS_PLATFORM = {"linux": "linuxbsd", "windows": "windows", "macos": "macos"}

# The Android templates, by the name Gradle gives them in bin/. Only the ABIs that are built, see release.yml.
ANDROID_TEMPLATES = {
    "android_monoDebug.apk": "android_debug.apk",
    "android_monoRelease.apk": "android_release.apk",
    "android_source.zip": "android_source.zip",
}
ANDROID_ABIS = {"arm64-v8a": "android arm64"}
ANDROID_LIBRARY = "libgodot_android.so"
# Some of the Gradle project in android_source.zip, and the engine's libraries that it builds a game from.
ANDROID_SOURCE_FILES = ["build.gradle", "config.gradle", "gradlew", "gradle/wrapper/gradle-wrapper.jar"]
ANDROID_SOURCE_LIBRARIES = ["libs/debug/godot-lib.template_debug.aar", "libs/release/godot-lib.template_release.aar"]
# Only in an engine library that was built with the C# module.
ANDROID_DOTNET_SYMBOL = b"GodotPlugins.Game.Main"
# A class of modules/mono/thirdparty/libSystem.Security.Cryptography.Native.Android.jar, which only the .NET edition of
# the template programs has.
ANDROID_DOTNET_CLASS = b"net/dot/android/crypto/DotnetProxyTrustManager"

BUILD_NAME = "fable2recomp"
TRIAL = "4.8-refii0"
LICENSES = ["LICENSE.txt", "COPYRIGHT.txt", "THIRD_PARTY_BINARIES.txt"]
PACKAGES = ["Godot.NET.Sdk", "Godot.SourceGenerators", "GodotSharp", "GodotSharpEditor"]

# Ubuntu 22.04. The release notes state it.
MAX_GLIBC = 35

# Libraries that may not be in a release: NVIDIA's (DLSS, Streamline, Aftermath) except for DLSS_FILES in their place, and
# Microsoft's that forbid sharing.
FORBIDDEN_NAMES = re.compile(
    r"ngx|nvidia|nvlowlatency|nvperf|aftermath|(^|/)sl\.[^/]*\.dll$|d3d12core|d3d12sdklayers|winpix|envdte|visualstudio\.interop",
    re.IGNORECASE,
)
# Only in binaries that NVIDIA's static NGX library was linked into.
NGX_SYMBOL = b"NVSDK_NGX_VULKAN_Init"

# NVIDIA's files for DLSS and their SHA-256. They are only next to the editors for these systems, and only in a release
# with DLSS. The versions are the ones of install_ngx.py and install_streamline.py.
DLSS_FILES = {
    ("linux", "x86_64"): {
        "libnvidia-ngx-dlss.so.310.9.16": "30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6",
        "libnvidia-ngx-dlssd.so.310.9.16": "a5d59de18841f15779039dda567a15dd723ba737915f489271fdb5f109fbfb96",
        "libnvidia-ngx-dlssg.so.310.9.16": "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7",
        "nvidia-ngx-license.txt": "d4216e39ebef5f9b50a6712ebb37beeb5379862a67733a9999c651f21592aaf0",
    },
    ("windows", "x86_64"): {
        "sl.interposer.dll": "fabb19bb6495d743182c1bc51bcbbdc4481acc3dcaf445403f0b304a31a56ccc",
        "sl.common.dll": "eca8c0f1d4af654103a2f8b315e91fcd54ee4437570ac20c90ab78131c791274",
        "sl.dlss.dll": "164750168cb36a79e7552e7fc74bf5723347f97f69e5d466167aa09623615c03",
        "sl.dlss_d.dll": "7a36e3452a28cf56d5656890a5dbeb089d452ed18fbe502c7d5e23209f7dcfce",
        "sl.dlss_g.dll": "29b1e42a5f5447b0e39687017f7fd70dff09c3b1c9a4e7a592f3faed4a053ae0",
        "sl.nis.dll": "f8641e13326ede4ace056cbfead7b18b3cd11f696fec07b003b5d295e8588b21",
        "sl.pcl.dll": "14941cd6bbfdfe339574a148998b0c75ce083be6327a3e1725f5d7d1db851dc6",
        "sl.reflex.dll": "2fb1d61aa0b693a2294929ffc91799b70e231b1f22f610bf8b3ff17b911d06a7",
        "nvngx_dlss.dll": "a8f23de8116727a160a196f9f43604284cd973d801a62bb68c19c828f78e5f3b",
        "nvngx_dlssd.dll": "fbf5a6a0a6667e23c1aff783d77cffabc4b6a8951fcac9b861e627125eab7db8",
        "nvngx_dlssg.dll": "f66510b59cc2407226d2b38eb5c023abf8e43a40f28cb4b4eee0ed3af8645816",
        "NvLowLatencyVk.dll": "2a77dc3e1c724b7eea5755be0ae7423752e79a2459fae72181a9f00e3507e5d6",
        "nvidia-dlss-license.txt": "3027f23ca5a46dd9cb8183fbd522983a86f64d7daac5982912bf9f214671f294",
        "nvidia-reflex-license.txt": "ebf83c07fb3b2939908c3795d887afde3161c89a28ba391724efc784ce1bdabe",
        "nvidia-nis-license.txt": "f80ecfbce8a84a5b4c1c59dc5a9f0ee9cf5a989c9fba3a9486ee874f7595a454",
        "nvidia-streamline-license.txt": "7b6f23e7d6f3ad6292f9308d2b42cdc3d82ae4e9b2abb55f230279d83bedd43d",
        "nvidia-streamline-3rd-party-licenses.md": "4d5d9b8436d36cee01d27b7607634987618eef970b550f6b7ef03e82f9a6e473",
    },
}
DLSS_README = "nvidia-dlss-readme.txt"
# The project setting that turns DLSS on, and makes the exporter copy the files.
DLSS_SETTING = "rendering/streamline/enable_dlss"
# The Linux export templates have NVIDIA's static library in them. The readme goes with this license.
DLSS_TEMPLATES_LICENSE = "nvidia-ngx-license.txt"

MAC_MISSING = "**The Mac files aren't in this release yet.** They will be added to it when they are ready."
MAC_ADDED = "The Mac files are included. They have their own template archive and checksum lists."
DLSS_INCLUDED = f"""\
- **DLSS** is included but switched off. It works on NVIDIA RTX cards, on Windows and Linux with x86_64. It isn't available on ARM or on the Mac.
  - To use it in a project, switch on "Rendering > Streamline > Enable DLSS" in the project settings (`{DLSS_SETTING}`) and restart the editor. As long as it is off, the engine doesn't load or use any of NVIDIA's files.
  - Without DLSS, AMD's FSR 3.1 does its job, on graphics cards of all makers. Where a project selects DLSS Ray Reconstruction, the engine's own denoiser and FSR 3.1 are used. That denoiser needs a graphics card with support for cooperative matrices. On others, the image stays noisy.
  - The editors for these two systems come with NVIDIA's files for it. If the setting is on, they are also put into your exported games. Export for Windows from Windows and for Linux from Linux, because each editor only has the files for its own system.
  - **On Linux with x86_64, a part of NVIDIA's DLSS SDK is built into the editor and the export templates.** So every game you export for Linux x86_64 contains it, even with the setting off. It isn't used then. The export puts NVIDIA's license text next to the game, and it has to stay there. To export without anything from NVIDIA, build the export templates yourself with `use_ngx=no`.
  - NVIDIA's files and that built-in part belong to NVIDIA and are **not** under the MIT license. If you pass them on, also as a part of your game, you have to follow NVIDIA's terms. For example, you have to credit NVIDIA, and tell it before a commercial release. Read `nvidia-dlss-readme.txt` next to the editor.
  - On Windows, they need the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). Most computers have it. Without it, there is just no DLSS.
  - NVIDIA may update these files over the internet.
  - DLSS hasn't been tested with this build yet.
  - NVIDIA DLSS and NVIDIA Reflex: © NVIDIA Corporation. NVIDIA did not make this release and does not endorse it."""
DLSS_NOT_INCLUDED = f"""\
- **DLSS:** there are no NVIDIA files in this release. On Windows (not on ARM), the engine can load NVIDIA's Streamline files for DLSS if you put them next to the program yourself and switch on `{DLSS_SETTING}` in the project settings. That is untested with this build. The Linux version here was built without DLSS. AMD's FSR 3.1 works on graphics cards of all makers, and is used where a project selects DLSS."""
LICENSE_WITH_DLSS = "The engine is free under the MIT license, except for the NVIDIA software described above, which has NVIDIA's own terms."
LICENSE_WITHOUT_DLSS = "The engine is free under the MIT license."


class Version:
    """Everything that follows from a release name such as "4.8-refii1"."""

    def __init__(self, name: str) -> None:
        match = re.fullmatch(r"(\d+\.\d+(?:\.[1-9]\d*)?)-([a-z]+)(0|[1-9]\d*)", name)
        if not match:
            fail(f'"{name}" isn\'t a valid release name, expected something like "4.8-refii1".')
        self.name = name
        self.number = match[1]
        # Replaces "stable" through GODOT_VERSION_STATUS.
        self.status = match[2] + match[3]
        # The version Godot looks for export templates under, and the content of version.txt.
        self.templates = f"{self.number}.{self.status}.mono"
        # build_assemblies.py puts a dot before the last number.
        self.three_part = self.number if self.number.count(".") == 2 else f"{self.number}.0"
        self.packages = f"{self.three_part}-{match[2]}.{match[3]}"

        self.templates_file = f"Godot_v{name}_mono_export_templates.tpz"
        self.nuget_file = f"Godot_v{name}_nuget.zip"
        self.macos_file = f"Godot_v{name}_mono_macos.arm64.zip"
        self.macos_templates_file = f"Godot_v{name}_mono_macos.arm64_export_templates.tpz"
        self.android_templates_file = f"Godot_v{name}_mono_android_export_templates.tpz"

    def editor_folder(self, platform: str, arch: str) -> str:
        suffix = {("windows", "x86_64"): "win64"}.get((platform, arch), f"{platform}_{arch}")
        return f"Godot_v{self.name}_mono_{suffix}"

    def editor_file(self, platform: str, arch: str) -> str:
        return self.macos_file if platform == "macos" else self.editor_folder(platform, arch) + ".zip"

    def editor_binaries(self, platform: str, arch: str) -> dict[str, str]:
        """Names in the archive's folder, by the name in bin/."""
        built = f"godot.{SCONS_PLATFORM[platform]}.editor.{arch}.mono"
        folder = self.editor_folder(platform, arch)
        if platform == "windows":
            return {f"{built}.exe": f"{folder}.exe", f"{built}.console.exe": f"{folder}_console.exe"}
        return {built: f"Godot_v{self.name}_mono_linux.{arch}"}

    def template_binaries(self, platform: str, arch: str) -> dict[str, str]:
        names = {}
        for config in ["release", "debug"]:
            built = f"godot.{SCONS_PLATFORM[platform]}.template_{config}.{arch}.mono"
            if platform == "windows":
                names[f"{built}.exe"] = f"windows_{config}_{arch}.exe"
                names[f"{built}.console.exe"] = f"windows_{config}_{arch}_console.exe"
            elif platform == "linux":
                names[built] = f"linux_{config}.{arch}"
            else:
                names[built] = f"godot_macos_{config}.{arch}"
        return names

    def package_files(self) -> list[str]:
        files = [f"{package}.{self.packages}.nupkg" for package in PACKAGES]
        return sorted(files + [f"{package}.{self.packages}.snupkg" for package in ["GodotSharp", "GodotSharpEditor"]])

    def release_files(self, which: str) -> list[str]:
        """Every file of a part of the release, except for its checksum lists."""
        if which == "macos":
            return [self.macos_file, self.macos_templates_file]
        if which == "android":
            return [self.android_templates_file]
        editors = [self.editor_file(platform, arch) for platform, arch in DESKTOP]
        return [*editors, self.templates_file, self.nuget_file, *LICENSES]


def fail(message: str) -> NoReturn:
    sys.exit(f"ERROR: {message}")


def sums_files(which: str) -> dict[str, str]:
    suffix = "" if which == "desktop" else f"-{which}"
    return {"sha256": f"SHA256-SUMS{suffix}.txt", "sha512": f"SHA512-SUMS{suffix}.txt"}


def file_sum(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def binary_arch(data: bytes) -> str:
    if data[:4] == b"\x7fELF":
        machine = int.from_bytes(data[18:20], "little")
        system = "android" if b"\x00libandroid.so\x00" in data or b"\x00liblog.so\x00" in data else "linux"
        return {62: f"{system} x86_64", 183: f"{system} arm64"}.get(machine, "unknown ELF")
    if data[:2] == b"MZ":
        header = int.from_bytes(data[0x3C:0x40], "little")
        machine = int.from_bytes(data[header + 4 : header + 6], "little")
        return {0x8664: "windows x86_64", 0xAA64: "windows arm64"}.get(machine, "unknown PE")
    if data[:4] == b"\xcf\xfa\xed\xfe":
        cpu = int.from_bytes(data[4:8], "little")
        return {0x01000007: "macos x86_64", 0x0100000C: "macos arm64"}.get(cpu, "unknown Mach-O")
    return "unknown file"


def check_binary(version: Version, name: str, data: bytes, platform: str, arch: str, dlss: bool) -> None:
    if binary_arch(data) != f"{platform} {arch}":
        fail(f"{name} is made for {binary_arch(data)} instead of {platform} {arch}.")
    ngx = dlss and (platform, arch) == ("linux", "x86_64")
    if ngx != (NGX_SYMBOL in data):
        fail(f"{name} {'has no' if ngx else 'has'} {NGX_SYMBOL.decode()}, which comes from NVIDIA's DLSS SDK.")
    # The console programs only start the real one.
    if not name.endswith("console.exe"):
        if version.templates.encode() not in data:
            fail(f"{name} doesn't contain the version {version.templates}.")
        if dlss and (platform, arch) == ("windows", "x86_64") and b"sl.interposer.dll" not in data:
            fail(f"{name} was built without Streamline, so it can't use DLSS.")
    if platform == "linux":
        glibc = max(int(minor) for minor in re.findall(rb"GLIBC_2\.(\d+)", data))
        if glibc > MAX_GLIBC:
            fail(f"{name} needs glibc 2.{glibc}, but it must run on 2.{MAX_GLIBC}.")


def check_android_library(version: Version, name: str, data: bytes, abi: str) -> None:
    """The engine's library for one ABI, from a template program or from android_source.zip."""
    if binary_arch(data) != ANDROID_ABIS[abi]:
        fail(f"{name} is made for {binary_arch(data)} instead of {ANDROID_ABIS[abi]}.")
    if NGX_SYMBOL in data:
        fail(f"{name} has {NGX_SYMBOL.decode()}, which comes from NVIDIA's DLSS SDK.")
    if version.templates.encode() not in data:
        fail(f"{name} doesn't contain the version {version.templates}.")
    if ANDROID_DOTNET_SYMBOL not in data:
        fail(f"{name} was built without .NET (module_mono_enabled=yes).")


def check_android_libraries(version: Version, name: str, data: bytes, folder: str, dotnet_classes: bool) -> None:
    """A template program (libraries in lib/) or an engine library archive (in jni/)."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        fail(f"{name} isn't a ZIP archive.")
    with archive:
        if broken := archive.testzip():
            fail(f"{broken} in {name} is damaged.")
        names = archive.namelist()
        libraries = [entry for entry in names if entry.startswith(f"{folder}/") and entry.endswith(".so")]
        abis = sorted({entry.split("/")[1] for entry in libraries})
        if abis != sorted(ANDROID_ABIS):
            fail(f"{name} has libraries for {abis}, expected {sorted(ANDROID_ABIS)}.")
        for entry in libraries:
            if FORBIDDEN_NAMES.search(entry):
                fail(f"{name} contains {entry}, which may not be published.")
        for abi in ANDROID_ABIS:
            entry = f"{folder}/{abi}/{ANDROID_LIBRARY}"
            if entry not in names:
                fail(f"{name} doesn't contain {entry}.")
            check_android_library(version, f"{entry} in {name}", archive.read(entry), abi)
        if dotnet_classes:
            code = [entry for entry in names if re.fullmatch(r"classes\d*\.dex", entry)]
            if not any(ANDROID_DOTNET_CLASS in archive.read(entry) for entry in code):
                fail(f"{name} isn't the .NET edition: it has no {ANDROID_DOTNET_CLASS.decode()}.")


def check_android_template(version: Version, name: str, data: bytes) -> None:
    if name.endswith(".apk"):
        check_android_libraries(version, name, data, "lib", True)
        return
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        fail(f"{name} isn't a ZIP archive.")
    with archive:
        if broken := archive.testzip():
            fail(f"{broken} in {name} is damaged.")
        names = archive.namelist()
        for wanted in ANDROID_SOURCE_FILES:
            if wanted not in names:
                fail(f"{name} doesn't contain {wanted}.")
        for library in ANDROID_SOURCE_LIBRARIES:
            if library not in names:
                fail(f"{name} doesn't contain {library}.")
            check_android_libraries(version, f"{library} in {name}", archive.read(library), "jni", False)


def read_binary(version: Version, bin_dir: Path, name: str, platform: str, arch: str, dlss: bool) -> bytes:
    path = bin_dir / name
    if not path.is_file():
        fail(f"{path} is missing.")
    data = path.read_bytes()
    check_binary(version, name, data, platform, arch, dlss)
    return data


def check_dlss_file(name: str, data: bytes, checksum: str) -> None:
    if hashlib.sha256(data).hexdigest() != checksum:
        fail(f"{name} isn't the expected file from NVIDIA.")


def read_dlss_file(bin_dir: Path, name: str, checksum: str) -> bytes:
    path = bin_dir / name
    if not path.is_file():
        fail(f"{path} is missing. Download it with install_ngx.py --runtime and install_streamline.py.")
    data = path.read_bytes()
    check_dlss_file(name, data, checksum)
    return data


class Archive:
    """A ZIP file with the same date on all entries and Unix permissions, whichever system writes it."""

    def __init__(self, path: Path) -> None:
        print(f"Writing {path.name}", flush=True)
        self.zip = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9)
        self.date = time.gmtime()[:6]

    def __enter__(self) -> "Archive":
        return self

    def __exit__(self, *_: object) -> None:
        self.zip.close()

    def add(self, name: str, data: bytes, executable: bool = False) -> None:
        info = zipfile.ZipInfo(name, self.date)
        info.create_system = 3  # Unix, so that the permissions count.
        info.external_attr = (0o100755 if executable else 0o100644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        self.zip.writestr(info, data)

    def add_folder(self, name: str, folder: Path) -> None:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                self.add(f"{name}/{path.relative_to(folder).as_posix()}", path.read_bytes())

    def add_licenses(self, folder: str) -> None:
        for name in LICENSES:
            self.add(f"{folder}/{name}", license_path(name).read_bytes())


def license_path(name: str) -> Path:
    return ROOT / "misc" / "dist" / name if name in ["THIRD_PARTY_BINARIES.txt", DLSS_README] else ROOT / name


def check_assemblies(version: Version, folder: Path) -> None:
    for name in ["Api/Debug/GodotSharp.dll", "Api/Release/GodotSharp.dll", "Tools/GodotTools.dll"]:
        if not (folder / name).is_file():
            fail(f"{folder / name} is missing.")
    packages = sorted(path.name for path in (folder / "Tools" / "nupkgs").iterdir())
    if packages != version.package_files():
        fail(f"Expected the C# packages {version.package_files()}, but found {packages}.")


def write_sums(version: Version, out: Path, which: str) -> None:
    for algorithm, sums in sums_files(which).items():
        lines = [f"{file_sum(out / name, algorithm)}  {name}\n" for name in version.release_files(which)]
        (out / sums).write_text("".join(lines), encoding="utf-8", newline="\n")


def package_desktop(version: Version, bin_dir: Path, out: Path, dlss: bool) -> None:
    sharp = bin_dir / "GodotSharp"
    check_assemblies(version, sharp)

    for platform, arch in DESKTOP:
        folder = version.editor_folder(platform, arch)
        with Archive(out / version.editor_file(platform, arch)) as archive:
            for built, name in version.editor_binaries(platform, arch).items():
                archive.add(f"{folder}/{name}", read_binary(version, bin_dir, built, platform, arch, dlss), True)
            archive.add_folder(f"{folder}/GodotSharp", sharp)
            archive.add_licenses(folder)
            if dlss and (platform, arch) in DLSS_FILES:
                for name, checksum in DLSS_FILES[platform, arch].items():
                    archive.add(f"{folder}/{name}", read_dlss_file(bin_dir, name, checksum))
                archive.add(f"{folder}/{DLSS_README}", license_path(DLSS_README).read_bytes())

    with Archive(out / version.templates_file) as archive:
        for platform, arch in DESKTOP:
            for built, name in version.template_binaries(platform, arch).items():
                archive.add(f"templates/{name}", read_binary(version, bin_dir, built, platform, arch, dlss), True)
        archive.add("templates/version.txt", f"{version.templates}\n".encode())
        archive.add_licenses("templates")
        if dlss:
            checksum = DLSS_FILES["linux", "x86_64"][DLSS_TEMPLATES_LICENSE]
            license_text = read_dlss_file(bin_dir, DLSS_TEMPLATES_LICENSE, checksum)
            archive.add(f"templates/{DLSS_TEMPLATES_LICENSE}", license_text)
            archive.add(f"templates/{DLSS_README}", license_path(DLSS_README).read_bytes())

    with Archive(out / version.nuget_file) as archive:
        archive.add_folder("nupkgs", sharp / "Tools" / "nupkgs")
        archive.add_licenses("nupkgs")

    for name in LICENSES:
        shutil.copyfile(license_path(name), out / name)
    write_sums(version, out, "desktop")


def package_macos(version: Version, bin_dir: Path, out: Path) -> None:
    sharp = bin_dir / "GodotSharp"
    check_assemblies(version, sharp)

    with tempfile.TemporaryDirectory() as work:
        # Same as `generate_bundle` in platform/macos/platform_macos_builders.py, but it stops on errors and includes
        # the licenses.
        app = Path(work) / "Godot_mono.app"
        contents = app / "Contents"
        shutil.copytree(
            ROOT / "misc" / "dist" / "macos_tools.app" / "Contents",
            contents,
            ignore=shutil.ignore_patterns("Info*.plist"),
        )
        (contents / "MacOS").mkdir(exist_ok=True)
        built = "godot.macos.editor.arm64.mono"
        (contents / "MacOS" / "Godot").write_bytes(read_binary(version, bin_dir, built, "macos", "arm64", False))
        (contents / "MacOS" / "Godot").chmod(0o755)
        shutil.copytree(sharp, contents / "Resources" / "GodotSharp")
        for name in LICENSES:
            shutil.copyfile(license_path(name), contents / "Resources" / name)

        dist = ROOT / "misc" / "dist" / "macos"
        plist = (dist / "editor_info_plist.template").read_text(encoding="utf-8")
        plist = plist.replace("$version", f"{version.three_part}.{version.status}.{BUILD_NAME}")
        plist = plist.replace("$short_version", version.three_part)
        plist = plist.replace("org.godotengine.godot", f"org.godotengine.godot.{BUILD_NAME}")
        plistlib.loads(plist.encode())
        (contents / "Info.plist").write_text(plist, encoding="utf-8", newline="\n")

        # An ad-hoc signature. Macs with Apple silicon don't start programs without one.
        sign = ["codesign", "-s", "-", "--deep", "--force", "--options=runtime", "--entitlements"]
        subprocess.run([*sign, str(dist / "editor.entitlements"), str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app)], check=True)
        print(f"Writing {version.macos_file}", flush=True)
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(app), str(out / version.macos_file)], check=True)

        template = Path(work) / "macos.zip"
        with Archive(template) as archive:
            archive.add_folder("macos_template.app", ROOT / "misc" / "dist" / "macos_template.app")
            for built, name in version.template_binaries("macos", "arm64").items():
                data = read_binary(version, bin_dir, built, "macos", "arm64", False)
                archive.add(f"macos_template.app/Contents/MacOS/{name}", data, True)
        with Archive(out / version.macos_templates_file) as archive:
            archive.add("templates/macos.zip", template.read_bytes())
            archive.add("templates/version.txt", f"{version.templates}\n".encode())
            archive.add_licenses("templates")

    write_sums(version, out, "macos")


def package_android(version: Version, bin_dir: Path, out: Path) -> None:
    with Archive(out / version.android_templates_file) as archive:
        for built, name in ANDROID_TEMPLATES.items():
            path = bin_dir / built
            if not path.is_file():
                fail(f"{path} is missing.")
            data = path.read_bytes()
            check_android_template(version, name, data)
            archive.add(f"templates/{name}", data)
        archive.add("templates/version.txt", f"{version.templates}\n".encode())
        archive.add_licenses("templates")

    write_sums(version, out, "android")


def verify(version: Version, files: Path, which: str, nuget: "Path | None", dlss: bool) -> None:
    """Checks the finished files, without relying on how they were made."""
    sums = sums_files(which)
    expected = sorted([*version.release_files(which), *sums.values()])
    found = sorted(path.name for path in files.iterdir())
    if found != expected:
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        fail(f"The files are not the expected ones. Missing: {missing}. Unexpected: {extra}.")

    for algorithm, name in sums.items():
        lines = "".join(f"{file_sum(files / file, algorithm)}  {file}\n" for file in version.release_files(which))
        if (files / name).read_text(encoding="utf-8") != lines:
            fail(f"The checksums in {name} don't match the files.")

    # What NVIDIA's files are allowed to be, and their checksums, by archive.
    allowed: dict[str, dict[str, str]] = {}
    if which == "desktop" and dlss:
        readme = file_sum(license_path(DLSS_README), "sha256")
        for (platform, arch), nvidia in DLSS_FILES.items():
            folder = version.editor_folder(platform, arch)
            allowed[version.editor_file(platform, arch)] = {
                f"{folder}/{name}": checksum for name, checksum in {**nvidia, DLSS_README: readme}.items()
            }
        checksum = DLSS_FILES["linux", "x86_64"][DLSS_TEMPLATES_LICENSE]
        allowed[version.templates_file] = {
            f"templates/{DLSS_TEMPLATES_LICENSE}": checksum,
            f"templates/{DLSS_README}": readme,
        }

    names = {}
    for file in version.release_files(which):
        if file in LICENSES:
            continue
        with zipfile.ZipFile(files / file) as archive:
            if broken := archive.testzip():
                fail(f"{broken} in {file} is damaged.")
            names[file] = [name for name in archive.namelist() if not name.endswith("/")]
            for name in names[file]:
                if FORBIDDEN_NAMES.search(name) and name not in allowed.get(file, {}):
                    fail(f"{file} contains {name}, which may not be published.")
            for name, checksum in allowed.get(file, {}).items():
                if name not in names[file]:
                    fail(f"{file} doesn't contain {name}.")
                check_dlss_file(name, archive.read(name), checksum)
            if file.endswith(".tpz") and archive.read("templates/version.txt").decode().strip() != version.templates:
                fail(f"version.txt in {file} isn't {version.templates}.")

    def require(file: str, wanted: list[str], exact: bool = False) -> None:
        missing = sorted(set(wanted) - set(names[file]))
        extra = sorted(set(names[file]) - set(wanted)) if exact else []
        if missing or extra:
            fail(f"Wrong content in {file}. Missing: {missing}. Unexpected: {extra}.")

    packages = version.package_files()
    sharp = ["Api/Debug/GodotSharp.dll", "Api/Release/GodotSharp.dll", "Tools/GodotTools.dll"]
    sharp += [f"Tools/nupkgs/{name}" for name in packages]
    texts = ["version.txt", *LICENSES]
    if which == "macos":
        resources = "Godot_mono.app/Contents/Resources"
        wanted = [f"{resources}/GodotSharp/{name}" for name in sharp]
        wanted += [f"{resources}/{name}" for name in LICENSES]
        app = ["MacOS/Godot", "Info.plist", "_CodeSignature/CodeResources"]
        require(version.macos_file, wanted + [f"Godot_mono.app/Contents/{name}" for name in app])
        require(version.macos_templates_file, [f"templates/{name}" for name in ["macos.zip", *texts]], True)
        if nuget:
            with zipfile.ZipFile(files / version.macos_file) as ours, zipfile.ZipFile(nuget) as released:
                for name in packages:
                    if ours.read(f"{resources}/GodotSharp/Tools/nupkgs/{name}") != released.read(f"nupkgs/{name}"):
                        fail(f"The {name} in {version.macos_file} isn't the one in {nuget.name}.")
    elif which == "android":
        file = version.android_templates_file
        require(file, [f"templates/{name}" for name in [*ANDROID_TEMPLATES.values(), *texts]], True)
        with zipfile.ZipFile(files / file) as archive:
            for name in ANDROID_TEMPLATES.values():
                check_android_template(version, name, archive.read(f"templates/{name}"))
    else:
        templates: list[str] = []
        for platform, arch in DESKTOP:
            folder = version.editor_folder(platform, arch)
            wanted = [*version.editor_binaries(platform, arch).values(), *LICENSES]
            wanted += [f"GodotSharp/{name}" for name in sharp]
            require(version.editor_file(platform, arch), [f"{folder}/{name}" for name in wanted])
            templates += version.template_binaries(platform, arch).values()
        if dlss:
            texts += [DLSS_TEMPLATES_LICENSE, DLSS_README]
        require(version.templates_file, [f"templates/{name}" for name in [*templates, *texts]], True)
        for platform, arch in DESKTOP:
            folder = version.editor_folder(platform, arch)
            with zipfile.ZipFile(files / version.editor_file(platform, arch)) as archive:
                for name in version.editor_binaries(platform, arch).values():
                    check_binary(version, name, archive.read(f"{folder}/{name}"), platform, arch, dlss)
            with zipfile.ZipFile(files / version.templates_file) as archive:
                for name in version.template_binaries(platform, arch).values():
                    check_binary(version, name, archive.read(f"templates/{name}"), platform, arch, dlss)
        require(version.nuget_file, [f"nupkgs/{name}" for name in [*packages, *LICENSES]], True)

    print(f"All {len(expected)} files are there and correct:")
    print((files / sums["sha256"]).read_text(encoding="utf-8"), end="")


def info() -> None:
    """Prints outputs for GitHub Actions: a pushed tag is the name of a release, anything else is a trial run."""
    publish = os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ.get("GITHUB_EVENT_NAME") == "push"
    version = Version(os.environ["GITHUB_REF_NAME"] if publish else TRIAL)
    if publish and version.name == TRIAL:
        fail(f"{TRIAL} is only for trial runs.")

    sys.path.insert(0, str(ROOT))
    import version as source

    number = f"{source.major}.{source.minor}" + (f".{source.patch}" if source.patch else "")
    if number != version.number:
        fail(f"{version.name} can't be built from the source code of Godot {number}.")
    print(f"version={version.name}")
    print(f"status={version.status}")
    print(f"publish={'true' if publish else 'false'}")
    dlss = os.environ.get("RELEASE_DLSS") or "no"
    if dlss not in ["yes", "no"]:
        fail(f'RELEASE_DLSS is "{dlss}", but it has to be "yes" or "no".')
    print(f"dlss={dlss}")


def notes(version: Version, before: "Path | None", dlss: bool) -> None:
    if before:
        # Keeps any changes made by hand.
        print(before.read_text(encoding="utf-8").replace(MAC_MISSING, MAC_ADDED), end="")
        return
    text = (ROOT / "misc" / "dist" / "release_notes.md").read_text(encoding="utf-8")
    values = {
        "version": version.name,
        "packages": version.packages,
        "templates": version.templates,
        "mac": MAC_MISSING,
        "dlss": DLSS_INCLUDED if dlss else DLSS_NOT_INCLUDED,
        "license": LICENSE_WITH_DLSS if dlss else LICENSE_WITHOUT_DLSS,
    }
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    print(text, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, description in {
        "info": "work out the version from the tag or branch of a GitHub Actions run",
        "desktop": "package everything but the Mac files",
        "macos": "package the Mac files (on a Mac)",
        "android": "package the Android export templates",
        "verify": "check finished files",
        "notes": "print the release notes",
    }.items():
        sub = commands.add_parser(command, help=description)
        if command != "info":
            sub.add_argument("--version", required=True, type=Version, help='release name, such as "4.8-refii1"')
        if command in ["desktop", "macos", "android"]:
            sub.add_argument("--bin", required=True, type=Path, help="folder with the binaries and GodotSharp")
            sub.add_argument("--out", required=True, type=Path, help="new folder for the release files")
        elif command == "verify":
            sub.add_argument("--set", required=True, choices=["desktop", "macos", "android"])
            sub.add_argument("--files", required=True, type=Path)
            sub.add_argument("--same-packages", type=Path, metavar="NUGET_ZIP", help="published C# packages to compare")
        elif command == "notes":
            sub.add_argument("--macos-added", type=Path, metavar="NOTES", help="published notes to update")
        if command in ["desktop", "verify", "notes"]:
            sub.add_argument("--dlss", choices=["yes", "no"], help="whether the release has NVIDIA's files for DLSS")
    args = parser.parse_args()

    # The Mac and Android never have DLSS. For the rest, there is no default, so that it can't be forgotten.
    never = ["macos", "android"]
    no_dlss = args.command in never or getattr(args, "set", "") in never or getattr(args, "macos_added", None)
    if args.command != "info" and not no_dlss and not args.dlss:
        parser.error("--dlss is required")
    dlss = not no_dlss and getattr(args, "dlss", "no") == "yes"

    if args.command == "info":
        info()
    elif args.command == "verify":
        verify(args.version, args.files, args.set, args.same_packages, dlss)
    elif args.command == "notes":
        notes(args.version, args.macos_added, dlss)
    else:
        os.makedirs(args.out)
        if args.command == "macos":
            package_macos(args.version, args.bin, args.out)
        elif args.command == "android":
            package_android(args.version, args.bin, args.out)
        else:
            package_desktop(args.version, args.bin, args.out, dlss)


if __name__ == "__main__":
    main()
