#!/usr/bin/env python3
"""Tests packaged release files on the system they are made for. Used by
`.github/workflows/release.yml` and `release_macos.yml`.

Unpacks the editor and export templates the way Return to Albion's build does, then exports a small C# project with them
and runs it.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from package_release import (
    BUILD_NAME,
    DLSS_FILES,
    DLSS_README,
    DLSS_SETTING,
    DLSS_TEMPLATES_LICENSE,
    FORBIDDEN_NAMES,
    PACKAGES,
    Version,
    file_sum,
    license_path,
)

NUGET_CONFIG = """<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="godot" value="{feed}" />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" protocolVersion="3" />
  </packageSources>
  <packageSourceMapping>
    <clear />
    <packageSource key="godot">
{patterns}
    </packageSource>
    <packageSource key="nuget.org">
      <package pattern="*" />
    </packageSource>
  </packageSourceMapping>
</configuration>
"""

PROJECT = f"""config_version=5

[application]

config/name="Smoke"
run/main_scene="res://main.tscn"
config/features=PackedStringArray("4.8", "C#")

[dotnet]

project/assembly_name="Smoke"

[rendering]

textures/vram_compression/import_etc2_astc=true
{DLSS_SETTING.removeprefix("rendering/")}={{dlss}}
"""

CSPROJ = """<Project Sdk="Godot.NET.Sdk/{packages}">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <EnableDynamicLoading>true</EnableDynamicLoading>
  </PropertyGroup>
</Project>
"""

SOLUTION = """Microsoft Visual Studio Solution File, Format Version 12.00
Project("{FAE04EC0-301F-11D3-BF4B-00C04F79EFBC}") = "Smoke", "Smoke.csproj", "{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}"
EndProject
Global
	GlobalSection(SolutionConfigurationPlatforms) = preSolution
		Debug|Any CPU = Debug|Any CPU
		ExportDebug|Any CPU = ExportDebug|Any CPU
		ExportRelease|Any CPU = ExportRelease|Any CPU
	EndGlobalSection
	GlobalSection(ProjectConfigurationPlatforms) = postSolution
		{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}.Debug|Any CPU.ActiveCfg = Debug|Any CPU
		{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}.Debug|Any CPU.Build.0 = Debug|Any CPU
		{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}.ExportDebug|Any CPU.ActiveCfg = ExportDebug|Any CPU
		{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}.ExportDebug|Any CPU.Build.0 = ExportDebug|Any CPU
		{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}.ExportRelease|Any CPU.ActiveCfg = ExportRelease|Any CPU
		{0D3F5C0E-6D0B-4F0C-9B0E-2B8E3C1A7F10}.ExportRelease|Any CPU.Build.0 = ExportRelease|Any CPU
	EndGlobalSection
EndGlobal
"""

SCENE = """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://Main.cs" id="1"]

[node name="Main" type="Node"]
script = ExtResource("1")
"""

# Path tracing is only in our engine, so this doesn't build with the official C# packages.
SCRIPT = """using Godot;

public partial class Main : Node
{
    public override void _Ready()
    {
        using var environment = new Environment { PathtracingEnabled = true, PathtracingMaxBounces = 5 };
        var result = new Godot.Collections.Dictionary
        {
            ["version"] = Engine.GetVersionInfo()["string"],
            ["arch"] = Engine.GetArchitectureName(),
            ["debug"] = OS.IsDebugBuild(),
            ["bounces"] = environment.PathtracingEnabled ? environment.PathtracingMaxBounces : 0,
        };
        // A file, because release exports have no console on Windows.
        System.IO.File.WriteAllText(System.Environment.GetEnvironmentVariable("SMOKE_RESULT"), Json.Stringify(result));
        GetTree().Quit();
    }
}
"""

# `nvidia_dlss/include_libraries` no longer exists. It is here to show that old presets still load and that it does nothing.
PRESET = """[preset.0]

name="Smoke"
platform="{platform}"
runnable=true
export_filter="all_resources"
include_filter=""
exclude_filter=""
export_path=""

[preset.0.options]

binary_format/architecture="{arch}"
binary_format/embed_pck=true
application/bundle_identifier="org.fable2recomp.smoke"
application/min_macos_version_arm64="13.0"
codesign/codesign=1
nvidia_dlss/include_libraries=true
notarization/notarization=0
"""


def run(command: "list[str | Path]", timeout: int, **options: str) -> str:
    print("+", *command, flush=True)
    environment = {**os.environ, **options}
    result = subprocess.run(
        [str(part) for part in command],
        env=environment,
        timeout=timeout,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    print(result.stdout, flush=True)
    if result.returncode != 0:
        sys.exit(f"ERROR: {Path(command[0]).name} failed with exit code {result.returncode}.")
    return result.stdout


def stage(version: Version, files: Path, work: Path, target: str, arch: str) -> "tuple[Path, Path]":
    """Returns the paths of the editor and of its C# packages."""
    unpacked = work / "unpacked"
    editor_dir = work / "godot"
    unpacked.mkdir()
    archive = files / version.editor_file(target, arch)
    if target == "macos":
        run(["ditto", "-x", "-k", archive, unpacked], 600)
        run(["ditto", unpacked / "Godot_mono.app", editor_dir / "Godot_mono.app"], 600)
        run(["codesign", "--verify", "--deep", "--strict", editor_dir / "Godot_mono.app"], 600)
        editor = editor_dir / "Godot_mono.app" / "Contents" / "MacOS" / "Godot"
        packages = editor_dir / "Godot_mono.app" / "Contents" / "Resources" / "GodotSharp" / "Tools" / "nupkgs"
        templates_file = version.macos_templates_file
        templates = ["macos.zip"]
    else:
        run(["cmake", "-E", "chdir", unpacked, "cmake", "-E", "tar", "xf", archive.resolve()], 600)
        shutil.copytree(unpacked / version.editor_folder(target, arch), editor_dir)
        editor = editor_dir / list(version.editor_binaries(target, arch).values())[-1]
        packages = editor_dir / "GodotSharp" / "Tools" / "nupkgs"
        templates_file = version.templates_file
        templates = list(version.template_binaries(target, arch).values())
    shutil.rmtree(unpacked)

    # Self-contained mode: the editor keeps its data, export templates included, next to itself.
    (editor_dir / "._sc_").touch()
    templates_dir = editor_dir / "editor_data" / "export_templates" / version.templates
    templates_dir.mkdir(parents=True)
    with zipfile.ZipFile(files / templates_file) as archive_file:
        for name in [*templates, "version.txt"]:
            (templates_dir / name).write_bytes(archive_file.read(f"templates/{name}"))
            (templates_dir / name).chmod(0o755)
    return editor, packages


def check_dlss(folder: Path, expected: dict[str, str]) -> None:
    found = {
        path.name: file_sum(path, "sha256")
        for path in folder.rglob("*")
        if path.is_file() and FORBIDDEN_NAMES.search(path.name)
    }
    if found != expected:
        sys.exit(f"ERROR: The export has these files from NVIDIA: {found}, expected {expected}.")


def main() -> None:
    # Windows would stop on characters that its own encoding doesn't have.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, type=Version, help='release name, such as "4.8-refii1"')
    parser.add_argument("--files", required=True, type=Path, help="folder with the release files")
    parser.add_argument("--work", required=True, type=Path, help="new folder to work in")
    parser.add_argument("--dlss", choices=["yes", "no"], default="no", help="whether the release has NVIDIA's files")
    parser.add_argument("--platform", required=True, choices=["linux", "windows", "macos"])
    parser.add_argument("--arch", required=True, choices=["x86_64", "arm64"])
    args = parser.parse_args()
    version: Version = args.version

    args.work.mkdir(parents=True)
    work = args.work.resolve()
    editor, packages = stage(version, args.files, work, args.platform, args.arch)

    reported = run([editor, "--headless", "--version"], 120).strip()
    if not reported.startswith(f"{version.templates}.{BUILD_NAME}."):
        sys.exit(f"ERROR: The editor says it is {reported}, expected {version.templates}.{BUILD_NAME}.")

    # The files that the exporter has to take from next to the editor. This only checks that they are copied, and that
    # they don't stop a headless start, which never creates a Vulkan device or uses DLSS. A normal start with them has to
    # be tried by hand, also without an NVIDIA graphics card and without Vulkan.
    dlss = dict(DLSS_FILES.get((args.platform, args.arch), {})) if args.dlss == "yes" else {}
    if dlss:
        dlss[DLSS_README] = file_sum(license_path(DLSS_README), "sha256")
    # Linux games have NVIDIA's static library in them, so they get its license even without the other files.
    notices = {name: dlss[name] for name in [DLSS_TEMPLATES_LICENSE, DLSS_README] if DLSS_TEMPLATES_LICENSE in dlss}

    project = work / "project"
    project.mkdir()
    export_platform = {"linux": "Linux", "windows": "Windows Desktop", "macos": "macOS"}[args.platform]
    patterns = "\n".join(f'      <package pattern="{package}" />' for package in PACKAGES)
    for name, text in {
        "NuGet.config": NUGET_CONFIG.format(feed=packages, patterns=patterns),
        "Smoke.csproj": CSPROJ.format(packages=version.packages),
        "Smoke.sln": SOLUTION,
        "main.tscn": SCENE,
        "Main.cs": SCRIPT,
    }.items():
        (project / name).write_text(text, encoding="utf-8", newline="\n")

    # A NuGet cache of its own, so that no other package of the same version gets in.
    # The build servers would keep the output pipe open.
    options = {
        "NUGET_PACKAGES": str(work / "nuget"),
        "MSBUILDDISABLENODEREUSE": "1",
        "DOTNET_CLI_DO_NOT_USE_MSBUILD_SERVER": "1",
        "UseSharedCompilation": "false",
    }
    for config in ["release", "debug"]:
        out = work / config
        out.mkdir()
        # DLSS is only on for the release export. The debug one has to run without NVIDIA's files and may not get them.
        include = bool(dlss) and config == "release"
        settings = PROJECT.format(dlss=str(include).lower())
        (project / "project.godot").write_text(settings, encoding="utf-8", newline="\n")
        preset = PRESET.format(platform=export_platform, arch=args.arch)
        (project / "export_presets.cfg").write_text(preset, encoding="utf-8", newline="\n")
        game = out / {"linux": f"Smoke.{args.arch}", "windows": "Smoke.exe", "macos": "Smoke.app"}[args.platform]
        run([editor, "--headless", "--path", project, f"--export-{config}", "Smoke", game], 900, **options)
        program = game / "Contents" / "MacOS" / "Smoke" if args.platform == "macos" else game
        if not program.is_file():
            sys.exit(f"ERROR: The export didn't create {program}.")
        check_dlss(out, dlss if include else notices)

        result_path = out / "result.json"
        run([program, "--headless"], 120, SMOKE_RESULT=str(result_path))
        if not result_path.is_file():
            sys.exit("ERROR: The exported C# project didn't run.")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        print(result, flush=True)
        expected = {"arch": args.arch, "debug": config == "debug", "bounces": 5}
        wrong = {key: result[key] for key, value in expected.items() if result[key] != value}
        if wrong or not result["version"].startswith(f"{version.number}-{version.status} "):
            sys.exit(f"ERROR: The exported project reported {result}, expected {expected} and {version.name}.")

    print(f"{version.name} works on {platform.platform()}.")


if __name__ == "__main__":
    main()
