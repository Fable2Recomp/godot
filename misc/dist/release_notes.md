A build of our own version of the Godot game engine, with hardware ray tracing. It is based on Godot 4.8 and is the engine behind Return to Albion.

**This is not an official Godot release.** Please don't report problems with it to the Godot project. The official engine is at [godotengine.org](https://godotengine.org).

### If you only want to play

You don't need anything from this page. The game comes with everything it needs.

### If you make mods or build the game yourself

The launcher and the build scripts download the right files for you. To get the editor by hand, pick the one for your computer:

| Computer | Editor |
|---|---|
| Windows | `Godot_v{version}_mono_win64.zip` |
| Windows on ARM | `Godot_v{version}_mono_windows_arm64.zip` |
| Linux | `Godot_v{version}_mono_linux_x86_64.zip` |
| Linux on ARM | `Godot_v{version}_mono_linux_arm64.zip` |
| Mac with Apple silicon | `Godot_v{version}_mono_macos.arm64.zip` |

{mac}

- You also need the [.NET 10 SDK](https://dotnet.microsoft.com/download).
- To export a game, you need the export templates: `Godot_v{version}_mono_export_templates.tpz`, or for the Mac `Godot_v{version}_mono_macos.arm64_export_templates.tpz`. They belong in the folder `{templates}`. There are none for Android, iOS and the web.
- C# projects need `Godot.NET.Sdk/{packages}`. These packages are not on nuget.org. They are in the editor, in `GodotSharp/Tools/nupkgs`, and in `Godot_v{version}_nuget.zip`.

### Good to know

- **Windows and Mac will warn you.** The files are not signed with a paid certificate. On Windows, choose "More info", then "Run anyway". On a Mac, try to open the editor once, then allow it in System Settings under "Privacy & Security".
- **Linux** needs glibc 2.35 or newer, for example Ubuntu 22.04. **Macs** need macOS 13 or newer and Apple silicon.
- **Ray tracing** needs Vulkan and a graphics card that supports it. It doesn't work with Direct3D 12 or on Macs.
- **DLSS:** there are no NVIDIA files in this release. On Windows (not on ARM), the engine can load NVIDIA's Streamline files for DLSS if you put them next to the program yourself. That is untested with this build. The Linux version here was built without DLSS. FSR works on graphics cards of all makers.
- **Visual Studio:** the editor can't open scripts in Visual Studio, because the libraries for that may not be shared. Visual Studio Code and Rider work.
- **Windows on ARM** has no occlusion culling, because the library for it can't be built there.

You can check your downloads with `SHA256-SUMS.txt` or `SHA512-SUMS.txt`. The Mac files have their own lists, which end in `-macos.txt`.

The engine is free under the MIT license. See `LICENSE.txt`, `COPYRIGHT.txt` and `THIRD_PARTY_BINARIES.txt`.
