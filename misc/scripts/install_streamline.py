#!/usr/bin/env python3

if __name__ != "__main__":
    raise SystemExit(f'Utility script "{__file__}" should not be used as a module!')

import argparse
import hashlib
import os
import shutil
import urllib.request
import zipfile

# Windows builds load NVIDIA Streamline at run time, so it isn't needed to compile the engine. Its libraries aren't part
# of this repository. This downloads NVIDIA's own release of them and unpacks what the engine loads into bin/, next to
# the built editor. Files that are already there and intact are kept.
parser = argparse.ArgumentParser(description="Download the NVIDIA Streamline and DLSS libraries for Windows x86_64.")
parser.parse_args()

# This has to be compatible with the headers in thirdparty/streamline, which are from 2.10.0. The headers of 2.10.3 only
# differ in the version number, and it fixes a crash of frame generation.
streamline_version = "2.10.3"
archive_url = (
    "https://github.com/NVIDIA-RTX/Streamline/releases/download/"
    f"v{streamline_version}/streamline-sdk-v{streamline_version}.zip"
)
archive_checksum = "8564646ca6dd7c3960370d05b06054549563f499bfb93d160b46b7494a47bb3c"

# Name in bin/, path in the archive, SHA-256. The production libraries of the features that
# `StreamlineContext::initialize()` asks for, and nothing else. Keep `dlss_libraries` in
# platform/windows/export/export_plugin.cpp and DLSS_FILES in misc/scripts/package_release.py in sync.
files = [
    (
        "sl.interposer.dll",
        "bin/x64/sl.interposer.dll",
        "fabb19bb6495d743182c1bc51bcbbdc4481acc3dcaf445403f0b304a31a56ccc",
    ),
    ("sl.common.dll", "bin/x64/sl.common.dll", "eca8c0f1d4af654103a2f8b315e91fcd54ee4437570ac20c90ab78131c791274"),
    ("sl.dlss.dll", "bin/x64/sl.dlss.dll", "164750168cb36a79e7552e7fc74bf5723347f97f69e5d466167aa09623615c03"),
    ("sl.dlss_d.dll", "bin/x64/sl.dlss_d.dll", "7a36e3452a28cf56d5656890a5dbeb089d452ed18fbe502c7d5e23209f7dcfce"),
    ("sl.dlss_g.dll", "bin/x64/sl.dlss_g.dll", "29b1e42a5f5447b0e39687017f7fd70dff09c3b1c9a4e7a592f3faed4a053ae0"),
    ("sl.nis.dll", "bin/x64/sl.nis.dll", "f8641e13326ede4ace056cbfead7b18b3cd11f696fec07b003b5d295e8588b21"),
    ("sl.pcl.dll", "bin/x64/sl.pcl.dll", "14941cd6bbfdfe339574a148998b0c75ce083be6327a3e1725f5d7d1db851dc6"),
    ("sl.reflex.dll", "bin/x64/sl.reflex.dll", "2fb1d61aa0b693a2294929ffc91799b70e231b1f22f610bf8b3ff17b911d06a7"),
    ("nvngx_dlss.dll", "bin/x64/nvngx_dlss.dll", "a8f23de8116727a160a196f9f43604284cd973d801a62bb68c19c828f78e5f3b"),
    ("nvngx_dlssd.dll", "bin/x64/nvngx_dlssd.dll", "fbf5a6a0a6667e23c1aff783d77cffabc4b6a8951fcac9b861e627125eab7db8"),
    ("nvngx_dlssg.dll", "bin/x64/nvngx_dlssg.dll", "f66510b59cc2407226d2b38eb5c023abf8e43a40f28cb4b4eee0ed3af8645816"),
    (
        "NvLowLatencyVk.dll",
        "bin/x64/NvLowLatencyVk.dll",
        "2a77dc3e1c724b7eea5755be0ae7423752e79a2459fae72181a9f00e3507e5d6",
    ),
    (
        "nvidia-dlss-license.txt",
        "bin/x64/nvngx_dlss.license.txt",
        "3027f23ca5a46dd9cb8183fbd522983a86f64d7daac5982912bf9f214671f294",
    ),
    (
        "nvidia-reflex-license.txt",
        "bin/x64/reflex.license.txt",
        "ebf83c07fb3b2939908c3795d887afde3161c89a28ba391724efc784ce1bdabe",
    ),
    (
        "nvidia-nis-license.txt",
        "bin/x64/nis.license.txt",
        "f80ecfbce8a84a5b4c1c59dc5a9f0ee9cf5a989c9fba3a9486ee874f7595a454",
    ),
    (
        "nvidia-streamline-license.txt",
        "license.txt",
        "7b6f23e7d6f3ad6292f9308d2b42cdc3d82ae4e9b2abb55f230279d83bedd43d",
    ),
    (
        "nvidia-streamline-3rd-party-licenses.md",
        "3rd-party-licenses.md",
        "4d5d9b8436d36cee01d27b7607634987618eef970b550f6b7ef03e82f9a6e473",
    ),
]

root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
bin_folder = os.path.join(root, "bin")


def file_checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def is_intact(name, checksum):
    path = os.path.join(bin_folder, name)
    return os.path.isfile(path) and file_checksum(path) == checksum


def install(archive):
    print(f"Downloading NVIDIA Streamline {streamline_version} (about 210 MB) from {archive_url} ...")
    try:
        with urllib.request.urlopen(archive_url, timeout=60) as response, open(archive, "wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
    except OSError as error:
        raise SystemExit(f"Could not download {archive_url}: {error}")
    if file_checksum(archive) != archive_checksum:
        raise SystemExit(f"Checksum mismatch for {archive_url}")

    with zipfile.ZipFile(archive) as sdk:
        for name, path, checksum in files:
            data = sdk.read(path)
            if hashlib.sha256(data).hexdigest() != checksum:
                raise SystemExit(f"Checksum mismatch for {path} in {archive_url}")
            with open(os.path.join(bin_folder, name), "wb") as f:
                f.write(data)


os.makedirs(bin_folder, exist_ok=True)
if not all(is_intact(name, checksum) for name, _, checksum in files):
    archive = os.path.join(bin_folder, "streamline-sdk.zip.part")
    try:
        install(archive)
    finally:
        if os.path.exists(archive):
            os.remove(archive)
    print(
        f"NVIDIA Streamline {streamline_version} installed successfully in {bin_folder}.\n"
        "Using it means accepting NVIDIA's licenses, see the nvidia-*-license.txt files there. They also have terms for "
        "releasing games with DLSS."
    )

# Exported games with DLSS get this copy.
shutil.copyfile(
    os.path.join(root, "misc", "dist", "nvidia-dlss-readme.txt"), os.path.join(bin_folder, "nvidia-dlss-readme.txt")
)
