"""Find or install the Godot build the race server uses (4.6.3-stable).

The private simulator reads `GODOT_BIN`, like `find` here; otherwise Godot is
installed once under `~/.cache/inertia/godot/`, checked against the official
SHA-512. The race server runs the Linux build; on macOS we install the macOS
build (the whole signed app bundle, which macOS needs) for local renders.
"""

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = "4.6.3-stable"
RELEASE = f"https://github.com/godotengine/godot/releases/download/{VERSION}"
# Archive, binary inside it, and the archive's SHA-512 from the release's SHA512-SUMS.txt.
BUILDS = {
    "linux": (
        f"Godot_v{VERSION}_linux.x86_64.zip",
        f"Godot_v{VERSION}_linux.x86_64",
        "a035258da32b77f966a5376f9fa29c30a6adde826a85ba918e1605bd1fc9823e"
        "ba7d85f1dd5e748956bd2ba72827c0025ffa11bb82aec91128c407a2e723c99c",
    ),
    "darwin": (
        f"Godot_v{VERSION}_macos.universal.zip",
        "Godot.app/Contents/MacOS/Godot",
        "0155bbc8dcf179edab4ef08e3dbbd4480d7434ab1990cb3fb25517d453b1b657"
        "87c7fe6dfc8824b15ff25e1fdcec59e8584f765054106894fee00311868c3964",
    ),
}
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "inertia" / "godot"


def _build() -> tuple[str, str, str]:
    platform = "darwin" if sys.platform == "darwin" else "linux"
    return BUILDS[platform]


def _target() -> Path:
    archive, member, _ = _build()
    return CACHE / archive.removesuffix(".zip") / member


def find() -> Path:
    """`GODOT_BIN`, else the cached install, else an error saying how to install."""
    configured = os.environ.get("GODOT_BIN")
    if configured:
        return Path(configured)
    cached = _target()
    if cached.is_file():
        return cached
    raise FileNotFoundError(
        f"Godot {VERSION} not found: run `uv run python -m inertia.sim godot-install` or set GODOT_BIN"
    )


def install() -> Path:
    """Download and verify Godot into the cache; returns the binary's path."""
    archive_name, member, sha512 = _build()
    target = _target()
    if target.is_file():
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / f"{archive_name}.part"
    digest = hashlib.sha512()
    with urllib.request.urlopen(f"{RELEASE}/{archive_name}", timeout=60) as response, archive.open("wb") as file:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            file.write(chunk)
    if digest.hexdigest() != sha512:
        archive.unlink()
        raise RuntimeError(f"{archive_name} does not match the official SHA-512")
    folder = CACHE / archive_name.removesuffix(".zip")
    partial = folder.with_name(f"{folder.name}.part")
    shutil.rmtree(partial, ignore_errors=True)
    if sys.platform == "darwin":
        # ditto keeps the bundle's symlinks and signature intact.
        subprocess.run(["ditto", "-x", "-k", str(archive), str(partial)], check=True)
    else:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extract(member, partial)
    archive.unlink()
    partial.rename(folder)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target
