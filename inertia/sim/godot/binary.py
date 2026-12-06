"""Find or install the Godot build the race server uses (4.6.3-stable).

The private simulator reads `GODOT_BIN`, like `find` here; otherwise Godot is
installed once under `~/.cache/inertia/godot/`, checked against the official
SHA-512.
"""

import hashlib
import os
import shutil
import stat
import urllib.request
import zipfile
from pathlib import Path

VERSION = "4.6.3-stable"
NAME = f"Godot_v{VERSION}_linux.x86_64"
URL = f"https://github.com/godotengine/godot/releases/download/{VERSION}/{NAME}.zip"
# From the release's SHA512-SUMS.txt.
SHA512 = (
    "a035258da32b77f966a5376f9fa29c30a6adde826a85ba918e1605bd1fc9823e"
    "ba7d85f1dd5e748956bd2ba72827c0025ffa11bb82aec91128c407a2e723c99c"
)
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "inertia" / "godot"


def find() -> Path:
    """`GODOT_BIN`, else the cached install, else an error saying how to install."""
    configured = os.environ.get("GODOT_BIN")
    if configured:
        return Path(configured)
    cached = CACHE / NAME
    if cached.is_file():
        return cached
    raise FileNotFoundError(
        f"Godot {VERSION} not found: run `uv run python -m inertia.sim godot-install` or set GODOT_BIN"
    )


def install() -> Path:
    """Download and verify Godot into the cache; returns the binary's path."""
    target = CACHE / NAME
    if target.is_file():
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / f"{NAME}.zip.part"
    digest = hashlib.sha512()
    with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as file:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            file.write(chunk)
    if digest.hexdigest() != SHA512:
        archive.unlink()
        raise RuntimeError(f"{URL} does not match the official SHA-512")
    with zipfile.ZipFile(archive) as bundle, bundle.open(NAME) as source, (CACHE / f"{NAME}.part").open("wb") as out:
        shutil.copyfileobj(source, out)
    archive.unlink()
    (CACHE / f"{NAME}.part").rename(target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target
