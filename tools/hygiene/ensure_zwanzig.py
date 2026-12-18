#!/usr/bin/env python3
"""Resolve the pinned zwanzig binary, downloading + verifying it on first use.

stdout: the absolute path of the binary (nothing else).
stderr: progress and errors.
Usage:
    ensure_zwanzig.py                 # print binary path
    ensure_zwanzig.py -- <args...>    # run zwanzig with <args> (exit code passed through)

Every failure is loud: unsupported platform, network error, checksum mismatch
(the bad download is deleted), unsafe archive member, or missing binary.
"""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "v0.18.0"
ZIG_FRONTEND = "0.17.1"
BASE_URL = f"https://github.com/forketyfork/zwanzig/releases/download/{VERSION}"
DOWNLOAD_TIMEOUT_S = 120

# (system, machine) -> (archive name, sha256)
ARTIFACTS: dict[tuple[str, str], tuple[str, str]] = {
    ("Darwin", "arm64"): (
        f"zwanzig-{VERSION}-zig-{ZIG_FRONTEND}-macos-aarch64.tar.gz",
        "6fb483159a55e26619da4e5a81a7fabbd5f143110b3cd649cbcb8b247ffc4d86",
    ),
    ("Linux", "x86_64"): (
        f"zwanzig-{VERSION}-zig-{ZIG_FRONTEND}-linux-x86_64.tar.gz",
        "9870cd569e3380651c87e5107cc2dd7f341bf12eca8fcd155ef4cea94fc119f7",
    ),
    ("Windows", "AMD64"): (
        f"zwanzig-{VERSION}-zig-{ZIG_FRONTEND}-windows-x86_64.zip",
        "ee598cf97e28a52254e36a2e137d6a27b7ed024fe52e44fe9097ab047aec5216",
    ),
}

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".zig-cache" / "tools" / f"zwanzig-{VERSION}"


def die(msg: str) -> "NoReturn":  # type: ignore[name-defined]  # noqa: F821
    print(f"ensure_zwanzig: ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def binary_name() -> str:
    return "zwanzig.exe" if platform.system() == "Windows" else "zwanzig"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_member_name(name: str, dest: Path) -> None:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or name.startswith(("/", "\\")) or ":" in p.parts[0]:
        die(f"unsafe archive member path: {name!r}")
    resolved_dest = dest.resolve()
    target = (resolved_dest / p).resolve()
    if not target.is_relative_to(resolved_dest):
        die(f"archive member escapes destination: {name!r}")


def extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                check_member_name(info.filename, dest)
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    die(f"unsupported symlink in zip archive: {info.filename!r}")
            zf.extractall(dest)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            for m in tf.getmembers():
                check_member_name(m.name, dest)
                if not (m.isreg() or m.isdir()):
                    die(f"unsupported archive member type for {m.name!r}")
            kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tf.extractall(dest, **kwargs)  # members also validated above


def locate_binary(root: Path) -> Path:
    """Binary may sit at the archive root or one directory down."""
    name = binary_name()
    direct = root / name
    if direct.is_file():
        return direct
    nested = [p for p in root.glob(f"*/{name}") if p.is_file()]
    if len(nested) == 1:
        return nested[0]
    die(f"archive did not contain exactly one {name} (looked in {root})")


def install() -> None:
    key = (platform.system(), platform.machine())
    if key not in ARTIFACTS:
        die(f"no pinned zwanzig {VERSION} artifact for platform {key}; supported: {sorted(ARTIFACTS)}")
    archive_name, expected = ARTIFACTS[key]
    url = f"{BASE_URL}/{archive_name}"

    CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"zwanzig-{VERSION}-", dir=CACHE_DIR.parent))
    try:
        archive = work / archive_name
        print(f"ensure_zwanzig: downloading {url}", file=sys.stderr)
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp, archive.open("wb") as out:
                shutil.copyfileobj(resp, out)
        except OSError as e:  # URLError/HTTPError/timeouts are OSError subclasses
            die(f"download failed for {url}: {e}")

        actual = sha256_of(archive)
        if actual != expected:
            archive.unlink()
            die(f"SHA256 mismatch for {archive_name}: expected {expected}, got {actual} (download deleted)")

        staged = work / "extracted"
        extract(archive, staged)
        binary = locate_binary(staged)
        binary.chmod(binary.stat().st_mode | 0o111)
        publish_dir = binary.parent

        # Atomic publish: rename the directory containing the binary into place.
        if CACHE_DIR.exists() and not (CACHE_DIR / binary_name()).is_file():
            shutil.rmtree(CACHE_DIR, ignore_errors=True)
        try:
            os.rename(publish_dir, CACHE_DIR)
        except OSError as e:
            if not (CACHE_DIR / binary_name()).is_file():
                die(f"failed to publish {publish_dir} -> {CACHE_DIR}: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def resolve() -> Path:
    binary = CACHE_DIR / binary_name()
    if not binary.is_file():
        install()
    if not binary.is_file():
        die(f"install finished but {binary} is missing")
    if not os.access(binary, os.X_OK):
        binary.chmod(binary.stat().st_mode | 0o111)
    return binary


def main(argv: list[str]) -> int:
    binary = resolve()
    if not argv:
        print(binary)
        return 0
    if argv[0] != "--":
        die("usage: ensure_zwanzig.py [-- <zwanzig args...>]")
    try:
        return subprocess.run([str(binary), *argv[1:]], cwd=REPO_ROOT, timeout=600).returncode
    except subprocess.TimeoutExpired:
        die("zwanzig timed out after 600s")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
