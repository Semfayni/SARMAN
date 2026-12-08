"""Download the bundled Kyiv demo scene (Sentinel-1C, 24 Nov 2025) into images/.

Usage:  python scripts/get_demo_scene.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "https://github.com/Semfayni/SARMAN/releases/download/demo-scene-kyiv-2025-11-24"
FILES = {
    "VV.tiff": (888314954, "85fb63d349f060b40c780717e2e4f064179d731b6dde6eb99ccc351a8e727216"),
    "VH.tiff": (888314954, "8d282486ba610170dd77cc30b4f57495573b90a9aaac5a353e2280625c5f18e7"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, size: int, digest: str) -> None:
    dst = ROOT / "images" / name
    if dst.exists() and dst.stat().st_size == size:
        print(f"{name}: already present")
        return
    part = dst.with_name(name + ".part")
    done = 0
    with requests.get(f"{RELEASE}/{name}", stream=True, timeout=60) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\r{name}: {done / 1e6:,.0f} / {size / 1e6:,.0f} MB", end="", flush=True)
    print()
    if part.stat().st_size != size or sha256(part) != digest:
        part.unlink()
        sys.exit(f"{name}: download incomplete or corrupted. Run the script again.")
    part.replace(dst)
    print(f"{name}: OK")


def main() -> None:
    (ROOT / "images").mkdir(exist_ok=True)
    for name, (size, digest) in FILES.items():
        download(name, size, digest)
    print("Demo scene ready. Start the app and choose the bundled Kyiv scene.")


if __name__ == "__main__":
    main()
