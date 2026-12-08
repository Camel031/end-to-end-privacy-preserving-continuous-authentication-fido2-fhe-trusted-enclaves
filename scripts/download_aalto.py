"""Download and extract the Aalto Keystrokes dataset (Dhakal et al. CHI 2018).

Source: https://userinterfaces.aalto.fi/136Mkeystrokes/

The zip is ~1.4 GB. After extraction the structure is:

    data/aalto/Keystrokes/
        files_ids.txt
        files/<participant_id>.txt

Each per-user TSV has columns:
    PARTICIPANT_ID  TEST_SECTION_ID  SENTENCE  USER_INPUT
    KEYSTROKE_ID    PRESS_TIME       RELEASE_TIME  LETTER  KEYCODE

PRESS_TIME / RELEASE_TIME are in milliseconds.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Optional

import requests

AALTO_URL = "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip"


def _download_with_progress(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        with open(out, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100.0 * downloaded / total
                    sys.stdout.write(f"\r  download {downloaded/1e9:.2f} GB / {total/1e9:.2f} GB ({pct:5.1f}%)")
                    sys.stdout.flush()
        sys.stdout.write("\n")


def fetch_aalto_zip(zip_path: Path) -> None:
    """Download Keystrokes.zip if it is not already present."""
    if zip_path.exists() and zip_path.stat().st_size > 0:
        print(f"  reusing existing {zip_path}")
        return
    print(f"  downloading from {AALTO_URL}")
    _download_with_progress(AALTO_URL, zip_path)


def extract_aalto_zip(zip_path: Path, out_dir: Path) -> Path:
    """Extract the Aalto zip and return the directory containing per-user TSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    files_dir = out_dir / "Keystrokes" / "files"
    if not files_dir.is_dir():
        raise RuntimeError(
            f"Expected {files_dir} after extraction; the zip layout has changed."
        )
    return files_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=Path("data/aalto/Keystrokes.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/aalto"))
    args = parser.parse_args()

    fetch_aalto_zip(args.zip)
    files_dir = extract_aalto_zip(args.zip, args.out)
    n = sum(1 for _ in files_dir.glob("*.txt"))
    print(f"Extracted {n} per-user TSVs into {files_dir}")


if __name__ == "__main__":
    main()
