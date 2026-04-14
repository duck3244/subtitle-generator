#!/usr/bin/env python3
"""Download minimal test fixtures from license-clean public sources.

Usage:
    python scripts/fetch_test_data.py

Fetches the LibriSpeech sample automatically. Common Voice clips require
manual download (the dataset gates downloads behind an email form), so this
script prints instructions for those.

All sources and their licenses are documented in tests/fixtures/LICENSES.md.
"""

import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_MEMBER = "LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac"
LIBRISPEECH_OUT = FIXTURES / "librispeech_sample.flac"


def _human(bytes_n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if bytes_n < 1024:
            return f"{bytes_n:.1f} {unit}"
        bytes_n /= 1024
    return f"{bytes_n:.1f} TB"


def _download(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk = 1024 * 64
        with open(dest, "wb") as f:
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                f.write(buf)
                downloaded += len(buf)
                if total:
                    pct = downloaded / total * 100
                    print(
                        f"\r  {_human(downloaded)} / {_human(total)} "
                        f"({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()


def fetch_librispeech() -> None:
    if LIBRISPEECH_OUT.exists():
        print(f"[skip] {LIBRISPEECH_OUT.name} already present")
        return
    print("== LibriSpeech sample (CC-BY 4.0) ==")
    print("Downloading dev-clean.tar.gz (~337 MB) to extract a single 10s clip.")
    print("The tarball is removed after extraction.")
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / "dev-clean.tar.gz"
        _download(LIBRISPEECH_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tar:
            try:
                member = tar.getmember(LIBRISPEECH_MEMBER)
            except KeyError:
                sys.exit(
                    f"Expected member {LIBRISPEECH_MEMBER} not found in archive"
                )
            extracted = tar.extractfile(member)
            if extracted is None:
                sys.exit("Failed to extract LibriSpeech member")
            LIBRISPEECH_OUT.write_bytes(extracted.read())
    print(f"[ok] wrote {LIBRISPEECH_OUT}")


def print_common_voice_instructions() -> None:
    print()
    print("== Mozilla Common Voice (CC0) ==")
    print("Common Voice gates downloads behind an email form, so this script")
    print("cannot fetch it automatically. To add Korean + English samples:")
    print()
    print("  1. Visit https://commonvoice.mozilla.org/datasets")
    print("  2. Pick a recent 'Common Voice Delta Segment' for Korean (~MB) and")
    print("     English. Provide an email when prompted; download starts.")
    print("  3. Extract any single short clip from each language's 'clips/'")
    print("     directory and copy them as:")
    print(f"       {FIXTURES / 'commonvoice_ko_sample.mp3'}")
    print(f"       {FIXTURES / 'commonvoice_en_sample.mp3'}")
    print()
    print("These clips are CC0 — no attribution required, but provenance is")
    print("still recorded in tests/fixtures/LICENSES.md.")


def main() -> int:
    try:
        fetch_librispeech()
    except Exception as e:
        print(f"[error] LibriSpeech download failed: {e}", file=sys.stderr)
        return 1
    print_common_voice_instructions()
    print()
    print("Done. Run `pytest -m e2e` to exercise the end-to-end smoke tests.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
