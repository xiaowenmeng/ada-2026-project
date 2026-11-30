"""Obtain and checksum-verify the official Meituan export.

OpenAI Codex assisted with implementation.
"""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILENAME = "all_waybill_info_meituan_0322.csv"
SHA256 = "1d31aac21e17c11aec6ab0033d4040c03aea5bab1dfd60aa11e74d766bbd2c04"
SIZE = 121698401
SOURCE_COMMIT = "1f9b4288cee5a78d1e5da007fc306bbaa662fc6d"
URL = (
    "https://raw.githubusercontent.com/meituan/Meituan-INFORMS-TSL-Research-Challenge/"
    + SOURCE_COMMIT
    + "/"
    + FILENAME
    + ".zip"
)


def verify(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if Path(path).stat().st_size != SIZE or digest != SHA256:
        raise ValueError(f"Data version mismatch: {path}; SHA-256={digest}")


def obtain(destination, source=None):
    destination = Path(destination)
    if destination.exists():
        verify(destination)
        print(f"Already verified: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="waybill_", dir=destination.parent
    ) as temporary:
        temporary = Path(temporary)
        if source is None:
            source = temporary / "official.zip"
            print(f"Downloading {URL}", flush=True)
            with urlopen(URL, timeout=120) as response, source.open("wb") as output:
                shutil.copyfileobj(response, output)
        source = Path(source)
        candidate = temporary / FILENAME
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as archive:
                members = [
                    m
                    for m in archive.infolist()
                    if not m.is_dir() and Path(m.filename).name == FILENAME
                ]
                if len(members) != 1 or members[0].file_size != SIZE:
                    raise ValueError(
                        "Archive must contain exactly one expected CSV of the recorded size."
                    )
                # Stream only the named member; never extract arbitrary archive paths.
                with archive.open(members[0]) as stream, candidate.open("wb") as output:
                    shutil.copyfileobj(stream, output)
        else:
            shutil.copyfile(source, candidate)
        verify(candidate)
        # Exclusive creation preserves an existing file even if another process creates it.
        with destination.open("xb") as output, candidate.open("rb") as stream:
            shutil.copyfileobj(stream, output)
    print(f"Verified {SIZE:,} bytes; SHA-256 {SHA256}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="Local official ZIP or CSV; avoids network access."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    obtain(args.output_dir / FILENAME, args.input)


if __name__ == "__main__":
    main()
