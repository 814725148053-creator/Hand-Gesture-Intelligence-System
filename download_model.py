"""Download and verify the MediaPipe Hand Landmarker model bundle.

Usage:
    python download_model.py
    python download_model.py --dest models/hand_landmarker.task
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_DEST = Path(__file__).parent / "models" / "hand_landmarker.task"
MIN_EXPECTED_BYTES = 1_000_000  # Sanity check: valid bundle is ~7.5 MB


def download_model(dest: Path = DEFAULT_DEST, url: str = MODEL_URL) -> Path:
    """Download the model bundle atomically to `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"Downloading MediaPipe HandLandmarker model from:\n  {url}")
    print(f"Destination:\n  {dest}")

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            chunk_size = 64 * 1024

            with tmp_path.open("wb") as out:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = (downloaded / total) * 100
                        print(f"\rProgress: {pct:5.1f}% ({downloaded / 1e6:.2f} / {total / 1e6:.2f} MB)", end="")
            print()

        if downloaded < MIN_EXPECTED_BYTES:
            raise RuntimeError(
                f"Downloaded file is unexpectedly small ({downloaded} bytes). "
                "Please check your network or download manually."
            )

        tmp_path.replace(dest)
        print(f"Model saved successfully ({downloaded / 1e6:.2f} MB).")
        return dest

    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download model: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MediaPipe HandLandmarker model.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help=f"Output path for hand_landmarker.task (default: {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists.",
    )
    args = parser.parse_args()

    if args.dest.exists() and not args.force:
        size_mb = args.dest.stat().st_size / 1e6
        print(f"Model already exists at {args.dest} ({size_mb:.2f} MB). Use --force to re-download.")
        return 0

    try:
        download_model(args.dest)
        return 0
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
