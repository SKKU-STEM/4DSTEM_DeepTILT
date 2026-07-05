#!/usr/bin/env python3
"""Download external data/model files for 4DSTEM_DeepTILT from Google Drive.

Usage
-----
python scripts/download_external_files.py --config configs/external_files_google_drive.yaml

The Google Drive files must be shared as "Anyone with the link can view".
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download DeepTILT external files from Google Drive.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/external_files_google_drive.yaml"),
        help="YAML file containing Google Drive IDs and local output paths.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite files if they already exist.",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    if not isinstance(manifest, dict) or "files" not in manifest:
        raise ValueError("Manifest must contain a top-level 'files' list.")
    return manifest


def main() -> None:
    args = parse_args()

    try:
        import gdown
    except ImportError as exc:
        raise SystemExit(
            "The 'gdown' package is required. Install it with:\n\n"
            "    pip install gdown\n"
        ) from exc

    manifest = load_manifest(args.config)

    for item in manifest["files"]:
        name = item["name"]
        file_id = item["google_drive_id"]
        output_path = Path(item["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not args.overwrite:
            print(f"[SKIP] {name}: already exists at {output_path}")
            continue

        url = f"https://drive.google.com/uc?id={file_id}"
        print(f"[DOWNLOAD] {name}")
        print(f"           -> {output_path}")
        gdown.download(url=url, output=str(output_path), quiet=False, fuzzy=True)

    print("Done.")


if __name__ == "__main__":
    main()
