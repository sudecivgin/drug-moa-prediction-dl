"""Download BBBC021 metadata and (optionally) image archives.

    python scripts/download_bbbc021.py --metadata-only
    python scripts/download_bbbc021.py --plates 2      # metadata + first 2 plate archives
    python scripts/download_bbbc021.py --all           # everything (tens of GB)

The file names follow the dataset page at https://bbbc.broadinstitute.org/BBBC021 as we
expect them; check them against that page on the first run (see docs/dataset.md).
Existing files are skipped, so the script can be re-run after an interruption.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://data.broadinstitute.org/bbbc/BBBC021/"
METADATA = ["BBBC021_v1_image.csv", "BBBC021_v1_compound.csv", "BBBC021_v1_moa.csv"]


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip   {dest.name}")
        return
    print(f"fetch  {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def plate_archives(image_csv: Path) -> list[str]:
    """One zip per plate folder, named after the folder in the image table."""
    import pandas as pd

    folders = pd.read_csv(image_csv)["Image_PathName_DAPI"].drop_duplicates()
    return [f"BBBC021_v1_images_{Path(str(f)).name}.zip" for f in folders]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw", type=Path)
    p.add_argument("--base-url", default=BASE_URL)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--metadata-only", action="store_true")
    g.add_argument("--plates", type=int, help="download only the first N plate archives")
    g.add_argument("--all", action="store_true")
    p.add_argument("--no-extract", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name in METADATA:
        fetch(args.base_url + name, args.out / name)
    if args.metadata_only or not (args.plates or args.all):
        print("metadata done. Next: cellmoa index --images data/raw/BBBC021_v1_image.csv --moa data/raw/BBBC021_v1_moa.csv")
        return

    archives = plate_archives(args.out / METADATA[0])
    if args.plates:
        archives = archives[: args.plates]
    for name in archives:
        dest = args.out / name
        try:
            fetch(args.base_url + name, dest)
        except Exception as exc:  # keep going; report at the end
            print(f"FAILED {name}: {exc}", file=sys.stderr)
            continue
        if not args.no_extract:
            with zipfile.ZipFile(dest) as z:
                z.extractall(args.out)


if __name__ == "__main__":
    main()
